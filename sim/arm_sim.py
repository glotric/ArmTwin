#!/usr/bin/env python3
"""The virtual robot: a UR5e with a Robotiq 2F-85 gripper in MuJoCo, driven by the TwinCAT PLC like real servo drives.

  uv run mjpython sim/arm_sim.py              PLC in the loop (needs the PLC running)
  uv run mjpython sim/arm_sim.py --direct     no PLC: the tracker's targets go straight to the joints (tuning)

Two jobs, because the TwinCAT ADS router takes one connection per source IP and the Jetson's ADS traffic would also
come from this Mac (10.211.55.2):
  gateway:   takes the tracker's JSON lines on 127.0.0.1:5700 (the Jetson reaches it through ssh -R) and writes each
             to MAIN.cmd.
  simulator: every 20 ms reads MAIN.setpointDeg and MAIN.gripSetpoint, feeds them to the joint position servos,
             steps the physics in real time and writes the measured joints back to MAIN.actualDeg (encoders).
ADS from the Mac uses the Net ID the Windows router already routes to 10.211.55.2 (192.168.2.2.1.1, the Jetson's
from the Dubli demo; only one of the two may use it at a time).
"""
import argparse, json, os, socket, threading, time

import mujoco
import mujoco.viewer
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MENAGERIE = os.path.join(ROOT, 'third_party', 'mujoco_menagerie')
HOME = [0, -90, 90, -90, -90, 0]  # degrees
MOUNT = 1.0  # m: the robot stands on a pedestal at shoulder height, so it can hang its arm down like you


def build():
    arm = mujoco.MjSpec.from_file(os.path.join(MENAGERIE, 'universal_robots_ur5e', 'scene.xml'))
    grip = mujoco.MjSpec.from_file(os.path.join(MENAGERIE, 'robotiq_2f85', '2f85.xml'))
    arm.option.impratio, arm.option.cone = 10, mujoco.mjtCone.mjCONE_ELLIPTIC  # what the gripper model asks for
    arm.attach(grip, site=arm.site('attachment_site'), prefix='gripper/')
    arm.body('base').pos = [0, 0, MOUNT]
    arm.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.06, MOUNT / 2, 0], pos=[0, 0, MOUNT / 2],
                           rgba=[0.3, 0.3, 0.35, 1], contype=0, conaffinity=0)
    m = arm.compile()
    d = mujoco.MjData(m)
    d.qpos[:6] = d.ctrl[:6] = np.radians(HOME)
    mujoco.mj_forward(m, d)
    return m, d


class Plc:
    def __init__(self, net_id, ip, local):
        import pyads
        self.pyads, self.target, self.conn, self.retry, self.lock = pyads, (net_id, 851, ip), None, 0.0, threading.Lock()
        pyads.open_port()
        pyads.set_local_address(local)
        pyads.close_port()

    def call(self, fn):
        """Run fn(connection) under the lock; on any ADS error drop the connection, retry after a second, -> None."""
        with self.lock:
            if self.conn is None:
                if time.monotonic() < self.retry:
                    return None
                try:
                    self.conn = self.pyads.Connection(*self.target)
                    self.conn.open()
                    self.conn.read_state()
                    print('PLC connected', flush=True)
                except Exception as e:
                    return self.fail(e)
            try:
                return fn(self.conn)
            except Exception as e:
                return self.fail(e)

    def fail(self, e):
        print('ADS:', e, flush=True)
        try:
            self.conn and self.conn.close()
        except Exception:
            pass
        self.conn, self.retry = None, time.monotonic() + 1
        return None


def gateway(port, on_msg):
    """Accept the tracker (one at a time) and hand every JSON line to on_msg."""
    srv = socket.create_server(('127.0.0.1', port))
    while True:
        conn, _ = srv.accept()
        print('tracker connected', flush=True)
        with conn, conn.makefile('r') as lines:
            for line in lines:
                try:
                    on_msg(json.loads(line))
                except (ValueError, KeyError) as e:
                    print('bad line from tracker:', e, flush=True)
        print('tracker gone', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--direct', action='store_true', help='no PLC: tracker targets drive the joints directly')
    ap.add_argument('--port', type=int, default=5700, help='where the tracker connects')
    ap.add_argument('--plc', default='10.211.55.3.1.1', help='AMS Net ID of the PLC runtime')
    ap.add_argument('--ip', default='10.211.55.3', help='Windows ADS router address')
    ap.add_argument('--local', default='192.168.2.2.1.1', help='Net ID the router has a route for (to this Mac)')
    a = ap.parse_args()

    m, d = build()
    pyads = None if a.direct else __import__('pyads')
    plc = None if a.direct else Plc(a.plc, a.ip, a.local)
    want = {'q': HOME, 'grip': 0.0, 'active': 0}  # direct mode: the tracker's last targets

    def on_msg(msg):
        if plc:
            cmd = [msg['seq'], *msg['q'], msg['grip'], msg['active']]
            plc.call(lambda c: c.write_by_name('MAIN.cmd', cmd, pyads.PLCTYPE_LREAL * 9))
        elif msg['active']:
            want.update(msg)
    threading.Thread(target=gateway, args=(a.port, on_msg), daemon=True).start()

    count = 0
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = [-0.3, 0, MOUNT]  # from behind the robot: it moves the way you move
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 180, -20, 2.6
        start = time.monotonic() - d.time
        while viewer.is_running():
            tick = time.monotonic()
            actual = np.degrees(d.qpos[:6]).tolist()
            count += 1
            if plc:
                def exchange(c):
                    sp = c.read_by_name('MAIN.setpointDeg', pyads.PLCTYPE_LREAL * 6)
                    g = c.read_by_name('MAIN.gripSetpoint', pyads.PLCTYPE_LREAL)
                    c.write_by_name('MAIN.actualDeg', actual, pyads.PLCTYPE_LREAL * 6)
                    c.write_by_name('MAIN.simCount', count, pyads.PLCTYPE_UDINT)
                    return sp, g
                got = plc.call(exchange)
                if got:  # offline: the drives keep their last setpoint, as real ones would hold position
                    d.ctrl[:6] = np.radians(got[0])
                    d.ctrl[6] = 255 * min(max(got[1], 0), 1)
            else:
                d.ctrl[:6] = np.radians(want['q'])
                d.ctrl[6] = 255 * want['grip']
            while d.time < time.monotonic() - start:  # physics in real time, never more than 40 ms behind
                if time.monotonic() - start - d.time > 0.04:
                    start = time.monotonic() - d.time
                mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(max(0.0, 0.02 - (time.monotonic() - tick)))


if __name__ == '__main__':
    main()
