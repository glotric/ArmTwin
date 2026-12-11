"""The arm PLC on its own: this script plays both the tracker (MAIN.cmd) and the robot (MAIN.actualDeg, simCount).
Needs the PLC running and nothing else talking to it. Run on the Mac:  uv run python tests/test_plc.py
Times are generous: in the Parallels VM the PLC clock runs at ~0.53x real time."""
import time

import pyads

HOME = [0, -90, 90, -90, -90, 0]
LR6, LR9 = pyads.PLCTYPE_LREAL * 6, pyads.PLCTYPE_LREAL * 9
pyads.open_port()
pyads.set_local_address('192.168.2.2.1.1')
pyads.close_port()
plc = pyads.Connection('10.211.55.3.1.1', 851, '10.211.55.3')
plc.open()
rd = lambda name, t=pyads.PLCTYPE_LREAL: plc.read_by_name('MAIN.' + name, t)
seq = int(rd('cmd', LR9)[0])


def send(q, grip=0.0, active=1, seconds=0.0):
    """Send the same command every 50 ms for `seconds` (at least once), as the tracker does."""
    global seq
    end = time.monotonic() + seconds
    while True:
        seq += 1
        plc.write_by_name('MAIN.cmd', [seq, *q, grip, active], LR9)
        if time.monotonic() >= end:
            return
        time.sleep(0.05)


def check(label, ok, value):
    print(f'{label}: {value}')
    assert ok, label


fresh = rd('state', pyads.PLCTYPE_INT) == 0  # PLC just started, has not seen the robot yet
plc.write_by_name('MAIN.actualDeg', HOME, LR6)
plc.write_by_name('MAIN.simCount', 1, pyads.PLCTYPE_UDINT)
time.sleep(0.3)
sp = rd('setpointDeg', LR6)
if fresh:
    check('Starts where the robot is', all(abs(a - b) < 0.01 for a, b in zip(sp, HOME)), [round(x, 2) for x in sp])
else:
    print('Starts where the robot is: skipped, the PLC had already started (restart TwinCAT to test it)')

target = [30, -60, 60, -90, -90, 45]
send(target, seconds=0.4)
check('Follows: state 2', rd('state', pyads.PLCTYPE_INT) == 2, rd('state', pyads.PLCTYPE_INT))
peak = 0
for _ in range(20):
    send(target, seconds=0.1)
    peak = max(peak, max(abs(v) for v in rd('velocityDeg', LR6)))
check('Speed limit 120 deg/s', 0 < peak <= 120.01, round(peak, 1))
send(target, seconds=1.5)
sp = rd('setpointDeg', LR6)
check('Reaches the target', all(abs(a - b) < 0.5 for a, b in zip(sp, target)), [round(x, 1) for x in sp])

send([30, -60, 200, -90, -90, 45], seconds=3)
elbow = rd('setpointDeg', LR6)[2]
check('Elbow stops at its 160 deg limit', 159.5 < elbow <= 160, round(elbow, 2))

send(HOME, active=0, seconds=1)
a = rd('setpointDeg', LR6)
send(HOME, active=0, seconds=0.5)
b = rd('setpointDeg', LR6)
check('Fist holds still', rd('state', pyads.PLCTYPE_INT) == 1 and a == b, [round(x, 1) for x in b])

send(HOME, grip=1, seconds=2.5)
check('Gripper closes', abs(rd('gripSetpoint') - 1) < 1e-6, rd('gripSetpoint'))

send([150, -90, 90, -90, -90, 0], seconds=0.5)  # a long move under way...
time.sleep(1.5)  # ...then the tracker goes silent: 500 ms of PLC time ~ 1 s here
a = rd('setpointDeg', LR6)
time.sleep(0.5)
b = rd('setpointDeg', LR6)
check('Frozen stream: stops mid-move and holds', not rd('streamFresh', pyads.PLCTYPE_BOOL) and a == b and 0 < b[0] < 140,
      [round(x, 1) for x in b])

send(HOME, seconds=4)  # leave it at home for the next run
plc.close()
print('ok')
