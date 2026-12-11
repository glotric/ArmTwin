#!/usr/bin/env python3
"""Track your right arm and hand in the camera and send 6 robot joint targets + gripper, once per processed frame.

  ~/dubli-vision-venv/bin/python arm_track.py 'tcp://127.0.0.1:5600?listen=1' --serve 8091 --send 127.0.0.1:5700

MediaPipe's pose landmarker gives shoulders, hips, right elbow and wrist in metres (world landmarks); its hand
landmarker gives the right hand. The robot (a UR5e) stands where you stand and faces where you face:
  joints 1-3 copy your shoulder and elbow: pan = where your arm points around you, lift = how high the upper arm is,
             elbow = the bend between upper arm and forearm.
  joints 4-6 are solved exactly so the gripper points where your hand points (wrist to middle knuckle), rolled like
             your palm (index knuckle to little-finger knuckle).
  gripper:   pinch thumb and index tip together to close.
  fist:      the arm holds still (active = 0), as it does with nobody in view.
Each processed frame sends one JSON line {"seq", "active", "q" (6 joint degrees), "grip" (0 open .. 1 closed)} to the
Mac's arm_sim.py, which writes it to the PLC. The PLC decides how the arm actually moves.
"""
import argparse, json, math, os, socket, time

import cv2
import numpy as np

L_SH, R_SH, R_EL, R_WR, L_HIP, R_HIP = 11, 12, 14, 16, 23, 24   # MediaPipe pose landmarks (the person's own sides)
OPEN, CLOSED = 0.8, 0.25  # thumb-to-index-tip distance / palm length: gripper open above, closed below
# UR5e at all joints 0 (measured in MuJoCo): tool frame columns x, y, z in the robot base frame.
M = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
HOME = [0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0]  # UR5e home, radians
LIMIT = math.radians(340)  # inside the PLC's ±350° joint limit (twincat MAIN.MAX_DEG)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def robot_frame(pose):
    """33 pose world landmarks (camera axes: x right, y down, z away) -> 3x3 whose rows are the robot base x, y, z in
    camera axes. Robot -x = your forward, +y = your right, +z = up (the UR5e's arm points along -x at pan 0)."""
    p = np.asarray(pose, float)
    right = unit(p[R_SH] - p[L_SH])
    up = p[L_SH] + p[R_SH] - p[L_HIP] - p[R_HIP]
    up = unit(up - up @ right * right)
    return np.array([-np.cross(up, right), right, up])


def arm_joints(A, B, prev):
    """Upper arm A and forearm B in the robot frame -> (pan, lift, elbow) radians. The elbow copies your elbow bend;
    pan and lift put the robot's wrist in the same direction from its shoulder as yours. A UR5e bends only in a
    vertical plane (lift and elbow axes are parallel and horizontal), so a sideways bend of your arm becomes the
    same bend in the vertical plane through your wrist. UR5e: lift = -elevation of the upper arm, elbow = upper-arm
    angle minus forearm angle; links 0.425 and 0.392 m."""
    S = A + B
    h = S[:2]  # shoulder to wrist, seen from above: where the arm points around you
    if np.linalg.norm(h) < 0.25 * (np.linalg.norm(A) + np.linalg.norm(B)):
        h = A[:2]  # wrist nearly above or below the shoulder: use the upper arm
    phi = math.atan2(h[1], h[0]) if np.linalg.norm(h) > 0.1 * np.linalg.norm(A) else prev[0] + math.pi
    u = np.array([math.cos(phi), math.sin(phi)])
    bend = math.acos(np.clip(A @ B / max(np.linalg.norm(A) * np.linalg.norm(B), 1e-9), -1, 1))
    in_plane = math.atan2(A[2], A[:2] @ u) - math.atan2(B[2], B[:2] @ u)  # your bend seen in that vertical plane
    side = math.copysign(1, wrap(in_plane)) if abs(wrap(in_plane)) > 0.3 * bend else math.copysign(1, prev[2] or 1)
    offset = math.atan2(0.392 * math.sin(bend), 0.425 + 0.392 * math.cos(bend))  # wrist line to upper arm, robot
    t1 = math.atan2(S[2], S[:2] @ u) + side * offset
    return wrap(phi - math.pi), -t1, side * bend


def wrist_joints(q123, tool, prev):
    """Joints 1-3 and the wanted tool orientation (3x3, columns x, y, z in the robot frame) -> (q4, q5, q6) radians.
    UR5e wrist axes at zero are -y, -z, -y, so Rarm^T * tool * M^T = Ry(-q4) Rz(-q5) Ry(-q6): Euler Y-Z-Y."""
    W = (rot_z(q123[0]) @ rot_y(-(q123[1] + q123[2]))).T @ tool @ M.T
    sb = math.hypot(W[0, 1], W[2, 1])
    if sb < math.sin(math.radians(8)) and W[1, 1] > 0:
        # Singular: tool along the wrist_1 axis, so q4 and q6 do the same thing. Keep q4 and turn q6 only.
        return prev[0], 0.0, prev[0] - math.atan2(W[0, 2], W[0, 0])
    best = None
    for s in (1, -1):  # the two solutions; take the one nearest the last pose so the wrist never flips
        b = math.atan2(s * sb, W[1, 1])
        a, c = math.atan2(s * W[2, 1], -s * W[0, 1]), math.atan2(s * W[1, 2], s * W[1, 0])
        q = (-a, -b, -c)
        cost = sum(abs(wrap(x - y)) for x, y in zip(q, prev))
        if best is None or cost < best[0]:
            best = (cost, q)
    return best[1]


def tool_frame(hand, R):
    """21 hand world landmarks (camera axes) -> wanted tool orientation in the robot frame: z = wrist to middle
    knuckle, x = index knuckle to little-finger knuckle (across the palm), y = z cross x."""
    h = np.asarray(hand, float)
    z = unit(R @ (h[9] - h[0]))
    x = R @ (h[17] - h[5])
    x = unit(x - x @ z * z)
    return np.column_stack([x, np.cross(z, x), z])


def fist(h):
    """All four fingers curled: each fingertip nearer the wrist than its middle joint."""
    return all(math.dist(h[0], h[tip]) < math.dist(h[0], h[tip - 2]) for tip in (8, 12, 16, 20))


def grip(h):
    r = math.dist(h[4], h[8]) / max(math.dist(h[0], h[9]), 1e-6)
    return min(max((OPEN - r) / (OPEN - CLOSED), 0.0), 1.0)


def solve(pose, hand, prev):
    """pose: 33 world landmarks, hand: 21 hand world landmarks of the right hand or None; prev: last 6 joints in
    radians -> 6 joints in radians, unwrapped next to prev so no joint ever swings the long way round."""
    R = robot_frame(pose)
    p = np.asarray(pose, float)
    A, B = R @ (p[R_EL] - p[R_SH]), R @ (p[R_WR] - p[R_EL])
    q = list(arm_joints(A, B, prev))
    q += wrist_joints(q, tool_frame(hand, R), prev[3:]) if hand is not None else prev[3:]
    # the elbow is a bend (±180°, PLC limit ±160°): unwrapping it would let it drift by 360° and get clamped
    out = [x if i == 2 else y + wrap(x - y) for i, (x, y) in enumerate(zip(q, prev))]
    # the others may wind up past the PLC's ±350° and get stuck there: take the same angle one turn back instead
    return [x - math.copysign(2 * math.pi, x) if abs(x) > LIMIT else x for x in out]


class Link:
    """JSON lines to arm_sim.py on the Mac. Never blocks the camera loop for long: a failed send drops the connection
    and the next try waits a second."""
    def __init__(self, addr):
        host, port = addr.rsplit(':', 1)
        self.addr, self.sock, self.retry, self.seq = (host, int(port)), None, 0.0, 0

    def send(self, active, q, g):
        if self.sock is None:
            if time.monotonic() < self.retry:
                return False
            try:
                self.sock = socket.create_connection(self.addr, timeout=0.5)
            except OSError:
                self.retry = time.monotonic() + 1
                return False
        self.seq = self.seq % 1_000_000 + 1
        msg = {'seq': self.seq, 'active': int(active), 'q': [round(math.degrees(x), 2) for x in q], 'grip': round(g, 3)}
        try:
            self.sock.sendall((json.dumps(msg) + '\n').encode())
            return True
        except OSError:
            self.sock.close()
            self.sock, self.retry = None, time.monotonic() + 1
            return False


def draw(frame, pose_px, hand_px, active, q, g, linked, fps):
    """Mirrored picture with your right arm (orange), right hand (green) and what is sent."""
    w = frame.shape[1]
    frame = cv2.flip(frame, 1)
    m = lambda p: (int(w - p[0]), int(p[1]))
    if pose_px is not None:
        for a, b in ((L_SH, R_SH), (R_SH, R_EL), (R_EL, R_WR), (R_SH, R_HIP), (L_SH, L_HIP), (L_HIP, R_HIP)):
            arm = (a, b) in ((R_SH, R_EL), (R_EL, R_WR))
            cv2.line(frame, m(pose_px[a]), m(pose_px[b]), (0, 200, 255) if arm else (160, 160, 160), 5)
    for p in ([] if hand_px is None else hand_px):
        cv2.circle(frame, m(p), 4, (0, 255, 0), -1)
    lines = ['FOLLOWING' if active else 'HOLD (fist or nobody)',
             '  '.join(f'J{i + 1} {math.degrees(x):+.0f}' for i, x in enumerate(q[:3])),
             '  '.join(f'J{i + 4} {math.degrees(x):+.0f}' for i, x in enumerate(q[3:])),
             f'grip {g:.2f}   ' + ('sim linked' if linked else 'sim NOT linked') + f'   {fps:.0f} fps']
    for i, text in enumerate(lines):
        for colour, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(frame, text, (20, 50 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, thick, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', help='stream URL, camera number or video file')
    ap.add_argument('--serve', type=int, help='live view on http://127.0.0.1:PORT/')
    ap.add_argument('--send', default='127.0.0.1:5700', help="arm_sim.py's address (through the SSH tunnel)")
    ap.add_argument('--pose-model', default=os.path.expanduser('~/models/pose_landmarker_full.task'))
    ap.add_argument('--hand-model', default=os.path.expanduser('~/models/hand_landmarker.task'))
    ap.add_argument('--rtmw3d', metavar='ENGINE', help='track with RTMW3D on the GPU (TensorRT engine) instead of '
                    'MediaPipe on the CPU, e.g. ~/models/rtmw3d-x-384x288-fp16.engine')
    a = ap.parse_args()

    import stream
    if a.rtmw3d:
        import rtmw3d
        detect = rtmw3d.Tracker(os.path.expanduser(a.rtmw3d))
    else:
        detect = mediapipe_detector(a.pose_model, a.hand_model)
    link, out = Link(a.send), stream.LiveOut(a.serve) if a.serve else None
    q, g, last, fps = list(HOME), 0.0, None, 0.0
    for _, frame, _ in stream.frames([a.src]):
        now = time.monotonic()
        pose, pose_px, hand, hand_px = detect(frame)
        active = pose is not None and not (hand is not None and fist(hand))
        if active:
            q = solve(pose, hand, q)
            if hand is not None:
                g = grip(hand)
        linked = link.send(active, q, g)
        if last:
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
        last = now
        if out:
            out.write(draw(frame, pose_px, hand_px, active, q, g, linked, fps))
        else:
            print(active, [round(math.degrees(x)) for x in q], round(g, 2), flush=True)


def mediapipe_detector(pose_model, hand_model):
    """frame (BGR) -> (pose 33 world landmarks or None, pose pixels, right hand 21 world landmarks or None, pixels)."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    video = vision.RunningMode.VIDEO
    poser = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=pose_model), running_mode=video, num_poses=1))
    hander = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=hand_model), running_mode=video, num_hands=2))
    ms = 0

    def detect(frame):
        nonlocal ms
        ms = max(ms + 1, int(time.monotonic() * 1000))  # the landmarkers need strictly increasing timestamps
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pres, hres = poser.detect_for_video(img, ms), hander.detect_for_video(img, ms)
        h, w = frame.shape[:2]
        pose = [(p.x, p.y, p.z) for p in pres.pose_world_landmarks[0]] if pres.pose_world_landmarks else None
        pose_px = [(p.x * w, p.y * h) for p in pres.pose_landmarks[0]] if pres.pose_landmarks else None
        for world, marks, side in zip(hres.hand_world_landmarks, hres.hand_landmarks, hres.handedness):
            if side[0].category_name == 'Right':  # the user's own side on this camera (checked live in Dubli)
                return pose, pose_px, [(p.x, p.y, p.z) for p in world], [(p.x * w, p.y * h) for p in marks]
        return pose, pose_px, None, None
    return detect


if __name__ == '__main__':
    main()
