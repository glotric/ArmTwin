"""The tracker's joint mapping checked against MuJoCo's own UR5e model, with made-up people: no camera, model or PLC.
Run on the Mac:  uv run python tests/test_mapping.py"""
import math, os, sys

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'tracker'))
from arm_track import HOME, fist, grip, solve, wrap

m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, 'third_party/mujoco_menagerie/universal_robots_ur5e/scene.xml'))
d = mujoco.MjData(m)
F, Rt, U = np.array([1., 0, 0]), np.array([0., 1, 0]), np.array([0., 0, 1])  # body: forward, right, up


def cam(v):
    """Body (forward, right, up) -> MediaPipe camera axes (x right, y down, z away) for a person facing the camera."""
    return np.array([-v[1], -v[2], -v[0]])


def person(A, B):
    """33 pose world landmarks: shoulders, hips, right elbow and wrist, arm segments A and B (body axes, metres)."""
    p = np.zeros((33, 3))
    p[11], p[12] = cam(-0.18 * Rt + 0.5 * U), cam(0.18 * Rt + 0.5 * U)
    p[23], p[24] = cam(-0.1 * Rt), cam(0.1 * Rt)
    p[14] = p[12] + cam(0.3 * A)
    p[16] = p[14] + cam(0.27 * B)
    return p


def hand(H, P):
    """21 hand world landmarks: wrist 0, middle knuckle 9 along H, index 5 and little finger 17 across the palm along P."""
    h = np.zeros((21, 3))
    h[9] = cam(0.09 * H)
    h[5], h[17] = cam(0.08 * H - 0.03 * P), cam(0.07 * H + 0.03 * P)
    for tip in (8, 12, 16, 20):  # fingers straight
        h[tip - 2], h[tip] = cam(0.12 * H), cam(0.17 * H)
    h[4] = cam(0.05 * H - 0.08 * P)  # thumb out: pinch open
    return h


def to_robot(v):
    return np.array([-v[0], v[1], v[2]])  # robot -x = forward, +y = right, +z = up


def angle(a, b):
    return math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def check(name, A, B, H, P, in_plane=True):
    A, B, H, P = (np.array(v, float) / np.linalg.norm(v) for v in (A, B, H, P))
    q = solve(person(A, B), hand(H, P), list(HOME))
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    axis = d.xaxis[1]  # lift/elbow axis: the links are offset sideways along it
    flat = lambda v: v - v @ axis * axis
    upper = flat(d.body('forearm_link').xpos - d.body('upper_arm_link').xpos)
    fore = flat(d.body('wrist_1_link').xpos - d.body('forearm_link').xpos)
    tool = d.site('attachment_site').xmat.reshape(3, 3)
    P_flat = to_robot(P) - to_robot(P) @ to_robot(H) * to_robot(H)
    errs = {'wrist direction': angle(upper + fore, to_robot(0.3 * A + 0.27 * B)),
            'elbow bend': abs(angle(upper, fore) - angle(A, B)),
            'tool': angle(tool[:, 2], to_robot(H)), 'roll': angle(tool[:, 0], P_flat)}
    if in_plane:  # a pose the UR5e can copy: each link points like yours (link length ratios differ a little)
        errs |= {'upper arm': angle(upper, to_robot(A)) / 3, 'forearm': angle(fore, to_robot(B)) / 3}
    print(f'{name:34s} q = {[round(math.degrees(x)) for x in q]}  max error {max(errs.values()):.2f} deg ({max(errs, key=errs.get)})')
    assert max(errs.values()) < 1.0, (name, errs)
    return q


check('arm straight forward', F, F, F, Rt)
check('arm to the right, forearm forward', Rt, F, F, -U, in_plane=False)
check('upper arm down, forearm forward', -U + 0.05 * F, F, F + 0.3 * Rt, U)
check('arm raised, forearm forward', U + 0.1 * F, F, -U + F, Rt)
check('reaching forward and down', F - U, F - 0.5 * U, -U, Rt)
check('hand bent up, forearm a bit sideways', F, F + 0.2 * Rt, U + F, -Rt + U, in_plane=False)

# Continuity: arm swept from the right side round to the front; no joint may jump.
prev = list(HOME)
for deg in range(90, -1, -5):
    a = math.radians(deg)
    q = solve(person(math.cos(a) * F + math.sin(a) * Rt, F), hand(F, -U), prev)
    assert prev == list(HOME) or max(abs(x - y) for x, y in zip(q, prev)) < math.radians(40), (deg, q, prev)
    prev = q

# An elbow that drifted a turn (seen live as J3 = -397 deg) must come back as a real bend, not be clamped by the PLC.
q = solve(person(F, F), hand(F, -U), [0, 0, math.radians(-397), 0, 0, 0])
assert abs(q[2]) < math.radians(10), q
# Joints wound up as seen live (J1 +342, J2 +386, J5 +261) must stay inside the PLC's ±350° and keep their angle.
wound = [math.radians(d) for d in (342, 386, -98, -200, 261, 32)]
q = solve(person(F, F), hand(F, -U), wound)
assert all(abs(x) <= math.radians(340) for x in q), [round(math.degrees(x)) for x in q]
ref = solve(person(F, F), hand(F, -U), list(HOME))
assert all(abs(wrap(x - y)) < 1e-6 for x, y in zip(q, ref)), (q, ref)

h = hand(F, Rt)
assert not fist(h) and grip(h) == 0.0, 'open hand: active, gripper open'
h[4] = h[8]  # thumb on index tip
assert grip(h) == 1.0, 'pinch closes'
for tip in (8, 12, 16, 20):
    h[tip] = cam(0.03 * F)
assert fist(h), 'fist'
print('ok')
