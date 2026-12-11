#!/usr/bin/env python3
"""RTMW3D crop and decode without a GPU: a fake engine answers with peaks exactly where known keypoints are; the
tracker must return them in image pixels and metres, and crop round the person on the next frame."""
import os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tracker'))
import rtmw3d
from rtmw3d import H, W, Z_RANGE

frame = np.zeros((720, 1280, 3), np.uint8)
rng = np.random.default_rng(1)
u = rng.uniform(450, 830, 133)  # image pixels of all 133 keypoints
v = rng.uniform(150, 650, 133)
z = rng.uniform(-0.5, 0.5, 133)  # metres from the hips, + away from the camera
u[[5, 6, 11, 12]], v[[5, 6, 11, 12]] = [740, 540, 720, 560], [300, 300, 560, 560]  # shoulders 200 px, torso 260 px


class FakeEngine:
    """Answers for the crop the test expects: one peak per keypoint where it should be."""
    def __init__(self):
        self.calls = []

    def __call__(self, x):
        assert x.shape == (1, 3, H, W) and x.dtype == np.float32
        cx, cy, k = self.calls.pop(0)
        out = [np.zeros((1, 133, 2 * W)), np.zeros((1, 133, 2 * H)), np.zeros((1, 133, 2 * W))]
        bins = [((u - cx) * k + W / 2) * 2, ((v - cy) * k + H / 2) * 2, (z / Z_RANGE + 1) * W]
        for o, b in zip(out, bins):
            o[0, np.arange(133), np.clip(np.round(b).astype(int), 0, o.shape[2] - 1)] = 1.0
        return out


e = FakeEngine()
t = rtmw3d.Tracker(e)

# First frame: nobody seen before, so the whole frame (1280 wide -> 1600 with padding) is the crop.
e.calls.append((640, 360, W / 1600))
pose, px, hand, hpx = t(frame)
step = 1600 / W / 2  # image pixels per SimCC bin
assert np.allclose(px[12], [u[6], v[6]], atol=step) and np.allclose(px[16], [u[10], v[10]], atol=step), px[[12, 16]]
assert np.allclose(hpx, np.c_[u, v][112:133], atol=step)
m = rtmw3d.SH_HIP / (200 + 260)
assert np.allclose(pose[14], [u[8] * m, v[8] * m, z[8]], atol=step * m + Z_RANGE / W), (pose[14], u[8] * m)
assert hand is not None and len(hand) == 21

# Second frame: crops round the person found, padded by 1.25 and widened to the model's 3:4.
x0, y0 = min(u[:17].min(), u[91:].min()), min(v[:17].min(), v[91:].min())
x1, y1 = max(u[:17].max(), u[91:].max()), max(v[:17].max(), v[91:].max())
assert np.allclose(t.box, (x0, y0, x1, y1), atol=step), (t.box, (x0, y0, x1, y1))
bw = max((t.box[2] - t.box[0]) * 1.25, (t.box[3] - t.box[1]) * 1.25 * W / H)
e.calls.append(((t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2, W / bw))
pose2, px2, _, _ = t(frame)
assert np.allclose(px2[12], [u[6], v[6]], atol=bw / W / 2), (px2[12], u[6], v[6])
print('ok')
