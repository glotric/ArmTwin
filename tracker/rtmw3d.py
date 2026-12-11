"""RTMW3D-x on the Jetson GPU (TensorRT fp16): one person's 133 COCO-WholeBody keypoints in 3D, returned as the
33-point pose and 21-point right hand that arm_track.solve() takes (camera axes: x right, y down, z away, metres).

Engine, built once on the Jetson (~12 min; then ~12 ms per frame on the Orin):
  /usr/src/tensorrt/bin/trtexec --onnx=rtmw3d-x-384x288.onnx --saveEngine=rtmw3d-x-384x288-fp16.engine --fp16
ONNX: https://huggingface.co/Soykaf/RTMW3D-x (rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx).

The model gives x, y in image pixels and z as depth in metres relative to the hips (MMPose SimCC3DLabel). Pixels
become metres with a scale from the body itself (shoulder width + torso height), so no camera calibration is needed.
"""
import cv2
import numpy as np

W, H = 288, 384  # model input, pixels
Z_RANGE = 2.1744869  # metres: the training codec's depth range
MEAN, STD = np.array([123.675, 116.28, 103.53], np.float32), np.array([58.395, 57.12, 57.375], np.float32)
BODY = {5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24}  # COCO-WholeBody -> MediaPipe pose index
ARM = (6, 8, 10)  # right shoulder, elbow, wrist: needed to follow
R_HAND = slice(112, 133)  # right hand, same 21-point order as MediaPipe's
# shortcut: a typical adult's shoulder width + shoulder-to-hip height sets pixels -> metres; a child or a much
# smaller or larger person changes how far depth tilts the arm, upgrade with a calibration pose if that shows
SH_HIP = 0.37 + 0.50
MIN_SCORE = 0.3


class Engine:
    """A TensorRT engine with one input and its outputs in engine order, run synchronously."""
    def __init__(self, path):
        import tensorrt as trt
        from cuda import cudart
        self.cudart = cudart
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(path, 'rb').read())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.host, self.dev = {}, {}
        for n in names:
            self.host[n] = np.zeros(tuple(self.engine.get_tensor_shape(n)), trt.nptype(self.engine.get_tensor_dtype(n)))
            self.dev[n] = self.ck(cudart.cudaMalloc(self.host[n].nbytes))
            self.ctx.set_tensor_address(n, self.dev[n])
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.outs = [n for n in names if n != self.inp]
        self.stream = self.ck(cudart.cudaStreamCreate())

    def ck(self, res):
        err, *val = res
        if err != self.cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f'CUDA: {err}')
        return val[0] if val else None

    def __call__(self, x):
        c = self.cudart
        np.copyto(self.host[self.inp], x)
        self.ck(c.cudaMemcpy(self.dev[self.inp], self.host[self.inp].ctypes.data, x.nbytes,
                             c.cudaMemcpyKind.cudaMemcpyHostToDevice))
        if not self.ctx.execute_async_v3(self.stream):
            raise RuntimeError('TensorRT inference failed')
        self.ck(c.cudaStreamSynchronize(self.stream))
        for n in self.outs:
            self.ck(c.cudaMemcpy(self.host[n].ctypes.data, self.dev[n], self.host[n].nbytes,
                                 c.cudaMemcpyKind.cudaMemcpyDeviceToHost))
        return [self.host[n] for n in self.outs]


class Tracker:
    """frame (BGR) -> (pose 33x3 or None, pose pixels, right hand 21x3 or None, hand pixels). Crops round the person
    found in the last frame (the whole frame when nobody was found), as the model expects one person per crop."""
    def __init__(self, engine):
        self.engine = Engine(engine) if isinstance(engine, str) else engine
        self.box = None

    def __call__(self, frame):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.box or (0, 0, w, h)
        cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.25, (y1 - y0) * 1.25
        bw = max(bw, bh * W / H)  # fit the model's 3:4 aspect, keeping all of the box
        k = W / bw  # model pixels per image pixel
        crop = cv2.warpAffine(frame, np.float32([[k, 0, W / 2 - k * cx], [0, k, H / 2 - k * cy]]), (W, H))
        x = ((cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) - MEAN) / STD).transpose(2, 0, 1)[None]
        sx, sy, sz = (o.reshape(133, -1) for o in self.engine(x.astype(np.float32)))
        score = np.minimum(sx.max(1), sy.max(1))
        u = (sx.argmax(1) / 2 - W / 2) / k + cx  # SimCC bins are half pixels
        v = (sy.argmax(1) / 2 - H / 2) / k + cy
        z = (sz.argmax(1) / 2 / (W / 2) - 1) * Z_RANGE

        seen = score > MIN_SCORE
        body = seen[:17]
        if body.sum() < 5:
            self.box = None
            return None, None, None, None
        pts = np.c_[u, v][np.r_[np.flatnonzero(body), 91 + np.flatnonzero(seen[91:])]]
        self.box = (*pts.min(0), *pts.max(0))
        if not seen[list(ARM)].all():
            return None, None, None, None

        mid = lambda a, b: (np.array([u[a], v[a]]) + [u[b], v[b]]) / 2
        px = np.hypot(u[5] - u[6], v[5] - v[6]) + np.linalg.norm(mid(5, 6) - mid(11, 12))
        m = SH_HIP / max(px, 1e-6)  # metres per image pixel at the person
        p3 = np.c_[u * m, v * m, z]
        pose, pose_px = np.zeros((33, 3)), np.zeros((33, 2))
        for c, mp in BODY.items():
            pose[mp], pose_px[mp] = p3[c], (u[c], v[c])
        hand = p3[R_HAND] if score[R_HAND].mean() > MIN_SCORE else None
        hand_px = np.c_[u, v][R_HAND] if hand is not None else None
        return pose, pose_px, hand, hand_px
