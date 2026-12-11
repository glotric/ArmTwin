# ArmTwin

Move your right arm in front of the Mac's webcam; a simulated 6-axis robot arm (UR5e with a Robotiq 2F-85 gripper)
follows it, controlled by a Beckhoff TwinCAT PLC like a real robot with servo drives. No hardware needed.

```text
Mac webcam --ffmpeg--> SSH -L --> Jetson tracker/arm_track.py  (MediaPipe pose + hand -> 6 joint targets + gripper)
                                     |  JSON lines, SSH -R 5700
                                     v
Mac sim/arm_sim.py  --ADS-->  TwinCAT PLC (Parallels VM)  --ADS-->  sim/arm_sim.py  (MuJoCo: drives, physics, encoders)
    gateway: MAIN.cmd            limits, speed and acceleration       MAIN.setpointDeg -> joints, MAIN.actualDeg <- joints
```

The Mac is the only ADS client: the TwinCAT ADS router takes one connection per source IP, and the Jetson's ADS
traffic would also arrive from the Mac (10.211.55.2) through the tunnel. The Mac uses Net ID 192.168.2.2.1.1, which the
Windows router already routes to 10.211.55.2 (set up for Dubli's pointing demo): run only one of the two at a time.

## How you drive it

| You | Robot |
|---|---|
| Upper arm and elbow | Joints 1-3. Your elbow bend is copied; pan and lift put the robot's wrist in the same direction from its shoulder as yours. A UR5e bends only in a vertical plane, so a sideways bend of your arm becomes the same bend in the vertical plane through your wrist. |
| Hand direction and palm | Joints 4-6, solved exactly so the gripper points where your hand points (wrist to middle knuckle) and rolls like your palm. |
| Pinch thumb and index | Gripper closes. |
| Fist, or nobody in view | The arm brakes and holds. |

The robot stands where you stand and faces where you face, on a 1 m pedestal so it can hang its arm down like you.
The 3D view looks from behind it, so it moves the way you move.

## Run

One-time setup on the Mac (models are a sparse clone of MuJoCo Menagerie, 45 MB):

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie && git -C third_party/mujoco_menagerie sparse-checkout set universal_robots_ur5e robotiq_2f85
```

On the Jetson: `~/armtwin/` holds `arm_track.py`, `rtmw3d.py` and `stream.py` (copy them with scp), `~/models/` holds
`pose_landmarker_full.task` and `hand_landmarker.task`; it uses the Dubli vision venv (MediaPipe 1.3).

GPU tracking (`--rtmw3d`, ~23 frames/s instead of ~4): one RTMW3D-x model for body and both hands, as a TensorRT
engine built once on the Jetson (~12 min):

```bash
cd ~/models && curl -L -o rtmw3d-x-384x288.onnx https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx && /usr/src/tensorrt/bin/trtexec --onnx=rtmw3d-x-384x288.onnx --saveEngine=rtmw3d-x-384x288-fp16.engine --fp16 --memPoolSize=workspace:1024
```

1. PLC: open `twincat/ArmTwin.sln` in XAE, target 10.211.55.3.1.1, Activate Configuration (the 7-day TC3 trial
   license must be valid). It replaces whatever the runtime ran before (e.g. Dubli's PLC).
2. Simulator (Mac, opens the 3D window):
   ```bash
   uv run mjpython sim/arm_sim.py
   ```
3. Tracker (Jetson, through the Mac), live view on http://127.0.0.1:8091:
   ```bash
   ssh -L 5600:127.0.0.1:5600 -L 8091:127.0.0.1:8091 -R 5700:127.0.0.1:5700 jetson 'cd armtwin && ~/dubli-vision-venv/bin/python -u arm_track.py "tcp://127.0.0.1:5600?listen=1" --serve 8091 --send 127.0.0.1:5700'
   ```
   Add `--rtmw3d ~/models/rtmw3d-x-384x288-fp16.engine` (inside the quotes) to track on the GPU instead of MediaPipe.
4. Webcam (Mac):
   ```bash
   ffmpeg -f avfoundation -pixel_format nv12 -framerate 30 -video_size 1280x720 -i "0:none" -c:v libx264 -preset ultrafast -tune zerolatency -g 30 -b:v 2M -f mpegts tcp://127.0.0.1:5600
   ```

`uv run mjpython sim/arm_sim.py --direct` skips the PLC: the tracker's targets go straight to the joints.

## Interfaces

Tracker to simulator, one JSON line per processed frame:
`{"seq": 17, "active": 1, "q": [j1..j6 degrees], "grip": 0.0}` (grip 0 open .. 1 closed).

PLC `MAIN` (all LREAL unless noted):

| Symbol | Direction | Meaning |
|---|---|---|
| `cmd[0..8]` | gateway to PLC | [0] sequence, [1..6] joint targets (deg), [7] gripper 0..1, [8] 1 follow / 0 hold |
| `actualDeg[1..6]`, `simCount` (UDINT) | simulator to PLC | measured joints; a counter raised on every write |
| `setpointDeg[1..6]`, `gripSetpoint` | PLC to simulator | position setpoints for the joint servos and the gripper |
| `state` (INT), `streamFresh`, `velocityDeg[1..6]` | status | 0 waiting for the robot, 1 holding, 2 following |

The PLC starts from the robot's measured position (no jump), clamps targets to joint limits (elbow ±160°, others
±350°), and moves each joint with at most 120 °/s and 600 °/s², braking so it never overshoots. The gripper opens or
closes in 0.5 s. Hold (fist, nobody in view) and a stream older than 500 ms both brake every joint and stop.

Timing in the Parallels VM: the user-mode runtime runs ~54 of the 100 cycles/s it is set to, and its clock advances
per cycle, so PLC time runs at ~0.53x real time. The arm moves at about half the speeds above, and the 500 ms stop
takes ~1 s. On a real controller the figures hold as written.

## Tests

```bash
uv run python tests/test_mapping.py   # tracker math against MuJoCo's UR5e kinematics: no camera, PLC or Jetson
uv run python tests/test_rtmw3d.py    # RTMW3D crop and decode with a fake engine: no GPU
uv run python tests/test_plc.py       # the PLC alone (plays tracker and robot); stop arm_sim.py first
```

## Not done yet

- Joint signs and the pose model's left/right labels are verified in the test but not yet with a real person.
- No following-error check (setpoint vs measured) and no collision checking between robot and pedestal or floor.
- MediaPipe runs ~4 frames/s on the Jetson CPU; `--rtmw3d` runs ~23 on its GPU (26 ms GPU, 10 ms crop on the CPU).
- RTMW3D turns pixels into metres with a typical adult's shoulder width and torso height, not a calibration.
