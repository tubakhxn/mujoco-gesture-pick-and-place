#dev/creator-tubakhxn

# Gesture Robot Arm - Auto Pick and Place

Control a simulated 3R robot arm with your webcam and hand gestures. Make a fist and the arm picks up the red cube and carries it to the blue bin by itself. Show an open palm and it drops the cube in.

Built with MuJoCo (physics), OpenCV (webcam) and MediaPipe Hands (hand tracking).

## Demo flow

1. Start the app, allow camera access.
2. Make a FIST and hold it for half a second.
3. The arm moves to the cube, grabs it, lifts it and carries it over the bin.
4. Show an OPEN PALM and hold it for half a second.
5. The cube drops into the bin and the arm goes back home.

## Gestures

| Gesture | Action |
|---|---|
| FIST (hold ~0.4 s) | auto pick the cube and carry it over the bin |
| OPEN PALM (hold ~0.4 s) | drop the cube and return home |
| Right hand move | manual X / Y (when no auto run is active) |
| Left hand move | manual Z (when no auto run is active) |
| Pinch (thumb + index) | manual gripper close, release to open |

## Keys

| Key | Action |
|---|---|
| C | calibrate |
| R | reset |
| P | pause |
| E / Space | e-stop |
| + / - | sensitivity |
| Q | quit |

## Run

Windows: double-click START.bat

Manual:

    pip install -r requirements.txt
    python robot_arm_teleop.py

Another webcam: python robot_arm_teleop.py --camera 1

Headless physics test (no webcam): python robot_arm_teleop.py --selftest

MediaPipe 0.10.21 needs Python 3.9 to 3.12.

## Files

| File | What it is |
|---|---|
| robot_arm_teleop.py | main app: arm model, kinematics, hand tracking, auto pick and place |
| config.json | tuning: gesture hold time, speeds, smoothing, workspace, camera index |
| check_deps.py | checks and installs missing packages |
| START.bat | Windows launcher |
| requirements.txt | Python dependencies |

## Tuning

Edit config.json. Useful values: gesture_hold (how long to hold fist / palm), auto_hover (travel height), max_speed_xy and max_speed_z (arm speed), camera_index.

## Creator

dev/creator-tubakhxn

- GitHub: https://github.com/tubakhxn
- Portfolio: https://tubakhan.vercel.app
- Email: tubakhan.work@gmail.com
