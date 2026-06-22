# g1_upper_body_teleop

Upper-body teleoperation of the Unitree G1: a **webcam + MediaPipe** tracks your
arms and five fingers, the **arms** are driven through **MoveIt 2 Servo**, and the
**dexterous hands** are driven through **ros2_control**, all executing in
**Gazebo**. Only the upper body (two 7-DOF arms + two 3-finger hands) is
controlled — legs and base are left alone.

```
 webcam ─▶ body_tracker_node ─┬─ /teleop/<side>_hand/pose ───▶ arm_teleop_node ─▶ TwistStamped
 (MediaPipe)                  │                                                    │
                             │                                          /<side>_arm/servo_node
                             │                                          (MoveIt 2 Servo)
                             │                                                    │
                             │                                          /<side>_arm_controller
                             │                                          (ros2_control, Gazebo)
                             │
                             └─ /teleop/<side>_hand/fingers ─▶ hand_teleop_node ─▶ /<side>_hand_controller
                                                              (direct retarget)   (ros2_control, Gazebo)
```

Why this split: arm motion needs limit/singularity/collision-aware IK at the
tracking rate, which is exactly **MoveIt Servo** (its real-time jogging
interface — far cheaper than replanning a trajectory every frame). Fingers have
nothing to plan around, so they retarget straight to joint commands for minimum
latency.

## Layout

| Path | What |
|------|------|
| `g1_upper_body_teleop/retargeting.py` | Pure-math: human wrist/finger → robot frame. Unit-tested, no ROS. |
| `g1_upper_body_teleop/body_tracker_node.py` | Webcam + MediaPipe → wrist poses + finger curls. |
| `g1_upper_body_teleop/arm_teleop_node.py` | Poses → Cartesian twists → MoveIt Servo (both arms). |
| `g1_upper_body_teleop/hand_teleop_node.py` | Finger curls → G1 hand joint commands. |
| `config/controllers.yaml` | ros2_control arm + hand controllers. |
| `config/servo_left.yaml`, `servo_right.yaml` | MoveIt Servo params (one per arm). |
| `config/teleop_params.yaml` | The knobs you actually tune (camera, shoulder offsets, gains). |
| `srdf/g1_upper_body.srdf` | `left_arm` / `right_arm` / hand planning groups. |
| `launch/gazebo.launch.py` | Sim + ros2_control + move_group + Servo (robot side). |
| `launch/teleop.launch.py` | Everything: includes the above + the tracking nodes. |

## Prerequisites

1. **ROS 2 (Jazzy or Humble) + MoveIt 2 + Gazebo (gz)**, with `moveit_servo`,
   `ros_gz_sim`, `gz_ros2_control`, and the standard ros2_control controllers.
2. **A G1 MoveIt config package.** The sibling [`g1_moveit_config`](../g1_moveit_config)
   package in this repo is ready to go — it ships a self-contained **stub URDF**
   (correct joint/link names, crude geometry) so the whole stack runs end-to-end
   immediately. To use the real robot, swap in the Unitree G1 URDF/meshes inside
   that package (`use_stub:=false` + fill the include) — the joint names, SRDF
   groups, and Servo configs stay the same. Override the package with
   `moveit_config_pkg:=` if you keep your own.
3. **Tracking Python deps** in the same environment:
   ```bash
   pip install -r requirements-tracking.txt
   ```

> Joint/link names (`left_shoulder_pitch_joint`, `right_wrist_yaw_link`,
> `right_hand_thumb_0_joint`, …) are taken from the G1 model used elsewhere in
> this repo. If your G1 description differs, change them in **three** places kept
> in sync: `controllers.yaml`, `servo_*.yaml`, and `srdf/g1_upper_body.srdf`.

## Build

```bash
cd ros2_ws
colcon build --packages-select g1_upper_body_teleop g1_moveit_config
source install/setup.bash
```

## Run

Everything at once (sim + tracking):

```bash
ros2 launch g1_upper_body_teleop teleop.launch.py
# pick a different webcam:
ros2 launch g1_upper_body_teleop teleop.launch.py camera_index:=1
# point at your MoveIt config package if not named g1_moveit_config:
ros2 launch g1_upper_body_teleop teleop.launch.py moveit_config_pkg:=my_g1_moveit
```

Or split across terminals (robot first, tracking second):

```bash
ros2 launch g1_upper_body_teleop gazebo.launch.py            # sim + MoveIt + Servo
ros2 launch g1_upper_body_teleop teleop.launch.py start_sim:=false   # tracking only
```

Stand ~1.5–2 m from the camera so your torso, both arms, and hands are in frame.
Move your arms to move the robot's hands; open/close your fingers to open/close
the grippers.

`demo.launch.py` and the full stack both open **RViz** with the robot model, the
two arm planning groups (interactive markers — drag to plan/execute), and the
live `LeftHandTarget` / `RightHandTarget` pose axes from the tracker. The RViz
layout is [`g1_moveit_config/config/moveit.rviz`](../g1_moveit_config/config/moveit.rviz).

## Running on macOS (Docker, browser-based — no Linux needed)

Native ROS 2 + MoveIt + Gazebo on macOS isn't practical, so everything runs in a
Docker container that also serves a **desktop in your browser** — no XQuartz, no
X11 setup. You only need [Docker Desktop](https://www.docker.com/products/docker-desktop/).
The [`Dockerfile`](../../Dockerfile), [`docker-compose.yml`](../../docker-compose.yml),
and [`docker/supervisord.conf`](../../docker/supervisord.conf) are all here.

```bash
# from the repo root — build + start (first build is long: it pulls ROS desktop)
docker compose -f ros2_ws/docker-compose.yml up -d --build

# open the GUI in any browser (RViz and Gazebo windows appear here):
#   http://localhost:6080/vnc.html      (click "Connect")

# open a terminal in the container (ROS + workspace are auto-sourced):
docker compose -f ros2_ws/docker-compose.yml exec g1teleop bash
```

Inside that terminal:

```bash
# sanity check — RViz + MoveIt only (watch it in the browser tab):
ros2 launch g1_moveit_config demo.launch.py

# full stack — sim + Servo + tracking from a streamed camera:
ros2 launch g1_upper_body_teleop teleop.launch.py \
     camera_source:=rtsp://<phone-or-cam-ip>:554/stream
```

Stop with `docker compose -f ros2_ws/docker-compose.yml down`.

### Three things to know on Mac

- **Performance.** No GPU in the container, so rendering is software GL
  (`LIBGL_ALWAYS_SOFTWARE=1`) — expect modest frame rates. On Apple Silicon the
  image is built `linux/amd64` (for the mediapipe wheel) and runs under emulation,
  which is slower still. If Gazebo's GUI is sluggish, run it **headless** and
  watch only RViz: edit `gazebo.launch.py`'s `gz_args` to `"-s -r empty.sdf"`.
  To try faster native arm64, comment out `platform: linux/amd64` in the compose
  file and rebuild (mediapipe may then fail to install — that's the tradeoff).
- **The webcam (the real catch).** Docker Desktop on macOS runs in a VM and
  **cannot** pass the Mac's built-in camera through — `camera_index` is dead in
  the container. Use the included host-side helper
  [`tools/host_camera.py`](../../tools/host_camera.py), which runs **on the Mac**
  and serves the webcam as a stream the container reads via `camera_source`
  (full step-by-step under "Run everything" below). Alternatives: any phone
  IP-webcam app's `rtsp://…`/`http://…` URL, or replay a recorded clip
  (`host_camera.py record`, then mount it and use `camera_source:=/clip.mp4`).
- **Ports.** `6080` is noVNC (browser); `5901` is raw VNC if you prefer a native
  viewer. Both are published to `localhost` only.

## Run everything (end-to-end on a Mac)

Three terminals. **A** = the Mac host, **B/C** = inside the container.

```bash
# --- Terminal A (Mac host): one-time, then start the camera stream ---
python3 -m pip install opencv-python                 # once
python3 ros2_ws/tools/host_camera.py test            # optional: check framing, press q
python3 ros2_ws/tools/host_camera.py stream --port 8080   # leave running

# --- one-time: build + start the container ---
docker compose -f ros2_ws/docker-compose.yml up -d --build
#   then open http://localhost:6080/vnc.html in a browser and click "Connect"

# --- Terminal B (container): the robot + tracking stack ---
docker compose -f ros2_ws/docker-compose.yml exec g1teleop bash
ros2 launch g1_upper_body_teleop teleop.launch.py \
     camera_source:=http://host.docker.internal:8080/
```

Watch the browser tab (`localhost:6080`): Gazebo + RViz come up, and as you move
in front of the Mac's camera the G1's arms/fingers follow. Stand ~1.5–2 m back so
your torso, both arms, and hands are all in frame.

```bash
# --- Terminal C (container, optional): inspect the live data ---
docker compose -f ros2_ws/docker-compose.yml exec g1teleop bash
ros2 topic echo /teleop/right_hand/pose --once        # is tracking publishing?
ros2 topic hz   /right_arm/servo_node/delta_twist_cmds # are twists flowing?
```

Quicker check without the camera at all — just the robot + MoveIt in RViz:

```bash
# Terminal B (container):
ros2 launch g1_moveit_config demo.launch.py
# in the browser: drag the arm's interactive marker, hit "Plan & Execute"
```

Stop: `docker compose -f ros2_ws/docker-compose.yml down`, and Ctrl-C the host
camera in Terminal A.

## Tuning ([`config/teleop_params.yaml`](config/teleop_params.yaml))

| Symptom | Knob |
|---------|------|
| Hand keeps hitting its reach limit | raise `reach_scale` |
| Motion too twitchy / over-shoots | lower `arm_teleop_node.lin_gain` / `ang_gain` |
| Targets sit in the wrong place vs. the body | adjust `left/right_shoulder_offset` |
| Fingers jitter | raise `hand_teleop_node.smoothing` (toward 1.0) |
| Wrong webcam | `camera_index` |
| No camera in Docker / want a stream or clip | `camera_source` (URL or file path) |

The five human fingers map onto the G1's 3-finger hand (thumb, index, middle);
human ring+pinky fold into the middle finger so a full fist closes the whole
hand. The mapping is in `retargeting.G1_FINGER_MAP`.

## Topic contract

If you want to drive this from a different tracker, just publish these and skip
`body_tracker_node`:

| Topic | Type | Meaning |
|-------|------|---------|
| `/teleop/{left,right}_hand/pose` | `geometry_msgs/PoseStamped` | wrist target in `base_frame` |
| `/teleop/{left,right}_hand/fingers` | `sensor_msgs/JointState` | names `thumb,index,middle,ring,pinky`, position = curl 0..1 |

## Tests

```bash
cd ros2_ws/src/g1_upper_body_teleop
PYTHONPATH=. python3 -m pytest test/        # retargeting math, no ROS needed
```
