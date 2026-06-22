# Humanoid Picking Simulation (MuJoCo)

A MuJoCo simulation of a humanoid at an order-picking / commissioning station.
Includes the real **Unitree G1** (from MuJoCo Menagerie) in a warehouse scene,
plus a zero-setup toy humanoid for quick tests.

![warehouse preview](docs/g1_warehouse_preview.png)

## Folder structure

```
humanoid_sim/
├── README.md
├── requirements.txt
├── src/                          # Python drivers (entry points)
│   ├── g1.py                     #   real Unitree G1 (recommended)
│   └── toy_humanoid.py           #   built-in toy humanoid (no download)
├── scenes/                       # MuJoCo scene XML files
│   ├── g1_warehouse_scene.xml    #   G1 + shelf + bins + items (default)
│   ├── g1_scene.xml              #   G1 + plain table
│   └── toy_scene.xml             #   toy humanoid + table
├── outputs/                      # generated videos & frames land here
└── docs/                         # preview images
```

Scenes, source, and outputs are separated so the project stays tidy as it
grows. The scripts resolve these folders relative to themselves, so you can run
them from anywhere.

## Requirements

```bash
pip install -r requirements.txt
git clone https://github.com/google-deepmind/mujoco_menagerie   # for the G1
```

## Run the Unitree G1 (warehouse scene)

From the project root, point `--menagerie` at your clone:

```bash
# headless video -> outputs/g1_rollout.mp4
python src/g1.py --menagerie ./mujoco_menagerie video --seconds 6

# interactive window (macOS needs mjpython instead of python)
mjpython src/g1.py --menagerie ./mujoco_menagerie viewer

# domain-randomization frames -> outputs/g1_random_frames/
python src/g1.py --menagerie ./mujoco_menagerie randomize --n 8
```

Headless GL backend if needed: prefix with `MUJOCO_GL=egl` (GPU) or
`MUJOCO_GL=osmesa` (CPU).

### Switching scenes
The warehouse scene loads by default. Use `--scene` to pick another:

```bash
python src/g1.py --menagerie ./mujoco_menagerie --scene g1_scene.xml video
```
[Watch a demo video](https://drive.google.com/file/d/1qq_qdx1A6RClsl6R_9RWWbsJ832iVQLb/view?usp=sharing)


## The warehouse scene

`scenes/g1_warehouse_scene.xml` dresses the station as a commissioning
workplace:

- **rack** — a 3-level pallet rack (orange uprights, wood decks) stocked with
  boxes and cans on the upper shelves.
- **table** + **bin_left / bin_right** — a packing station with two order totes.
- **item, item2, item3, item4** — free pickable items (boxes + a cylinder)
  staged on the table. `item` is the primary target used by `randomize`.

Add assets by copying a `<body>` block: static decoration goes inside an
existing body (e.g. `rack`); anything the robot should pick up needs its own
`<body>` with a `<freejoint/>`.

> The G1 `stand` keyframe only sets the robot's joints and resets the rest of
> the state, which would drop free items to the floor. `g1.py` calls
> `restore_free_items()` after loading the keyframe to place them back — new
> free items you add are handled automatically.

## Pick-and-place (IK + weld grip)

`src/pick_place.py` drives the G1 to **pick an item off the shelf and drop it
into the bin**, using scene `scenes/g1_pickplace_scene.xml`.

How it works:

- **Inverse kinematics (IK).** A damped-least-squares solver moves only the
  right-arm joints so the hand reaches target XYZ points. You specify *where*
  the hand should go, not joint angles.
- **Weld grip.** A weld constraint snaps the item to the wrist when the hand
  arrives (grasp) and releases it over the bin (place). The G1's base model has
  no fingers, so this is the standard way to fake a grasp in simulation.
- **State machine.** Waypoints run in order: REACH → DESCEND → GRASP → LIFT →
  CARRY → PLACE → RELEASE → RETRACT → DONE. The console prints each phase.
- **Stationary base.** The pelvis is pinned each step (`pin_base()`) so arm
  reaction torques can't topple the floating-base robot. Remove that and add a
  balance controller for a free base.



---

## Keyboard teleoperation

`src/teleop.py` lets you drive the G1 live from the keyboard in the interactive
viewer: glide the body around and move each hand by its end-effector position
(IK solves the joints). macOS needs `mjpython`.

```bash
mjpython src/teleop.py --menagerie ./mujoco_menagerie                       # macOS
python   src/teleop.py --menagerie ./mujoco_menagerie                       # Linux/Win
# for finger control, load a hands scene:
mjpython src/teleop.py --menagerie ./mujoco_menagerie --scene g1_pickplace_grasp_scene.xml
```

Controls (click the viewer window first so it has keyboard focus):

| Keys | Action |
|------|--------|
| `W` / `S` | body forward / back (facing direction) |
| `A` / `D` | body strafe left / right |
| `Q` / `E` | body turn left / right |
| `R` / `F` | body raise / lower |
| `I` / `K` | right hand x (forward / back) |
| `J` / `L` | right hand y (left / right) |
| `U` / `O` | right hand z (up / down) |
| Numpad `8`/`5`, `4`/`6`, `7`/`9` | left hand x, y, z |
| `C` / `V` | close / open right hand (hands scene) |
| `N` / `M` | close / open left hand (hands scene) |
| `X` | reset arm targets to current hand positions |
| `Space` | print hand positions |

Notes:
- The body **glides** (slides/rotates while staying upright) rather than walking
  — the base is pinned each step. Real stepping would need a balance controller.
- Arm keys move an **end-effector target**; Jacobian IK solves the joint angles
  each step. If the target goes outside the arm's reach, the hand simply stops
  at the closest reachable point.
- Finger keys only do something in a `g1_with_hands` scene; the plain warehouse
  scene has no actuated fingers.

---

## Body-tracking teleop (ROS 2 + MoveIt 2 + Gazebo)

For hands-free upper-body teleop, [`ros2_ws/src/g1_upper_body_teleop/`](ros2_ws/src/g1_upper_body_teleop/)
replaces the keyboard with a **webcam + MediaPipe** body/hand tracker: your arms
drive the G1 arms through **MoveIt 2 Servo**, and your five fingers drive the
dexterous hands through **ros2_control**, executing in **Gazebo**. Upper body
only (arms + fingers) — legs and base are untouched.

This is a self-contained ROS 2 workspace under [`ros2_ws/`](ros2_ws/); it does
**not** use the MuJoCo scripts above. Two packages: `g1_upper_body_teleop` (the
tracking + teleop nodes) and `g1_moveit_config` (a ready-to-run MoveIt config
with a **stub G1 URDF**, so the stack runs out of the box — swap in the real
Unitree G1 description for fidelity). See the
[package README](ros2_ws/src/g1_upper_body_teleop/README.md) for full details:

```bash
cd ros2_ws && colcon build --packages-select g1_upper_body_teleop g1_moveit_config
source install/setup.bash
ros2 launch g1_upper_body_teleop teleop.launch.py
```

**On a Mac with no Linux?** A browser-based Docker setup is included — no XQuartz,
no ROS install. Build it, then open `http://localhost:6080/vnc.html` for the GUI:

```bash
docker compose -f ros2_ws/docker-compose.yml up -d --build
docker compose -f ros2_ws/docker-compose.yml exec g1teleop bash   # then ros2 launch ...
```

Details (incl. the webcam caveat — feed a phone stream via `camera_source`) are
in the [package README](ros2_ws/src/g1_upper_body_teleop/README.md#running-on-macos-docker-browser-based--no-linux-needed).
