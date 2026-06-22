"""
teleop.py — keyboard control of the Unitree G1.

You drive two things:
  * the BODY: glide the standing robot around (translate + turn). The robot is
    kept upright by pinning its base each step, so this slides/rotates it rather
    than simulating real bipedal walking (which would need a balance controller).
  * the ARMS: move each hand by its END-EFFECTOR position (x/y/z). You command
    where the hand should go; Jacobian IK solves the joint angles.

Runs in the interactive MuJoCo viewer, so on macOS launch it with `mjpython`.

------------------------------------------------------------------ controls
  BODY (glide):
    W / S     forward / back        (robot's facing direction)
    A / D     strafe left / right
    Q / E     turn left / right
    R / F     raise / lower base

  RIGHT ARM end-effector:
    I / K     forward / back  (x)
    J / L     left / right    (y)
    U / O     up / down       (z)

  LEFT ARM end-effector (numpad):
    Numpad 8 / 5   forward / back (x)
    Numpad 4 / 6   left / right   (y)
    Numpad 7 / 9   up / down      (z)

  HANDS (if the model has fingers):
    C         close right hand        V  open right hand
    N         close left hand         M  open left hand

  X           reset arms to neutral
  SPACE       print current hand positions
  ESC         quit (via viewer)

Usage (from project root):
  mjpython src/teleop.py --menagerie ./mujoco_menagerie               # macOS
  python   src/teleop.py --menagerie ./mujoco_menagerie               # Linux/Win
  python   src/teleop.py --menagerie ./mujoco_menagerie --scene g1_warehouse_scene.xml
"""

import argparse
import os
import shutil
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENES_DIR = os.path.join(ROOT, "scenes")

# Default scene. The warehouse scene uses the plain G1 (no fingers); the grasp
# scene uses g1_with_hands.xml. Hand-close keys only do something with hands.
DEFAULT_SCENE = "g1_warehouse_scene.xml"

# per-keypress step sizes; bump for coarser/faster jogging
BODY_STEP = 0.03     # m, base translation
BODY_TURN = 0.06     # rad, base yaw
ARM_STEP = 0.02      # m, end-effector

ARM_JOINTS = {
    "right": ["right_shoulder_pitch_joint", "right_shoulder_roll_joint",
              "right_shoulder_yaw_joint", "right_elbow_joint",
              "right_wrist_roll_joint", "right_wrist_pitch_joint",
              "right_wrist_yaw_joint"],
    "left":  ["left_shoulder_pitch_joint", "left_shoulder_roll_joint",
              "left_shoulder_yaw_joint", "left_elbow_joint",
              "left_wrist_roll_joint", "left_wrist_pitch_joint",
              "left_wrist_yaw_joint"],
}
EEF_BODY = {"right": "right_wrist_yaw_link", "left": "left_wrist_yaw_link"}

FINGERS = {
    "right": ["right_hand_thumb_0_joint", "right_hand_thumb_1_joint",
              "right_hand_thumb_2_joint", "right_hand_index_0_joint",
              "right_hand_index_1_joint", "right_hand_middle_0_joint",
              "right_hand_middle_1_joint"],
    "left":  ["left_hand_thumb_0_joint", "left_hand_thumb_1_joint",
              "left_hand_thumb_2_joint", "left_hand_index_0_joint",
              "left_hand_index_1_joint", "left_hand_middle_0_joint",
              "left_hand_middle_1_joint"],
}
FINGER_CLOSED = {"thumb_0": -0.4, "thumb_1": 0.6, "thumb_2": -1.2,
                 "index_0": 1.2, "index_1": 1.3, "middle_0": 1.2, "middle_1": 1.3}


def resolve_scene(menagerie, scene_file):
    if not menagerie:
        menagerie = os.environ.get("MENAGERIE_PATH")
    if not menagerie:
        sys.exit("Provide --menagerie /path/to/mujoco_menagerie (or set MENAGERIE_PATH).")
    g1_dir = os.path.join(menagerie, "unitree_g1")
    # the scene's <include> names either g1.xml or g1_with_hands.xml; both live here
    if not os.path.exists(os.path.join(g1_dir, "g1.xml")):
        sys.exit(f"Could not find g1 models in {g1_dir}.")
    src = os.path.join(SCENES_DIR, scene_file)
    if not os.path.exists(src):
        sys.exit(f"Scene not found: {src}")
    dst = os.path.join(g1_dir, "_g1_active_scene.xml")
    shutil.copyfile(src, dst)
    return dst


def restore_free_items(model, data):
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if "floating_base" in name or "pelvis" in name:
            continue
        a = model.jnt_qposadr[jid]
        data.qpos[a:a + 7] = model.qpos0[a:a + 7]


def load(menagerie, scene_file):
    model = mujoco.MjModel.from_xml_path(resolve_scene(menagerie, scene_file))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    restore_free_items(model, data)
    mujoco.mj_forward(model, data)
    return model, data


def eef_pos(model, data, side):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EEF_BODY[side])
    return data.xpos[bid].copy()


def arm_indices(model, side):
    qpos_adr, dof_adr = [], []
    for jn in ARM_JOINTS[side]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qpos_adr.append(model.jnt_qposadr[jid])
        dof_adr.append(model.jnt_dofadr[jid])
    return np.array(qpos_adr), np.array(dof_adr)


def solve_arm_ik(model, scratch, data, side, target, qpos_adr, dof_adr,
                 max_iter=30, tol=1e-3):
    """Damped-least-squares position IK for one arm, on a scratch MjData."""
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = 0
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EEF_BODY[side])
    jacp = np.zeros((3, model.nv))
    for _ in range(max_iter):
        mujoco.mj_forward(model, scratch)
        err = target - scratch.xpos[bid]
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacBody(model, scratch, jacp, None, bid)
        J = jacp[:, dof_adr]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-2 * np.eye(3), err)
        q = scratch.qpos[qpos_adr] + dq
        for i, jn in enumerate(ARM_JOINTS[side]):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            lo, hi = model.jnt_range[jid]
            q[i] = np.clip(q[i], lo, hi)
        scratch.qpos[qpos_adr] = q
    return scratch.qpos[qpos_adr].copy()


class Teleop:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.scratch = mujoco.MjData(model)
        self.base_ctrl = data.ctrl.copy()

        # base pose we pin to (x, y, z, yaw) — start from the stand keyframe
        self.base_pos = data.qpos[0:3].copy()
        self.base_quat = data.qpos[3:7].copy()
        self.base_yaw = 0.0

        # per-arm IK setup + current EE targets (start at current hand pos)
        self.arm = {}
        for side in ("right", "left"):
            qa, da = arm_indices(model, side)
            self.arm[side] = {
                "qpos_adr": qa, "dof_adr": da,
                "target": eef_pos(model, data, side),
                "solved": data.qpos[qa].copy(),
                "act": [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
                        for jn in ARM_JOINTS[side]],
            }

        # fingers (may be absent in plain scene)
        self.finger = {}
        for side in ("right", "left"):
            acts = []
            for jn in FINGERS[side]:
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
                acts.append((jn, aid))
            self.finger[side] = {"acts": acts, "closed": False}

        self.has_fingers = any(
            aid >= 0 for side in ("right", "left")
            for _, aid in self.finger[side]["acts"])

        # facing direction (unit xy) from yaw
        self._update_facing()

    def _update_facing(self):
        self.fwd = np.array([np.cos(self.base_yaw), np.sin(self.base_yaw), 0.0])
        self.right = np.array([np.sin(self.base_yaw), -np.cos(self.base_yaw), 0.0])

    def on_key(self, keycode):
        try:
            ch = chr(keycode).lower()
        except ValueError:
            ch = ""

        moved_base = True
        if ch == "w":
            self.base_pos[:2] += BODY_STEP * self.fwd[:2]
        elif ch == "s":
            self.base_pos[:2] -= BODY_STEP * self.fwd[:2]
        elif ch == "a":
            self.base_pos[:2] -= BODY_STEP * self.right[:2]
        elif ch == "d":
            self.base_pos[:2] += BODY_STEP * self.right[:2]
        elif ch == "q":
            self.base_yaw += BODY_TURN; self._update_facing()
        elif ch == "e":
            self.base_yaw -= BODY_TURN; self._update_facing()
        elif ch == "r":
            self.base_pos[2] += BODY_STEP
        elif ch == "f":
            self.base_pos[2] -= BODY_STEP
        else:
            moved_base = False

        if moved_base:
            # rebuild base quaternion from yaw (about world z)
            self.base_quat = np.array([np.cos(self.base_yaw / 2), 0, 0,
                                       np.sin(self.base_yaw / 2)])
            return

        # right arm: i/k x, j/l y, u/o z
        ra = self.arm["right"]["target"]
        if   ch == "i": ra[0] += ARM_STEP
        elif ch == "k": ra[0] -= ARM_STEP
        elif ch == "j": ra[1] += ARM_STEP
        elif ch == "l": ra[1] -= ARM_STEP
        elif ch == "u": ra[2] += ARM_STEP
        elif ch == "o": ra[2] -= ARM_STEP

        # left arm: numpad cluster (keycodes), fall back to t/g/y/h/b/n-ish
        la = self.arm["left"]["target"]
        # numpad keycodes in GLFW: 320-329 = KP_0..KP_9
        if   keycode == 322: la[0] += ARM_STEP   # KP_8 forward
        elif keycode == 319: la[0] -= ARM_STEP   # KP_5 back
        elif keycode == 324: la[1] += ARM_STEP   # KP_4 left
        elif keycode == 326: la[1] -= ARM_STEP   # KP_6 right
        elif keycode == 327: la[2] += ARM_STEP   # KP_7 up
        elif keycode == 329: la[2] -= ARM_STEP   # KP_9 down

        # hands
        if ch == "c": self.finger["right"]["closed"] = True
        elif ch == "v": self.finger["right"]["closed"] = False
        elif ch == "n": self.finger["left"]["closed"] = True
        elif ch == "m": self.finger["left"]["closed"] = False

        if ch == "x":
            for side in ("right", "left"):
                self.arm[side]["target"] = eef_pos(self.model, self.data, side)
        if ch == " ":
            for side in ("right", "left"):
                print(f"  {side} hand at "
                      f"{np.round(eef_pos(self.model, self.data, side), 3)}  "
                      f"target {np.round(self.arm[side]['target'], 3)}")

    def step_control(self):
        c = self.base_ctrl.copy()
        # solve each arm toward its target and write position actuator commands
        for side in ("right", "left"):
            A = self.arm[side]
            A["solved"] = solve_arm_ik(self.model, self.scratch, self.data, side,
                                       A["target"], A["qpos_adr"], A["dof_adr"])
            for i, aid in enumerate(A["act"]):
                if aid >= 0:
                    c[aid] = A["solved"][i]
        # fingers
        for side in ("right", "left"):
            closed = self.finger[side]["closed"]
            for jn, aid in self.finger[side]["acts"]:
                if aid < 0:
                    continue
                key = jn.split("_hand_")[1].replace("_joint", "")
                c[aid] = FINGER_CLOSED.get(key, 0.0) if closed else 0.0
        self.data.ctrl[:] = c

    def pin_base(self):
        self.data.qpos[0:3] = self.base_pos
        self.data.qpos[3:7] = self.base_quat
        self.data.qvel[0:6] = 0.0


def main():
    p = argparse.ArgumentParser(description="Keyboard teleop for the Unitree G1.")
    p.add_argument("--menagerie", type=str, default=None)
    p.add_argument("--scene", type=str, default=DEFAULT_SCENE,
                   help="scene file in scenes/ (default warehouse). For finger "
                        "control use a g1_with_hands scene, e.g. "
                        "g1_pickplace_grasp_scene.xml")
    a = p.parse_args()

    try:
        import mujoco.viewer
    except Exception as e:
        sys.exit(f"Interactive viewer unavailable: {e}")

    model, data = load(a.menagerie, a.scene)
    teleop = Teleop(model, data)

    print(__doc__.split("controls")[1] if "controls" in __doc__ else "")
    print(f"Fingers available in this scene: {teleop.has_fingers}")
    print("Click the viewer window so it has focus, then use the keys above.\n")

    with mujoco.viewer.launch_passive(
            model, data, key_callback=teleop.on_key) as viewer:
        while viewer.is_running():
            teleop.step_control()
            mujoco.mj_step(model, data)
            teleop.pin_base()
            viewer.sync()


if __name__ == "__main__":
    main()
