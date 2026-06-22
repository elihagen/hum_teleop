"""
pick_place_grasp.py — G1 picks an item off the (large) warehouse shelf and
drops it in the bin using a REAL finger grasp (no weld).

Differences from pick_place.py (the weld version):
  * uses g1_with_hands.xml (dexterous right hand: thumb + index + middle)
  * the item is held by FRICTION as the fingers close around it — no weld
  * arm moved by Jacobian IK; fingers driven by their position actuators

Grasping by friction is finicky in simulation, so the item is small, light,
and high-friction, the palm is brought to it precisely, and the carry is gentle.

State machine:
  REACH -> DESCEND -> CLOSE -> LIFT -> CARRY -> OPEN -> RETRACT -> DONE

Usage (from project root):
  python src/pick_place_grasp.py --menagerie ./mujoco_menagerie video --seconds 14
  mjpython src/pick_place_grasp.py --menagerie ./mujoco_menagerie viewer    # macOS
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
OUTPUTS_DIR = os.path.join(ROOT, "outputs")

SCENE_FILE = "g1_pickplace_grasp_scene.xml"
EEF_BODY = "right_hand_palm_link"
# The point IK actually positions: the grasp center where the fingers converge,
# expressed in the palm body's local frame (measured from the open hand).
# This makes IK place the *grasp center* (not the palm origin) at the target.
GRASP_OFFSET = np.array([-0.02, 0.015, -0.029])

RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# joint targets (radians) for the open/closed hand. tuned by eye for this
# small cube; if the grasp slips or crushes, adjust the CLOSED values.
FINGER_OPEN = {
    "right_hand_thumb_0_joint": 0.3,
    "right_hand_thumb_1_joint": 0.0,
    "right_hand_thumb_2_joint": 0.0,
    "right_hand_index_0_joint": 0.0,
    "right_hand_index_1_joint": 0.0,
    "right_hand_middle_0_joint": 0.0,
    "right_hand_middle_1_joint": 0.0,
}
FINGER_CLOSED = {
    "right_hand_thumb_0_joint": -0.4,
    "right_hand_thumb_1_joint": 0.6,
    "right_hand_thumb_2_joint": -1.2,
    "right_hand_index_0_joint": 1.2,
    "right_hand_index_1_joint": 1.3,
    "right_hand_middle_0_joint": 1.2,
    "right_hand_middle_1_joint": 1.3,
}


def resolve_scene(menagerie):
    if not menagerie:
        menagerie = os.environ.get("MENAGERIE_PATH")
    if not menagerie:
        sys.exit("Provide --menagerie /path/to/mujoco_menagerie (or set MENAGERIE_PATH).")
    g1_dir = os.path.join(menagerie, "unitree_g1")
    if not os.path.exists(os.path.join(g1_dir, "g1_with_hands.xml")):
        sys.exit(f"Could not find g1_with_hands.xml in {g1_dir}.")
    src = os.path.join(SCENES_DIR, SCENE_FILE)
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
    mujoco.mj_forward(model, data)


_BASE_QPOS = None


def load(menagerie):
    model = mujoco.MjModel.from_xml_path(resolve_scene(menagerie))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    restore_free_items(model, data)
    global _BASE_QPOS
    _BASE_QPOS = data.qpos[0:7].copy()
    return model, data


def pin_base(model, data):
    if _BASE_QPOS is not None:
        data.qpos[0:7] = _BASE_QPOS
        data.qvel[0:6] = 0.0


def eef_pos(model, data):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EEF_BODY)
    R = data.xmat[bid].reshape(3, 3)
    return data.xpos[bid] + R @ GRASP_OFFSET


def arm_dof_indices(model):
    qpos_adr, dof_adr = [], []
    for jn in RIGHT_ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qpos_adr.append(model.jnt_qposadr[jid])
        dof_adr.append(model.jnt_dofadr[jid])
    return np.array(qpos_adr), np.array(dof_adr)


def ik_step(model, data, target, dof_adr, qpos_adr, max_iter=200, tol=1e-3,
            target_quat=None):
    """
    Damped-least-squares IK on the right arm. Solves for palm POSITION, and
    optionally ORIENTATION (target_quat, world frame) so the palm faces the
    item — essential for the fingers to wrap around it. When target_quat is
    given the task is 6-D (3 pos + 3 rot); otherwise 3-D position only.
    """
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EEF_BODY)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    damping = 1e-2
    cur_quat = np.zeros(4)
    dq_quat = np.zeros(4)
    err_rot = np.zeros(3)

    for _ in range(max_iter):
        mujoco.mj_forward(model, data)
        err_pos = target - eef_pos(model, data)

        if target_quat is None:
            if np.linalg.norm(err_pos) < tol:
                break
            mujoco.mj_jacBody(model, data, jacp, None, bid)
            J = jacp[:, dof_adr]
            err = err_pos
        else:
            mujoco.mju_mat2Quat(cur_quat, data.xmat[bid])
            # rotation error as a 3-vec (axis-angle from cur -> target)
            neg = np.zeros(4); mujoco.mju_negQuat(neg, cur_quat)
            mujoco.mju_mulQuat(dq_quat, target_quat, neg)
            mujoco.mju_quat2Vel(err_rot, dq_quat, 1.0)
            if np.linalg.norm(err_pos) < tol and np.linalg.norm(err_rot) < 0.05:
                break
            mujoco.mj_jacBody(model, data, jacp, jacr, bid)
            J = np.vstack([jacp[:, dof_adr], 0.5 * jacr[:, dof_adr]])
            err = np.concatenate([err_pos, 0.5 * err_rot])

        JJt = J @ J.T + damping * np.eye(J.shape[0])
        dq = J.T @ np.linalg.solve(JJt, err)
        q = data.qpos[qpos_adr] + dq
        for i, jn in enumerate(RIGHT_ARM_JOINTS):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            lo, hi = model.jnt_range[jid]
            q[i] = np.clip(q[i], lo, hi)
        data.qpos[qpos_adr] = q
    return data.qpos[qpos_adr].copy()


class GraspController:
    def __init__(self, model, data):
        self.model = model
        self.qpos_adr, self.dof_adr = arm_dof_indices(model)
        self.base_ctrl = data.ctrl.copy()
        self.act = {}
        for jn in RIGHT_ARM_JOINTS + list(FINGER_OPEN):
            self.act[jn] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)

        item0 = model.qpos0[model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "item_free")]:][:3]
        bin_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bin")
        bin_xyz = data.xpos[bin_bid].copy()
        bin_top = bin_xyz + np.array([0.0, 0.0, 0.60])

        self.P_above = item0 + np.array([0.0, 0.0, 0.12])
        self.P_at    = item0 + np.array([0.0, 0.0, 0.0])
        self.P_lift  = item0 + np.array([0.0, 0.0, 0.18])
        self.P_carry = bin_top + np.array([0.0, 0.0, 0.10])
        self.P_drop  = bin_top + np.array([0.0, 0.0, 0.10])

        # Grasp orientation: the palm's local +z (finger curl direction) should
        # point DOWN at the item, so the fingers wrap it from above. Build a
        # quaternion whose rotation sends local +z -> world -z (180 deg about x).
        self.grasp_quat = np.array([0.0, 1.0, 0.0, 0.0])

        # (name, target, duration_s, finger_target, use_orientation)
        self.phases = [
            ("REACH",   self.P_above, 2.0, FINGER_OPEN,   False),
            ("DESCEND", self.P_at,    1.8, FINGER_OPEN,   False),
            ("CLOSE",   self.P_at,    1.5, FINGER_CLOSED, False),
            ("LIFT",    self.P_lift,  1.8, FINGER_CLOSED, False),
            ("CARRY",   self.P_carry, 3.0, FINGER_CLOSED, False),
            ("OPEN",    self.P_drop,  1.0, FINGER_OPEN,   False),
            ("RETRACT", self.P_above, 1.8, FINGER_OPEN,   False),
            ("DONE",    self.P_above, 2.0, FINGER_OPEN,   False),
        ]
        self.t0 = 0.0
        self.phase_i = 0
        self.solved_arm = data.qpos[self.qpos_adr].copy()
        self._scratch = mujoco.MjData(model)
        self._last_solve = -1.0
        self._solve_every = 0.05
        self.fingers = dict(FINGER_OPEN)

    def _solve_arm(self, data, target, iters=40, quat=None):
        self._scratch.qpos[:] = data.qpos
        self._scratch.qvel[:] = 0
        return ik_step(self.model, self._scratch, target,
                       self.dof_adr, self.qpos_adr, max_iter=iters,
                       target_quat=quat)

    def __call__(self, data, t):
        if self.phase_i >= len(self.phases):
            name, target, _, ftgt, use_o = self.phases[-1]
        else:
            name, target, dur, ftgt, use_o = self.phases[self.phase_i]
            if t - self.t0 > dur:
                self.phase_i += 1
                self.t0 = t
                if self.phase_i < len(self.phases):
                    name, target, dur, ftgt, use_o = self.phases[self.phase_i]

        for jn in self.fingers:
            goal = ftgt[jn]
            self.fingers[jn] += np.clip(goal - self.fingers[jn], -0.06, 0.06)

        if t - self._last_solve >= self._solve_every:
            quat = self.grasp_quat if use_o else None
            self.solved_arm = self._solve_arm(data, target, quat=quat)
            self._last_solve = t

        c = self.base_ctrl.copy()
        for i, jn in enumerate(RIGHT_ARM_JOINTS):
            c[self.act[jn]] = self.solved_arm[i]
        for jn, val in self.fingers.items():
            c[self.act[jn]] = val
        return c, name


def _camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.35, -0.2, 0.85]
    cam.distance = 2.5
    cam.azimuth = 205
    cam.elevation = -12
    return cam


def run_viewer(menagerie):
    try:
        import mujoco.viewer
    except Exception as e:
        sys.exit(f"viewer unavailable: {e}. Use 'video' mode headless.")
    model, data = load(menagerie)
    ctl = GraspController(model, data)
    with mujoco.viewer.launch_passive(model, data) as v:
        start = data.time
        while v.is_running():
            c, _ = ctl(data, data.time - start)
            data.ctrl[:] = c
            mujoco.mj_step(model, data)
            pin_base(model, data)
            v.sync()


def run_video(menagerie, seconds=14.0, out="g1_pickplace_grasp.mp4", fps=20, width=560, height=580):
    try:
        import imageio.v2 as imageio
    except Exception:
        sys.exit("pip install imageio imageio-ffmpeg")
    model, data = load(menagerie)
    ctl = GraspController(model, data)
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = _camera()
    n_steps = int(seconds / model.opt.timestep)
    frame_every = max(1, int(1.0 / (fps * model.opt.timestep)))
    frames, start, last = [], data.time, None
    for i in range(n_steps):
        c, phase = ctl(data, data.time - start)
        if phase != last:
            print(f"  t={data.time-start:5.1f}s  phase={phase}")
            last = phase
        data.ctrl[:] = c
        mujoco.mj_step(model, data)
        pin_base(model, data)
        if i % frame_every == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())
    del renderer
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    out = out if os.path.isabs(out) else os.path.join(OUTPUTS_DIR, out)
    imageio.mimsave(out, frames, fps=fps)
    print(f"Wrote {out}  ({len(frames)} frames, {seconds:.1f}s)")


def main():
    p = argparse.ArgumentParser(description="G1 real-grasp pick-and-place (IK + fingers).")
    p.add_argument("--menagerie", type=str, default=None)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("viewer")
    pv = sub.add_parser("video")
    pv.add_argument("--seconds", type=float, default=14.0)
    pv.add_argument("--out", type=str, default="g1_pickplace_grasp.mp4")
    pv.add_argument("--fps", type=int, default=20)
    a = p.parse_args()
    if a.mode == "viewer":
        run_viewer(a.menagerie)
    else:
        run_video(a.menagerie, seconds=a.seconds, out=a.out, fps=a.fps)


if __name__ == "__main__":
    main()
