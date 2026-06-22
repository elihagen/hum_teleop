"""
pick_place.py — drive the Unitree G1 to pick an item off the shelf and drop
it into the bin, using:

  * Jacobian-based inverse kinematics (IK) on the RIGHT ARM to move the hand
    to target XYZ positions, while the rest of the body holds the stand pose
  * a weld-grip: a weld equality constraint that snaps the item to the wrist
    when the hand arrives ("grasp"), and releases it over the bin ("place")

The motion is a state machine over waypoints:
  REACH  -> hand moves to just above the item on the shelf
  GRASP  -> hand lowers to the item; weld activates (item sticks to hand)
  LIFT   -> hand raises with the item
  CARRY  -> hand moves over the bin
  PLACE  -> weld releases; item drops into the bin
  DONE   -> hold

This is a scripted demo. The IK + waypoint layer is exactly where a learned
policy would later plug in (replace `target_xyz` with policy output).

Usage (from project root):
  python src/pick_place.py --menagerie ./mujoco_menagerie video --seconds 12
  mjpython src/pick_place.py --menagerie ./mujoco_menagerie viewer        # macOS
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

SCENE_FILE = "g1_pickplace_scene.xml"
EEF_BODY = "right_wrist_yaw_link"     # IK end-effector
GRASP_OFFSET = np.array([0.05, -0.02, 0.0])  # palm point relative to wrist body

# right-arm actuator/joint names (these are the DoF IK is allowed to move)
RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def resolve_scene(menagerie):
    if not menagerie:
        menagerie = os.environ.get("MENAGERIE_PATH")
    if not menagerie:
        sys.exit("Provide --menagerie /path/to/mujoco_menagerie (or set MENAGERIE_PATH).")
    g1_dir = os.path.join(menagerie, "unitree_g1")
    if not os.path.exists(os.path.join(g1_dir, "g1.xml")):
        sys.exit(f"Could not find g1.xml in {g1_dir}.")
    src = os.path.join(SCENES_DIR, SCENE_FILE)
    if not os.path.exists(src):
        sys.exit(f"Scene not found: {src}")
    dst = os.path.join(g1_dir, "_g1_active_scene.xml")
    shutil.copyfile(src, dst)
    return dst


def restore_free_items(model, data):
    """The stand keyframe zeros free bodies; put them back from qpos0."""
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if "floating_base" in name or "pelvis" in name:
            continue
        a = model.jnt_qposadr[jid]
        data.qpos[a:a + 7] = model.qpos0[a:a + 7]
    mujoco.mj_forward(model, data)


def load(menagerie):
    model = mujoco.MjModel.from_xml_path(resolve_scene(menagerie))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    restore_free_items(model, data)
    # remember the standing base pose so pin_base can hold it
    global _BASE_QPOS
    _BASE_QPOS = data.qpos[0:7].copy()
    return model, data


_BASE_QPOS = None


def pin_base(model, data):
    """
    Freeze the floating-base DoF (first free joint = pelvis) to the standing
    pose every step, so reaction torques from arm motion can't topple the
    robot. Legs and arms still move normally. This turns the G1 into a
    stationary picking station — appropriate for an arm-focused demo.
    """
    if _BASE_QPOS is not None:
        data.qpos[0:7] = _BASE_QPOS
        data.qvel[0:6] = 0.0


def eef_pos(model, data):
    """World position of the grasp point (wrist body + fixed offset)."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EEF_BODY)
    R = data.xmat[bid].reshape(3, 3)
    return data.xpos[bid] + R @ GRASP_OFFSET


def arm_dof_indices(model):
    """qpos addresses and DoF (qvel) indices for the right-arm joints."""
    qpos_adr, dof_adr = [], []
    for jn in RIGHT_ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qpos_adr.append(model.jnt_qposadr[jid])
        dof_adr.append(model.jnt_dofadr[jid])
    return np.array(qpos_adr), np.array(dof_adr)


def ik_step(model, data, target, dof_adr, qpos_adr, max_iter=200, tol=1e-3):
    """
    Damped-least-squares IK: iteratively adjust ONLY the right-arm joints so
    the grasp point reaches `target`. Returns the solved arm qpos. Operates on
    a scratch copy so it doesn't disturb the live sim until we apply ctrl.
    """
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EEF_BODY)
    jacp = np.zeros((3, model.nv))
    damping = 1e-2

    for _ in range(max_iter):
        mujoco.mj_forward(model, data)
        cur = eef_pos(model, data)
        err = target - cur
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacBody(model, data, jacp, None, bid)
        J = jacp[:, dof_adr]                      # 3 x n_arm
        # damped least squares: dq = J^T (J J^T + l^2 I)^-1 err
        JJt = J @ J.T + damping * np.eye(3)
        dq = J.T @ np.linalg.solve(JJt, err)
        # apply to the arm joints only, respecting limits
        q = data.qpos[qpos_adr] + dq
        for i, jn in enumerate(RIGHT_ARM_JOINTS):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            lo, hi = model.jnt_range[jid]
            q[i] = np.clip(q[i], lo, hi)
        data.qpos[qpos_adr] = q
    return data.qpos[qpos_adr].copy()


def set_grip(model, data, on):
    eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grip")
    if on:
        # set the weld's relative pose to the CURRENT wrist<-item transform so
        # the item stays exactly where it is when grabbed (no snap/jerk)
        wid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EEF_BODY)
        iid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item")
        # relpose = wrist^-1 * item, as (pos quat)
        wpos, wquat = data.xpos[wid].copy(), np.zeros(4)
        mujoco.mju_mat2Quat(wquat, data.xmat[wid])
        ipos, iquat = data.xpos[iid].copy(), np.zeros(4)
        mujoco.mju_mat2Quat(iquat, data.xmat[iid])
        wquat_inv = np.zeros(4); mujoco.mju_negQuat(wquat_inv, wquat)
        relpos = np.zeros(3)
        dpos = ipos - wpos
        mujoco.mju_rotVecQuat(relpos, dpos, wquat_inv)
        relquat = np.zeros(4); mujoco.mju_mulQuat(relquat, wquat_inv, iquat)
        model.eq_data[eq, 3:10] = np.concatenate([relpos, relquat])
        model.eq_active0[eq] = 1
        data.eq_active[eq] = 1
    else:
        model.eq_active0[eq] = 0
        data.eq_active[eq] = 0


class PickPlaceController:
    """
    Holds the stand pose on all joints, overrides the right arm with IK toward
    the current waypoint, and toggles the weld grip at the right moments.
    """
    def __init__(self, model, data):
        self.model = model
        self.qpos_adr, self.dof_adr = arm_dof_indices(model)
        # baseline ctrl/pose = the stand keyframe
        self.base_ctrl = data.ctrl.copy()
        # map each right-arm joint to its actuator index (position actuators)
        self.act_idx = {}
        for jn in RIGHT_ARM_JOINTS:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            self.act_idx[jn] = aid

        # waypoints in world XYZ for the grasp point
        item0 = model.qpos0[model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "item_free")]:][:3]
        bin_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bin")
        bin_xyz = data.xpos[bin_bid].copy()
        # the bin tray sits at local z=0.55, so the tray opening is ~0.56 world
        bin_top = bin_xyz + np.array([0.0, 0.0, 0.60])

        self.P_above_item = item0 + np.array([0.0, 0.0, 0.12])
        self.P_at_item    = item0 + np.array([0.0, 0.0, 0.03])
        self.P_lift       = item0 + np.array([0.0, 0.0, 0.18])
        self.P_over_bin   = bin_top + np.array([0.0, 0.0, 0.18])
        self.P_in_bin     = bin_top + np.array([0.0, 0.0, 0.06])

        # phases: (name, target, duration_s, grip_after)
        self.phases = [
            ("REACH",  self.P_above_item, 2.0, None),
            ("DESCEND", self.P_at_item,   1.5, None),
            ("GRASP",  self.P_at_item,    0.6, True),   # turn weld ON
            ("LIFT",   self.P_lift,       1.5, None),
            ("CARRY",  self.P_over_bin,   2.5, None),
            ("PLACE",  self.P_in_bin,     1.2, None),
            ("RELEASE", self.P_in_bin,    0.5, False),  # turn weld OFF
            ("RETRACT", self.P_over_bin,  1.5, None),
            ("DONE",   self.P_over_bin,   2.0, None),
        ]
        self.t0 = 0.0
        self.phase_i = 0
        self.solved_arm = data.qpos[self.qpos_adr].copy()
        self._scratch = mujoco.MjData(model)
        self._last_solve_t = -1.0
        self._solve_every = 0.05   # re-solve IK at 20 Hz, hold between

    def _solve_arm(self, data, target, iters=40):
        # copy live state into scratch, solve IK there, return arm qpos.
        # warm-starts from the current arm pose (targets move smoothly, so
        # only a few iterations are needed per re-solve).
        self._scratch.qpos[:] = data.qpos
        self._scratch.qvel[:] = 0
        return ik_step(self.model, self._scratch, target,
                       self.dof_adr, self.qpos_adr, max_iter=iters)

    def __call__(self, data, t):
        if self.phase_i >= len(self.phases):
            name, target = "DONE", self.P_over_bin
        else:
            name, target, dur, grip = self.phases[self.phase_i]
            if t - self.t0 > dur:
                # phase complete: apply grip toggle, advance
                if grip is True:
                    set_grip(self.model, data, True)
                elif grip is False:
                    set_grip(self.model, data, False)
                self.phase_i += 1
                self.t0 = t
                if self.phase_i < len(self.phases):
                    name, target = self.phases[self.phase_i][0], self.phases[self.phase_i][1]

        # solve IK toward current target (throttled), command arm via actuators
        if t - self._last_solve_t >= self._solve_every:
            self.solved_arm = self._solve_arm(data, target)
            self._last_solve_t = t
        c = self.base_ctrl.copy()
        for i, jn in enumerate(RIGHT_ARM_JOINTS):
            c[self.act_idx[jn]] = self.solved_arm[i]
        return c, name


def _camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.35, -0.25, 0.7]
    cam.distance = 2.4
    cam.azimuth = 200
    cam.elevation = -14
    return cam


def run_viewer(menagerie):
    try:
        import mujoco.viewer
    except Exception as e:
        sys.exit(f"viewer unavailable: {e}. Use 'video' mode headless.")
    model, data = load(menagerie)
    ctl = PickPlaceController(model, data)
    with mujoco.viewer.launch_passive(model, data) as v:
        start = data.time
        while v.is_running():
            c, _ = ctl(data, data.time - start)
            data.ctrl[:] = c
            mujoco.mj_step(model, data)
            pin_base(model, data)
            v.sync()


def run_video(menagerie, seconds=12.0, out="g1_pickplace.mp4", fps=20, width=520, height=560):
    try:
        import imageio.v2 as imageio
    except Exception:
        sys.exit("pip install imageio imageio-ffmpeg")
    model, data = load(menagerie)
    ctl = PickPlaceController(model, data)
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = _camera()

    n_steps = int(seconds / model.opt.timestep)
    frame_every = max(1, int(1.0 / (fps * model.opt.timestep)))
    frames, start = [], data.time
    last_phase = None
    for i in range(n_steps):
        c, phase = ctl(data, data.time - start)
        if phase != last_phase:
            print(f"  t={data.time-start:5.1f}s  phase={phase}")
            last_phase = phase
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
    p = argparse.ArgumentParser(description="G1 pick-and-place (IK + weld grip).")
    p.add_argument("--menagerie", type=str, default=None)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("viewer")
    pv = sub.add_parser("video")
    pv.add_argument("--seconds", type=float, default=12.0)
    pv.add_argument("--out", type=str, default="g1_pickplace.mp4")
    pv.add_argument("--fps", type=int, default=30)
    a = p.parse_args()
    if a.mode == "viewer":
        run_viewer(a.menagerie)
    else:
        run_video(a.menagerie, seconds=a.seconds, out=a.out, fps=a.fps)


if __name__ == "__main__":
    main()
