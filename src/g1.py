"""
g1.py — picking simulation using the REAL Unitree G1 humanoid
from MuJoCo Menagerie (29 actuated DoF; 43 with dexterous hands).

Modes:
  viewer     : interactive window (needs a display)
  video      : headless render to MP4
  randomize  : domain-randomization frames (item pose, mass, lighting)

Setup (one-time):
  git clone https://github.com/google-deepmind/mujoco_menagerie
  # then point --menagerie at it (or set MENAGERIE_PATH env var)

Usage:
  python g1.py viewer     --menagerie /path/to/mujoco_menagerie
  python g1.py video      --menagerie /path/to/mujoco_menagerie --seconds 6
  python g1.py randomize  --menagerie /path/to/mujoco_menagerie --n 8
"""

import argparse
import os
import shutil
import sys
import tempfile
import numpy as np
import mujoco

# Project layout (this file lives in <root>/src/):
#   <root>/scenes/   scene XML files
#   <root>/outputs/  generated videos / frames
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENES_DIR = os.path.join(ROOT, "scenes")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")


def scene_path(scene_file):
    """Resolve a scene name to <root>/scenes/<name>, or accept an absolute path."""
    if os.path.isabs(scene_file) and os.path.exists(scene_file):
        return scene_file
    return os.path.join(SCENES_DIR, scene_file)


def _output_path(name):
    """Put bare filenames under <root>/outputs/; pass through absolute paths."""
    if os.path.isabs(name):
        return name
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    return os.path.join(OUTPUTS_DIR, name)


def resolve_scene(menagerie, scene_file="g1_warehouse_scene.xml"):
    """
    The scene XML uses <include file="g1.xml">, so it must sit inside the
    Menagerie unitree_g1 folder (which holds g1.xml + assets). We copy our
    scene file in there and return its path.
    """
    if not menagerie:
        menagerie = os.environ.get("MENAGERIE_PATH")
    if not menagerie:
        sys.exit("Provide --menagerie /path/to/mujoco_menagerie (or set MENAGERIE_PATH).\n"
                 "Clone it: git clone https://github.com/google-deepmind/mujoco_menagerie")
    g1_dir = os.path.join(menagerie, "unitree_g1")
    if not os.path.exists(os.path.join(g1_dir, "g1.xml")):
        sys.exit(f"Could not find g1.xml in {g1_dir}. Is the menagerie path correct?")
    src = scene_path(scene_file)
    if not os.path.exists(src):
        sys.exit(f"Scene file not found: {src}")
    dst = os.path.join(g1_dir, "_g1_active_scene.xml")
    shutil.copyfile(src, dst)
    return dst


def restore_free_items(model, data):
    """
    The G1 'stand' keyframe only specifies the robot's joints, but loading it
    resets the WHOLE qpos vector — which zeros any free-floating item bodies so
    they spawn at the origin and fall through the floor. Restore every free
    joint that isn't the robot's floating base from the model defaults (qpos0).
    """
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if "floating_base" in name or "pelvis" in name:
            continue  # leave the robot's base as the keyframe set it
        a = model.jnt_qposadr[jid]
        data.qpos[a:a + 7] = model.qpos0[a:a + 7]
    mujoco.mj_forward(model, data)


def load(menagerie, scene_file="g1_warehouse_scene.xml"):
    path = resolve_scene(menagerie, scene_file)
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    restore_free_items(model, data)
    return model, data


def actuator_index(model):
    return {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(model.nu)}


def make_controller(model, data):
    """
    Returns a function ctrl(t). Baseline = the keyframe ctrl that holds the
    stand pose. We add a smooth reaching offset on the right arm. Replace the
    offset block with your learned policy's output.
    """
    base = data.ctrl.copy()             # keyframe ctrl = stand pose
    idx = actuator_index(model)

    def ctrl(t):
        c = base.copy()
        phase = np.clip(t / 3.0, 0.0, 1.0)
        wave = 0.5 * (1 - np.cos(np.pi * phase))   # smooth 0 -> 1

        def add(name, delta):
            if name in idx:
                c[idx[name]] += delta * wave

        # reach right arm down/forward toward the table item.
        # offsets are radians added to the stand pose; bump these if the hand
        # stops short of / overshoots the item for a given scene layout.
        add("right_shoulder_pitch_joint",  0.5)
        add("right_shoulder_roll_joint",  -0.3)
        add("right_elbow_joint",           0.7)
        add("waist_pitch_joint",           0.25)
        return c

    return ctrl


def run_viewer(menagerie, scene_file="g1_warehouse_scene.xml"):
    try:
        import mujoco.viewer
    except Exception as e:
        sys.exit(f"viewer unavailable: {e}. Use 'video' mode headless.")
    model, data = load(menagerie, scene_file)
    ctrl = make_controller(model, data)
    with mujoco.viewer.launch_passive(model, data) as v:
        start = data.time
        while v.is_running():
            data.ctrl[:] = ctrl(data.time - start)
            mujoco.mj_step(model, data)
            v.sync()


def _camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.45, 0.3, 0.7]
    cam.distance = 2.8
    cam.azimuth = 235
    cam.elevation = -13
    return cam


def run_video(menagerie, scene_file="g1_warehouse_scene.xml", seconds=6.0, out="g1_rollout.mp4", fps=30, width=720, height=540):
    try:
        import imageio.v2 as imageio
    except Exception:
        sys.exit("pip install imageio imageio-ffmpeg")
    model, data = load(menagerie, scene_file)
    ctrl = make_controller(model, data)
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = _camera()

    n_steps = int(seconds / model.opt.timestep)
    frame_every = max(1, int(1.0 / (fps * model.opt.timestep)))
    frames, start = [], data.time
    for i in range(n_steps):
        data.ctrl[:] = ctrl(data.time - start)
        mujoco.mj_step(model, data)
        if i % frame_every == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())
    del renderer
    out = _output_path(out)
    imageio.mimsave(out, frames, fps=fps)
    print(f"Wrote {out}  ({len(frames)} frames, {seconds:.1f}s)")


def run_randomize(menagerie, scene_file="g1_warehouse_scene.xml", n=8, out_dir="g1_random_frames", width=720, height=540, seed=0):
    try:
        import imageio.v2 as imageio
    except Exception:
        sys.exit("pip install imageio")
    out_dir = _output_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    model, data = load(menagerie, scene_file)
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = _camera()

    item_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "item_free")
    qadr = model.jnt_qposadr[item_jid]
    item_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item")
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")

    # use the primary item's default spawn as the randomization center, so this
    # works for any scene layout (table in front, or table to the side)
    base_xyz = model.qpos0[qadr:qadr + 3].copy()

    for k in range(n):
        if key >= 0:
            mujoco.mj_resetDataKeyframe(model, data, key)
        restore_free_items(model, data)
        ctrl0 = data.ctrl.copy()

        # randomize the primary item's pose around its default spawn
        x = base_xyz[0] + rng.uniform(-0.10, 0.10)
        y = base_xyz[1] + rng.uniform(-0.10, 0.10)
        data.qpos[qadr:qadr+3] = [x, y, base_xyz[2] + 0.02]
        yaw = rng.uniform(0, 2*np.pi)
        data.qpos[qadr+3:qadr+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]

        # randomize item mass and lighting
        model.body_mass[item_bid] = float(rng.uniform(0.05, 0.4))
        if model.nlight > 0:
            model.light_diffuse[0] = rng.uniform(0.4, 0.9, size=3)
            model.light_pos[0] = [rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(2.0, 3.5)]

        mujoco.mj_forward(model, data)
        for _ in range(300):
            data.ctrl[:] = ctrl0          # hold stand pose while item settles
            mujoco.mj_step(model, data)

        renderer.update_scene(data, camera=cam)
        path = os.path.join(out_dir, f"sample_{k:02d}.png")
        imageio.imwrite(path, renderer.render())
        print(f"  {path}  item=({x:.2f},{y:.2f})  mass={model.body_mass[item_bid]:.2f}kg")

    del renderer
    print(f"Saved {n} frames to {out_dir}/")


def main():
    p = argparse.ArgumentParser(description="Unitree G1 picking sim (MuJoCo Menagerie).")
    p.add_argument("--menagerie", type=str, default=None,
                   help="path to cloned mujoco_menagerie (or set MENAGERIE_PATH)")
    p.add_argument("--scene", type=str, default="g1_warehouse_scene.xml",
                   help="scene file to load (default: g1_warehouse_scene.xml; "
                        "use g1_scene.xml for the plain table scene)")
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("viewer")
    pv = sub.add_parser("video")
    pv.add_argument("--seconds", type=float, default=6.0)
    pv.add_argument("--out", type=str, default="g1_rollout.mp4")
    pv.add_argument("--fps", type=int, default=30)
    pr = sub.add_parser("randomize")
    pr.add_argument("--n", type=int, default=8)
    pr.add_argument("--out", type=str, default="g1_random_frames")
    pr.add_argument("--seed", type=int, default=0)

    a = p.parse_args()
    if a.mode == "viewer":
        run_viewer(a.menagerie, a.scene)
    elif a.mode == "video":
        run_video(a.menagerie, a.scene, seconds=a.seconds, out=a.out, fps=a.fps)
    elif a.mode == "randomize":
        run_randomize(a.menagerie, a.scene, n=a.n, out_dir=a.out, seed=a.seed)


if __name__ == "__main__":
    main()
