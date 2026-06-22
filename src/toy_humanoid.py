"""
humanoid.py — a simple MuJoCo humanoid simulation for a picking-style scene.

Three modes:
  1) viewer      : interactive 3D window (needs a local display)
  2) video       : headless render to an MP4 (works on servers / no display)
  3) randomize   : domain-randomization demo (light, item pose, mass) ->
                   renders several randomized frames. Relevant to building
                   sim data for VLA pretraining.

Usage:
  python humanoid.py viewer
  python humanoid.py video --seconds 6 --out rollout.mp4
  python humanoid.py randomize --n 6 --out random_frames

See README.md for setup and for swapping in a full Unitree G1 humanoid
from MuJoCo Menagerie.
"""

import argparse
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENE = os.path.join(ROOT, "scenes", "toy_scene.xml")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")


def _output_path(name):
    """Put bare filenames under <root>/outputs/; pass through absolute paths."""
    if os.path.isabs(name):
        return name
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    return os.path.join(OUTPUTS_DIR, name)


def load_model(path=SCENE):
    if not os.path.exists(path):
        sys.exit(f"Scene file not found: {path}")
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    return model, data


# Hand-crafted "reach toward the item" controller: a smooth sinusoidal reach,
# not a learned policy. This is the slot where a trained VLA policy would
# instead output `data.ctrl`.
def reach_controller(model, data, t):
    ctrl = np.zeros(model.nu)
    name2act = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
                for i in range(model.nu)}

    # Lean the spine forward slightly and reach the right arm toward the table.
    phase = np.clip(t / 2.5, 0.0, 1.0)            # ramp over 2.5 s
    wave = 0.5 * (1 - np.cos(np.pi * phase))      # smooth 0 -> 1

    def setc(name, value):
        if name in name2act:
            ctrl[name2act[name]] = np.clip(value, -1, 1)

    setc("m_spine",            0.35 * wave)
    setc("m_r_shoulder_pitch", 0.9 * wave)
    setc("m_r_shoulder_roll", -0.3 * wave)
    setc("m_r_elbow",         -0.8 * wave)
    setc("m_neck",             0.3 * wave)
    return ctrl


def run_viewer():
    """Interactive window. Requires a local display (won't work over plain SSH)."""
    try:
        import mujoco.viewer
    except Exception as e:
        sys.exit(f"mujoco.viewer unavailable: {e}\nUse 'video' mode on headless machines.")
    model, data = load_model()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        start = data.time
        while viewer.is_running():
            data.ctrl[:] = reach_controller(model, data, data.time - start)
            mujoco.mj_step(model, data)
            viewer.sync()


def run_video(seconds=6.0, out="rollout.mp4", fps=30, width=960, height=640):
    """Headless render to MP4. Works on servers with EGL/OSMesa."""
    try:
        import imageio.v2 as imageio
    except Exception:
        sys.exit("Need imageio + imageio-ffmpeg:  pip install imageio imageio-ffmpeg")

    model, data = load_model()
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.45, 0.1, 0.7]
    cam.distance = 2.2
    cam.azimuth = 135
    cam.elevation = -20

    n_steps = int(seconds / model.opt.timestep)
    frame_every = int(1.0 / (fps * model.opt.timestep))
    frames = []
    start = data.time
    for i in range(n_steps):
        data.ctrl[:] = reach_controller(model, data, data.time - start)
        mujoco.mj_step(model, data)
        if i % frame_every == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())
    del renderer
    out = _output_path(out)
    imageio.mimsave(out, frames, fps=fps)
    print(f"Wrote {out}  ({len(frames)} frames, {seconds:.1f}s)")


def run_randomize(n=6, out_dir="random_frames", width=640, height=480, seed=0):
    """
    Domain-randomization demo: for each sample, randomize lighting, the item's
    position on the table, and its mass; settle physics; save a frame.
    This is the seed of a sim data-generation loop for VLA pretraining.
    """
    try:
        import imageio.v2 as imageio
    except Exception:
        sys.exit("Need imageio:  pip install imageio")

    out_dir = _output_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    model, data = load_model()
    renderer = mujoco.Renderer(model, height=height, width=width)

    item_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "item_free")
    item_qadr = model.jnt_qposadr[item_jid]
    item_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item")

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.5, 0.1, 0.6]
    cam.distance = 2.0
    cam.azimuth = 130
    cam.elevation = -25

    for k in range(n):
        mujoco.mj_resetData(model, data)

        # --- randomize item pose on the table top (table top ~ z=0.46) ---
        x = 0.55 + rng.uniform(-0.18, 0.18)
        y = 0.0 + rng.uniform(-0.28, 0.28)
        z = 0.50
        data.qpos[item_qadr:item_qadr+3] = [x, y, z]
        # random yaw
        yaw = rng.uniform(0, 2 * np.pi)
        data.qpos[item_qadr+3:item_qadr+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]

        # --- randomize item mass (relevant: robot must handle varied weights) ---
        model.body_mass[item_bid] = float(rng.uniform(0.05, 0.4))

        # --- randomize lighting direction/intensity ---
        if model.nlight > 0:
            model.light_diffuse[0] = rng.uniform(0.3, 0.9, size=3)
            model.light_pos[0] = [rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(2.0, 3.5)]

        mujoco.mj_forward(model, data)
        for _ in range(300):           # let the item settle
            mujoco.mj_step(model, data)

        renderer.update_scene(data, camera=cam)
        frame = renderer.render()
        path = os.path.join(out_dir, f"sample_{k:02d}.png")
        imageio.imwrite(path, frame)
        print(f"  {path}  item=({x:.2f},{y:.2f})  mass={model.body_mass[item_bid]:.2f}kg")

    del renderer
    print(f"Saved {n} randomized frames to {out_dir}/")


def main():
    p = argparse.ArgumentParser(description="Simple MuJoCo humanoid picking sim.")
    sub = p.add_subparsers(dest="mode", required=True)

    sub.add_parser("viewer", help="interactive 3D window")

    pv = sub.add_parser("video", help="headless render to MP4")
    pv.add_argument("--seconds", type=float, default=6.0)
    pv.add_argument("--out", type=str, default="rollout.mp4")
    pv.add_argument("--fps", type=int, default=30)

    pr = sub.add_parser("randomize", help="domain-randomization frames")
    pr.add_argument("--n", type=int, default=6)
    pr.add_argument("--out", type=str, default="random_frames")
    pr.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    if args.mode == "viewer":
        run_viewer()
    elif args.mode == "video":
        run_video(seconds=args.seconds, out=args.out, fps=args.fps)
    elif args.mode == "randomize":
        run_randomize(n=args.n, out_dir=args.out, seed=args.seed)


if __name__ == "__main__":
    main()
