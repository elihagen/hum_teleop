"""
teleop_body.py — control the real Unitree G1's ARMS + HANDS from your upper body.

Native MuJoCo (no ROS/Docker): a webcam + MediaPipe tracks your arms and fingers,
and the G1's arms follow your wrists (Jacobian IK) while your fingers open/close
its dexterous hands. The LEGS and BASE are held fixed at the stand pose — only
the upper body is teleoperated.

Reuses the scene loader + IK from teleop.py, so it drives the exact menagerie
model (mujoco_menagerie/unitree_g1/g1_with_hands.xml).

Setup (on the Mac, in your venv):
    python3 -m pip install mujoco mediapipe opencv-python numpy

Run (macOS needs mjpython for the interactive viewer):
    mjpython src/teleop_body.py --menagerie ./mujoco_menagerie

Calibration (restart the script — it's instant, no rebuild):
    --reach-scale 0.9         hand reach gain (bigger = robot reaches further)
    --depth-sign / --lateral-sign / --vertical-sign  (1 or -1) flip an axis if
                              a direction is mirrored
    --no-mirror               disable the selfie mirror

Stand ~1.5-2 m back so your torso + both arms + hands are in frame.
"""

import argparse
import os
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import mujoco

# reuse the scene + IK machinery already in teleop.py (same directory)
import teleop as T

# ---- MediaPipe landmark indices ------------------------------------------- #
_POSE_SHOULDER = {"left": 11, "right": 12}
_POSE_ELBOW = {"left": 13, "right": 14}
_POSE_WRIST = {"left": 15, "right": 16}
_ELBOW_BODY = {"left": "left_elbow_link", "right": "right_elbow_link"}
# human finger -> (mcp, pip, tip) for curl; thumb uses (cmc, ip, tip)
HUMAN_FINGERS = {
    "thumb":  (1, 3, 4), "index": (5, 6, 8), "middle": (9, 10, 12),
    "ring":   (13, 14, 16), "pinky": (17, 18, 20),
}
SHOULDER_BODY = {"left": "left_shoulder_pitch_link", "right": "right_shoulder_pitch_link"}

# connections for drawing the skeleton overlay on the camera image
_ARM_BONES = [(11, 13), (13, 15), (12, 14), (14, 16)]    # shoulder-elbow-wrist
_TORSO_BONES = [(11, 12), (11, 23), (12, 24), (23, 24)]  # shoulders + hips box
_POSE_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24]
_FINGER_TIPS = [4, 8, 12, 16, 20]
_HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
               (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]

_MODELS = {
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task",
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}


# ---- 1€ filter (adaptive smoothing) --------------------------------------- #
class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.4, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = self.t_prev = None
        self.dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        x = np.asarray(x, float)
        if self.x_prev is None:
            self.x_prev, self.t_prev, self.dx_prev = x, t, np.zeros_like(x)
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


def solve_arm_sew(model, scratch, data, side, wrist_tgt, elbow_tgt,
                  qpos_adr, dof_adr, wrist_bid, elbow_bid,
                  max_iter=20, tol=1e-3, elbow_weight=0.5):
    """SEW IK: drive the arm so the WRIST hits wrist_tgt (primary) and the
    ELBOW hits elbow_tgt (secondary) — so the whole arm matches the human's
    shoulder-elbow-wrist configuration, not just the hand position.

    Damped least-squares on the stacked wrist+elbow position Jacobians.
    """
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = 0
    jacw = np.zeros((3, model.nv))
    jace = np.zeros((3, model.nv))
    for _ in range(max_iter):
        mujoco.mj_forward(model, scratch)
        ew = wrist_tgt - scratch.xpos[wrist_bid]
        ee = elbow_tgt - scratch.xpos[elbow_bid]
        if np.linalg.norm(ew) < tol and np.linalg.norm(ee) < tol * 2:
            break
        mujoco.mj_jacBody(model, scratch, jacw, None, wrist_bid)
        mujoco.mj_jacBody(model, scratch, jace, None, elbow_bid)
        J = np.vstack([jacw[:, dof_adr], elbow_weight * jace[:, dof_adr]])
        err = np.concatenate([ew, elbow_weight * ee])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-2 * np.eye(6), err)
        q = scratch.qpos[qpos_adr] + dq
        for i, jn in enumerate(T.ARM_JOINTS[side]):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            lo, hi = model.jnt_range[jid]
            q[i] = np.clip(q[i], lo, hi)
        scratch.qpos[qpos_adr] = q
    return scratch.qpos[qpos_adr].copy()


def finger_curls(hand):
    """Per-human-finger curl in [0,1] (0 straight, 1 bent) from 21 landmarks."""
    out = {}
    for name, (a, b, c) in HUMAN_FINGERS.items():
        v1, v2 = hand[a] - hand[b], hand[c] - hand[b]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            out[name] = 0.0
            continue
        ang = np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))
        out[name] = float(np.clip((np.pi - ang) / (np.pi * 0.5), 0, 1))
    return out


# ---- webcam + MediaPipe tracker ------------------------------------------- #
class Tracker:
    def __init__(self, camera, mirror=True, show=False, det_width=480, hand_every=2):
        import cv2
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        import mediapipe as mp
        self.cv2, self.mp, self.mirror, self.show = cv2, mp, mirror, show
        self.det_width, self.hand_every = det_width, max(1, hand_every)
        self.last_frame = None
        self._hands_cache = {"left": None, "right": None}
        self._hand_draw = []      # last hand image-landmarks, for the overlay
        self.cap = cv2.VideoCapture(camera)
        # smaller capture = faster detection / less lag
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            sys.exit(f"could not open camera {camera} (check macOS camera permission).")
        paths = self._models()
        self.hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=paths["hand"]),
                running_mode=vision.RunningMode.IMAGE, num_hands=2,
                min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.3))
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=paths["pose"]),
                running_mode=vision.RunningMode.IMAGE, num_poses=1,
                min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3,
                min_tracking_confidence=0.3))
        self._n = 0

    @staticmethod
    def _models():
        cache = os.path.join(tempfile.gettempdir(), "mp_models")
        os.makedirs(cache, exist_ok=True)
        out = {}
        for k, url in _MODELS.items():
            p = os.path.join(cache, os.path.basename(url))
            if not os.path.exists(p):
                print(f"downloading {k} model...")
                urllib.request.urlretrieve(url, p)
            out[k] = p
        return out

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None, dict(self._hands_cache)
        if self.mirror:
            frame = self.cv2.flip(frame, 1)
        self._n += 1
        # detect on a downscaled image (much faster; landmarks are normalised)
        h, w = frame.shape[:2]
        scale = self.det_width / float(w)
        small = self.cv2.resize(frame, (self.det_width, max(1, int(h * scale))))
        rgb = np.ascontiguousarray(self.cv2.cvtColor(small, self.cv2.COLOR_BGR2RGB))
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)

        pose = None
        pr = self.pose.detect(img)
        if pr.pose_world_landmarks:
            pose = np.array([[l.x, l.y, l.z] for l in pr.pose_world_landmarks[0]])

        # hands are slow; only re-detect every Nth frame, reuse otherwise
        if self._n % self.hand_every == 0:
            hr = self.hand.detect(img)
            # Assign each detected hand to the SAME side as the nearest pose
            # wrist, so the gripper always matches its arm (handedness labels and
            # image-position both get out of sync with the pose under mirroring).
            wrist_img = None
            if pr.pose_landmarks:
                pw = pr.pose_landmarks[0]
                wrist_img = {"left": (pw[15].x, pw[15].y),
                             "right": (pw[16].x, pw[16].y)}
            dets = []   # (img_x, img_y, world_landmarks) per detected hand
            for i, lms in enumerate(hr.hand_world_landmarks):
                dets.append((hr.hand_landmarks[i][0].x, hr.hand_landmarks[i][0].y,
                             np.array([[l.x, l.y, l.z] for l in lms])))
            hands = {"left": None, "right": None}
            d2 = lambda h, w: (h[0] - w[0]) ** 2 + (h[1] - w[1]) ** 2
            if wrist_img is None:                       # no pose: split by image x
                for h in dets:
                    hands["left" if h[0] < 0.5 else "right"] = h[2]
            elif len(dets) >= 2:
                # 1:1 assignment of the two hands to the two wrists (pick the
                # pairing with the smaller total distance) so BOTH slots fill
                a0, a1 = dets[0], dets[1]
                costA = d2(a0, wrist_img["left"]) + d2(a1, wrist_img["right"])
                costB = d2(a0, wrist_img["right"]) + d2(a1, wrist_img["left"])
                hands["left"], hands["right"] = ((a0[2], a1[2]) if costA <= costB
                                                 else (a1[2], a0[2]))
            elif len(dets) == 1:
                h = dets[0]
                side = ("left" if d2(h, wrist_img["left"]) < d2(h, wrist_img["right"])
                        else "right")
                hands[side] = h[2]
            self._hands_cache = hands
            self._hand_draw = hr.hand_landmarks      # keep for the overlay
        hands = dict(self._hands_cache)

        if self.show:
            self._draw(frame, pr)
            self.last_frame = frame
        return pose, hands

    def _draw(self, frame, pr):
        """Overlay the arm / torso / finger mapping on the camera image.

        Colours: torso = cyan, arms = green, fingers = orange (tips highlighted).
        Hands use the last detection (self._hand_draw) so they don't blink on
        the frames where hand detection is skipped for speed.
        """
        cv2, h, w = self.cv2, frame.shape[0], frame.shape[1]
        try:
            if pr.pose_landmarks:
                p = [(int(l.x * w), int(l.y * h)) for l in pr.pose_landmarks[0]]
                for a, b in _TORSO_BONES:
                    cv2.line(frame, p[a], p[b], (255, 220, 0), 3)   # cyan-ish (BGR)
                for a, b in _ARM_BONES:
                    cv2.line(frame, p[a], p[b], (0, 255, 0), 4)      # green
                for i in _POSE_JOINTS:
                    cv2.circle(frame, p[i], 6, (0, 200, 0), -1)
                cv2.putText(frame, "L", (p[15][0] + 8, p[15][1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, "R", (p[16][0] + 8, p[16][1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            for lms in self._hand_draw:
                p = [(int(l.x * w), int(l.y * h)) for l in lms]
                for a, b in _HAND_BONES:
                    cv2.line(frame, p[a], p[b], (0, 170, 255), 2)        # orange
                for i in range(21):
                    cv2.circle(frame, p[i], 5 if i in _FINGER_TIPS else 3,
                               (0, 120, 255), -1)
            nhands = len(self._hand_draw)
            tag = (f"tracking OK | hands: {nhands}" if pr.pose_landmarks
                   else "no person detected - stand back")
            cv2.putText(frame, f"torso(cyan) arms(green) fingers(orange) | {tag}",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        except Exception as e:                       # never let drawing kill teleop
            print("overlay draw error:", e)

    def close(self):
        self.cap.release()


def start_preview_server(tracker, port=8080):
    """Serve the annotated camera as MJPEG (view in a browser). Avoids cv2.imshow,
    which can't open a window under mjpython on macOS."""
    cv2 = tracker.cv2

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    frame = tracker.last_frame
                    if frame is None:
                        time.sleep(0.03)
                        continue
                    ok, jpg = cv2.imencode(".jpg", frame)
                    if ok:
                        b = jpg.tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(b)}\r\n\r\n".encode())
                        self.wfile.write(b)
                        self.wfile.write(b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"\n>>> camera overlay: open  http://localhost:{port}/  in a browser <<<\n")


def main():
    p = argparse.ArgumentParser(description="Body-tracking teleop of the G1 arms+hands (MuJoCo).")
    p.add_argument("--menagerie", default=None)
    p.add_argument("--scene", default="g1_pickplace_grasp_scene.xml",
                   help="a g1_with_hands scene (default has an item + bin to pick)")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--reach-scale", type=float, default=0.9)
    p.add_argument("--depth-sign", type=float, default=-1.0)
    p.add_argument("--lateral-sign", type=float, default=-1.0)
    p.add_argument("--vertical-sign", type=float, default=-1.0)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--swap-hands", action="store_true",
                   help="swap which of your hands controls the robot's left/right arm")
    p.add_argument("--wrist-only", action="store_true",
                   help="match only the wrist position (skip elbow matching / SEW)")
    # weld-on-grasp "magnet" (reliable pick-and-place)
    p.add_argument("--no-magnet", action="store_true",
                   help="disable weld-on-grasp; rely on friction only")
    p.add_argument("--grasp-radius", type=float, default=0.14,
                   help="hand-to-item distance (m) within which closing grabs it")
    p.add_argument("--grasp-close", type=float, default=0.5, help="grip to grab")
    p.add_argument("--grasp-open", type=float, default=0.3, help="grip below this releases")
    p.add_argument("--show-camera", action="store_true",
                   help="serve the camera + tracked skeleton as MJPEG at http://localhost:<port>/")
    p.add_argument("--preview-port", type=int, default=8080)
    # 1€ filter smoothing. Higher beta = less lag when moving; higher min-cutoff
    # = snappier overall (but jitterier when still).
    p.add_argument("--smooth-min-cutoff", type=float, default=1.0)
    p.add_argument("--smooth-beta", type=float, default=0.4)
    # extra smoothing on the IK joint output (0 = off/snappy, ->1 = very smooth)
    p.add_argument("--joint-smoothing", type=float, default=0.6)
    # detection speed (lag): smaller det-width + larger hand-every = faster
    p.add_argument("--det-width", type=int, default=480)
    p.add_argument("--hand-every", type=int, default=2)
    a = p.parse_args()

    # which human side drives each robot arm
    hmap = ({"left": "right", "right": "left"} if a.swap_hands
            else {"left": "left", "right": "right"})

    try:
        import mujoco.viewer
    except Exception as e:
        sys.exit(f"viewer unavailable: {e}. On macOS run with mjpython.")

    model, data = T.load(a.menagerie, a.scene)
    base_qpos = data.qpos[0:7].copy()   # floating-base pose to pin every step

    # per-arm IK setup + actuators; shoulder anchor body
    arm = {}
    for side in ("left", "right"):
        qa, da = T.arm_indices(model, side)
        arm[side] = {
            "qpos_adr": qa, "dof_adr": da,
            "act": [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
                    for jn in T.ARM_JOINTS[side]],
            "shoulder_bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                              SHOULDER_BODY[side]),
            "wrist_bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                           T.EEF_BODY[side]),
            "elbow_bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                           _ELBOW_BODY[side]),
            "solved": data.qpos[qa].copy(),     # hold last solution if tracking drops
        }
    # finger actuators (suffix -> human finger that drives it)
    finger_src = {"thumb_0": "thumb", "thumb_1": "thumb", "thumb_2": "thumb",
                  "index_0": "index", "index_1": "index",
                  "middle_0": "grip", "middle_1": "grip"}
    finger = {}
    for side in ("left", "right"):
        acts = []
        for jn in T.FINGERS[side]:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            key = jn.split("_hand_")[1].replace("_joint", "")
            acts.append((aid, key))
        finger[side] = acts

    # weld-on-grasp setup: equality constraints + the item body
    item_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item")
    grasp_eq = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{s}")
                for s in ("left", "right")}
    holding = {"left": False, "right": False}
    magnet = (not a.no_magnet) and item_bid >= 0 and all(grasp_eq[s] >= 0 for s in grasp_eq)
    if not a.no_magnet and not magnet:
        print("note: weld-on-grasp unavailable in this scene (need 'item' + grasp_* welds)")

    axis = np.array([a.depth_sign, a.lateral_sign, a.vertical_sign])
    base_ctrl = data.ctrl.copy()        # holds legs/torso at the stand pose
    scratch = mujoco.MjData(model)
    euro = {s: OneEuro(min_cutoff=a.smooth_min_cutoff, beta=a.smooth_beta)
            for s in ("left", "right")}
    euro_e = {s: OneEuro(min_cutoff=a.smooth_min_cutoff, beta=a.smooth_beta)
              for s in ("left", "right")}    # elbow target smoothing

    tracker = Tracker(a.camera, mirror=not a.no_mirror, show=a.show_camera,
                      det_width=a.det_width, hand_every=a.hand_every)
    if a.show_camera:
        start_preview_server(tracker, a.preview_port)
    print("Tracking started. Move your arms; close your fists to grip. Ctrl-C / close window to quit.\n")

    dt = model.opt.timestep
    last_wall = time.time()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            pose, hands = tracker.read()
            c = base_ctrl.copy()
            t = time.time()

            grip_side = {"left": 0.0, "right": 0.0}
            for side in ("left", "right"):
                A = arm[side]
                hs = hmap[side]                      # human side driving this arm
                if pose is not None:
                    sh = pose[_POSE_SHOULDER[hs]]
                    # map a human point (rel. to shoulder) into the robot world frame
                    def mapv(v):
                        return np.array([axis[0] * v[2], axis[1] * v[0], axis[2] * v[1]])
                    anchor = data.xpos[A["shoulder_bid"]]
                    wtgt = euro[side](t, anchor + a.reach_scale * mapv(pose[_POSE_WRIST[hs]] - sh))
                    if a.wrist_only:
                        sol = T.solve_arm_ik(model, scratch, data, side, wtgt,
                                             A["qpos_adr"], A["dof_adr"])
                    else:
                        etgt = euro_e[side](t, anchor + a.reach_scale * mapv(pose[_POSE_ELBOW[hs]] - sh))
                        sol = solve_arm_sew(model, scratch, data, side, wtgt, etgt,
                                            A["qpos_adr"], A["dof_adr"],
                                            A["wrist_bid"], A["elbow_bid"])
                    # smooth the JOINT solution too (filters IK jitter / redundancy flips)
                    js = a.joint_smoothing
                    A["solved"] = js * A["solved"] + (1.0 - js) * sol
                for i, aid in enumerate(A["act"]):
                    if aid >= 0:
                        c[aid] = A["solved"][i]

                h = hands[hs]
                if h is not None:
                    curls = finger_curls(h)
                    grip = float(np.mean([curls["middle"], curls["ring"], curls["pinky"]]))
                    grip_side[side] = grip
                    src = dict(curls); src["grip"] = grip
                    for aid, key in finger[side]:
                        if aid < 0:
                            continue
                        closed = T.FINGER_CLOSED.get(key, 0.0)
                        c[aid] = closed * src.get(finger_src.get(key, "grip"), 0.0)

            # weld-on-grasp magnet: close near the item -> grab; open -> release
            # (so you open your hand over the bin and it drops in)
            if magnet:
                for side in ("left", "right"):
                    eq = grasp_eq[side]
                    other = "right" if side == "left" else "left"
                    dist = float(np.linalg.norm(
                        data.xpos[arm[side]["wrist_bid"]] - data.xpos[item_bid]))
                    if (not holding[side] and not holding[other]
                            and grip_side[side] > a.grasp_close and dist < a.grasp_radius):
                        data.eq_active[eq] = 1
                        holding[side] = True
                        print(f"[grasp] {side} hand grabbed the cube (d={dist:.2f} m)")
                    elif holding[side] and grip_side[side] < a.grasp_open:
                        data.eq_active[eq] = 0
                        holding[side] = False
                        print(f"[grasp] {side} hand released")

            data.ctrl[:] = c
            # step the sim to match the real time elapsed since last frame, so the
            # robot moves at real speed even though MediaPipe slows the loop
            now = time.time()
            n_steps = int(np.clip(round((now - last_wall) / dt), 1, 60))
            last_wall = now
            for _ in range(n_steps):
                mujoco.mj_step(model, data)
                data.qpos[0:7] = base_qpos     # pin the floating base each step
                data.qvel[0:6] = 0.0
            viewer.sync()

    tracker.close()


if __name__ == "__main__":
    main()
