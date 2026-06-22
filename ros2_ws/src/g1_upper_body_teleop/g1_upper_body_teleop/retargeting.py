"""
retargeting.py — pure math shared by the teleop nodes (no ROS imports).

Two jobs:

  1. ARM retargeting: turn a human wrist position observed by the camera into a
     target position expressed in the robot's base frame. MediaPipe gives us
     landmarks in a normalised image/world frame centred on the body; we
     express the wrist relative to the shoulder, scale human arm-length to
     robot arm-length, and re-map the axes into the robot frame.

  2. FINGER retargeting: turn the 21 MediaPipe hand landmarks into a per-finger
     "curl" value in [0, 1] (0 = fully open, 1 = fully closed), then map those
     onto the G1 dexterous hand's actual joints.

Everything here is plain numpy so it can be unit-tested without a ROS graph.
The numbers that need tuning for your camera placement and body are gathered in
ArmRetargetConfig — tweak those, not the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


# 1€ (One Euro) filter — adaptive low-pass for noisy human input. Smooths hard
# when the hand is slow (kills jitter), barely filters when fast (kills lag).
# Standard for teleop/mocap. Casiez et al., CHI 2012.
class OneEuroFilter:
    """Vectorized 1€ filter; works on scalars or numpy arrays (per-component)."""

    def __init__(self, min_cutoff=1.0, beta=0.3, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)   # lower -> smoother when still
        self.beta = float(beta)               # higher -> less lag when moving
        self.d_cutoff = float(d_cutoff)
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, t, x):
        x = np.asarray(x, float)
        if self._x_prev is None:
            self._x_prev, self._t_prev, self._dx_prev = x, t, np.zeros_like(x)
            return x
        dt = t - self._t_prev
        if dt <= 0:
            dt = 1e-3
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev, self._dx_prev, self._t_prev = x_hat, dx_hat, t
        return x_hat


# MediaPipe landmark indices (Pose and Hands solutions).
class PoseLM:
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24


class HandLM:
    WRIST = 0
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
    RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


# The five human fingers, each as the landmark chain (mcp, pip/ip, tip) we use
# to measure curl. Thumb uses (cmc, ip, tip) since it has no pip.
HUMAN_FINGERS = {
    "thumb":  (HandLM.THUMB_CMC, HandLM.THUMB_IP, HandLM.THUMB_TIP),
    "index":  (HandLM.INDEX_MCP, HandLM.INDEX_PIP, HandLM.INDEX_TIP),
    "middle": (HandLM.MIDDLE_MCP, HandLM.MIDDLE_PIP, HandLM.MIDDLE_TIP),
    "ring":   (HandLM.RING_MCP, HandLM.RING_PIP, HandLM.RING_TIP),
    "pinky":  (HandLM.PINKY_MCP, HandLM.PINKY_PIP, HandLM.PINKY_TIP),
}


# Arm retargeting.
@dataclass
class ArmRetargetConfig:
    """Per-side mapping from human wrist (relative to shoulder) to robot frame.

    The human vector is measured shoulder->wrist in MediaPipe world coordinates
    (x: right, y: down, z: toward camera, all roughly in metres). We flip/scale
    it into the robot base frame (x: forward, y: left, z: up) and add the robot
    shoulder offset so the target sits in front of the robot.
    """
    # robot shoulder position in the base/planning frame (metres)
    robot_shoulder: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    # multiply the (normalised) human reach by this to fill the robot's reach
    reach_scale: float = 0.55
    # axis remap + sign: row i of this 3x3 maps human xyz -> robot axis i.
    # default sends human +x(right)->robot -y, +y(down)->robot -z, +z(fwd)->robot +x
    axis_map: np.ndarray = field(default_factory=lambda: np.array([
        [0.0, 0.0, 1.0],    # robot_x  =  human_z   (toward camera -> forward)
        [-1.0, 0.0, 0.0],   # robot_y  = -human_x   (human right   -> robot right = -y)
        [0.0, -1.0, 0.0],   # robot_z  = -human_y   (human up       -> robot up)
    ]))
    # clamp the final target to a safe box around the shoulder (metres).
    # Roughly symmetric so a flipped axis sign still produces visible motion
    # (the arm reaches the "wrong" way rather than freezing against a one-sided
    # limit) — makes direction calibration possible.
    reach_min: np.ndarray = field(default_factory=lambda: np.array([-0.35, -0.6, -0.6]))
    reach_max: np.ndarray = field(default_factory=lambda: np.array([0.65, 0.6, 0.6]))


def retarget_wrist(shoulder_xyz: np.ndarray, wrist_xyz: np.ndarray,
                   cfg: ArmRetargetConfig) -> np.ndarray:
    """Map a human shoulder->wrist vector to a robot-frame target position."""
    human_vec = np.asarray(wrist_xyz, float) - np.asarray(shoulder_xyz, float)
    robot_vec = cfg.axis_map @ human_vec
    target = cfg.robot_shoulder + cfg.reach_scale * robot_vec
    rel = np.clip(target - cfg.robot_shoulder, cfg.reach_min, cfg.reach_max)
    return cfg.robot_shoulder + rel


def palm_orientation(hand_world: np.ndarray) -> np.ndarray:
    """Coarse palm orientation as a unit quaternion (w, x, y, z).

    Built from the hand frame: x = wrist->middle_mcp (finger direction),
    z = palm normal (x cross (wrist->index_mcp)), y = z cross x. Good enough to
    keep the gripper pointing the way the human hand points; Servo will refine.
    Returns identity if the landmarks are degenerate.
    """
    w = hand_world[HandLM.WRIST]
    mid = hand_world[HandLM.MIDDLE_MCP]
    idx = hand_world[HandLM.INDEX_MCP]
    x = mid - w
    nx = np.linalg.norm(x)
    if nx < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])
    x = x / nx
    z = np.cross(x, idx - w)
    nz = np.linalg.norm(z)
    if nz < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])
    z = z / nz
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    return _mat_to_quat(R)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> (w, x, y, z) quaternion."""
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


# Finger retargeting.
def finger_curls(hand_world: np.ndarray) -> dict[str, float]:
    """Return curl in [0, 1] for each of the five human fingers.

    Curl = 1 - normalised joint angle at the middle knuckle. A straight finger
    (~180 deg) -> 0; a fully bent finger (~90 deg or less) -> ~1.
    `hand_world` is the (21, 3) array of MediaPipe hand world landmarks.
    """
    curls = {}
    for name, (a, b, c) in HUMAN_FINGERS.items():
        v1 = hand_world[a] - hand_world[b]
        v2 = hand_world[c] - hand_world[b]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            curls[name] = 0.0
            continue
        cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        angle = np.arccos(cos)                       # ~pi straight, ->0 bent
        curl = (np.pi - angle) / (np.pi * 0.5)       # pi->0, pi/2->1
        curls[name] = float(np.clip(curl, 0.0, 1.0))
    return curls


# The G1 dexterous hand is a 3-finger hand (thumb, index, middle), 7 joints.
# We drive it from the human curls: thumb<-thumb, index<-index,
# middle<-mean(middle, ring, pinky) so a full human fist closes the whole hand.
# Each entry: robot_joint_suffix -> (human_finger, open_value, closed_value).
G1_FINGER_MAP = {
    "thumb_0":  ("thumb",  0.3, -0.4),
    "thumb_1":  ("thumb",  0.0,  0.6),
    "thumb_2":  ("thumb",  0.0, -1.2),
    "index_0":  ("index",  0.0,  1.2),
    "index_1":  ("index",  0.0,  1.3),
    "middle_0": ("grip",   0.0,  1.2),
    "middle_1": ("grip",   0.0,  1.3),
}


def g1_finger_targets(curls: dict[str, float], side: str) -> dict[str, float]:
    """Map human finger curls -> {full G1 joint name: target angle}."""
    grip = float(np.mean([curls.get("middle", 0.0),
                          curls.get("ring", 0.0),
                          curls.get("pinky", 0.0)]))
    src = dict(curls)
    src["grip"] = grip
    out = {}
    for suffix, (human, lo, hi) in G1_FINGER_MAP.items():
        c = src.get(human, 0.0)
        out[f"{side}_hand_{suffix}_joint"] = lo + c * (hi - lo)
    return out
