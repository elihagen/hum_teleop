"""Unit tests for the pure-math retargeting (no ROS needed)."""

import numpy as np
import pytest

from g1_upper_body_teleop.retargeting import (
    ArmRetargetConfig, HandLM,
    retarget_wrist, finger_curls, g1_finger_targets, palm_orientation,
    G1_FINGER_MAP,
)


def test_retarget_wrist_in_front_of_shoulder():
    cfg = ArmRetargetConfig(robot_shoulder=np.array([0.0, -0.18, 0.30]))
    shoulder = np.array([0.0, 0.0, 0.0])
    # human reaches forward (toward camera, +z) and a bit down (+y)
    wrist = np.array([0.0, 0.1, 0.4])
    target = retarget_wrist(shoulder, wrist, cfg)
    # +human_z maps to +robot_x (forward), so the target is in front of shoulder
    assert target[0] > cfg.robot_shoulder[0]
    # clamped within the reach box
    rel = target - cfg.robot_shoulder
    assert np.all(rel >= cfg.reach_min - 1e-9)
    assert np.all(rel <= cfg.reach_max + 1e-9)


def test_retarget_wrist_respects_reach_clamp():
    cfg = ArmRetargetConfig()
    shoulder = np.zeros(3)
    wrist = np.array([0.0, 0.0, 100.0])      # absurd forward reach
    target = retarget_wrist(shoulder, wrist, cfg)
    assert target[0] <= cfg.robot_shoulder[0] + cfg.reach_max[0] + 1e-9


def _flat_hand():
    """21x3 landmarks for a roughly straight (open) hand along +y."""
    pts = np.zeros((21, 3))
    for i in range(21):
        pts[i] = [0.0, i * 0.01, 0.0]
    return pts


def _fist_hand():
    """A hand where each finger folds back, giving a sharp angle at the knuckle."""
    pts = _flat_hand()
    # bend index: tip comes back toward the wrist
    pts[HandLM.INDEX_MCP] = [0.0, 0.05, 0.0]
    pts[HandLM.INDEX_PIP] = [0.0, 0.08, 0.0]
    pts[HandLM.INDEX_TIP] = [0.0, 0.05, 0.03]   # folded
    return pts


def test_finger_curls_open_is_low():
    curls = finger_curls(_flat_hand())
    assert all(0.0 <= c <= 1.0 for c in curls.values())
    assert curls["index"] < 0.3


def test_finger_curls_bent_is_higher_than_straight():
    open_curl = finger_curls(_flat_hand())["index"]
    bent_curl = finger_curls(_fist_hand())["index"]
    assert bent_curl > open_curl


def test_g1_finger_targets_span_open_to_closed():
    # fully open -> open values; fully closed -> closed values
    zero = {f: 0.0 for f in ("thumb", "index", "middle", "ring", "pinky")}
    one = {f: 1.0 for f in zero}
    open_t = g1_finger_targets(zero, "right")
    closed_t = g1_finger_targets(one, "right")
    for suffix, (_human, lo, hi) in G1_FINGER_MAP.items():
        joint = f"right_hand_{suffix}_joint"
        assert open_t[joint] == pytest.approx(lo)
        assert closed_t[joint] == pytest.approx(hi)


def test_g1_finger_targets_joint_names_for_side():
    t = g1_finger_targets({f: 0.5 for f in ("thumb", "index", "middle")}, "left")
    assert all(name.startswith("left_hand_") for name in t)
    assert len(t) == len(G1_FINGER_MAP)


def test_palm_orientation_is_unit_quat():
    q = palm_orientation(_flat_hand())
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-6)
