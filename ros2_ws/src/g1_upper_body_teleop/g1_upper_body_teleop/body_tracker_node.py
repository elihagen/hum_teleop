#!/usr/bin/env python3
"""
body_tracker_node — webcam + MediaPipe (Tasks API) upper-body tracker.

Reads frames from a webcam (or a stream/file via camera_source), runs the
MediaPipe Tasks PoseLandmarker + HandLandmarker, and publishes, per side:

  /teleop/<side>_hand/pose     geometry_msgs/PoseStamped   (wrist target, robot frame)
  /teleop/<side>_hand/fingers  sensor_msgs/JointState      (5 human-finger curls 0..1)

This node knows nothing about the robot's controllers — it just describes what
your body is doing. arm_teleop_node and hand_teleop_node consume these topics.

Only the UPPER body is tracked: arms (shoulder->wrist) and the five fingers of
each hand. Legs / base are intentionally ignored.

Uses the current Tasks API (mediapipe >= 0.10.x dropped the legacy mp.solutions
API). It needs two model files (downloaded into the image at
/opt/mediapipe_models/); override their paths with the *_model_path params.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Point
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA

from g1_upper_body_teleop.retargeting import (
    ArmRetargetConfig, PoseLM, HUMAN_FINGERS, OneEuroFilter,
    retarget_wrist, palm_orientation, finger_curls,
)

SIDES = ("left", "right")
_POSE_WRIST = {"left": PoseLM.LEFT_WRIST, "right": PoseLM.RIGHT_WRIST}
_POSE_SHOULDER = {"left": PoseLM.LEFT_SHOULDER, "right": PoseLM.RIGHT_SHOULDER}

# upper-body skeleton bones (MediaPipe Pose landmark index pairs)
_POSE_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
               (11, 23), (12, 24), (23, 24)]
_POSE_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24]
# hand bones (MediaPipe Hand landmark index pairs) for the 5 fingers
_HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4),          # thumb
               (0, 5), (5, 6), (6, 7), (7, 8),          # index
               (0, 9), (9, 10), (10, 11), (11, 12),     # middle
               (0, 13), (13, 14), (14, 15), (15, 16),   # ring
               (0, 17), (17, 18), (18, 19), (19, 20)]   # pinky


class BodyTrackerNode(Node):
    def __init__(self):
        super().__init__("body_tracker_node")

        self.declare_parameter("camera_index", 0)
        self.declare_parameter("camera_source", "")
        self.declare_parameter("base_frame", "torso_link")
        self.declare_parameter("publish_rate", 30.0)
        self.declare_parameter("min_detection_confidence", 0.5)
        self.declare_parameter("min_tracking_confidence", 0.5)
        self.declare_parameter("hand_model_path", "/opt/mediapipe_models/hand_landmarker.task")
        self.declare_parameter("pose_model_path", "/opt/mediapipe_models/pose_landmarker.task")
        # mirror the image (natural "looking in a mirror" feel)
        self.declare_parameter("flip_horizontal", True)
        # swap which physical hand drives the robot's left/right (fix if reversed)
        self.declare_parameter("swap_hands", False)
        # robot shoulder offsets in the base frame (metres): [x fwd, y left, z up]
        self.declare_parameter("left_shoulder_offset", [0.0, 0.18, 0.30])
        self.declare_parameter("right_shoulder_offset", [0.0, -0.18, 0.30])
        self.declare_parameter("reach_scale", 0.55)
        # camera->robot axis signs. The mapping is:
        #   robot_x(forward) = depth_sign  * human_depth   (reach toward camera/shelf)
        #   robot_y(left)    = lateral_sign * human_x
        #   robot_z(up)      = vertical_sign * human_y
        # Flip a sign (and relaunch — no rebuild) if a direction is mirrored.
        self.declare_parameter("depth_sign", -1.0)
        self.declare_parameter("lateral_sign", -1.0)
        self.declare_parameter("vertical_sign", -1.0)
        # 1€ filter on the wrist target (adaptive: smooth when still, snappy when
        # fast). Lower min_cutoff = smoother/less jitter; higher beta = less lag.
        self.declare_parameter("euro_min_cutoff", 1.0)
        self.declare_parameter("euro_beta", 0.4)
        # visualize the tracked skeleton as RViz markers. Off by default now —
        # the skeleton is drawn on the host camera feed instead (host_camera.py
        # --overlay). Set true to bring the green RViz overlay back.
        self.declare_parameter("publish_markers", False)
        self.declare_parameter("marker_frame", "world")
        # where the human figure is drawn: at the operator's spot, behind the
        # robot (which now faces -x toward the table), [x,y,z] metres
        self.declare_parameter("marker_anchor", [-0.45, 0.0, 1.0])
        self.declare_parameter("marker_scale", 1.0)

        self.base_frame = self.get_parameter("base_frame").value
        self.flip = bool(self.get_parameter("flip_horizontal").value)
        self.swap = bool(self.get_parameter("swap_hands").value)
        mc = float(self.get_parameter("euro_min_cutoff").value)
        beta = float(self.get_parameter("euro_beta").value)
        self._euro = {s: OneEuroFilter(min_cutoff=mc, beta=beta) for s in SIDES}
        scale = float(self.get_parameter("reach_scale").value)
        sx = float(self.get_parameter("depth_sign").value)
        sy = float(self.get_parameter("lateral_sign").value)
        sz = float(self.get_parameter("vertical_sign").value)
        axis_map = np.array([[0.0, 0.0, sx],     # robot x (forward) <- human depth
                             [sy, 0.0, 0.0],     # robot y (left)    <- human x
                             [0.0, sz, 0.0]])    # robot z (up)      <- human y
        self.cfg = {
            "left": ArmRetargetConfig(
                robot_shoulder=np.array(self.get_parameter("left_shoulder_offset").value),
                reach_scale=scale, axis_map=axis_map),
            "right": ArmRetargetConfig(
                robot_shoulder=np.array(self.get_parameter("right_shoulder_offset").value),
                reach_scale=scale, axis_map=axis_map),
        }

        self.pose_pub = {s: self.create_publisher(
            PoseStamped, f"/teleop/{s}_hand/pose", 10) for s in SIDES}
        self.finger_pub = {s: self.create_publisher(
            JointState, f"/teleop/{s}_hand/fingers", 10) for s in SIDES}

        self.publish_markers = bool(self.get_parameter("publish_markers").value)
        self.marker_frame = self.get_parameter("marker_frame").value
        self.marker_anchor = np.array(self.get_parameter("marker_anchor").value, float)
        self.marker_scale = float(self.get_parameter("marker_scale").value)
        self.marker_axis = self.cfg["left"].axis_map      # same human->robot remap
        self.marker_pub = self.create_publisher(MarkerArray, "/teleop/body_markers", 5)

        self._open_camera()
        self._open_mediapipe()

        rate = float(self.get_parameter("publish_rate").value)
        self.timer = self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(
            f"body_tracker up: base frame '{self.base_frame}', {rate:.0f} Hz, "
            f"flip={self.flip}, swap_hands={self.swap}")

    def _open_camera(self):
        import cv2
        self.cv2 = cv2
        src_str = str(self.get_parameter("camera_source").value).strip()
        if src_str:
            source = int(src_str) if src_str.isdigit() else src_str
        else:
            source = int(self.get_parameter("camera_index").value)
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open camera source {source!r}")
        self.get_logger().info(f"camera source: {source!r}")

    def _open_mediapipe(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        self.mp = mp

        conf = float(self.get_parameter("min_detection_confidence").value)
        track = float(self.get_parameter("min_tracking_confidence").value)
        hand_model = self.get_parameter("hand_model_path").value
        pose_model = self.get_parameter("pose_model_path").value

        self.hand_landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=hand_model),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=conf,
                min_hand_presence_confidence=conf,
                min_tracking_confidence=track))
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=pose_model),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=conf,
                min_pose_presence_confidence=conf,
                min_tracking_confidence=track))

    def _tick(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn("camera read failed", throttle_duration_sec=2.0)
            return
        if self.flip:
            frame = self.cv2.flip(frame, 1)
        rgb = np.ascontiguousarray(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB))
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        stamp = self.get_clock().now().to_msg()

        pose_res = self.pose_landmarker.detect(mp_image)
        hand_res = self.hand_landmarker.detect(mp_image)

        pose = None
        if pose_res.pose_world_landmarks:
            pose = self._world_array(pose_res.pose_world_landmarks[0])

        hands = {"left": None, "right": None}
        for lms, handed in zip(hand_res.hand_world_landmarks, hand_res.handedness):
            side = handed[0].category_name.lower()      # 'left' / 'right'
            if self.swap:
                side = "right" if side == "left" else "left"
            if side in hands:
                hands[side] = self._world_array(lms)

        for side in SIDES:
            if pose is not None:
                self._publish_pose(side, pose, hands[side], stamp)
            if hands[side] is not None:
                self._publish_fingers(side, hands[side], stamp)

        if self.publish_markers:
            self._publish_body_markers(pose, hands, stamp)

    @staticmethod
    def _world_array(landmarks):
        return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], float)

    def _map(self, raw):
        """Map a raw MediaPipe landmark into the RViz marker frame."""
        p = self.marker_anchor + self.marker_scale * (self.marker_axis @ np.asarray(raw, float))
        return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))

    def _publish_body_markers(self, pose, hands, stamp):
        ma = MarkerArray()
        # always (re)issue a DELETEALL so stale markers don't linger when tracking drops
        clear = Marker()
        clear.header.frame_id = self.marker_frame
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)

        if pose is not None:
            ma.markers.append(self._spheres(
                10, [self._map(pose[i]) for i in _POSE_JOINTS],
                0.045, (0.1, 0.9, 0.2, 1.0), stamp))
            bone_pts = []
            for a, b in _POSE_BONES:
                bone_pts += [self._map(pose[a]), self._map(pose[b])]
            ma.markers.append(self._lines(11, bone_pts, 0.018, (0.1, 0.8, 0.2, 1.0), stamp))

        for k, (side, color) in enumerate([("left", (0.2, 0.5, 1.0, 1.0)),
                                           ("right", (1.0, 0.4, 0.2, 1.0))]):
            h = hands[side]
            if h is None:
                continue
            # anchor the hand at its mapped wrist (from the pose), else at the anchor
            if pose is not None:
                base = np.asarray([self._map(pose[_POSE_WRIST[side]]).x,
                                   self._map(pose[_POSE_WRIST[side]]).y,
                                   self._map(pose[_POSE_WRIST[side]]).z])
            else:
                base = self.marker_anchor
            pts = []
            for a, b in _HAND_BONES:
                pa = base + self.marker_scale * (self.marker_axis @ h[a])
                pb = base + self.marker_scale * (self.marker_axis @ h[b])
                pts += [Point(x=float(pa[0]), y=float(pa[1]), z=float(pa[2])),
                        Point(x=float(pb[0]), y=float(pb[1]), z=float(pb[2]))]
            ma.markers.append(self._lines(20 + k, pts, 0.008, color, stamp))

        self.marker_pub.publish(ma)

    def _spheres(self, mid, points, size, rgba, stamp):
        m = Marker()
        m.header.frame_id = self.marker_frame
        m.header.stamp = stamp
        m.ns = "body"
        m.id = mid
        m.type = Marker.SPHERE_LIST
        m.action = Marker.ADD
        m.scale.x = m.scale.y = m.scale.z = size
        m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
        m.points = points
        m.pose.orientation.w = 1.0
        return m

    def _lines(self, mid, points, width, rgba, stamp):
        m = Marker()
        m.header.frame_id = self.marker_frame
        m.header.stamp = stamp
        m.ns = "body"
        m.id = mid
        m.type = Marker.LINE_LIST
        m.action = Marker.ADD
        m.scale.x = width
        m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
        m.points = points
        m.pose.orientation.w = 1.0
        return m

    def _publish_pose(self, side, pose, hand, stamp):
        wrist = pose[_POSE_WRIST[side]]
        shoulder = pose[_POSE_SHOULDER[side]]
        target = retarget_wrist(shoulder, wrist, self.cfg[side])

        t = self.get_clock().now().nanoseconds * 1e-9
        target = self._euro[side](t, target)

        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.base_frame
        msg.pose.position.x = float(target[0])
        msg.pose.position.y = float(target[1])
        msg.pose.position.z = float(target[2])
        quat = palm_orientation(hand) if hand is not None else np.array([1.0, 0, 0, 0])
        msg.pose.orientation.w = float(quat[0])
        msg.pose.orientation.x = float(quat[1])
        msg.pose.orientation.y = float(quat[2])
        msg.pose.orientation.z = float(quat[3])
        self.pose_pub[side].publish(msg)

    def _publish_fingers(self, side, hand, stamp):
        curls = finger_curls(hand)
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = list(HUMAN_FINGERS.keys())
        msg.position = [curls[n] for n in msg.name]
        self.finger_pub[side].publish(msg)

    def destroy_node(self):
        try:
            self.cap.release()
            self.hand_landmarker.close()
            self.pose_landmarker.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BodyTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
