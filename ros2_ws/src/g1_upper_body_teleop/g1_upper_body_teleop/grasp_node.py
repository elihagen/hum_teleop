#!/usr/bin/env python3
"""
grasp_node — weld-on-grasp pick-and-place for the sim.

Friction grasping with thin sim fingers is unreliable, so we cheat the way most
sim pick-and-place does: when your hand closes near an item, Gazebo welds the
item to the palm (a DetachableJoint, attached via topic); opening your hand
detaches it so it drops/places.

Decision per hand, each tick:
  * grip = how closed your hand is (mean of middle/ring/pinky curl from the
    tracker's /teleop/<side>_hand/fingers)
  * palm position from TF (base/world -> <side>_wrist_yaw_link)
  * item positions from /model/<item>/pose (bridged from Gazebo)
  -> hand closes (grip > close_thr) and an item is within grasp_radius of the
     palm and not already held  =>  publish attach
  -> hand opens (grip < open_thr) while holding                =>  publish detach

One item per hand. Topics match the DetachableJoint plugins in g1.urdf.xacro and
are bridged to Gazebo in gazebo.launch.py.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
import tf2_ros

SIDES = ("left", "right")
ITEMS = ["item_box_a", "item_box_b", "item_can"]
EEF_LINK = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
GRIP_FINGERS = ("middle", "ring", "pinky")   # mean curl of these = "grip"


class GraspNode(Node):
    def __init__(self):
        super().__init__("grasp_node")
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("grasp_radius", 0.16)   # m, palm-to-item to grab
        self.declare_parameter("close_threshold", 0.6)  # grip to attach
        self.declare_parameter("open_threshold", 0.35)  # grip to release
        self.world_frame = self.get_parameter("world_frame").value
        self.radius = float(self.get_parameter("grasp_radius").value)
        self.close_thr = float(self.get_parameter("close_threshold").value)
        self.open_thr = float(self.get_parameter("open_threshold").value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.grip = {s: 0.0 for s in SIDES}
        self.item_pos = {it: None for it in ITEMS}
        self.holding = {s: None for s in SIDES}   # item name or None

        for s in SIDES:
            self.create_subscription(
                JointState, f"/teleop/{s}_hand/fingers",
                lambda m, s=s: self._on_fingers(s, m), 10)
        for it in ITEMS:
            self.create_subscription(
                PoseStamped, f"/model/{it}/pose",
                lambda m, it=it: self._on_item(it, m), 10)

        # attach/detach publishers per (side, item)
        self.attach_pub = {}
        self.detach_pub = {}
        for s in SIDES:
            for it in ITEMS:
                self.attach_pub[(s, it)] = self.create_publisher(
                    Empty, f"/grasp/{s}/{it}/attach", 1)
                self.detach_pub[(s, it)] = self.create_publisher(
                    Empty, f"/grasp/{s}/{it}/detach", 1)

        self.timer = self.create_timer(0.05, self._tick)   # 20 Hz
        self.get_logger().info(
            f"grasp_node up: radius {self.radius:.2f} m, close>{self.close_thr}, "
            f"open<{self.open_thr}")

    def _on_fingers(self, side, msg: JointState):
        d = dict(zip(msg.name, msg.position))
        vals = [d[f] for f in GRIP_FINGERS if f in d]
        if vals:
            self.grip[side] = float(np.mean(vals))

    def _on_item(self, item, msg: PoseStamped):
        p = msg.pose.position
        self.item_pos[item] = np.array([p.x, p.y, p.z])

    def _palm_pos(self, side):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.world_frame, EEF_LINK[side], rclpy.time.Time())
        except tf2_ros.TransformException:
            return None
        t = tf.transform.translation
        return np.array([t.x, t.y, t.z])

    def _held_by_anyone(self, item):
        return any(self.holding[s] == item for s in SIDES)

    def _tick(self):
        for side in SIDES:
            grip = self.grip[side]
            held = self.holding[side]

            if held is None and grip > self.close_thr:
                palm = self._palm_pos(side)
                if palm is None:
                    continue
                # nearest free item within reach of the palm
                best, best_d = None, self.radius
                for it in ITEMS:
                    pos = self.item_pos[it]
                    if pos is None or self._held_by_anyone(it):
                        continue
                    d = float(np.linalg.norm(pos - palm))
                    if d < best_d:
                        best, best_d = it, d
                if best is not None:
                    self.attach_pub[(side, best)].publish(Empty())
                    self.holding[side] = best
                    self.get_logger().info(
                        f"{side} hand grasped {best} (d={best_d:.3f} m)")

            elif held is not None and grip < self.open_thr:
                self.detach_pub[(side, held)].publish(Empty())
                self.get_logger().info(f"{side} hand released {held}")
                self.holding[side] = None


def main(args=None):
    rclpy.init(args=args)
    node = GraspNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
