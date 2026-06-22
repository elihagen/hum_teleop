#!/usr/bin/env python3
"""
hand_teleop_node — drive each simple 2-finger gripper from your hand's openness.

Subscribes to the tracked finger curls and opens/closes each gripper:

  /teleop/<side>_hand/fingers   -> /<side>_hand_controller/commands
                                   (std_msgs/Float64MultiArray, both jaw joints)

grip = mean curl of middle/ring/pinky (0 = open hand, 1 = fist). Each jaw is a
prismatic joint in [0 (closed) .. max_open (open)], so commanded opening is
max_open * (1 - grip). The actual hold of an object is done by grasp_node's
weld; this just animates the gripper and gives the open/close gesture.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

SIDES = ("left", "right")
GRIP_FINGERS = ("middle", "ring", "pinky")


class HandTeleopNode(Node):
    def __init__(self):
        super().__init__("hand_teleop_node")

        self.declare_parameter("command_rate", 30.0)
        self.declare_parameter("smoothing", 0.4)        # 0=instant, ->1 = slower
        self.declare_parameter("max_open", 0.03)        # jaw travel (m), matches URDF limit

        self.alpha = float(self.get_parameter("smoothing").value)
        self.max_open = float(self.get_parameter("max_open").value)
        # each hand controller expects [left_joint, right_joint]
        self.joints = {s: [f"{s}_gripper_left_joint", f"{s}_gripper_right_joint"]
                       for s in SIDES}
        self.state = {s: self.max_open for s in SIDES}   # start open
        self.grip = {s: None for s in SIDES}

        self.cmd_pub = {}
        for s in SIDES:
            self.create_subscription(
                JointState, f"/teleop/{s}_hand/fingers",
                lambda m, s=s: self._on_fingers(s, m), 10)
            self.cmd_pub[s] = self.create_publisher(
                Float64MultiArray, f"/{s}_hand_controller/commands", 10)

        rate = float(self.get_parameter("command_rate").value)
        self.timer = self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(f"hand_teleop up: commanding grippers at {rate:.0f} Hz")

    def _on_fingers(self, side, msg: JointState):
        d = dict(zip(msg.name, msg.position))
        vals = [d[f] for f in GRIP_FINGERS if f in d]
        if vals:
            self.grip[side] = float(np.clip(np.mean(vals), 0.0, 1.0))

    def _tick(self):
        for side in SIDES:
            if self.grip[side] is None:
                continue
            target_open = self.max_open * (1.0 - self.grip[side])
            # exponential smoothing to avoid jittery jaw commands
            self.state[side] = self.alpha * self.state[side] + (1.0 - self.alpha) * target_open
            msg = Float64MultiArray()
            # both jaws move together
            msg.data = [float(self.state[side]), float(self.state[side])]
            self.cmd_pub[side].publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = HandTeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
