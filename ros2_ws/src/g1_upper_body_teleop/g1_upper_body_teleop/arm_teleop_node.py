#!/usr/bin/env python3
"""
arm_teleop_node — drive the G1 arms to the tracked wrist poses via IK.

End-effector control, the robust way (no MoveIt Servo):
  * subscribe to the tracked target pose      (/teleop/<side>_hand/pose)
  * subscribe to /joint_states                (used as the IK seed, for continuity)
  * call MoveIt's /compute_ik for each arm     (target pose -> joint angles)
  * publish the joint solution to that arm's position controller
        /<side>_arm_controller/commands  (std_msgs/Float64MultiArray)

The position controller drives the joints, Gazebo simulates them, and the
resulting /joint_states move the robot in RViz.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from moveit_msgs.srv import GetPositionIK
from builtin_interfaces.msg import Duration as DurationMsg

SIDES = ("left", "right")
GROUP = {"left": "left_arm", "right": "right_arm"}
EEF_LINK = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
ARM_JOINTS = {
    s: [f"{s}_shoulder_pitch_joint", f"{s}_shoulder_roll_joint",
        f"{s}_shoulder_yaw_joint", f"{s}_elbow_joint",
        f"{s}_wrist_roll_joint", f"{s}_wrist_pitch_joint",
        f"{s}_wrist_yaw_joint"] for s in SIDES
}
_SUCCESS = 1   # moveit_msgs/MoveItErrorCodes.SUCCESS


class ArmTeleopNode(Node):
    def __init__(self):
        super().__init__("arm_teleop_node")
        self.declare_parameter("command_rate", 20.0)
        self.declare_parameter("ik_timeout", 0.05)
        self.declare_parameter("joint_smoothing", 0.4)   # 0=instant, ->1 = slower
        self.declare_parameter("pose_timeout", 0.5)       # s; ignore stale targets

        self.ik_timeout = float(self.get_parameter("ik_timeout").value)
        self.alpha = float(self.get_parameter("joint_smoothing").value)
        self.timeout = float(self.get_parameter("pose_timeout").value)

        self.ik_cli = self.create_client(GetPositionIK, "/compute_ik")

        self.targets = {s: None for s in SIDES}
        self.last_seen = {s: None for s in SIDES}
        self.busy = {s: False for s in SIDES}
        self.cmd = {s: None for s in SIDES}      # last (smoothed) joint solution
        self.joint_state = None
        self.cmd_pub = {}
        for s in SIDES:
            self.create_subscription(
                PoseStamped, f"/teleop/{s}_hand/pose",
                lambda m, s=s: self._on_pose(s, m), 10)
            self.cmd_pub[s] = self.create_publisher(
                Float64MultiArray, f"/{s}_arm_controller/commands", 10)
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)

        rate = float(self.get_parameter("command_rate").value)
        self.timer = self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(f"arm_teleop up: IK end-effector control at {rate:.0f} Hz")

    def _on_pose(self, side, msg):
        self.targets[side] = msg
        self.last_seen[side] = self.get_clock().now()

    def _on_js(self, msg):
        self.joint_state = msg

    def _tick(self):
        if not self.ik_cli.service_is_ready():
            self.get_logger().warn("waiting for /compute_ik (move_group)...",
                                   throttle_duration_sec=5.0)
            return
        now = self.get_clock().now()
        for side in SIDES:
            target, seen = self.targets[side], self.last_seen[side]
            if target is None or seen is None or self.busy[side]:
                continue
            if (now - seen) > Duration(seconds=self.timeout):
                continue
            self._request_ik(side, target)

    def _request_ik(self, side, target):
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = GROUP[side]
        r.ik_link_name = EEF_LINK[side]
        r.pose_stamped = target
        r.avoid_collisions = False
        r.timeout = DurationMsg(sec=0, nanosec=int(self.ik_timeout * 1e9))
        if self.joint_state is not None:
            r.robot_state.joint_state = self.joint_state   # seed -> continuous IK
        self.busy[side] = True
        fut = self.ik_cli.call_async(req)
        fut.add_done_callback(lambda f, s=side: self._on_ik(s, f))

    def _on_ik(self, side, fut):
        self.busy[side] = False
        res = fut.result()
        if res is None or res.error_code.val != _SUCCESS:
            return                       # unreachable target -> hold last pose
        d = dict(zip(res.solution.joint_state.name,
                     res.solution.joint_state.position))
        try:
            sol = np.array([d[j] for j in ARM_JOINTS[side]], float)
        except KeyError:
            return
        prev = self.cmd[side]
        if prev is not None and 0.0 < self.alpha < 1.0:
            sol = self.alpha * prev + (1.0 - self.alpha) * sol
        self.cmd[side] = sol
        msg = Float64MultiArray()
        msg.data = [float(v) for v in sol]
        self.cmd_pub[side].publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ArmTeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
