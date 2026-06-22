"""
demo.launch.py — self-contained MoveIt-only sanity check (no Gazebo).

Starts robot_state_publisher + joint_state_publisher + move_group + RViz so you
can confirm the URDF parses, the planning groups are valid, and IK/planning work
before wiring up the full Gazebo stack.

  ros2 launch g1_moveit_config demo.launch.py

There's no controller here, so "Plan" shows the planned path but "Execute" won't
drive the model. For actual motion use the full stack (teleop.launch.py /
gazebo.launch.py), which runs ros2_control in Gazebo.
"""

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    moveit_config = (
        MoveItConfigsBuilder("g1", package_name="g1_moveit_config")
        .robot_description()
        .robot_description_semantic()
        .robot_description_kinematics()
        .joint_limits()
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )

    rviz_cfg = os.path.join(
        get_package_share_directory("g1_moveit_config"), "config", "moveit.rviz")

    robot_state_publisher = Node(
        package="robot_state_publisher", executable="robot_state_publisher",
        output="screen", parameters=[moveit_config.robot_description],
    )

    # zero joint states keep TF complete so RViz renders the robot (no controllers here)
    joint_state_publisher = Node(
        package="joint_state_publisher", executable="joint_state_publisher",
        output="screen", parameters=[moveit_config.robot_description],
    )

    move_group = Node(
        package="moveit_ros_move_group", executable="move_group",
        output="screen", parameters=[moveit_config.to_dict()],
    )

    rviz = Node(
        package="rviz2", executable="rviz2", output="screen",
        arguments=["-d", rviz_cfg],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.planning_pipelines,
            moveit_config.joint_limits,
        ],
    )

    return LaunchDescription(
        [robot_state_publisher, joint_state_publisher, move_group, rviz])
