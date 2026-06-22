"""
teleop.launch.py — the whole upper-body teleop stack in one command.

Includes gazebo.launch.py (sim + ros2_control + move_group + Servo) and adds the
tracking + retargeting nodes:
    body_tracker_node  webcam + MediaPipe -> wrist poses + finger curls
    arm_teleop_node    poses -> Servo twist commands (both arms)
    hand_teleop_node   finger curls -> hand controller commands

  ros2 launch g1_upper_body_teleop teleop.launch.py
  ros2 launch g1_upper_body_teleop teleop.launch.py camera_index:=1
  ros2 launch g1_upper_body_teleop teleop.launch.py params:=/abs/path/teleop_params.yaml
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg = "g1_upper_body_teleop"
    share = get_package_share_directory(pkg)
    default_params = os.path.join(share, "config", "teleop_params.yaml")

    params = LaunchConfiguration("params")
    camera_index = LaunchConfiguration("camera_index")
    camera_source = LaunchConfiguration("camera_source")
    start_sim = LaunchConfiguration("start_sim")
    # camera->robot axis calibration (override live by relaunching, no rebuild)
    depth_sign = LaunchConfiguration("depth_sign")
    lateral_sign = LaunchConfiguration("lateral_sign")
    vertical_sign = LaunchConfiguration("vertical_sign")
    swap_hands = LaunchConfiguration("swap_hands")

    args = [
        DeclareLaunchArgument("params", default_value=default_params,
                              description="YAML with node parameters."),
        DeclareLaunchArgument("camera_index", default_value="0",
                              description="Webcam device index."),
        DeclareLaunchArgument("camera_source", default_value="",
                              description="Stream URL / video file; overrides camera_index "
                                          "(use this inside Docker on macOS)."),
        DeclareLaunchArgument("start_sim", default_value="true",
                              description="Also launch Gazebo/MoveIt (gazebo.launch.py)."),
        DeclareLaunchArgument("depth_sign", default_value="1.0",
                              description="reach forward -> shelf. Flip to -1.0 if reversed."),
        DeclareLaunchArgument("lateral_sign", default_value="-1.0",
                              description="hand left/right. Flip if mirrored."),
        DeclareLaunchArgument("vertical_sign", default_value="-1.0",
                              description="hand up/down. Flip if inverted."),
        DeclareLaunchArgument("swap_hands", default_value="false",
                              description="swap which hand drives the robot's left/right."),
    ]

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(share, "launch", "gazebo.launch.py")),
        condition=IfCondition(start_sim),
    )

    # teleop nodes must use sim time too, so the twist/pose timestamps line up
    # with Servo + the controllers (which run on Gazebo's clock).
    sim_time = {"use_sim_time": True}
    tracker = Node(
        package=pkg, executable="body_tracker_node", output="screen",
        parameters=[params, sim_time,
                    {"camera_index": ParameterValue(camera_index, value_type=int)},
                    {"camera_source": ParameterValue(camera_source, value_type=str)},
                    {"depth_sign": ParameterValue(depth_sign, value_type=float)},
                    {"lateral_sign": ParameterValue(lateral_sign, value_type=float)},
                    {"vertical_sign": ParameterValue(vertical_sign, value_type=float)},
                    {"swap_hands": ParameterValue(swap_hands, value_type=bool)}],
    )
    arm = Node(
        package=pkg, executable="arm_teleop_node", output="screen",
        parameters=[params, sim_time],
    )
    hand = Node(
        package=pkg, executable="hand_teleop_node", output="screen",
        parameters=[params, sim_time],
    )
    grasp = Node(
        package=pkg, executable="grasp_node", output="screen",
        parameters=[params, sim_time],
    )

    # let the sim + servo come up before the teleop nodes start commanding
    teleop_nodes = TimerAction(period=10.0, actions=[tracker, arm, hand, grasp])

    return LaunchDescription(args + [sim, teleop_nodes])
