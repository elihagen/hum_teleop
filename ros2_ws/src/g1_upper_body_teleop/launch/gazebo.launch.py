"""
gazebo.launch.py — bring up the G1 upper body in Gazebo with ros2_control,
MoveIt 2 move_group, and one MoveIt Servo node per arm.

This is the "robot side" of the teleop. It does NOT start the camera/tracking
nodes — teleop.launch.py includes this file and adds those.

Uses a G1 MoveIt config package (default `g1_moveit_config`, which ships a
runnable stub URDF in this repo). It provides the URDF/xacro, the SRDF (with the
left_arm/right_arm groups) and the kinematics. Point `moveit_config_pkg` at a
different one (e.g. your real-G1 config) with:

  ros2 launch g1_upper_body_teleop gazebo.launch.py moveit_config_pkg:=my_g1_moveit
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def launch_setup(context, *args, **kwargs):
    # resolve args to plain strings (MoveItConfigsBuilder needs them at build time)
    moveit_config_pkg = LaunchConfiguration("moveit_config_pkg").perform(context)
    robot_name = LaunchConfiguration("robot_name").perform(context)
    headless = LaunchConfiguration("headless").perform(context).lower() in ("1", "true", "yes")
    use_rviz = LaunchConfiguration("rviz").perform(context).lower() in ("1", "true", "yes")
    base_yaw = LaunchConfiguration("base_yaw").perform(context)

    try:
        from moveit_configs_utils import MoveItConfigsBuilder
    except ImportError:
        raise RuntimeError(
            "moveit_configs_utils not found. Source your ROS 2 + MoveIt 2 install "
            "before launching (e.g. `source /opt/ros/jazzy/setup.bash`).")

    moveit_config = (
        MoveItConfigsBuilder(robot_name, package_name=moveit_config_pkg)
        .robot_description(mappings={"base_yaw": base_yaw})
        .robot_description_semantic()
        .robot_description_kinematics()
        .joint_limits()
        # OMPL only — avoids needing Pilz/CHOMP/STOMP config files we don't ship.
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )

    teleop_share = get_package_share_directory("g1_upper_body_teleop")
    controllers_yaml = os.path.join(teleop_share, "config", "controllers.yaml")
    world_path = os.path.join(teleop_share, "worlds", "pickplace.sdf")

    # --- Gazebo (gz sim) ---
    # headless ("-s") = physics server only, no GUI. Much faster under software
    # GL / emulation; watch the robot + items in RViz instead.
    gz_args = (f"-s -r {world_path}" if headless else f"-r {world_path}")
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])),
        launch_arguments={"gz_args": gz_args}.items(),
    )

    # bridge Gazebo's simulation clock onto ROS /clock so use_sim_time works,
    # plus each pickable item's pose so world_markers_node can draw it in RViz.
    item_names = ["item_box_a", "item_box_b", "item_can"]
    bridge_args = ["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]
    for name in item_names:
        bridge_args.append(f"/model/{name}/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose")
    # weld-on-grasp triggers: ROS -> gz (the ']' means ROS publishes to gz)
    for s in ("left", "right"):
        for name in item_names:
            bridge_args.append(f"/grasp/{s}/{name}/attach@std_msgs/msg/Empty]gz.msgs.Empty")
            bridge_args.append(f"/grasp/{s}/{name}/detach@std_msgs/msg/Empty]gz.msgs.Empty")
    gz_bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge",
        arguments=bridge_args, output="screen",
    )
    world_markers = Node(
        package="g1_upper_body_teleop", executable="world_markers_node",
        output="screen",
    )
    sim_time = {"use_sim_time": True}

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[moveit_config.robot_description, sim_time],
    )

    # spawns from the robot_description topic, so it must come up after RSP
    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-topic", "robot_description", "-name", robot_name, "-z", "0.0"],
        output="screen",
    )

    # --- ros2_control controllers ---
    spawners = [
        Node(package="controller_manager", executable="spawner",
             arguments=["joint_state_broadcaster"], output="screen"),
        Node(package="controller_manager", executable="spawner",
             arguments=["left_arm_controller", "--param-file", controllers_yaml],
             output="screen"),
        Node(package="controller_manager", executable="spawner",
             arguments=["right_arm_controller", "--param-file", controllers_yaml],
             output="screen"),
        Node(package="controller_manager", executable="spawner",
             arguments=["left_hand_controller", "--param-file", controllers_yaml],
             output="screen"),
        Node(package="controller_manager", executable="spawner",
             arguments=["right_hand_controller", "--param-file", controllers_yaml],
             output="screen"),
    ]

    # --- MoveIt move_group: provides /compute_ik (the arm IK service the teleop
    #     node calls) + the robot model. No Servo — arm_teleop drives the
    #     position controllers directly from IK solutions. ---
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[moveit_config.to_dict(), sim_time],
    )

    # --- RViz (how you watch the robot when Gazebo is headless) ---
    rviz_cfg = os.path.join(
        get_package_share_directory("g1_moveit_config"), "config", "moveit.rviz")
    rviz = Node(
        package="rviz2", executable="rviz2", output="screen",
        arguments=["-d", rviz_cfg],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.planning_pipelines,
            moveit_config.joint_limits,
            sim_time,
        ],
    )

    # give the sim + controllers a moment before move_group connects
    delayed_actions = [move_group]
    if use_rviz:
        delayed_actions.append(rviz)
    delayed = TimerAction(period=5.0, actions=delayed_actions)

    return [gz_sim, gz_bridge, world_markers, robot_state_publisher, spawn,
            *spawners, delayed]


def generate_launch_description():
    args = [
        DeclareLaunchArgument(
            "moveit_config_pkg", default_value="g1_moveit_config",
            description="Name of the G1 MoveIt config package (URDF+SRDF+kinematics)."),
        DeclareLaunchArgument(
            "robot_name", default_value="g1",
            description="Robot name passed to MoveItConfigsBuilder / gz spawn."),
        DeclareLaunchArgument(
            "headless", default_value="true",
            description="Run Gazebo without its GUI (recommended on Mac/Docker)."),
        DeclareLaunchArgument(
            "rviz", default_value="true",
            description="Launch RViz to visualize the robot + tracking targets."),
        DeclareLaunchArgument(
            "base_yaw", default_value="0",
            description="Rotate the robot about world Z (radians); 0 faces the table (at +x)."),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=launch_setup)])
