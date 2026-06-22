import os
from glob import glob
from setuptools import find_packages, setup

package_name = "g1_upper_body_teleop"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "srdf"), glob("srdf/*")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.sdf")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Elisa Hagensieker",
    maintainer_email="elisa.hagensieker@sereact.ai",
    description="Upper-body teleop of the Unitree G1 via MediaPipe + MoveIt 2 Servo + ros2_control.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "body_tracker_node = g1_upper_body_teleop.body_tracker_node:main",
            "arm_teleop_node = g1_upper_body_teleop.arm_teleop_node:main",
            "hand_teleop_node = g1_upper_body_teleop.hand_teleop_node:main",
            "world_markers_node = g1_upper_body_teleop.world_markers_node:main",
            "grasp_node = g1_upper_body_teleop.grasp_node:main",
        ],
    },
)
