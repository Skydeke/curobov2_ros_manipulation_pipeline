# SPDX-License-Identifier: Apache-2.0
"""Standalone component_container_mt for a graspgenx_ros smoke test.

In the pipeline this component is loaded into the cuRobo container, after
cuRobo has created the process-wide embedded Python interpreter.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

# `gripper_assets_dir` is the root that CONTAINS x_grippers/, not x_grippers
# itself. In the GraspGenX image that root is
# <GRASPGENX_GRIPPER_CFG_DIR>/gripper_descriptions/assets. The old
# `/opt/graspgenx/assets` default did not exist in the image, so a standalone
# launch could not resolve the configured gripper asset.
DEFAULT_GRIPPER_ASSETS_DIR = os.path.join(
    os.environ.get(
        "GRASPGENX_GRIPPER_CFG_DIR", "/opt/graspgenx/ext/gripper_descriptions"
    ),
    "gripper_descriptions",
    "assets",
)


def generate_launch_description():
    namespace = LaunchConfiguration("namespace")
    checkpoint_dir = LaunchConfiguration("checkpoint_dir")
    gripper_name = LaunchConfiguration("gripper_name")
    gripper_assets_dir = LaunchConfiguration("gripper_assets_dir")
    objects_topic = LaunchConfiguration("objects_topic")
    cloud_topic = LaunchConfiguration("cloud_topic")
    frame_id = LaunchConfiguration("frame_id")
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription(
        [
            DeclareLaunchArgument("namespace", default_value=""),
            DeclareLaunchArgument("checkpoint_dir", default_value=""),
            DeclareLaunchArgument("gripper_name", default_value=""),
            DeclareLaunchArgument(
                "gripper_assets_dir", default_value=DEFAULT_GRIPPER_ASSETS_DIR
            ),
            DeclareLaunchArgument("objects_topic", default_value="objects"),
            DeclareLaunchArgument(
                "cloud_topic", default_value="filtered_cloud"
            ),
            DeclareLaunchArgument("frame_id", default_value="base_footprint"),
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            ComposableNodeContainer(
                name="graspgenx_container",
                namespace=namespace,
                package="rclcpp_components",
                executable="component_container_mt",
                parameters=[{"use_sim_time": use_sim_time}],
                composable_node_descriptions=[
                    ComposableNode(
                        package="graspgenx_ros",
                        plugin="graspgenx_ros::GraspGenXComponent",
                        name="graspgenx",
                        parameters=[
                            {
                                # Components do not inherit the container's
                                # `use_sim_time`; pass it explicitly.
                                "use_sim_time": use_sim_time,
                                "checkpoint_dir": checkpoint_dir,
                                "gripper_name": gripper_name,
                                "gripper_assets_dir": gripper_assets_dir,
                                "objects_topic": objects_topic,
                                "cloud_topic": cloud_topic,
                                "frame_id": frame_id,
                            }
                        ],
                        extra_arguments=[{"use_intra_process_comms": True}],
                    )
                ],
                output="screen",
            ),
        ]
    )
