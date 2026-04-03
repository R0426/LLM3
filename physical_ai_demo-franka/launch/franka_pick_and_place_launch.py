#!/usr/bin/env python3
import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from moveit_configs_utils import MoveItConfigsBuilder


def launch_setup(context, *args, **kwargs):
    use_sim = LaunchConfiguration("use_sim").perform(context)
    robot_name = LaunchConfiguration("robot_name").perform(context)
    moveit_config_pkg = LaunchConfiguration("moveit_config_pkg").perform(context)

    # SRDF/Joint limits 파일명이 robot_name과 같다고 가정 (franka.srdf 등)
    srdf_path = Path("config") / robot_name / f"{robot_name}.srdf"
    joint_limits_path = Path("config") / robot_name / "joint_limits.yaml"
    controllers_path = Path("config") / robot_name / "moveit_controllers.yaml"

    moveit_config = (
        MoveItConfigsBuilder(robot_name=robot_name, package_name=moveit_config_pkg)
        .robot_description_semantic(srdf_path)
        .joint_limits(joint_limits_path)
        .trajectory_execution(controllers_path)
        .to_moveit_configs()
    )

    demo_node = Node(
        package="franka_pick_and_place",
        executable="franka_pick_and_place",
        name="franka_camera_position",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.joint_limits,
            {"use_sim_time": (use_sim.lower() == "true")},
        ],
    )

    return [demo_node]


def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument("use_sim", default_value="false"),
        DeclareLaunchArgument("robot_name", default_value="panda"),
        DeclareLaunchArgument("moveit_config_pkg", default_value="moveit_resources_panda_moveit_config"),
    ]

    return LaunchDescription(declared_arguments + [OpaqueFunction(function=launch_setup)])
