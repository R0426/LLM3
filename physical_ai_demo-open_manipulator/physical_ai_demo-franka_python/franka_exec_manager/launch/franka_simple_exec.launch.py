from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package="franka_skill_server",
            executable="franka_skill_server",
            name="franka_skill_server",
            output="screen",
            parameters=[{
                "arm_group": "arm",
                "gripper_group": "gripper",
                "planning_pipeline": "ompl",
                "planner_id": "",
                "planning_frame": "link0",
                "ik_timeout_s": 0.5
            }],
        ),
        Node(
            package="franka_exec_manager",
            executable="franka_simple_exec",
            name="franka_simple_exec",
            output="screen",
            parameters=[
                        {"camera_image_topic": "/camera/camera/color/image_rect_raw"}],
        ),
    ])
