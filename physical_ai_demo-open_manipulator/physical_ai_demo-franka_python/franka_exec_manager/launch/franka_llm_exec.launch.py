from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    # launch 파일이 있는 패키지(예: bringup 패키지) 기준으로 config/params.yaml을 찾습니다.
    exec_param = get_package_share_directory("franka_exec_manager")
    param_file = os.path.join(exec_param, "config", "params.yaml")

    return LaunchDescription([
        Node(
            package="franka_skill_server",
            executable="franka_skill_server",
            name="franka_skill_server",
            output="screen",
            parameters=[param_file],
        ),
        Node(
            package="franka_exec_manager",
            executable="llm_franka_exec",
            name="franka_exec_manager",
            output="screen",
            parameters=[param_file],
        ),
    ])
