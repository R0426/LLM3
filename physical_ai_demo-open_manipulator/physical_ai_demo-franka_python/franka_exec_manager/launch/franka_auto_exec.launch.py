from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "command",
            default_value="블록을 집어서 빈 칸에 내려놔",
            description="Korean pick+place command (can include color and slot)",
        ),

        DeclareLaunchArgument(
            "block_color",
            default_value="red",
            description="Default block color if not specified in command (red|blue|green|yellow|black)",
        ),

        DeclareLaunchArgument(
            "place_slot_id",
            default_value="1",
            description="Default place slot id (1..9) if not specified in command",
        ),

        DeclareLaunchArgument(
            "place_pre_z_offset",
            default_value="0.12",
            description="Hover height above slot before dropping (m)",
        ),

        DeclareLaunchArgument(
            "place_drop_z_offset",
            default_value="0.00",
            description="Drop height offset relative to slot.z (m)",
        ),

        # --- NEW: pick Z policy (table/plate) ---
        DeclareLaunchArgument(
            "table_z_m",
            default_value="0.010",
            description="Calibrated table height in base frame (link0), meters",
        ),
        DeclareLaunchArgument(
            "grasp_clearance_m",
            default_value="0.020",
            description="Clearance above table before applying touch_offset (m)",
        ),
        DeclareLaunchArgument(
            "touch_offset_m",
            default_value="-0.005",
            description="Small extra down/up at grasp (m). Negative = slightly down",
        ),
        DeclareLaunchArgument(
            "plate_extra_z_m",
            default_value="0.040",
            description="Extra Z to avoid colliding with plate (m). 0.04 = 4cm higher",
        ),

        # --- Optional: pregrasp/backoff tuning (recommended to expose) ---
        DeclareLaunchArgument(
            "pick_pre_z_offset",
            default_value="0.30",
            description="Pregrasp height offset added to measured z (m)",
        ),
        DeclareLaunchArgument(
            "pick_pre_z_min",
            default_value="0.30",
            description="Minimum absolute pregrasp height in base frame (m)",
        ),
        DeclareLaunchArgument(
            "pick_pre_z_max",
            default_value="0.55",
            description="Maximum absolute pregrasp height in base frame (m)",
        ),
        DeclareLaunchArgument(
            "pick_pre_z_backoff_step",
            default_value="0.05",
            description="If IK fails at pregrasp, step Z down by this amount each try (m)",
        ),
        DeclareLaunchArgument(
            "pick_pre_z_backoff_tries",
            default_value="8",
            description="Number of Z backoff tries for pregrasp",
        ),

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
                "ik_timeout_s": 0.5,
            }],
        ),

        Node(
            package="franka_exec_manager",
            executable="franka_auto_exec",
            name="franka_auto_exec",
            output="screen",
            parameters=[
                {"base_frame": "link0"},
                {"ee_frame": "link6"},

                {"detected_bboxes_topic": "/detected_bboxes"},
                {"foundationpose_pose_topic": "/foundationpose/pose"},
                {"depth_image_topic": "/camera/camera/depth/image_rect_raw"},
                {"depth_info_topic": "/camera/camera/depth/camera_info"},
                {"camera_image_topic": "/camera/color/image_raw"},

                #user command
                {"user_command_topic": "/franka/user_command"},

                # one-shot command
                {"startup_command": ParameterValue(LaunchConfiguration("command"), value_type=str)},

                # defaults
                {"default_block_color": LaunchConfiguration("block_color")},
                {"place_slot_id": LaunchConfiguration("place_slot_id")},

                # place tuning
                {"place_pre_z_offset": LaunchConfiguration("place_pre_z_offset")},
                {"place_drop_z_offset": LaunchConfiguration("place_drop_z_offset")},

                # yaw safety
                {"yaw_symmetry_deg": 90.0},
                {"yaw_deadband_deg": 12.0},
                {"yaw_max_delta_deg": 60.0},
                {"require_fp_for_yaw": False},

                # --- NEW params to match updated pick logic ---
                {"table_z_m": LaunchConfiguration("table_z_m")},
                {"grasp_clearance_m": LaunchConfiguration("grasp_clearance_m")},
                {"touch_offset_m": LaunchConfiguration("touch_offset_m")},
                {"plate_extra_z_m": LaunchConfiguration("plate_extra_z_m")},

                {"pick_pre_z_offset": LaunchConfiguration("pick_pre_z_offset")},
                {"pick_pre_z_min": LaunchConfiguration("pick_pre_z_min")},
                {"pick_pre_z_max": LaunchConfiguration("pick_pre_z_max")},
                {"pick_pre_z_backoff_step": LaunchConfiguration("pick_pre_z_backoff_step")},
                {"pick_pre_z_backoff_tries": LaunchConfiguration("pick_pre_z_backoff_tries")},
            ],
        ),
    ])
