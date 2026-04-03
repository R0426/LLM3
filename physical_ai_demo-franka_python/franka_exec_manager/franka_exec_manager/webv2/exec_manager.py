#!/usr/bin/env python3
import json
import requests
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from franka_msgs.action import (
    MoveEePose,
    OpenGripper,
    CloseGripper,
    MoveJoints,
    SetGripperJoint,
)

from threading import Event


# ------------------------------------------------------------
# Home pose
# ------------------------------------------------------------
home = {
    "frame": "link0",
    "pose": {
        "x": 0.364080,
        "y": -0.137346,
        "z": 0.219179,
        "qx": 0.492453,
        "qy": 0.492437,
        "qz": 0.507466,
        "qw": 0.507419,
    },
    "speed_level": 1,
    "planning_time_s": 3.0,
}


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def parse_args_json(s: str) -> dict:
    if not s or not isinstance(s, str):
        return {}
    return json.loads(s)


def to_pose_stamped(node: Node, frame: str, pose_dict: dict) -> PoseStamped:
    ps = PoseStamped()
    ps.header.stamp = node.get_clock().now().to_msg()
    ps.header.frame_id = frame

    ps.pose.position.x = float(pose_dict["x"])
    ps.pose.position.y = float(pose_dict["y"])
    ps.pose.position.z = float(pose_dict["z"])
    ps.pose.orientation.x = float(pose_dict["qx"])
    ps.pose.orientation.y = float(pose_dict["qy"])
    ps.pose.orientation.z = float(pose_dict["qz"])
    ps.pose.orientation.w = float(pose_dict["qw"])
    return ps


def quat_to_rpy_deg(qx, qy, qz, qw):
    """Quaternion → RPY (deg), ROS convention."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return [
        math.degrees(roll),
        math.degrees(pitch),
        math.degrees(yaw),
    ]


# ------------------------------------------------------------
# Exec Manager
# ------------------------------------------------------------
class OmyExecManager(Node):
    def __init__(self):
        super().__init__("franka_exec_manager")

        self.declare_parameter("llm_url", "http://127.0.0.1:8002/plan")
        self._llm_url = self.get_parameter("llm_url").value

        self._ac_move = ActionClient(self, MoveEePose, "/franka/move_ee_pose")
        self._ac_open = ActionClient(self, OpenGripper, "/franka/open_gripper")
        self._ac_close = ActionClient(self, CloseGripper, "/franka/close_gripper")
        self._ac_movej = ActionClient(self, MoveJoints, "/franka/move_joints")
        self._ac_set_gripper = ActionClient(self, SetGripperJoint, "/franka/set_gripper_joint")

        # ----------------------------------------------------
        # FIX: TRANSIENT_LOCAL QoS for pose_used (latched)
        # ----------------------------------------------------
        qos_pose_used = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._pub_pose_used = self.create_publisher(
            String,
            "/franka/pose_used",
            qos_pose_used,
        )

        self.get_logger().info("Waiting for action servers...")
        self._ac_move.wait_for_server()
        self._ac_open.wait_for_server()
        self._ac_close.wait_for_server()
        self._ac_movej.wait_for_server()
        self._ac_set_gripper.wait_for_server()
        self.get_logger().info("Action servers are ready.")

        self._js_event = Event()
        self._last_js_map = {}
        self._home_joints = None
        self._home_joint_names = [
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
        ]

        self.create_subscription(
            JointState,
            "/joint_states",
            self._on_joint_states,
            10,
        )

    # --------------------------------------------------------
    # ROS callbacks
    # --------------------------------------------------------
    def _on_joint_states(self, msg: JointState):
        if msg.name and msg.position and len(msg.name) == len(msg.position):
            self._last_js_map = {
                n: float(p) for n, p in zip(msg.name, msg.position)
            }
            self._js_event.set()

    # --------------------------------------------------------
    # Planning
    # --------------------------------------------------------
    def request_plan(self, user_command: str) -> dict:
        r = requests.post(
            self._llm_url,
            json={"user_command": user_command},
            timeout=20,
        )
        r.raise_for_status()
        return r.json()["plan"]

    # --------------------------------------------------------
    # Main entry
    # --------------------------------------------------------
    def run(self, user_command: str):
        plan = self.request_plan(user_command)
        steps = plan.get("plan", [])

        # go home first
        self.dispatch("move_ee_pose", home)

        for step in steps:
            tool = step["tool_name"]
            args = parse_args_json(step.get("args_json", "{}"))
            self.dispatch(tool, args)

        # return home
        self.dispatch("move_ee_pose", home)

    # --------------------------------------------------------
    # Dispatch
    # --------------------------------------------------------
    def dispatch(self, tool: str, args: dict) -> bool:
        if tool == "move_ee_pose":
            frame = args.get("frame", "link0")
            pose = args.get("pose")

            # Accept flat pose dicts (LLM output)
            if pose is None:
                required = ["x", "y", "z", "qx", "qy", "qz", "qw"]
                if all(k in args for k in required):
                    pose = {k: args[k] for k in required}
                else:
                    self.get_logger().error("move_ee_pose: missing pose fields")
                    return False

            # ---- publish pose_used (REAL DATA, LATCHED) ----
            try:
                rpy = quat_to_rpy_deg(
                    float(pose["qx"]),
                    float(pose["qy"]),
                    float(pose["qz"]),
                    float(pose["qw"]),
                )

                msg = String()
                msg.data = json.dumps(
                    {
                        "selected": "pose_used",
                        "source": "exec_manager",
                        "frame": frame,
                        "xyz": [
                            float(pose["x"]),
                            float(pose["y"]),
                            float(pose["z"]),
                        ],
                        "rpy": rpy,
                        "quality": "ok",
                        "joints": "ee_target",
                        "updated_ts": time.time(),
                    },
                    ensure_ascii=False,
                )
                self._pub_pose_used.publish(msg)
            except Exception as e:
                self.get_logger().warn(f"pose_used publish failed: {e}")

            goal = MoveEePose.Goal()
            goal.target = to_pose_stamped(self, frame, pose)
            goal.speed_level = int(args.get("speed_level", 1))
            goal.planning_time_s = float(args.get("planning_time_s", 3.0))

            gh = self._ac_move.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            h = gh.result()
            if not h or not h.accepted:
                return False

            rf = h.get_result_async()
            rclpy.spin_until_future_complete(self, rf)
            return bool(rf.result().result.success)

        if tool == "open_gripper":
            goal = OpenGripper.Goal()
            goal.width_mm = float(args.get("width_mm", 60.0))
            gh = self._ac_open.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            return bool(gh.result().accepted)

        if tool == "close_gripper":
            goal = CloseGripper.Goal()
            goal.force_level = int(args.get("force_level", 2))
            gh = self._ac_close.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            return bool(gh.result().accepted)

        if tool == "move_joints":
            goal = MoveJoints.Goal()
            goal.joint_names = list(args["joint_names"])
            goal.joint_positions = [float(x) for x in args["joint_positions"]]
            goal.speed_level = int(args.get("speed_level", 1))
            goal.planning_time_s = float(args.get("planning_time_s", 3.0))
            gh = self._ac_movej.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            return bool(gh.result().accepted)

        if tool == "set_gripper_joint":
            goal = SetGripperJoint.Goal()
            goal.joint_name = str(args.get("joint_name", "rh_r1_joint"))
            goal.position = float(args["position"])
            goal.tolerance = float(args.get("tolerance", 0.01))
            goal.speed_level = int(args.get("speed_level", 2))
            goal.planning_time_s = float(args.get("planning_time_s", 2.0))
            gh = self._ac_set_gripper.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            return bool(gh.result().accepted)

        return True


# ------------------------------------------------------------
# main
# ------------------------------------------------------------
def main():
    rclpy.init()
    node = OmyExecManager()

    # Run once
    node.run("빨간 블록을 집어서 오른쪽 마커 위치에 올려줘")

    # KEEP NODE ALIVE so latched topics exist
    node.get_logger().info("Exec manager idle, waiting...")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
