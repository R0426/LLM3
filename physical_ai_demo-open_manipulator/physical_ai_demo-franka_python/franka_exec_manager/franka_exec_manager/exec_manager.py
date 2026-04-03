import json
import requests

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from geometry_msgs.msg import PoseStamped
from franka_msgs.action import MoveEePose, OpenGripper, CloseGripper, MoveJoints, SetGripperJoint

from sensor_msgs.msg import JointState
from threading import Event

home = {
  "frame": "link0",
  "pose": {"x": 0.364080, "y": -0.137346, "z": 0.219179,
           "qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419},
  "speed_level": 1,
  "planning_time_s": 3.0
}


def parse_args_json(s: str) -> dict:
    if not s or not isinstance(s, str):
        return {}
    return json.loads(s)


def to_pose_stamped(node: Node, frame: str, pose_dict: dict) -> PoseStamped:
    ps = PoseStamped()
    ps.header.stamp = node.get_clock().now().to_msg()   # ★ 0 대신 현재 시간 권장
    ps.header.frame_id = frame

    ps.pose.position.x = float(pose_dict["x"])
    ps.pose.position.y = float(pose_dict["y"])
    ps.pose.position.z = float(pose_dict["z"])
    ps.pose.orientation.x = float(pose_dict["qx"])
    ps.pose.orientation.y = float(pose_dict["qy"])
    ps.pose.orientation.z = float(pose_dict["qz"])
    ps.pose.orientation.w = float(pose_dict["qw"])
    return ps


def normalize_step(tool: str, args: dict) -> dict:
    if tool == "move_ee_pose":
        if "pose" not in args:
            keys = ["x", "y", "z", "qx", "qy", "qz", "qw"]
            if all(k in args for k in keys):
                args["pose"] = {k: args[k] for k in keys}
                for k in keys:
                    args.pop(k, None)

        if "speed" in args and "speed_level" not in args:
            s = str(args["speed"]).lower()
            if s in ["slow", "low"]:
                args["speed_level"] = 1
            elif s in ["medium", "mid", "normal"]:
                args["speed_level"] = 2
            else:
                args["speed_level"] = 3
            args.pop("speed", None)

        args.setdefault("speed_level", 1)
        args.setdefault("planning_time_s", 3.0)

    if tool == "close_gripper":
        if "force" in args and "force_level" not in args:
            try:
                f = float(args["force"])
                args["force_level"] = 1 if f <= 0.35 else (2 if f <= 0.70 else 3)
            except Exception:
                args["force_level"] = 2
            args.pop("force", None)
        args.setdefault("force_level", 2)

    if tool == "open_gripper":
        args.setdefault("width_mm", 60.0)
        
    if tool == "set_gripper_joint":
        args.setdefault("joint_name", "rh_r1_joint")
        args.setdefault("tolerance", 0.01)
        args.setdefault("speed_level", 2)
        args.setdefault("planning_time_s", 2.0)

    return args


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

        self.get_logger().info("Waiting for action servers...")
        self._ac_move.wait_for_server()
        self._ac_open.wait_for_server()
        self._ac_close.wait_for_server()
        self._ac_movej.wait_for_server()
        self._ac_set_gripper.wait_for_server()
        self.get_logger().info("Action servers are ready.")

        self._js_event = Event()
        self._last_js = None                  # JointState 마지막 1개
        self._last_js_map = {}                # name -> position
        self._home_joints = None              # dict(name->pos)
        self._home_joint_names = ["joint1","joint2","joint3","joint4","joint5","joint6"]  # 필요하면 파라미터화 가능

        self.create_subscription(
            JointState, "/joint_states", self._on_joint_states, 10
        )

    def request_plan(self, user_command: str) -> dict:
        r = requests.post(self._llm_url, json={"user_command": user_command}, timeout=20)
        r.raise_for_status()
        return r.json()["plan"]
        

    def _on_joint_states(self, msg: JointState):
        self._last_js = msg
        # name/position 매핑
        if msg.name and msg.position and len(msg.name) == len(msg.position):
            self._last_js_map = {n: float(p) for n, p in zip(msg.name, msg.position)}
            self._js_event.set()

    def _capture_home_joints(self) -> bool:
        """현재 수신된 joint_states에서 home 관절값을 저장"""
        if not self._js_event.is_set():
            return False
        # 필요한 관절이 모두 있는지 확인
        missing = [n for n in self._home_joint_names if n not in self._last_js_map]
        if missing:
            self.get_logger().error(f"joint_states missing joints: {missing}")
            return False
        self._home_joints = {n: self._last_js_map[n] for n in self._home_joint_names}
        self.get_logger().info(f"Captured home joints: {self._home_joints}")
        return True


    def run(self, user_command: str):
        plan_obj = self.request_plan(user_command)
        self.get_logger().info("PLAN_RAW=" + json.dumps(plan_obj, ensure_ascii=False))
        steps = plan_obj.get("plan", [])
        self.get_logger().info(f"Received intent={plan_obj.get('intent')} steps={len(steps)}")

        # ★ 항상 home 복귀를 보장 (실로봇 안전)
        try:
            self.get_logger().info("Going home (start)...")
            
            if not self._js_event.wait(timeout=3.0):
                self.get_logger().warn("No /joint_states yet (will capture after moving home).")

            self.dispatch("move_ee_pose", home)
            # self.dispatch("move_joints", {
            #     "joint_names": ["joint1","joint2","joint3","joint4","joint5","joint6"],
            #     "joint_positions": self._home_joints,
            #     "speed_level": 1,
            #     "planning_time_s": 3.0,
            # })
            
            if not self._home_joints:
                if not self._capture_home_joints():
                    self.get_logger().warn("Failed to capture home joints after going home.")

            abort = False

            for idx, step in enumerate(steps):
                tool = step["tool_name"]
                args = normalize_step(tool, parse_args_json(step.get("args_json", "{}")))

                ok = self.dispatch(tool, args)
                if ok:
                    continue

                on_fail = step.get("on_fail", {"policy": "ABORT", "recovery_steps": []})
                policy = on_fail.get("policy", "ABORT")
                rec_steps = on_fail.get("recovery_steps", [])

                if policy == "RETRY_ONCE":
                    self.get_logger().warn(f"[{idx}] retry once: {tool}")
                    ok2 = self.dispatch(tool, args)
                    if ok2:
                        continue
                    self.get_logger().error(f"[{idx}] retry failed -> abort")
                    abort = True
                    break

                if policy == "RECOVER_ONCE":
                    self.get_logger().warn(f"[{idx}] recover once ({len(rec_steps)} steps)")
                    recovered = True
                    for rstep in rec_steps:
                        rtool = rstep["tool_name"]
                        rargs = normalize_step(rtool, parse_args_json(rstep.get("args_json", "{}")))
                        if not self.dispatch(rtool, rargs):
                            recovered = False
                            break

                    if recovered:
                        self.get_logger().warn(f"[{idx}] recovery ok -> retry original step")
                        if self.dispatch(tool, args):
                            continue

                    self.get_logger().error(f"[{idx}] recovery failed -> abort")
                    abort = True
                    break

                # ABORT
                self.get_logger().error(f"[{idx}] abort by policy")
                abort = True
                break

            if abort:
                self.get_logger().warn("Plan aborted. Returning home (abort)...")
            else:
                self.get_logger().info("Plan finished. Returning home (done)...")

        finally:
            # ★ 어떤 경우든 마지막에 home 복귀 시도
            # self.dispatch("move_ee_pose", home)
            self.dispatch("move_joints", {
                "joint_names": ["joint1","joint2","joint3","joint4","joint5","joint6"],
                "joint_positions": self._home_joints,
                "speed_level": 1,
                "planning_time_s": 3.0,
            })

    def dispatch(self, tool: str, args: dict) -> bool:
        if tool == "move_ee_pose":
            frame = args.get("frame", "link0")
            pose = args.get("pose", None)
            if pose is None:
                self.get_logger().error("move_ee_pose missing pose")
                return False

            goal = MoveEePose.Goal()
            goal.target = to_pose_stamped(self, frame, pose)
            goal.speed_level = int(args.get("speed_level", 1))
            goal.planning_time_s = float(args.get("planning_time_s", 3.0))

            gh = self._ac_move.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            goal_handle = gh.result()
            if not goal_handle or not goal_handle.accepted:
                self.get_logger().error("move_ee_pose goal rejected")
                return False

            rf = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, rf)
            result = rf.result().result
            self.get_logger().info(f"move_ee_pose result: success={result.success} msg={result.message}")
            return bool(result.success)

        if tool == "open_gripper":
            goal = OpenGripper.Goal()
            goal.width_mm = float(args.get("width_mm", 60.0))

            gh = self._ac_open.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            goal_handle = gh.result()
            if not goal_handle or not goal_handle.accepted:
                self.get_logger().error("open_gripper rejected")
                return False

            rf = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, rf)
            result = rf.result().result
            self.get_logger().info(f"open_gripper result: success={result.success} msg={result.message}")
            return bool(result.success)

        if tool == "close_gripper":
            goal = CloseGripper.Goal()
            goal.force_level = int(args.get("force_level", 2))

            gh = self._ac_close.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            goal_handle = gh.result()
            if not goal_handle or not goal_handle.accepted:
                self.get_logger().error("close_gripper rejected")
                return False

            rf = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, rf)
            result = rf.result().result
            self.get_logger().info(f"close_gripper result: success={result.success} msg={result.message}")
            return bool(result.success)

        # tool not supported in MVP
        self.get_logger().warn(f"Unsupported tool: {tool} (skipped)")
        return True

        if tool == "move_joints":
            goal = MoveJoints.Goal()
            goal.joint_names = list(args["joint_names"])
            goal.joint_positions = [float(x) for x in args["joint_positions"]]
            goal.speed_level = int(args.get("speed_level", 1))
            goal.planning_time_s = float(args.get("planning_time_s", 3.0))
            gh = self._ac_movej.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            h = gh.result()
            if not h.accepted:
                self.get_logger().error("move_joints rejected")
                return False
            rf = h.get_result_async()
            rclpy.spin_until_future_complete(self, rf)
            res = rf.result().result
            self.get_logger().info(f"move_joints result: success={res.success} msg={res.message}")
            return bool(res.success)

        if tool == "set_gripper_joint":
            goal = SetGripperJoint.Goal()
            goal.joint_name = str(args.get("joint_name", "rh_r1_joint"))
            goal.position = float(args["position"])
            goal.tolerance = float(args.get("tolerance", 0.01))
            goal.speed_level = int(args.get("speed_level", 2))
            goal.planning_time_s = float(args.get("planning_time_s", 2.0))

            gh = self._ac_set_gripper.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            goal_handle = gh.result()
            if not goal_handle.accepted:
                self.get_logger().error("set_gripper_joint rejected")
                return False

            rf = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, rf)
            result = rf.result().result
            self.get_logger().info(f"set_gripper_joint result: success={result.success} msg={result.message}")
            return bool(result.success)


def main():
    rclpy.init()
    node = OmyExecManager()

    user_command = "빨간 블록을 집어서 오른쪽 마커 위치에 올려줘"
    node.run(user_command)

    node.destroy_node()
    rclpy.shutdown()
