#!/usr/bin/env python3
import os
import json
import time
import base64
import requests
from typing import Any, Dict, List, Optional

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped

from franka_msgs.action import MoveEePose, OpenGripper, CloseGripper,  MoveJoints, SetGripperJoint
from sensor_msgs.msg import JointState
from threading import Event

import numpy as np
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
import tf2_ros
from tf2_ros import TransformException

try:
    # 보통 이 형태로 됩니다.
    from tf2_geometry_msgs import do_transform_point
except Exception:
    # 환경에 따라 서브모듈 경로가 다른 경우 방어
    from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point


# ---------------------------
# 사용자 환경에 맞춰 수정 가능
# ---------------------------
HOME_POSE = {
    "frame": "base",
    "pose": {
        "x": 0.364080, "y": -0.137346, "z": 0.219179,
        "qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419
    },
    "speed_level": 1,
    "planning_time_s": 3.0
}


def parse_args_json(s: str) -> dict:
    if not s or not isinstance(s, str):
        return {}
    return json.loads(s)


def to_pose_stamped(frame: str, pose_dict: dict) -> PoseStamped:
    ps = PoseStamped()
    ps.header.stamp.sec = 0
    ps.header.stamp.nanosec = 0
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
        # flat -> pose{}
        if "pose" not in args:
            keys = ["x", "y", "z", "qx", "qy", "qz", "qw"]
            if all(k in args for k in keys):
                args["pose"] = {k: args[k] for k in keys}
                for k in keys:
                    args.pop(k, None)

        # speed -> speed_level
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

        # ---- Params ----
        self.declare_parameter("camera_image_topic", "/camera/color/image_raw")  # 필요 시 변경
        
        self.declare_parameter("vision_timeout_s", 2.0)

        self.declare_parameter("base_frame", "link0")  # 또는 "base" 사용중이면 base로
        self._base_frame = self.get_parameter("base_frame").value

        self._bridge = CvBridge()
        self._last_depth_msg = None
        self._last_cam_info = None

        self._img_topic = self.get_parameter("camera_image_topic").value
        self._vision_timeout_s = float(self.get_parameter("vision_timeout_s").value)

        # ---- Latest image cache ----
        self._last_img_msg: Optional[Image] = None
        self._last_img_time: float = 0.0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._img_sub = self.create_subscription(
            Image, self._img_topic, self._on_image, qos
        )
        self.create_subscription(
            CameraInfo,
            "/camera/camera/depth/camera_info",
            self._on_cam_info,
            10,
        )
        self.create_subscription(
            Image,
            "/camera/camera/depth/image_rect_raw",
            self._on_depth,
            qos,
        )
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self._dbg_det_pub = self.create_publisher(Image, "/franka/debug/detections_image", 10)


        # ---- Action clients ----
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
        
        self._home_joint_names = ["joint1","joint2","joint3","joint4","joint5","joint6"]  # 필요하면 파라미터화 가능

        self._home_joints = {
            "joint1": -0.06733935974319857,
            "joint2": 0.14075472151341292,
            "joint3": 1.2308278346797414,
            "joint4": 0.16945694016174193,
            "joint5": 1.572965471502766,
            "joint6": 0.06696784877113252,
        }

        self.create_subscription(
            JointState, "/joint_states", self._on_joint_states, 10
        )

        # ---- Vision state cache ----
        self._vision_state: Dict[str, Any] = {"objects": []}

    def _plan_has_motion(self, steps: list) -> bool:
        motion_tools = {"move_ee_pose", "move_joints", "open_gripper", "close_gripper", "set_gripper_joint"}
        return any(s.get("tool_name") in motion_tools for s in steps)

    def _pick_best_red_block(self, objects: list) -> Optional[dict]:
        cands = [o for o in objects if o.get("label") == "red_block" and "pose" in o]
        if not cands:
            return None
        cands.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
        return cands[0]

    def _build_local_pick_place_steps(self, red_obj: dict, dx_m: float = 0.05) -> list:
        """
        red_obj: {"pose":{"frame":..., "x":..., "y":..., "z":...}, ...}
        dx_m: +X 방향 이동(오른쪽) 거리
        """
        p = red_obj["pose"]
        frame = p.get("frame", self._base_frame)
        x, y, z = float(p["x"]), float(p["y"]), float(p["z"])

        # ---- 튜닝 파라미터(환경에 맞게 조정) ----
        # 물체 위로 접근 높이/집는 높이/들어올리는 높이
        pregrasp_dz = 0.12     # 12cm 위
        grasp_dz    = 0.02     # 2cm 위(그리퍼/물체 높이에 맞춰 조정)
        lift_dz     = 0.15     # 15cm 들어올림

        # z가 이상하게 나오면(음수 등) 안전 클램프
        z = max(z, 0.02)

        # EE 자세는 홈 자세의 orientation을 그대로 사용(가장 안전/단순)
        qx = HOME_POSE["pose"]["qx"]
        qy = HOME_POSE["pose"]["qy"]
        qz = HOME_POSE["pose"]["qz"]
        qw = HOME_POSE["pose"]["qw"]

    def mk_pose(px, py, pz):
        return {
            "frame": frame,
            "pose": {"x": px, "y": py, "z": pz, "qx": qx, "qy": qy, "qz": qz, "qw": qw},
            "speed_level": 1,
            "planning_time_s": 3.0,
        }

        # 집기/놓기 포인트
        pregrasp = mk_pose(x, y, z + pregrasp_dz)
        grasp    = mk_pose(x, y, z + grasp_dz)
        lift     = mk_pose(x, y, z + lift_dz)

        place_pre = mk_pose(x + dx_m, y, z + pregrasp_dz)
        place     = mk_pose(x + dx_m, y, z + grasp_dz)
        place_up  = mk_pose(x + dx_m, y, z + lift_dz)

        steps = [
            {"tool_name": "open_gripper", "args": {"width_mm": 60.0}},
            {"tool_name": "move_ee_pose", "args": pregrasp},
            {"tool_name": "move_ee_pose", "args": grasp},

            # 그리퍼를 "값으로" 제어 (원하는 방식)
            # 아래 position 값은 SRDF에서 close=1.1, open=0 이었으니 그대로 사용
            {"tool_name": "set_gripper_joint", "args": {"joint_name": "rh_r1_joint", "position": 0.6, "tolerance": 0.01, "speed_level": 2, "planning_time_s": 2.0}},

            {"tool_name": "move_ee_pose", "args": lift},
            {"tool_name": "move_ee_pose", "args": place_pre},
            {"tool_name": "move_ee_pose", "args": place},

            {"tool_name": "set_gripper_joint", "args": {"joint_name": "rh_r1_joint", "position": 0.0, "tolerance": 0.01, "speed_level": 2, "planning_time_s": 2.0}},

            {"tool_name": "move_ee_pose", "args": place_up},
        ]
        return steps
    # ---------------------------
    # ROS callbacks
    # ---------------------------
    def _on_image(self, msg: Image):
        self._last_img_msg = msg
        self._last_img_time = time.time()

    # ---------------------------
    # Image -> JPEG base64
    # ---------------------------
    def _image_to_jpeg_b64(self, msg: Image) -> str:
        """
        sensor_msgs/Image -> JPEG base64
        - 대부분 RGB8/BGR8 지원
        - OpenCV 없이도 최소 동작하도록 numpy+cv2 둘 다 시도
        """
        import numpy as np

        h, w = msg.height, msg.width
        enc = msg.encoding.lower()
        data = msg.data

        if enc in ["rgb8", "bgr8"]:
            arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
            if enc == "rgb8":
                # RGB -> BGR for OpenCV
                arr = arr[:, :, ::-1]
        elif enc in ["mono8"]:
            arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w)
        else:
            raise RuntimeError(f"Unsupported image encoding: {msg.encoding}")

        # JPEG encode
        try:
            import cv2
            ok, jpg = cv2.imencode(".jpg", arr)
            if not ok:
                raise RuntimeError("cv2.imencode failed")
            return base64.b64encode(jpg.tobytes()).decode("utf-8")
        except Exception:
            # OpenCV 없으면 PIL fallback
            try:
                from PIL import Image as PILImage
                import io
                if arr.ndim == 2:
                    pil = PILImage.fromarray(arr, mode="L")
                else:
                    pil = PILImage.fromarray(arr[:, :, ::-1], mode="RGB")  # BGR->RGB
                buf = io.BytesIO()
                pil.save(buf, format="JPEG", quality=90)
                return base64.b64encode(buf.getvalue()).decode("utf-8")
            except Exception as e:
                raise RuntimeError(f"JPEG encode failed (need opencv-python or pillow): {e}")

                
    def _publish_detection_overlay(self, det: Dict[str, Any]):
        if self._last_img_msg is None:
            return
        try:
            import cv2
            img = self._bridge.imgmsg_to_cv2(self._last_img_msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"overlay: cv_bridge/cv2 failed: {e}")
            return

        objs = det.get("objects", [])
        for o in objs:
            bbox = o.get("bbox_xyxy", None)
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in bbox]
            label = str(o.get("label", "obj"))
            conf = float(o.get("confidence", 0.0))

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img, f"{label} {conf:.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )

        out = self._bridge.cv2_to_imgmsg(img, encoding="bgr8")
        out.header = self._last_img_msg.header
        self._dbg_det_pub.publish(out)

    def _on_depth(self, msg: Image):
        self._last_depth_msg = msg

    def _on_cam_info(self, msg: CameraInfo):
        self._last_cam_info = msg


    def _on_joint_states(self, msg: JointState):
        self._last_js = msg
        # name/position 매핑
        if msg.name and msg.position and len(msg.name) == len(msg.position):
            self._last_js_map = {n: float(p) for n, p in zip(msg.name, msg.position)}
            self._js_event.set()

    def _simple_pick_place(self):
        """
        3x3 고정 그리드(총 9점):
        - 사용자가 지정하는 pick_center (x,y,z)
        - 고정 place_center (x,y,z)
        간격: 0.04 m (4 cm)

        동작:
        for i in 0..8:
            open -> 접근 -> 하강 -> grasp -> 상승 -> 이동 -> 하강 -> release -> 상승
        """

        # =========================
        # 1) 사용자가 지정하는 중앙(PICK) 위치
        #    아래 값을 원하는 값으로 바꾸면 됩니다.
        # =========================
        pick_center = {
            "frame": "link0",            # 필요하면 base_link 등으로 변경
            "x": 0.456137,
            "y": -0.078194,
            "z": 0.123759,                   # 테이블 기준 집는 높이(환경에 맞게 조정)
        }

        # =========================
        # 2) PLACE 중앙 위치 (고정)
        #    아래 값을 원하는 위치로 고정해 두십시오.
        # =========================
        place_center = {
            "frame": "link0",
            "x": 0.35,
            "y": 0.20,
            "z": 0.05,
        }

        # =========================
        # 3) 그리드/모션 파라미터
        # =========================
        spacing = 0.04          # 4 cm
        pre_dz  = 0.05          # 접근 높이(12cm 위)
        grasp_dz = 0.005        # 집는 높이 오프셋(2cm 위) - 필요시 0.00~0.03 튜닝
        lift_dz = 0.07          # 들어올리기(15cm 위)

        speed_level = 1
        planning_time_s = 3.0

        # EE orientation (가장 안전: 홈 orientation 고정)
        # 환경에서 HOME q를 쓰고 있으면 그대로 사용
        q = {"qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419}

        # =========================
        # 4) 3x3 오프셋 생성 (row-major: +y 위에서 아래로 보고 싶으면 dy 순서를 바꾸면 됨)
        #    여기서는 (dx, dy) = (-s,0,+s) x (-s,0,+s) 순서로 9개 생성
        # =========================
        def make_grid(center_xyz, spacing_m):
            cx, cy, cz = float(center_xyz["x"]), float(center_xyz["y"]), float(center_xyz["z"])
            frame = center_xyz.get("frame", "link0")

            offs = [-spacing_m, 0.0, +spacing_m]
            pts = []
            for dy in offs:
                for dx in offs:
                    pts.append({"frame": frame, "x": cx + dx, "y": cy + dy, "z": cz})
            return pts

        pick_pts  = make_grid(pick_center, spacing)
        place_pts = make_grid(place_center, spacing)


        targets = [
            {"frame": "link0", "x": 0.459117, "y": 0.033058, "z": 0.032118, "qx": 0.484638, "qy": 0.489052, "qz": 0.482648, "qw": 0.541300},
            {"frame": "link0", "x": 0.465445, "y": -0.044631, "z": 0.028642, "qx": 0.504264, "qy": 0.469061, "qz": 0.515150, "qw": 0.510215},
            {"frame": "link0", "x": 0.463046, "y": -0.128339, "z": 0.023680, "qx": 0.480787, "qy": 0.468938, "qz": 0.491425, "qw": 0.554475},
            {"frame": "link0", "x": 0.386546, "y": 0.034634, "z": 0.023563, "qx": 0.465100, "qy": 0.514504, "qz": 0.473499, "qw": 0.542924},
            {"frame": "link0", "x": 0.389035, "y": -0.047010, "z": 0.027331, "qx": 0.453186, "qy": 0.482887, "qz": 0.485683, "qw": 0.570574},
            {"frame": "link0", "x": 0.384469, "y": -0.122302, "z": 0.025417, "qx": 0.493055, "qy": 0.462478, "qz": 0.521047, "qw": 0.521076},
            {"frame": "link0", "x": 0.300848, "y": 0.034205, "z": 0.02051, "qx": 0.485117, "qy": 0.499326, "qz": 0.509321, "qw": 0.505892},
            {"frame": "link0", "x": 0.299609, "y": -0.045308, "z": 0.019591, "qx": 0.475571, "qy":  0.487896, "qz": 0.517816, "qw": 0.517355},
            {"frame": "link0", "x": 0.303915, "y": -0.128564, "z": 0.028195, "qx": 0.473006, "qy": 0.489231, "qz": 0.510980, "qw": 0.525184}
        ]



        # =========================
        # 5) move_ee_pose args 만들기(당신의 dispatch 규격에 맞춤)
        # =========================
        def mk_move(frame, x, y, z, q):
            if isinstance(q, (list, tuple)) and len(q) == 4:
                q = {"qx": q[0], "qy": q[1], "qz": q[2], "qw": q[3]}
            return {
                "frame": frame,
                "pose": {"x": x, "y": y, "z": z, **q},
                "speed_level": speed_level,
                "planning_time_s": planning_time_s,
            }

        # =========================
        # 7) 9개 반복 실행
        # =========================
        def step(tool, args):
            return {"tool_name": tool, "args_json": json.dumps(args, ensure_ascii=False)}

        steps = []
        
        for i in range(9):
            # p = pick_pts[i]
            d = place_pts[i]
            
            p = targets[i]
            q_i = {"qx": p["qx"], "qy": p["qy"], "qz": p["qz"], "qw": p["qw"]}

            # (A) Pick
            steps.append(step("open_gripper", {"width_mm": 60.0}))
            steps.append(step("move_ee_pose", mk_move(p["frame"], p["x"], p["y"], p["z"] + pre_dz, q_i)))
            steps.append(step("move_ee_pose", mk_move(p["frame"], p["x"], p["y"], p["z"] + grasp_dz, q_i)))

            steps.append(step("set_gripper_joint", {"joint_name": "rh_r1_joint", "position": 0.78, "tolerance": 0.01, "speed_level": 2, "planning_time_s": 2.0}))
            steps.append(step("move_ee_pose", mk_move(p["frame"], p["x"], p["y"], p["z"] + lift_dz, q_i)))
            # (B) Place
            steps.append(step("move_ee_pose", mk_move(d["frame"], d["x"], d["y"], d["z"] + pre_dz, q_i)))
            steps.append(step("move_ee_pose", mk_move(d["frame"], d["x"], d["y"], d["z"] + grasp_dz, q_i)))
            steps.append(step("open_gripper", {"width_mm": 60.0}))
            steps.append(step("move_ee_pose", mk_move(d["frame"], d["x"], d["y"], d["z"] + lift_dz, q_i)))


            # # (A) Pick
            # steps.append(step("open_gripper", {"width_mm": 60.0}))
            # steps.append(step("move_ee_pose", mk_move(p["frame"], p["x"], p["y"], p["z"] + pre_dz)))
            # steps.append(step("move_ee_pose", mk_move(p["frame"], p["x"], p["y"], p["z"] + grasp_dz)))

            # step.append(("set_gripper_joint", {"joint_name": "rh_r1_joint", "position": 0.5, "tolerance": 0.01, "speed_level": 2, "planning_time_s": 2.0}))
            # steps.append(step("move_ee_pose", mk_move(p["frame"], p["x"], p["y"], p["z"] + lift_dz)))
            # # (B) Place
            # steps.append(step("move_ee_pose", mk_move(d["frame"], d["x"], d["y"], d["z"] + pre_dz)))
            # steps.append(step("move_ee_pose", mk_move(d["frame"], d["x"], d["y"], d["z"] + grasp_dz)))
            # steps.append(step("open_gripper", {"width_mm": 60.0}))
            # steps.append(step("move_ee_pose", mk_move(d["frame"], d["x"], d["y"], d["z"] + lift_dz)))

        return steps


    def run(self, user_command: str):
        # 0) 먼저 home 이동 (IK 말썽 줄이기)
        self.get_logger().info("Going home (start)...")
        self.dispatch("move_joints", {
            "joint_names": ["joint1","joint2","joint3","joint4","joint5","joint6"],
            "joint_positions": [self._home_joints[n] for n in ["joint1","joint2","joint3","joint4","joint5","joint6"]] if self._home_joints else [],
            "speed_level": 1,
            "planning_time_s": 3.0,
        })

        steps = self._simple_pick_place()

        self.get_logger().info("Starting Simple Pick & Place...")

        # 4) steps 실행
        for step in steps:
            tool = step["tool_name"]
            args = normalize_step(tool, parse_args_json(step.get("args_json","{}")))
            self.dispatch(tool, args)

        # 5) 종료 home
        self.get_logger().info("Plan finished. Returning home (done)...")
        if self._home_joints:
            self.dispatch("move_joints", {
                "joint_names": ["joint1","joint2","joint3","joint4","joint5","joint6"],
                "joint_positions": [self._home_joints[n] for n in ["joint1","joint2","joint3","joint4","joint5","joint6"]],
                "speed_level": 1,
                "planning_time_s": 3.0,
            })

    # Tool dispatch
    # ---------------------------
    def dispatch(self, tool: str, args: dict) -> bool:
        if tool == "move_ee_pose":
            frame = args.get("frame", "link0")
            pose = args.get("pose", None)
            if pose is None:
                self.get_logger().error("move_ee_pose missing pose")
                return False

            goal = MoveEePose.Goal()
            goal.target = to_pose_stamped(frame, pose)
            goal.speed_level = int(args.get("speed_level", 1))
            goal.planning_time_s = float(args.get("planning_time_s", 3.0))

            gh = self._ac_move.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            goal_handle = gh.result()
            if not goal_handle.accepted:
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
            if not goal_handle.accepted:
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
            if not goal_handle.accepted:
                self.get_logger().error("close_gripper rejected")
                return False
            rf = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, rf)
            result = rf.result().result
            self.get_logger().info(f"close_gripper result: success={result.success} msg={result.message}")
            return bool(result.success)

        # ---- Query-type tools (plan에 나와도 동작은 하도록) ----
        if tool == "get_state_summary":
            verbosity = args.get("verbosity", "medium")
            _ = self.get_state_summary_local(verbosity=str(verbosity))
            return True

        if tool == "list_objects":
            self.list_objects(
                max_items=int(args.get("max_items", 10)),
                min_confidence=float(args.get("min_confidence", 0.5)),
            )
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

        self.get_logger().warn(f"Unsupported tool: {tool} (skipped)")
        return True


def main():
    rclpy.init()
    node = OmyExecManager()

    # 예시: 바로 실행
    user_command = "빨간 블록을 집어서 오른쪽에 5cm 옮겨서 내려놔"
    node.run(user_command)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
