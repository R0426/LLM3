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
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rcl_interfaces.msg import SetParametersResult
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
import cv2
import re
from std_msgs.msg import String

try:
    # 보통 이 형태로 됩니다.
    from tf2_geometry_msgs import do_transform_point
except Exception:
    # 환경에 따라 서브모듈 경로가 다른 경우 방어
    from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point

import subprocess
import tempfile
import math
import threading
import queue

from .web_control_server import start_web_server_in_thread

from rclpy.qos import DurabilityPolicy
from moveit_msgs.msg import PlanningScene, CollisionObject, AttachedCollisionObject
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose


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

# OpenAI Responses API endpoint
OPENAI_URL = "https://api.openai.com/v1/responses"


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
        args.setdefault("tolerance", 0.05)
        args.setdefault("speed_level", 2)
        args.setdefault("planning_time_s", 5.0)


    return args


class OmyExecManager(Node):
    def __init__(self):
        super().__init__("franka_exec_manager")

        # ---- Params ----
        
        self.declare_parameter("input_mode", "text")      # "text" or "voice"
        self.declare_parameter("enable_web_ui", True)
        self.declare_parameter("web_host", "0.0.0.0")
        self.declare_parameter("web_port", 8000)
        self.declare_parameter("web_ui_dir", "web_ui")  # index.html/app.js/style.css 경로
        
        
        self.declare_parameter("llm_url", "http://127.0.0.1:8002/plan")
        self.declare_parameter("camera_image_topic", "/camera/color/image_raw")  # 필요 시 변경
        self.declare_parameter("openai_model", "gpt-5")  # 또는 gpt-5-mini 등
        self.declare_parameter("vision_timeout_s", 2.0)

        self.declare_parameter("base_frame", "link0")  # 또는 "base" 사용중이면 base로
        self._base_frame = self.get_parameter("base_frame").value
        

        # ---- Sort bins (fixed areas in link0) ----
        self.declare_parameter("sort_bins_json", """
        {
        "yellow_block": {"xmin": 0.25, "xmax": 0.40, "ymin": 0.15, "ymax": 0.30},
        "blue_block":   {"xmin": 0.25, "xmax": 0.40, "ymin":-0.30, "ymax":-0.15},
        "red_block":    {"xmin": 0.42, "xmax": 0.55, "ymin": 0.15, "ymax": 0.30},
        "green_block":  {"xmin": 0.42, "xmax": 0.55, "ymin":-0.30, "ymax":-0.15}
        }
        """)
        self.declare_parameter("bin_slot_step_m", 0.06)   # 슬롯 간격(예: 6cm)
        self.declare_parameter("bin_margin_m", 0.015)     # bin 가장자리 마진(예: 1.5cm)

        self._sort_bins = self._load_sort_bins(self.get_parameter("sort_bins_json").value)
        self._bin_slot_step = float(self.get_parameter("bin_slot_step_m").value)
        self._bin_margin = float(self.get_parameter("bin_margin_m").value)          


        # ---- Safety zones ----
        self.declare_parameter("safety_enabled", True)
        self.declare_parameter("ee_frame", "end_effector_link")  # TF에서 EE 프레임 이름(환경에 맞게)
        # JSON 문자열로 금지영역 지정 (AABB)
        # [{"name":"zone1","frame":"link0","xmin":..,"xmax":..,"ymin":..,"ymax":..,"zmin":..,"zmax":..}, ...]
        self.declare_parameter("forbidden_zones_json", "[]")
        self._safety_enabled = bool(self.get_parameter("safety_enabled").value)
        self._ee_frame = str(self.get_parameter("ee_frame").value)
        self._forbidden_zones = self._load_forbidden_zones(
            str(self.get_parameter("forbidden_zones_json").value)
        )
        if self._safety_enabled and self._forbidden_zones:
            self.get_logger().info(f"[SAFETY] forbidden zones loaded: {len(self._forbidden_zones)}")
        
        
        
        self._bridge = CvBridge()
        self._last_depth_msg = None
        self._last_cam_info = None

        self._llm_url = self.get_parameter("llm_url").value
        self._img_topic = self.get_parameter("camera_image_topic").value
        self._openai_model = self.get_parameter("openai_model").value
        self._vision_timeout_s = float(self.get_parameter("vision_timeout_s").value)


        # ---- OpenAI key ----
        self._openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not self._openai_api_key:
            self.get_logger().warn("OPENAI_API_KEY is not set. Vision detection will be disabled.")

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


        # ---- debug detections image cache ----
        self._dbg_det_jpeg: Optional[bytes] = None
        self._dbg_det_jpeg_ts: float = 0.0

        # /franka/debug/detections_image 구독 (overlay 결과)
        self.create_subscription(
            Image, "/franka/debug/detections_image", self._on_dbg_det_image, 10
        )

        self._input_mode = self.get_parameter("input_mode").value
        self.add_on_set_parameters_callback(self._on_set_params)
        # ---- command queue ----
        self._cmd_q: "queue.Queue[str]" = queue.Queue()
        self._st_lock = threading.RLock()

         # ---- status (thread-safe) ----
        self._busy = False
        self._last_command = ""
        self._last_parse = None
        self._last_error = ""
        self._last_done_ts = 0.0
        self._objects_summary = []     # list[dict] e.g. [{"label":"red_block","confidence":0.9},...]
        self._exec_state = "READY"   # READY / RUNNING / ERROR
        self._exec_stage = "READY"   # READY / PARSE / PICK / PLACE / MOVING / HOME ...
        self._current_target = ""    # red_block / green_block ...
        self._current_tool = ""      # move_ee_pose / open_gripper ...
        self._step_idx = 0
        self._steps_total = 0


        # ---- topic for web/text command ----
        self._sub_cmd = self.create_subscription(
            String, "/franka/user_command", self._on_user_command, 10
        )
        # self._pub_cmd = self.create_publisher(String, "/franka/user_command", 10)

        # ---- periodic worker ----
        self._timer = self.create_timer(0.05, self._process_queue)

        # ---- (optional) voice loop thread handle ----
        self._voice_thread = None
        self._voice_stop_evt = threading.Event()

        # 부팅 시 input_mode에 따라 voice loop 시작
        if self._input_mode == "voice":
            self._start_voice_loop()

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


        # ---- Sorting / placing tuning (demo defaults) ----
        self._sort_offset_m = 0.08          # 노란/파란 분류 시 좌/우로 8cm
        self._place_occ_r_m = 0.035         # place 지점 점유 판정 반경 3.5cm
        self._place_search_step_m = 0.03    # 점유 시 주변 탐색 step 3cm


        # ---- PlanningScene (picked object) ----
        self.declare_parameter("scene_planning_frame", "link0")
        self.declare_parameter("scene_ee_link", "end_effector_link")    
        self.declare_parameter("picked_object_height_m", 0.04)    # z 두께(블록 높이). bbox로는 불안정해서 보통 상수 권장
        self.declare_parameter("picked_object_min_xy_m", 0.02)    # 너무 작게 추정되는 것 방지
        self.declare_parameter("picked_object_max_xy_m", 0.10)    # 너무 크게 추정되는 것 방지

        self.declare_parameter("scene_touch_links", ["__unset__"])  # STRING_ARRAY로 강제
        self._scene_touch_links = [s for s in self.get_parameter("scene_touch_links").value if s and s != "__unset__"]

        self._scene_frame = str(self.get_parameter("scene_planning_frame").value)
        self._scene_ee_link = str(self.get_parameter("scene_ee_link").value)
        self._picked_h = float(self.get_parameter("picked_object_height_m").value)
        self._picked_min_xy = float(self.get_parameter("picked_object_min_xy_m").value)
        self._picked_max_xy = float(self.get_parameter("picked_object_max_xy_m").value)

        qos_scene = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._planning_scene_pub = self.create_publisher(PlanningScene, "/planning_scene", qos_scene)




    def _on_set_params(self, params):
            for p in params:
                if p.name == "input_mode":
                    if p.type_ != Parameter.Type.STRING:
                        return SetParametersResult(successful=False, reason="input_mode must be string")
                    if p.value not in ("text", "voice"):
                        return SetParametersResult(successful=False, reason="input_mode must be 'text' or 'voice'")

            # apply after validation
            for p in params:
                if p.name == "input_mode":
                    old = self._input_mode
                    self._input_mode = p.value
                    self.get_logger().info(f"input_mode changed: {old} -> {self._input_mode}")

                    if self._input_mode == "voice" and old != "voice":
                        self._start_voice_loop()
                    if self._input_mode == "text" and old == "voice":
                        self._stop_voice_loop()

            return SetParametersResult(successful=True)


    def _set_stage(self, stage: str, *, target: str = None, tool: str = None):
        with self._st_lock:
            self._exec_state = "RUNNING" if stage != "READY" else "READY"
            self._exec_stage = stage
            if target is not None:
                self._current_target = target
            if tool is not None:
                self._current_tool = tool

    def _on_user_command(self, msg: String):
        text = (msg.data or "").strip()
        if not text:
            return
        self.enqueue_command(text)

    def enqueue_command(self, cmd: str):
        self._cmd_q.put(cmd)
        self.get_logger().info(f"[ENQUEUE] {cmd} (q={self._cmd_q.qsize()})")
        self._process_queue()

    # -------------------------
    # Worker
    # -------------------------
    def _process_queue(self):
        self._last_tick_log = getattr(self, "_last_tick_log", 0.0)
        now = time.time()
        with self._st_lock:
            b = self._busy
        if b and (now - self._last_tick_log) > 1.0:
            self.get_logger().info("[TICK] busy=True (queue=%d)" % self._cmd_q.qsize())
            self._last_tick_log = now
        if b:
            return

        # with self._st_lock:
        #     if self._busy:
        #         return
        try:
            cmd = self._cmd_q.get_nowait()
            self.get_logger().info(f"[DEQUEUE] {cmd} (q={self._cmd_q.qsize()})")
        except queue.Empty:
            return

        # self.get_logger().info(f"[DEQUEUE] {cmd} (q={self._cmd_q.qsize()})")

        with self._st_lock:
            self._busy = True
            self._last_command = cmd
            self._last_error = ""
            self._last_parse = None
            self._objects_summary = []

        threading.Thread(target=self._run_command_thread, args=(cmd,), daemon=True).start()

    def _run_command_thread(self, cmd: str):
        try:
            self._set_stage("PARSE", target="")   # 시작은 PARSE로
            with self._st_lock:
                self._last_command = cmd
                self._last_error = ""
            self.get_logger().info(f"[RUN] {cmd}")
            self.run(cmd)
            with self._st_lock:
                self._last_done_ts = time.time()
                self._set_stage("READY")  # 끝나면 READY
        except Exception as e:
            self.get_logger().error(f"Command failed: {e}")
            with self._st_lock:
                self._last_error = str(e)
                self._exec_state = "ERROR"
                self._exec_stage = "ERROR"
        finally:
            with self._st_lock:
                self._busy = False
            self.get_logger().info("[IDLE] ready for next command")
    # -------------------------
    # Voice loop (기존 run_voice_loop를 thread-friendly로 감싸기)
    # -------------------------
    def _start_voice_loop(self):
        if self._voice_thread and self._voice_thread.is_alive():
            return
        self._voice_stop_evt.clear()

        def _loop():
            # 기존 구현에 stop 이벤트를 반영할 수 있으면 가장 좋습니다.
            # 여기서는 예시로, run_voice_loop()가 내부에서 블로킹이라면
            # stop 로직을 추가로 개선해야 합니다.
            try:
                self.get_logger().info("Voice loop started.")
                self.run_voice_loop()  # 기존 함수
            except Exception as e:
                self.get_logger().error(f"Voice loop error: {e}")
            finally:
                self.get_logger().info("Voice loop ended.")

        self._voice_thread = threading.Thread(target=_loop, daemon=True)
        self._voice_thread.start()

    def _stop_voice_loop(self):
        # run_voice_loop가 stop을 지원하도록 만드는 것이 이상적입니다.
        # (예: while not self._voice_stop_evt.is_set(): ...)
        self._voice_stop_evt.set()
        self.get_logger().info("Voice loop stop requested. (run_voice_loop needs stop support)")

    def _on_dbg_det_image(self, msg: Image):
        try:
            img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ok, jpg = cv2.imencode(".jpg", img)
            if not ok:
                return
            with self._st_lock:
                self._dbg_det_jpeg = jpg.tobytes()
                self._dbg_det_jpeg_ts = time.time()
        except Exception:
            # 디버그 이미지 실패는 치명적 아님
            return

    def get_debug_detections_jpeg(self, arm: str = "right"):
        """Return (jpeg_bytes, timestamp). arm can be 'right' or 'left'."""
        if arm not in ("left", "right"):
            arm = "right"
        # 단일일 때: left 요청이 와도 right(단일) 버퍼로 반환
        return self._dbg_det_jpeg, self._dbg_det_jpeg_ts 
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


    def _detect_color_blocks_cv(self, img_msg: Image, min_area_px: int = 800) -> Dict[str, Any]:
        """
        Return:
        {"objects":[{"label":"red_block|green_block|blue_block|yellow_block",
                    "confidence":0.0-1.0,
                    "bbox_xyxy":[x1,y1,x2,y2]}]}
        """
        try:
            bgr = self._bridge.imgmsg_to_cv2(img_msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"cv detect: cv_bridge failed: {e}")
            return {"objects": []}

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # --- HSV 범위(환경 따라 튜닝 필요) ---
        # 빨강은 hue가 양 끝에 걸쳐서 2개 범위로 처리
        red1 = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
        red2 = cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
        mask_red = cv2.bitwise_or(red1, red2)

        mask_green = cv2.inRange(hsv, (35, 80, 60), (85, 255, 255))
        mask_blue  = cv2.inRange(hsv, (90, 80, 60), (140, 255, 255))
        mask_yellow = cv2.inRange(hsv, (20, 80, 80), (35, 255, 255))
        
        # 노이즈 제거
        kernel = np.ones((5, 5), np.uint8)
        def clean(m):
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
            return m

        masks = {
            "red_block": clean(mask_red),
            "green_block": clean(mask_green),
            "blue_block": clean(mask_blue),
            "yellow_block": clean(mask_yellow),
        }

        objects = []
        h, w = hsv.shape[:2]

        for label, m in masks.items():
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < min_area_px:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                x1, y1, x2, y2 = x, y, x + bw, y + bh

                # confidence는 단순히 면적 기반으로 0~1 스케일(데모용)
                conf = float(min(1.0, area / (0.15 * w * h)))  # 대충 정규화
                objects.append({
                    "label": label,
                    "confidence": conf,
                    "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)]
                })

        # 큰 것 먼저(여러 개 있으면 우선순위)
        objects.sort(key=lambda o: (o["confidence"]), reverse=True)
        return {"objects": objects}

    def _extract_responses_output_text(self, resp_json: dict) -> str:
        """Responses API raw JSON에서 output_text를 안전하게 추출"""
        chunks = []
        for item in resp_json.get("output", []):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") == "output_text":
                        chunks.append(c.get("text", ""))
        return "".join(chunks).strip()

    def _parse_cmd_openai(self, user_command: str) -> dict:
        if not self._openai_api_key:
            return {
                "mode": "move",
                "targets": [],
                "dx": 0.0,
                "dy": -0.05,
                "apply_to_all": False,
                "sort_rule": "none",
            }

        schema = {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["move", "sort"]},
                "targets": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["red_block", "green_block", "blue_block", "yellow_block"]},
                    "minItems": 0
                },
                "dx": {"type": "number", "description": "x displacement in meters (move mode)"},
                "dy": {"type": "number", "description": "y displacement in meters (move mode)"},
                "apply_to_all": {"type": "boolean", "description": "If true, process multiple blocks"},
                "sort_rule": {"type": "string", "enum": ["none", "yellow_left_blue_right"]},
            },
            "required": ["mode", "targets", "dx", "dy", "apply_to_all", "sort_rule"],
            "additionalProperties": False
        }

        instructions = (
            "You extract an action mode, target colors (targets array), and a 2D shift from a Korean/English command.\n"
            "\n"
            "MODE:\n"
            "- If the user says 분류/정리/구분/sort/classify => mode='sort'. Otherwise mode='move'.\n"
            "\n"
            "COLOR -> targets array:\n"
            "- red_block: 빨강/빨간/적색/red\n"
            "- green_block: 초록/녹색/green\n"
            "- blue_block: 파랑/파란/청색/blue\n"
            "- yellow_block: 노랑/노란/황색/yellow\n"
            "- If multiple colors are mentioned (e.g., '파란과 노란'), include all in targets.\n"
            "- If mode='sort' and no color is specified, set targets to all four colors.\n"
            "\n"
            "apply_to_all:\n"
            "- If mode='sort', set apply_to_all=true by default.\n"
            "- If user explicitly says only one (예: '하나만'), set apply_to_all=false.\n"
            "- For mode='move', default apply_to_all=false.\n"
            "\n"
            "Move mode direction mapping:\n"
            "- up/위/상 => +x, down/아래/하 => -x, left/왼쪽/좌 => +y, right/오른쪽/우 => -y.\n"
            "- If no direction in move mode, default right (-y).\n"
            "- Distance: mm/cm/m supported; no unit => cm; default 5cm.\n"
            "- Diagonal with one distance => normalize so sqrt(dx^2+dy^2)=d.\n"
            "\n"
            "Sort mode:\n"
            "- Set sort_rule='yellow_left_blue_right'. Set dx=0 dy=0 (controller will apply rule).\n"
            "\n"
            "Return only JSON matching the schema."
        )

        payload = {
            "model": self._openai_model,
            "reasoning": {"effort": "minimal"},
            "instructions": instructions,
            "input": [{"role": "user", "content": user_command}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "kr_command_parse_multi_targets",
                    "strict": True,
                    "schema": schema
                }
            },
            "max_output_tokens": 160,
        }

        headers = {
            "Authorization": f"Bearer {self._openai_api_key}",
            "Content-Type": "application/json"
        }

        r = requests.post(OPENAI_URL, headers=headers, json=payload, timeout=20)
        r.raise_for_status()
        j = r.json()

        txt = self._extract_responses_output_text(j)

        try:
            out = json.loads(txt)

            mode = out.get("mode", "move")
            targets = out.get("targets", [])
            dx = float(out.get("dx", 0.0))
            dy = float(out.get("dy", -0.05))
            apply_to_all = bool(out.get("apply_to_all", False))
            sort_rule = out.get("sort_rule", "none")

            # 타입 방어
            if not isinstance(targets, list):
                targets = []

            # sort 모드 + 색 미지정이면 전체 대상으로
            if mode == "sort" and len(targets) == 0:
                targets = ["red_block", "green_block", "blue_block", "yellow_block"]
                apply_to_all = True

            return {
                "mode": mode,
                "targets": targets,
                "dx": dx,
                "dy": dy,
                "apply_to_all": apply_to_all,
                "sort_rule": sort_rule,
            }

        except Exception:
            return {
                "mode": "move",
                "targets": [],
                "dx": 0.0,
                "dy": -0.05,
                "apply_to_all": False,
                "sort_rule": "none",
            }


    # ---------------------------
    # Place spot occupancy helpers
    # ---------------------------
    def _command_has_direction_words(self, s: str) -> bool:
        s = (s or "").strip().lower()
        # 사용자가 명시적으로 방향을 말했는지(위/아래/왼/오)
        return any(k in s for k in ["위", "상", "아래", "하", "왼쪽", "좌", "오른쪽", "우", "left", "right", "up", "down"])

    def _command_is_sorting(self, s: str) -> bool:
        s = (s or "").strip().lower()
        # "분류/정리" 같은 키워드가 있으면 자동 분류 모드
        return any(k in s for k in ["분류", "정리", "sort", "classify", "구분"])

    def _is_xy_occupied(self, objs: list, x: float, y: float,
                    occ_r: float = 0.035,
                    z_max_table: float = 0.08) -> bool:
        """
        (x,y) 근처에 '테이블 위' 물체가 있으면 점유로 판단
        z_max_table: 이 값보다 큰 z는 공중(집은 물체/손)로 보고 무시
        """
        for o in objs:
            p = o.get("pose")
            if not p:
                continue
            ox, oy = float(p.get("x", 0.0)), float(p.get("y", 0.0))
            oz = float(p.get("z", 0.0))

            if oz > z_max_table:
                continue

            if (ox - x) ** 2 + (oy - y) ** 2 <= (occ_r ** 2):
                return True
        return False

    def _find_free_place_xy(self, objs: list, x0: float, y0: float,
                            occ_r: float = 0.035, step: float = 0.08, rings: int = 3,
                            exclude_near: Optional[tuple] = None) -> (float, float):
        """
        목표(x0,y0)가 점유면 주변으로 살짝 띄운 빈 자리를 찾음.
        step: 오프셋 간격(m) (기본 3cm)
        rings: 탐색 범위(반경 단계 수)
        """
        # 0) 바로 그 자리
        if not self._is_xy_occupied(objs, x0, y0, occ_r=occ_r, z_max_table=0.10):
            return x0, y0

        # 1) 주변 후보(스파이럴/링 형태)
        offsets = [(0.0, 0.0)]
        for r in range(1, rings + 1):
            d = step * r
            offsets += [
                (0.0, +d), (0.0, -d),
                (+d, 0.0), (-d, 0.0),
                (+d, +d), (+d, -d),
                (-d, +d), (-d, -d),
            ]

        for ox, oy in offsets[1:]:
            xx, yy = x0 + ox, y0 + oy
            if not self._is_xy_occupied(objs, xx, yy, occ_r=occ_r, z_max_table=0.10):
                return xx, yy

        # 2) 못 찾으면 원래 자리(최후)
        return x0, y0

   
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
        self.get_debug_detections_jpeg()


    def _on_depth(self, msg: Image):
        self._last_depth_msg = msg

    def _on_cam_info(self, msg: CameraInfo):
        self._last_cam_info = msg

    def _depth_to_meters(self, depth_img: np.ndarray, encoding: str) -> np.ndarray:
        # 16UC1: mm, 32FC1: m 가 흔함
        if encoding == "16UC1":
            return depth_img.astype(np.float32) * 0.001
        return depth_img.astype(np.float32)

    def _median_depth_in_bbox(self, depth_m: np.ndarray, bbox_xyxy, z_min=0.05, z_max=3.0):
        x1, y1, x2, y2 = map(int, bbox_xyxy)
        h, w = depth_m.shape[:2]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
        if x2 <= x1 or y2 <= y1:
            return None

        roi = depth_m[y1:y2, x1:x2]
        valid = roi[np.isfinite(roi) & (roi > z_min) & (roi < z_max)]
        if valid.size < 20:
            return None
        return float(np.median(valid))

    def bbox_to_base_xyz(self, bbox_xyxy):
        """
        bbox_xyxy: [x1,y1,x2,y2] (pixel)
        return: (x,y,z) in self._base_frame or None
        """
        if self._last_depth_msg is None or self._last_cam_info is None:
            return None

        # depth image -> numpy
        depth = self._bridge.imgmsg_to_cv2(self._last_depth_msg, desired_encoding="passthrough")
        depth_m = self._depth_to_meters(depth, self._last_depth_msg.encoding)

        # bbox center pixel
        x1, y1, x2, y2 = bbox_xyxy
        u = int((x1 + x2) * 0.5)
        v = int((y1 + y2) * 0.5)

        # robust Z (median in bbox)
        Z = self._median_depth_in_bbox(depth_m, bbox_xyxy)
        if Z is None:
            return None

        K = self._last_cam_info.k  # [fx 0 cx 0 fy cy 0 0 1]
        fx, fy, cx, cy = K[0], K[4], K[2], K[5]

        if fx == 0.0 or fy == 0.0:
            return None

        # back-project to camera frame
        Yc = - (u - cx) / fx * Z
        Xc = (v - cy) / fy * Z
        Zc = Z

        ps = PointStamped()
        ps.header = self._last_depth_msg.header  # stamp/frame_id 사용
        ps.point.x = float(Xc)
        ps.point.y = float(Yc)
        ps.point.z = float(Zc)

        # tf to base_frame(link0)
        try:
            tf = self._tf_buffer.lookup_transform(
                self._base_frame,
                ps.header.frame_id,
                rclpy.time.Time()  # latest
            )
            out = do_transform_point(ps, tf)
            return (out.point.x, out.point.y, out.point.z)
        except TransformException as e:
            self.get_logger().warn(f"TF failed {ps.header.frame_id} -> {self._base_frame}: {e}")
            return None

    def list_objects(self, max_items=10, min_confidence=0.5):
        dets = self._vision_state.get("objects", [])
        out = []
        for o in dets:
            if o.get("confidence", 0.0) < min_confidence:
                continue
            bbox = o.get("bbox_xyxy")
            if bbox is not None:
                xyz = self.bbox_to_base_xyz(bbox)
                if xyz is not None:
                    x, y, z = xyz
                    o = dict(o)
                    o["pose"] = {"frame": self._base_frame, "x": x, "y": y, "z": z}
            out.append(o)
            if len(out) >= max_items:
                break
        self.get_logger().info(f"list_objects -> {out}")
        return out


    def _on_joint_states(self, msg: JointState):
        self._last_js = msg
        # name/position 매핑
        if msg.name and msg.position and len(msg.name) == len(msg.position):
            self._last_js_map = {n: float(p) for n, p in zip(msg.name, msg.position)}
            self._js_event.set()

    def _mk_step(self, stage: str, tool: str, args: dict) -> dict:
        return {"stage": stage, "tool_name": tool, "args_json": json.dumps(args, ensure_ascii=False)}

    # ---------------------------
    def _autogen_pick_and_shift_5cm(self, red_obj: dict, dx: float = 0.05, dy: float = 0.0):
        # red_obj["pose"] = {"frame":"link0","x":..,"y":..,"z":..}
        p = red_obj["pose"]
        frame = p.get("frame", self._base_frame)
        x, y, z = p["x"], p["y"], p["z"]

        # 데모용: 접근 높이/집기 높이(현장에 맞게 조절)
        z_pre = z + 0.10
        z_grasp = z + 0.04

        if z_grasp > 0.04 or z_grasp < 0.01:
            z_grasp = 0.035
    

        # orientation은 “현재 home에서 쓰는 q”를 그대로 쓰거나,
        # “수직 그립”용으로 고정(너 환경 맞춤 필요)
        q = {"qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419}

        def step(tool, args):
            return {"tool_name": tool, "args_json": json.dumps(args, ensure_ascii=False)}

        return [
            step("open_gripper", {"width_mm": 60.0}),
            step("move_ee_pose", {"frame": frame, "pose": {"x": x, "y": y, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            step("set_gripper_joint", {"joint_name": "rh_r1_joint", "position": 0.7, "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}),
            step("move_ee_pose", {"frame": frame, "pose": {"x": x, "y": y, "z": z_grasp, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            step("set_gripper_joint", {"joint_name": "rh_r1_joint", "position": 0.78, "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}),
            step("move_ee_pose", {"frame": frame, "pose": {"x": x, "y": y, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            step("move_ee_pose", {"frame": frame, "pose": {"x": x+dx, "y": y+dy, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            step("move_ee_pose", {"frame": frame, "pose": {"x": x+dx, "y": y+dy, "z": z_grasp, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            step("set_gripper_joint", {"joint_name": "rh_r1_joint", "position": 0.7, "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}),
            step("move_ee_pose", {"frame": frame, "pose": {"x": x+dx, "y": y+dy, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            step("open_gripper", {"width_mm": 60.0}),
        ]

    def _gen_pick_step(self, _obj: dict, dx: float = 0.05, dy: float = 0.0):
        p = _obj["pose"]
        frame = p.get("frame", self._base_frame)
        x, y, z = p["x"], p["y"], p["z"]

        z_pre = z + 0.05
        z_grasp = z + 0.005
        if z_grasp > 0.04 or z_grasp < 0.01:
            z_grasp = 0.035

        q = {"qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419}

        return [
            self._mk_step("PICK", "open_gripper", {"width_mm": 60.0}),
            self._mk_step("PICK", "move_ee_pose", {"frame": frame, "pose": {"x": x, "y": y, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 5.0}),
            self._mk_step("PICK", "set_gripper_joint", {"joint_name": "rh_r1_joint", "position": 0.7, "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}),
            self._mk_step("PICK", "move_ee_pose", {"frame": frame, "pose": {"x": x, "y": y, "z": z_grasp, **q}, "speed_level": 1, "planning_time_s": 5.0}),
            self._mk_step("PICK", "set_gripper_joint", {"joint_name": "rh_r1_joint", "position": 0.78, "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}),
            self._mk_step("PICK", "move_ee_pose", {"frame": frame, "pose": {"x": x, "y": y, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 5.0}),
            self._mk_step("PICK", "move_ee_pose", {"frame": frame, "pose": {"x": x+dx, "y": y+dy, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 5.0}),
        ]

    def _gen_place_step(self, _obj: dict, x_goal: float = 0.08, y_goal: float = 0.0 ):

        z = 0.03          # 테이블 여유
        z_pre = z + 0.05  # 접근 더 높게
        z_release = z + 0.02
        if z_release > 0.04 or z_release < 0.01:
            z_release = 0.035

        q = {"qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419}
        frame = "link0"

        return [
            self._mk_step("PLACE", "move_ee_pose", {"frame": frame, "pose": {"x": x_goal, "y": y_goal, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            self._mk_step("PLACE", "move_ee_pose", {"frame": frame, "pose": {"x": x_goal, "y": y_goal, "z": z_release, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            self._mk_step("PLACE", "set_gripper_joint", {"joint_name": "rh_r1_joint", "position": 0.7, "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}),
            self._mk_step("PLACE", "move_ee_pose", {"frame": frame, "pose": {"x": x_goal, "y": y_goal, "z": z_pre, **q}, "speed_level": 1, "planning_time_s": 3.0}),
            self._mk_step("PLACE", "open_gripper", {"width_mm": 60.0}),
        ]

    def _wait_new_rgbd(self, t0: float, timeout: float = 0.8) -> bool:
        """
        t0 이후에 들어온 color/depth를 잠깐 기다림(최신 프레임 확보용)
        """
        end = time.time() + timeout
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if (self._last_img_msg is not None and self._last_depth_msg is not None):
                # 단순히 wall time으로도 충분(더 엄밀히 stamp 비교해도 됨)
                if self._last_img_time >= t0:
                    return True
        return False


    def _refresh_scene_objects(self) -> list:
        """
        현재 시점 RGB+Depth로 다시 검출 -> bbox->pose(list_objects)까지 갱신해서 반환
        """
        t0 = time.time()
        self._wait_new_rgbd(t0, timeout=0.8)

        if self._last_img_msg is None:
            return []

        det = self._detect_color_blocks_cv(self._last_img_msg)
        self._vision_state = det
        self._publish_detection_overlay(det)

        objs = self.list_objects(max_items=10, min_confidence=0.01)
        summary = [{"label": o.get("label",""), "confidence": float(o.get("confidence", 0.0))} for o in objs]
        self.set_objects_summary(summary)
        return objs

    def parse_command_kr_simple(self, user_command: str):
        s = user_command.strip().lower()

        # --------------------
        # 1) 색상 타겟
        # --------------------
        if ("빨강" in s) or ("빨간" in s):
            target = "red_block"
        elif ("파랑" in s) or ("파란" in s):
            target = "blue_block"
        elif ("초록" in s) or ("초록색" in s):
            target = "green_block"
        elif ("노랑" in s) or ("노란" in s) or ("노란색" in s):
            target = "yellow_block"
        else:
            target = "unknown"

        # --------------------
        # 2) 방향 파싱 (사용자 언어 기준)
        #   - 오른쪽/왼쪽  -> dy축 (오른쪽=-y, 왼쪽=+y)
        #   - 위/아래      -> dx축 (위=+x, 아래=-x)
        # --------------------
        dx_dir = 0  # +x(위), -x(아래)
        dy_dir = 0  # +y(왼쪽), -y(오른쪽)

        # 세로(위/아래) -> x
        if ("위" in s) or ("상" in s):
            dx_dir += 1
        if ("아래" in s) or ("하" in s):
            dx_dir -= 1

        # 가로(왼/오) -> y (오른쪽=-y)
        if ("오른쪽" in s) or ("우" in s):
            dy_dir -= 1
        if ("왼쪽" in s) or ("좌" in s):
            dy_dir += 1

        # 방향이 하나도 없으면 기본: 오른쪽
        if dx_dir == 0 and dy_dir == 0:
            dy_dir = -1  # 오른쪽 = -y

        # --------------------
        # 3) 거리(cm) 파싱
        #   - x/y 개별 지정 있으면 우선
        #   - 없으면 N cm (기본 5cm) 를 전체 이동 크기로 사용
        # --------------------
        def _find_cm(patterns):
            for p in patterns:
                m = re.search(p, s)
                if m:
                    return float(m.group(1)) / 100.0
            return None

        # 여기서 "x 5cm"는 로봇의 x축(=위/아래 방향)에 대응
        dx_mag = _find_cm([
            r"x\s*([0-9]+(?:\.[0-9]+)?)\s*cm",
            r"앞\s*([0-9]+(?:\.[0-9]+)?)\s*cm",   # 필요 없으면 제거 가능
        ])
        # "y 5cm"는 로봇의 y축(=좌/우 방향)에 대응 (오른쪽=-y)
        dy_mag = _find_cm([
            r"y\s*([0-9]+(?:\.[0-9]+)?)\s*cm",
            r"옆\s*([0-9]+(?:\.[0-9]+)?)\s*cm",   # 필요 없으면 제거 가능
        ])

        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*cm", s)
        d_default = 0.05
        d = float(m.group(1)) / 100.0 if m else d_default

        if dx_mag is None and dy_mag is None:
            # 대각선이면 총 이동 크기가 d가 되도록 정규화
            norm = math.sqrt(dx_dir * dx_dir + dy_dir * dy_dir)
            dx_mag = d / norm
            dy_mag = d / norm
        else:
            if dx_mag is None:
                dx_mag = d
            if dy_mag is None:
                dy_mag = d

        dx = dx_dir * abs(dx_mag)
        dy = dy_dir * abs(dy_mag)

        return {"target": target, "dx": dx, "dy": dy}

    def _transform_point_xyz(self, x: float, y: float, z: float, src_frame: str, dst_frame: str):
        ps = PointStamped()
        ps.header.stamp.sec = 0
        ps.header.stamp.nanosec = 0
        ps.header.frame_id = src_frame
        ps.point.x = float(x)
        ps.point.y = float(y)
        ps.point.z = float(z)
        try:
            tf = self._tf_buffer.lookup_transform(dst_frame, src_frame, rclpy.time.Time())
            out = do_transform_point(ps, tf)
            return (float(out.point.x), float(out.point.y), float(out.point.z))
        except Exception as e:
            self.get_logger().warn(f"TF failed {src_frame}->{dst_frame}: {e}")
            return None


    def _load_sort_bins(self, s: str) -> dict:
        try:
            d = json.loads(s) if s else {}
            if not isinstance(d, dict):
                return {}
            out = {}
            for label, box in d.items():
                if not isinstance(box, dict):
                    continue
                out[str(label)] = {
                    "frame": self._base_frame,  # ✅ link0 기준(=base_frame)
                    "xmin": float(box["xmin"]), "xmax": float(box["xmax"]),
                    "ymin": float(box["ymin"]), "ymax": float(box["ymax"]),
                }
            return out
        except Exception as e:
            self.get_logger().error(f"[BINS] sort_bins_json parse failed: {e}")
            return {}

    def _iter_bin_slots(self, box: dict):
        """bin 박스 안을 grid 슬롯으로 순회 (link0 기준)"""
        step = float(self._bin_slot_step)
        m = float(self._bin_margin)

        xmin, xmax = box["xmin"] + m, box["xmax"] - m
        ymin, ymax = box["ymin"] + m, box["ymax"] - m

        # x, y 순회(원하는 fill 패턴으로 바꿔도 됨)
        x = xmin
        while x <= xmax + 1e-9:
            y = ymin
            while y <= ymax + 1e-9:
                yield (x, y)
                y += step
            x += step

    def _pick_free_slot_in_bin(self, label: str, objs: list, prefer_xy: tuple = None) -> Optional[tuple]:
        """
        label에 해당하는 bin 안에서 빈 슬롯(x,y)을 선택.
        prefer_xy가 있으면 그 점에 가까운 슬롯을 우선.
        """
        box = self._sort_bins.get(label)
        if not box:
            return None

        slots = list(self._iter_bin_slots(box))
        if not slots:
            return None

        # prefer_xy 가까운 순으로 정렬(없으면 기본 순서)
        if prefer_xy is not None:
            px, py = prefer_xy
            slots.sort(key=lambda s: (s[0]-px)**2 + (s[1]-py)**2)

        occ_r = float(getattr(self, "_place_occ_r_m", 0.035))
        for (x, y) in slots:
            if not self._is_xy_occupied(objs, x, y, occ_r=occ_r, z_max_table=0.10):
                return (x, y)

        # bin이 다 찼으면 None
        return None

    def _load_forbidden_zones(self, s: str) -> List[dict]:
        try:
            data = json.loads(s) if s else []
            if not isinstance(data, list):
                return []
            zones = []
            for z in data:
                if not isinstance(z, dict):
                    continue
                # 최소 필드 보정
                zones.append({
                    "name": str(z.get("name", "forbidden")),
                    "frame": str(z.get("frame", self._base_frame)),
                    "xmin": float(z.get("xmin", -1e9)),
                    "xmax": float(z.get("xmax",  1e9)),
                    "ymin": float(z.get("ymin", -1e9)),
                    "ymax": float(z.get("ymax",  1e9)),
                    "zmin": float(z.get("zmin", -1e9)),
                    "zmax": float(z.get("zmax",  1e9)),
                })
            return zones
        except Exception as e:
            self.get_logger().error(f"[SAFETY] forbidden_zones_json parse failed: {e}")
            return []

    def _point_in_zone(self, x: float, y: float, z: float, zone: dict) -> bool:
        return (zone["xmin"] <= x <= zone["xmax"] and
                zone["ymin"] <= y <= zone["ymax"] and
                zone["zmin"] <= z <= zone["zmax"])

    def _transform_xyz(self, x: float, y: float, z: float, src_frame: str, dst_frame: str):
        """(x,y,z) point를 TF로 dst_frame으로 변환. 실패 시 None"""
        ps = PointStamped()
        ps.header.stamp.sec = 0
        ps.header.stamp.nanosec = 0
        ps.header.frame_id = src_frame
        ps.point.x = float(x)
        ps.point.y = float(y)
        ps.point.z = float(z)
        try:
            tf = self._tf_buffer.lookup_transform(dst_frame, src_frame, rclpy.time.Time())
            out = do_transform_point(ps, tf)
            return (float(out.point.x), float(out.point.y), float(out.point.z))
        except Exception as e:
            self.get_logger().warn(f"[SAFETY] TF failed {src_frame}->{dst_frame}: {e}")
            return None

    def _get_current_ee_xyz_in_base(self):
        """현재 EE 위치를 TF에서 읽어 base_frame 좌표로 반환. 실패 시 None"""
        try:
            tf = self._tf_buffer.lookup_transform(self._base_frame, self._ee_frame, rclpy.time.Time())
            t = tf.transform.translation
            return (float(t.x), float(t.y), float(t.z))
        except Exception as e:
            self.get_logger().warn(f"[SAFETY] current EE TF failed {self._ee_frame}->{self._base_frame}: {e}")
            return None

    def _check_forbidden(self, frame: str, pose_xyz: tuple, *, sample_from_current: bool = True, samples: int = 15):
        """
        pose_xyz (x,y,z)가 금지영역에 들어가면 (True, reason) 반환.
        sample_from_current=True면 현재 EE->목표를 직선 샘플링해서 '경로 통과'도 검사.
        """
        if not self._safety_enabled or not self._forbidden_zones:
            return (False, "")

        x, y, z = pose_xyz

        # 1) 목표점 검사: zone frame 기준으로 변환해서 체크
        for zone in self._forbidden_zones:
            zf = zone["frame"]
            p = (x, y, z) if frame == zf else self._transform_xyz(x, y, z, frame, zf)
            if p is None:
                continue
            if self._point_in_zone(p[0], p[1], p[2], zone):
                return (True, f"target enters forbidden zone '{zone['name']}' (frame={zf})")

        # 2) (선택) 현재 EE->목표 직선 샘플링 검사
        if sample_from_current:
            cur = self._get_current_ee_xyz_in_base()
            if cur is not None:
                # base_frame에서 샘플 생성 후 zone frame으로 체크
                cx, cy, cz = cur
                # 목표를 base_frame으로 변환
                goal_base = (x, y, z) if frame == self._base_frame else self._transform_xyz(x, y, z, frame, self._base_frame)
                if goal_base is not None:
                    gx, gy, gz = goal_base
                    for i in range(1, max(2, samples) + 1):
                        a = i / float(max(2, samples))
                        sx = cx + (gx - cx) * a
                        sy = cy + (gy - cy) * a
                        sz = cz + (gz - cz) * a
                        for zone in self._forbidden_zones:
                            zf = zone["frame"]
                            sp = (sx, sy, sz) if zf == self._base_frame else self._transform_xyz(sx, sy, sz, self._base_frame, zf)
                            if sp is None:
                                continue
                            if self._point_in_zone(sp[0], sp[1], sp[2], zone):
                                return (True, f"path crosses forbidden zone '{zone['name']}' (frame={zf})")
        return (False, "")

    def _bbox_xy_size_m_from_depth(self, bbox_xyxy, Z_m: float):
        """bbox 픽셀 폭/높이 + Z + intrinsics -> (sx, sy) [m]"""
        if self._last_cam_info is None:
            return (0.05, 0.05)  # fallback

        x1, y1, x2, y2 = map(int, bbox_xyxy)
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        K = self._last_cam_info.k
        fx, fy = float(K[0]), float(K[4])
        if fx <= 0.0 or fy <= 0.0:
            return (0.05, 0.05)

        # 카메라 모델상, 픽셀 길이 -> 미터 길이 근사
        sx = (bh / fy) * Z_m   # 세로 픽셀(bh)은 카메라 Xc 축 길이에 대응
        sy = (bw / fx) * Z_m   # 가로 픽셀(bw)은 카메라 Yc 축 길이에 대응

        # clamp (너무 작거나 크게 튀는 것 방지)
        sx = float(min(self._picked_max_xy, max(self._picked_min_xy, sx)))
        sy = float(min(self._picked_max_xy, max(self._picked_min_xy, sy)))
        return sx, sy

    def _scene_add_world_box(self, obj_id: str, frame: str, x: float, y: float, z_center: float,
                         sx: float, sy: float, sz: float):
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.BOX
        prim.dimensions = [float(sx), float(sy), float(sz)]

        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(z_center)
        pose.orientation.w = 1.0

        co = CollisionObject()
        co.id = obj_id
        co.header.frame_id = frame
        co.primitives = [prim]
        co.primitive_poses = [pose]
        co.operation = CollisionObject.ADD

        ps = PlanningScene()
        ps.is_diff = True
        ps.world.collision_objects = [co]
        self._planning_scene_pub.publish(ps)

    def _scene_attach_box(self, obj_id: str, ee_link: str, touch_links: list):
        # attached object
        aco = AttachedCollisionObject()
        aco.link_name = ee_link
        aco.object.id = obj_id
        aco.object.operation = CollisionObject.ADD
        aco.touch_links = list(touch_links) if touch_links else [ee_link]

        # remove from world to avoid double-collision
        co_rm = CollisionObject()
        co_rm.id = obj_id
        co_rm.operation = CollisionObject.REMOVE

        ps = PlanningScene()
        ps.is_diff = True
        ps.world.collision_objects = [co_rm]
        ps.robot_state.attached_collision_objects = [aco]

        self._planning_scene_pub.publish(ps)

    def _scene_detach_and_place_box(self, obj_id: str, frame: str,
                                    x: float, y: float, z_center: float,
                                    sx: float, sy: float, sz: float,
                                    ee_link: str):
        # detach
        aco_rm = AttachedCollisionObject()
        aco_rm.link_name = ee_link
        aco_rm.object.id = obj_id
        aco_rm.object.operation = CollisionObject.REMOVE

        # add back to world
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.BOX
        prim.dimensions = [float(sx), float(sy), float(sz)]

        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(z_center)
        pose.orientation.w = 1.0

        co_add = CollisionObject()
        co_add.id = obj_id
        co_add.header.frame_id = frame
        co_add.primitives = [prim]
        co_add.primitive_poses = [pose]
        co_add.operation = CollisionObject.ADD

        ps = PlanningScene()
        ps.is_diff = True
        ps.robot_state.attached_collision_objects = [aco_rm]
        ps.world.collision_objects = [co_add]
        self._planning_scene_pub.publish(ps)

    def run(self, user_command: str):
        # 0) home 이동
        self.get_logger().info("Going home (start)...")
        self.dispatch("set_gripper_joint", {
            "joint_names": ["rh_r1_joint"],
            "position": 0.0,
            "speed_level": 2,
            "planning_time_s": 3.0,
        })
        self.dispatch("move_joints", {
            "joint_names": ["joint1","joint2","joint3","joint4","joint5","joint6"],
            "joint_positions": [self._home_joints[n] for n in ["joint1","joint2","joint3","joint4","joint5","joint6"]] if self._home_joints else [],
            "speed_level": 1,
            "planning_time_s": 3.0,
        })

        # 1) 최초 장면 확보
        t0 = time.time()
        while rclpy.ok() and (self._last_img_msg is None) and (time.time() - t0) < 1.0:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self._last_img_msg is None:
            raise RuntimeError("No camera image received (last_img_msg is None)")

        # 첫 검출(상태 UI용)
        det = self._detect_color_blocks_cv(self._last_img_msg)
        self._vision_state = det
        self._publish_detection_overlay(det)

        objs = self.list_objects(max_items=10, min_confidence=0.01)
        summary = [{"label": o.get("label",""), "confidence": float(o.get("confidence", 0.0))} for o in objs]
        self.set_objects_summary(summary)

        # 2) GPT 파싱 (멀티 타겟)
        cmd = self._parse_cmd_openai(user_command)
        mode = cmd.get("mode", "move")
        targets = cmd.get("targets", [])
        dx0 = float(cmd.get("dx", 0.0))
        dy0 = float(cmd.get("dy", -0.05))
        apply_to_all = bool(cmd.get("apply_to_all", False))
        sort_rule = cmd.get("sort_rule", "none")

        # 타입 방어
        if not isinstance(targets, list):
            targets = []

        # sort 모드인데 색 지정 없으면 전체 대상으로
        if mode == "sort" and len(targets) == 0:
            targets = ["red_block","green_block","blue_block","yellow_block"]
            apply_to_all = True

        self.get_logger().info(
            f"[CMD] mode={mode} targets={targets} apply_to_all={apply_to_all} dx0={dx0:.3f} dy0={dy0:.3f} rule={sort_rule}"
        )

        if len(targets) == 0:
            self.get_logger().error("No valid targets parsed.")
            return

        # 3) 라벨별 dx/dy 결정 (sort 규칙)
        def dxdy_for_label(label: str):
            if mode != "sort":
                return dx0, dy0
            if sort_rule == "yellow_left_blue_right":
                so = float(getattr(self, "_sort_offset_m", 0.08))  # 8cm
                if label == "yellow_block":
                    return 0.0, +abs(so)  # 왼쪽(+y)
                if label == "blue_block":
                    return 0.0, -abs(so)  # 오른쪽(-y)
                # 다른 색은 일단 이동 0 (원하면 규칙 추가)
                return 0.0, 0.0

            return 0.0, 0.0

        # 4) 반복 처리
        max_iters = 20
        it = 0
        while rclpy.ok() and it < max_iters:
            it += 1

            # 최신 장면 갱신(이전 place 후 반영)
            objs = self._refresh_scene_objects()

            # 이번 사이클 후보: targets에 포함된 것만
            cand = [o for o in objs if (o.get("label") in targets) and ("pose" in o)]
            if not cand:
                self.get_logger().info("[DONE] no more candidates.")
                break

            # move 모드 + apply_to_all=False면 1개만 처리하고 종료
            if mode == "move" and not apply_to_all and it > 1:
                break

            # 가장 신뢰도 높은 것부터
            cand.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
            obj = cand[0]
            label = obj.get("label", "unknown")
            self._set_stage("PLANNING", target=label)  # 또는 PARSE 완료 후
            p0 = obj["pose"]
            x_pick, y_pick, z_pick = float(p0["x"]), float(p0["y"]), float(p0["z"])
            frame = p0.get("frame", self._base_frame)

            bbox = obj.get("bbox_xyxy", None)
            if bbox and self._last_depth_msg is not None and self._last_cam_info is not None:
                # depth median (m)
                depth = self._bridge.imgmsg_to_cv2(self._last_depth_msg, desired_encoding="passthrough")
                depth_m = self._depth_to_meters(depth, self._last_depth_msg.encoding)
                Z = self._median_depth_in_bbox(depth_m, bbox, z_min=0.05, z_max=3.0)

                if Z is not None:
                    sx, sy = self._bbox_xy_size_m_from_depth(bbox, Z_m=Z)
                    sz = float(self._picked_h)

                    # base xyz (이미 obj["pose"] 있음)
                    p = obj["pose"]
                    x, y, z_surface = float(p["x"]), float(p["y"]), float(p["z"])

                    # ✅ depth 포인트가 “윗면”이라고 가정: 중심은 아래로 sz/2
                    z_center = z_surface - 0.5 * sz
                    obj_id = f"picked_{label}_{it}"

                    # self._scene_add_world_box(obj_id, frame=self._scene_frame,
                    #                         x=x, y=y, z_center=z_center,
                    #                         sx=sx, sy=sy, sz=sz)

            xyz0 = (float(p0["x"]), float(p0["y"]), float(p0["z"]))
            frame0 = "link0"
            if frame0 != self._base_frame:
                xyz_base = self._transform_point_xyz(xyz0[0], xyz0[1], xyz0[2], frame0, self._base_frame)
                if xyz_base is None:
                    self.get_logger().warn(f"[SKIP] cannot transform pose {frame0}->{self._base_frame}")
                    continue
                x_pick, y_pick, z_pick = xyz_base
                frame = self._base_frame   # ✅ link0 강제
            else:
                x_pick, y_pick, z_pick = xyz0
                frame = frame0             # ✅ 보통 link0

            # sort 모드면: label bin의 "빈 슬롯"을 goal로 사용 (link0 기준)
            if mode == "sort":
                # place 직전에 다시 갱신한 장면으로 슬롯 계산하는 게 안정적이라 여기서 한 번 더 갱신해도 됨
                objs_for_slot = self._refresh_scene_objects()

                slot = self._pick_free_slot_in_bin(label, objs_for_slot, prefer_xy=(x_pick, y_pick))
                if slot is None:
                    self.get_logger().warn(f"[SORT] No free slot in bin for label={label}. Stop.")
                    break
                x_goal, y_goal = slot
                dx, dy = 0.0, 0.0  # sort에서는 상대이동 개념 제거
            else:
                # move 모드(기존처럼 상대이동)
                dx, dy = dx0, dy0
                x_goal = x_pick + dx
                y_goal = y_pick + dy

            self.set_last_parse({"mode": mode, "targets": targets, "picked": label, "x_goal": x_goal, "y_goal": y_goal})


            self.set_last_parse({"targets": targets, "picked": label, "dx": dx, "dy": dy})

            # ---- PICK (마지막에 x+dx,y+dy,z_pre로 이동하는 구조) ----
            pick_steps = self._gen_pick_step(obj, dx=dx, dy=dy)


            attached = False
            for st in pick_steps:
                stage = st.get("stage", "PICK")
                tool = st["tool_name"]
                self._set_stage(stage, target=label, tool=tool)
                args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                
                ok = self.dispatch(tool, args)

                # if not ok:
                #     raise RuntimeError(f"Step failed: stage={stage} tool={tool}")
                # if (not attached) and tool == "set_gripper_joint" and float(args.get("position", 0.0)) >= 0.77:
                #     self._scene_attach_box(
                #         obj_id=obj_id,
                #         ee_link=self._scene_ee_link,
                #         touch_links=self._scene_touch_links
                #     )
                #     attached = True


            # ---- PLACE 직전: 다시 depth 포함 재검출해서 점유 확인 ----
            objs2 = self._refresh_scene_objects()

            occupied = self._is_xy_occupied(
                objs2, x_goal, y_goal,
                occ_r=float(getattr(self, "_place_occ_r_m", 0.035)),
                z_max_table=0.10
            )

            if occupied:
                if mode == "sort":
                    slot2 = self._pick_free_slot_in_bin(label, objs2, prefer_xy=(x_goal, y_goal))
                    if slot2 is None:
                        self.get_logger().warn(f"[SORT] Bin full after recheck: {label}")
                        break
                    x_goal, y_goal = slot2
                else:
                    # move 모드는 기존 주변 탐색
                    x_free, y_free = self._find_free_place_xy(objs2, x_goal, y_goal)
                    x_goal, y_goal = x_free, y_free

                # pick이 끝난 상태는 보통 z_pre이므로, z_pre에서 빈자리로 “살짝” 이동
                z_pre = z_pick + 0.10
                q = {"qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419}
                self.dispatch("move_ee_pose", {
                    "frame": frame,
                    "pose": {"x": x_goal, "y": y_goal, "z": z_pre, **q},
                    "speed_level": 1,
                    "planning_time_s": 3.0,
                })

            # ---- PLACE ----
            place_steps = self._gen_place_step(obj, x_goal=x_goal, y_goal=y_goal)
            for st in place_steps:
                stage = st.get("stage", "PLACE")
                tool = st["tool_name"]
                self._set_stage(stage, target=label, tool=tool)
                args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                ok = self.dispatch(tool, args)
                # if not ok:
                #     raise RuntimeError(f"Step failed: stage={stage} tool={tool}")

                # z_center_place = 0.02  # 테이블 기준이면 (테이블 높이 + sz/2)로 세팅 권장
                # self._scene_detach_and_place_box(
                #     obj_id=obj_id,
                #     frame=self._scene_frame,
                #     x=x_goal, y=y_goal, z_center=z_center_place,
                #     sx=sx, sy=sy, sz=sz,
                #     ee_link=self._scene_ee_link
                # )

            self.get_logger().info("Plan finished. Returning home (done)...")
            if self._home_joints:
                self.dispatch("move_joints", {
                    "joint_names": ["joint1","joint2","joint3","joint4","joint5","joint6"],
                    "joint_positions": [self._home_joints[n] for n in ["joint1","joint2","joint3","joint4","joint5","joint6"]],
                    "speed_level": 1,
                    "planning_time_s": 3.0,
                })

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
        tool_name = tool  
        stage = None
        if tool_name in ("move_ee_pose", "move_joints"):
            stage = "MOVING"
        elif tool_name in ("open_gripper", "close_gripper"):
            stage = "GRIPPER"
        # pick/place가 명확히 구분되는 시점이 있으면 더 세분화 가능

        if stage:
            self._set_stage(stage, tool=tool_name)

        if tool == "move_ee_pose":
            frame = args.get("frame", "link0")
            pose = args.get("pose", None)
            if pose is None:
                self.get_logger().error("move_ee_pose missing pose")
                return False

            # ---- SAFETY CHECK (hard block) ----
            px = float(pose.get("x", 0.0))
            py = float(pose.get("y", 0.0))
            pz = float(pose.get("z", 0.0))

            blocked, reason = self._check_forbidden(frame, (px, py, pz), sample_from_current=True, samples=15)
            if blocked:
                msg = f"[SAFETY] blocked move_ee_pose: {reason}"
                self.get_logger().error(msg)
                with self._st_lock:
                    self._last_error = msg
                    self._exec_state = "ERROR"
                    self._exec_stage = "ERROR"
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
            goal.tolerance = float(args.get("tolerance", 0.05))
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

    def _record_wav_from_pulse(self, pulse_source: str, seconds: float = 2.5) -> str:
        """
        Pulse 소스(예: bluez_input....)에서 seconds만큼 녹음 후 wav 경로 반환
        """
        wav_path = os.path.join(tempfile.gettempdir(), "franka_voice_cmd.wav")

        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "pulse", "-i", pulse_source,
            "-t", str(seconds),
            "-ac", "1", "-ar", "16000",
            "-y", wav_path
        ]
        subprocess.run(cmd, check=True)
        return wav_path

    def _stt_openai_transcribe(self, wav_path: str) -> str:
        """
        OpenAI Speech-to-Text: /v1/audio/transcriptions
        반환: 텍스트(문자열)
        """
        if not self._openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        headers = {"Authorization": f"Bearer {self._openai_api_key}"}

        with open(wav_path, "rb") as f:
            files = {
                "file": ("cmd.wav", f, "audio/wav"),
            }
            data = {
                "model": "gpt-4o-mini-transcribe",   # 또는 "gpt-4o-transcribe", "whisper-1"
                "response_format": "json",           # gpt-4o-mini-transcribe는 json/text 지원
                # "language": "ko",                  # 필요하면 고정 (자동도 됨)
                # "prompt": "로봇팔 데모 음성 명령. 예: 빨간 블록 옮겨줘, 파란 블록 집어줘"
            }

            r = requests.post("https://api.openai.com/v1/audio/transcriptions",
                            headers=headers, files=files, data=data, timeout=30)
            r.raise_for_status()
            j = r.json()

        # 응답은 보통 {"text": "..."} 형태
        txt = j.get("text", "")
        return txt.strip()

    # -------------------------     
    # Status hooks (Web UI에서 표시)
    # -------------------------
    def set_last_parse(self, parse_dict: dict):
        """run() 내부에서 파싱 결과를 만들었으면 여기에 넣어 UI에 표시"""
        with self._st_lock:
            self._last_parse = parse_dict

    def set_objects_summary(self, objs: list):
        """
        비전 결과를 UI에 표시하고 싶으면 run() 내부(또는 vision callback)에서 호출.
        objs 예: [{"label":"red_block","confidence":0.93}, ...]
        """
        with self._st_lock:
            self._objects_summary = objs[:50]

    def get_status_snapshot(self) -> dict:
        now = time.time()
        with self._st_lock:
            return {
                "ok": True,
                "ts": now,  # ✅ UI가 업데이트 여부를 판단할 수 있도록 항상 포함
                "node_name": self.get_name(),
                "input_mode": self._input_mode,
                "busy": self._busy,
                "last_command": self._last_command,
                "last_parse": self._last_parse,
                "last_error": self._last_error,
                "last_done_ts": self._last_done_ts,
                "objects": self._objects_summary,
                "queue_size": self._cmd_q.qsize(),
                "exec_state": self._exec_state,
                "exec_stage": self._exec_stage,
                "current_target": self._current_target,
                "current_tool": self._current_tool,
                "step_idx": self._step_idx,
                "steps_total": self._steps_total,

            }

    def run_voice_loop(self,
                pulse_source: str = "bluez_input.E4_92_82_61_4F_42.0",
                record_seconds: float = 5.0):
        """
        (단순 버전) N초 녹음 -> STT -> 그대로 node.run(user_command)
        """
        self.get_logger().info(f"[VOICE] using source={pulse_source}")
        while rclpy.ok() and not self._voice_stop_evt.is_set():
            try:
                self.get_logger().info("[VOICE] recording...")
                wav = self._record_wav_from_pulse(pulse_source, seconds=record_seconds)

                self.get_logger().info("[VOICE] transcribing...")
                user_command = self._stt_openai_transcribe(wav)

                if not user_command:
                    self.get_logger().warn("[VOICE] empty transcription (skip)")
                    continue

                self.get_logger().info(f"[VOICE] user_command='{user_command}'")
                self.get_logger().info(f"[VOICE CMD] {user_command}")
                # self._pub_cmd.publish(String(data=user_command))

            except subprocess.CalledProcessError as e:
                self.get_logger().error(f"[VOICE] ffmpeg failed: {e}")
            except Exception as e:
                self.get_logger().error(f"[VOICE] error: {e}")

def main():
    rclpy.init()
    
    node = OmyExecManager()

    # 파라미터로 동작 모드/웹 UI를 제어
    enable_web = bool(node.get_parameter("enable_web_ui").value)
    host = node.get_parameter("web_host").value
    port = int(node.get_parameter("web_port").value)
    ui_dir = node.get_parameter("web_ui_dir").value

    if enable_web:
        start_web_server_in_thread(node, host=host, port=port, ui_dir=ui_dir)
        node.get_logger().info(f"Web UI started: http://{host}:{port}")

    # executor spin
    exec_ = MultiThreadedExecutor()
    exec_.add_node(node)
    try:
        exec_.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
