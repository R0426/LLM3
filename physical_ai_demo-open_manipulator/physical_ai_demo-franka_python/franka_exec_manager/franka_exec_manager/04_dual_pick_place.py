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
import traceback

from threading import Lock
import time

from vision_msgs.msg import Detection2DArray
from franka_msgs.srv import FoundationPoseQuery
from copy import deepcopy

try:
    from tf2_geometry_msgs import do_transform_pose_stamped
except Exception:
    from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_pose_stamped


from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import PositionIKRequest
from moveit_msgs.msg import MoveItErrorCodes
from rclpy.callback_groups import ReentrantCallbackGroup

# ---------------------------
# Quaternion helpers (xyzw)
# ---------------------------
def quat_normalize_xyzw(q):
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n

def quat_to_yaw_xyzw(qx, qy, qz, qw):
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(math.atan2(siny_cosp, cosy_cosp))


def quat_to_rpy_xyzw(qx, qy, qz, qw):
    # roll (x-axis rotation)
    sinr_cosp = 2.0*(qw*qx + qy*qz)
    cosr_cosp = 1.0 - 2.0*(qx*qx + qy*qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0*(qw*qy - qz*qx)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi/2, sinp)
    else:
        pitch = math.asin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2.0*(qw*qz + qx*qy)
    cosy_cosp = 1.0 - 2.0*(qy*qy + qz*qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

def rpy_to_quat_xyzw(roll, pitch, yaw):
    cy = math.cos(yaw*0.5); sy = math.sin(yaw*0.5)
    cp = math.cos(pitch*0.5); sp = math.sin(pitch*0.5)
    cr = math.cos(roll*0.5); sr = math.sin(roll*0.5)

    qw = cr*cp*cy + sr*sp*sy
    qx = sr*cp*cy - cr*sp*sy
    qy = cr*sp*cy + sr*cp*sy
    qz = cr*cp*sy - sr*sp*cy
    return {"qx": float(qx), "qy": float(qy), "qz": float(qz), "qw": float(qw)}

def wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)

class IKFailed(Exception):
    def __init__(self, arm: str, tool: str, message: str):
        super().__init__(message)
        self.arm = arm
        self.tool = tool
        self.message = message

def _is_ik_failed_msg(msg: str) -> bool:
    if not msg:
        return False
    s = msg.lower()
    return ("ik failed" in s) or ("ik_failed" in s)

# ---------------------------
# 사용자 환경에 맞춰 수정 가능
# ---------------------------
HOME_POSE = {
    "frame": "link0",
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
        args.setdefault("tolerance", 0.01)
        args.setdefault("speed_level", 2)
        args.setdefault("planning_time_s", 2.0)


    return args

class OmyExecManager(Node):
    def __init__(self):
        super().__init__("franka_exec_manager")
        self._cbg = ReentrantCallbackGroup()  
        cbg = self._cbg            
    
        # ---- Params ----
        
        # ---- Safety Z floor ----
        self.declare_parameter("table_z_m", 0.000)          # 테이블 상판 z (base_frame 기준으로 맞추기)
        self.declare_parameter("z_safety_margin_m", -0.005)  # 최소 여유 (1cm)
        self.declare_parameter("z_max_m", 0.600)            # 선택: 과도한 z 방지

        self._table_z = float(self.get_parameter("table_z_m").value)
        self._z_margin = float(self.get_parameter("z_safety_margin_m").value)
        self._z_min = self._table_z + self._z_margin
        self._z_max = float(self.get_parameter("z_max_m").value)
        self.get_logger().warn(f"[SAFETY] table_z={self._table_z:.3f} z_min={self._z_min:.3f} z_max={self._z_max:.3f}")

        self.declare_parameter("input_mode", "text")      # "text" or "voice"
        self.declare_parameter("enable_web_ui", True)
        self.declare_parameter("web_host", "0.0.0.0")
        self.declare_parameter("web_port", 8000)
        self.declare_parameter("web_ui_dir", "web_ui")  # index.html/app.js/style.css 경로
        
        self.declare_parameter("llm_url", "http://127.0.0.1:8002/plan")
        
        
        self.declare_parameter("openai_model", "gpt-5")  # 또는 gpt-5-mini 등
        self.declare_parameter("vision_timeout_s", 2.0)

        self.declare_parameter("base_frame", "world")  # 또는 "base" 사용중이면 base로
        self._base_frame = self.get_parameter("base_frame").value
        
        # ---- Sort bins (fixed areas in world) ----
        self.declare_parameter("sort_bins_json", """
        {
        "blue_block":    {"xmin": 0.03, "xmax": 0.30, "ymin": 0.14, "ymax": 0.42},
        "red_block":    {"xmin": 0.03, "xmax": 0.30, "ymin": 0.14, "ymax": 0.42},
        "green_block":  {"xmin": -0.30, "xmax": -0.03, "ymin":-0.42, "ymax": -0.14},
        "yellow_block":  {"xmin": -0.30, "xmax": -0.03, "ymin":-0.42, "ymax": -0.14}
        }
        """)

        self.declare_parameter("bin_slot_step_m", 0.10)   # 슬롯 간격(예: 6cm)
        self.declare_parameter("bin_margin_m", 0.015)     # bin 가장자리 마진(예: 1.5cm)

        self._sort_bins = self._load_sort_bins(self.get_parameter("sort_bins_json").value)
        self._bin_slot_step = float(self.get_parameter("bin_slot_step_m").value)
        self._bin_margin = float(self.get_parameter("bin_margin_m").value)          

        # ---- Safety zones ----
        self.declare_parameter("safety_enabled", True)
        self.declare_parameter("ee_frame", "end_effector_link")  # TF에서 EE 프레임 이름(환경에 맞게)
        
        # (추가) 팔별 EE 프레임
        self.declare_parameter("left_ee_frame", "__unset__")
        self.declare_parameter("right_ee_frame", "__unset__")
        
        # JSON 문자열로 금지영역 지정 (AABB)
        # [{"name":"zone1","frame":"link0","xmin":..,"xmax":..,"ymin":..,"ymax":..,"zmin":..,"zmax":..}, ...]
        self.declare_parameter("forbidden_zones_json", "[]")
        self._safety_enabled = bool(self.get_parameter("safety_enabled").value)
        self._ee_frame = str(self.get_parameter("ee_frame").value)

        left_ee = str(self.get_parameter("left_ee_frame").value)
        right_ee = str(self.get_parameter("right_ee_frame").value)
        self._ee_frame_left = self._ee_frame if (not left_ee or left_ee == "__unset__") else left_ee
        self._ee_frame_right = self._ee_frame if (not right_ee or right_ee == "__unset__") else right_ee

        self._forbidden_zones = self._load_forbidden_zones(
            str(self.get_parameter("forbidden_zones_json").value)
        )
        if self._safety_enabled and self._forbidden_zones:
            self.get_logger().info(f"[SAFETY] forbidden zones loaded: {len(self._forbidden_zones)}")
        

        self._bridge = CvBridge()

        # Color
        self._last_img_msg_L: Optional[Image] = None
        self._last_img_time_L: float = 0.0

        self._last_img_msg_R: Optional[Image] = None
        self._last_img_time_R: float = 0.0

        self._last_depth_time_L: float = 0.0
        self._last_depth_time_R: float = 0.0

        # Depth
        self._last_depth_msg_L: Optional[Image] = None
        self._last_depth_msg_R: Optional[Image] = None

        # CameraInfo
        self._last_cam_info_L: Optional[CameraInfo] = None
        self._last_cam_info_R: Optional[CameraInfo] = None

        # 디텍션이 어느 카메라 기준인지 기록
        self._vision_state_L: Dict[str, Any] = {"objects": []}
        self._vision_state_R: Dict[str, Any] = {"objects": []}

        self._llm_url = self.get_parameter("llm_url").value


        self.declare_parameter("left_image_topic", "/camera/color/image_raw")  # 필요 시 변경
        self.declare_parameter("right_image_topic", "/camera/color/image_raw")  # 필요 시 변경
        
        self.declare_parameter("left_image_info", "/camera/cam_info")  # 필요 시 변경
        self.declare_parameter("right_image_info", "/camera/cam_info")  # 필요 시 변경
        
        self.declare_parameter("left_depth", "/camera/depth/image_raw")  # 필요 시 변경
        self.declare_parameter("right_depth", "/camera/depth/image_raw")  # 필요 시 변경

        self._img_topic_L = self.get_parameter("left_image_topic").value
        self._cam_info_L = self.get_parameter("left_image_info").value
        self._depth_L = self.get_parameter("left_depth").value
        self._img_topic_R = self.get_parameter("right_image_topic").value
        self._cam_info_R = self.get_parameter("right_image_info").value
        self._depth_R = self.get_parameter("right_depth").value



        self.declare_parameter("left_fp_bbox", "/left/fp_debug_bbox")
        self.declare_parameter("left_fp_pose", "/left/fp_debug_pose")
        self._fp_img_bbox_L = self.get_parameter("left_fp_bbox").value
        self._fp_img_pose_L = self.get_parameter("left_fp_pose").value


        self.declare_parameter("right_fp_bbox", "/right/fp_debug_bbox")
        self.declare_parameter("right_fp_pose", "/right/fp_debug_pose")
        self._fp_img_bbox_R = self.get_parameter("right_fp_bbox").value
        self._fp_img_pose_R = self.get_parameter("right_fp_pose").value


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

        # --- left ---
        self._img_sub_L = self.create_subscription(
            Image, self._img_topic_L, self._on_image_L, qos
        )
        self._cam_info_sub_L = self.create_subscription(
            CameraInfo, self._cam_info_L, self._on_cam_info_L, 10
        )
        self._depth_sub_L = self.create_subscription(
            Image, self._depth_L, self._on_depth_L, qos
        )

        # --- right ---
        self._img_sub_R = self.create_subscription(
            Image, self._img_topic_R, self._on_image_R, qos
        )
        self._cam_info_sub_R = self.create_subscription(
            CameraInfo, self._cam_info_R, self._on_cam_info_R, 10
        )
        self._depth_sub_R = self.create_subscription(
            Image, self._depth_R, self._on_depth_R, qos
        )
        # self._sub_fp_bbox_L = self.create_subscription(Image, self._fp_img_bbox_L, self._on_fp_bbox_L, 10)
        # self._sub_fp_pose_L = self.create_subscription(Image, self._fp_img_pose_L, self._on_fp_pose_L, 10)
        # self._sub_fp_bbox_R = self.create_subscription(Image, self._fp_img_bbox_R, self._on_fp_bbox_R, 10)
        # self._sub_fp_pose_R = self.create_subscription(Image, self._fp_img_pose_R, self._on_fp_pose_R, 10)

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self._dbg_det_pub = self.create_publisher(Image, "/franka/detections_image", 10)
        self._dbg_det_pub_L = self.create_publisher(Image, "/left/detections_image", 10)
        self._dbg_det_pub_R = self.create_publisher(Image, "/right/detections_image", 10)


        # ---- debug detections image cache ----
        self._dbg_det_jpeg: Optional[bytes] = None
        self._dbg_det_jpeg_ts: float = 0.0

        self._dbg_det_jpeg_L: Optional[bytes] = None
        self._dbg_det_jpeg_R: Optional[bytes] = None
        self._dbg_det_jpeg_ts_L = 0.0
        self._dbg_det_jpeg_ts_R = 0.0

        self._fp_bbox_jpeg_L = None
        self._fp_bbox_ts_L = -1.0
        self._fp_pose_jpeg_L = None
        self._fp_pose_ts_L = -1.0

        self._fp_bbox_jpeg_R = None
        self._fp_bbox_ts_R = -1.0
        self._fp_pose_jpeg_R = None
        self._fp_pose_ts_R = -1.0

        # # /franka/debug/detections_image 구독 (overlay 결과)
        # self.create_subscription(
        #     Image, "/left/detections_image", self._on_det_image_L, 10
        # )

        # self.create_subscription(
        #     Image, "/right/detections_image", self._on_det_image_R, 10
        # )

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
        self._current_mode = ""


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
        self._ac_move_L = ActionClient(self, MoveEePose, "/left/franka/move_ee_pose")
        self._ac_move_R = ActionClient(self, MoveEePose, "/right/franka/move_ee_pose")
        self._ac_movej_L = ActionClient(self, MoveJoints, "/left/franka/move_joints")
        self._ac_set_gripper_L = ActionClient(self, SetGripperJoint, "/left/franka/set_gripper_joint")
        self._ac_movej_R = ActionClient(self, MoveJoints, "/right/franka/move_joints")
        self._ac_set_gripper_R = ActionClient(self, SetGripperJoint, "/right/franka/set_gripper_joint")

        self._ik_srv = self._find_service_name(
            GetPositionIK, ["/compute_ik", "/move_group/compute_ik"]
        )
        if self._ik_srv is None:
            raise RuntimeError("GetPositionIK service not found. Check `ros2 service list`.")

        self._ik_client = self.create_client(GetPositionIK, self._ik_srv, callback_group=cbg)
        if not self._ik_client.wait_for_service(timeout_sec=15.0):
            raise RuntimeError(f"GetPositionIK service not ready after 15s: {self._ik_srv}")



        self.get_logger().info("Waiting for action servers...")
        self._ac_move_L.wait_for_server()
        self._ac_movej_L.wait_for_server()
        self._ac_set_gripper_L.wait_for_server()
        self._ac_move_R.wait_for_server()
        self._ac_movej_R.wait_for_server()
        self._ac_set_gripper_R.wait_for_server()
        self.get_logger().info("Action servers are ready.")


        self._js_event = Event()
        self._last_js = None                  # JointState 마지막 1개
        self._last_js_map = {}                # name -> position
        
        self._home_joint_names = ["joint1","joint2","joint3","joint4","joint5","joint6"]  # 필요하면 파라미터화 가능

        self._home_joints = {
            "joint1": -0.06733935974319857,
            "joint2": -0.14075472151341292,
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

        self.declare_parameter("left_arm_joint_names",
            ["left_joint1","left_joint2","left_joint3","left_joint4","left_joint5","left_joint6"])
        self.declare_parameter("right_arm_joint_names",
            ["right_joint1","right_joint2","right_joint3","right_joint4","right_joint5","right_joint6"])
            
        self._left_arm_joint_names  = list(self.get_parameter("left_arm_joint_names").value)
        self._right_arm_joint_names = list(self.get_parameter("right_arm_joint_names").value)
        # ---  for arm yiled  --- 
        self.declare_parameter("shared_gate_enable", True)
        self.declare_parameter("shared_box", [0.20, 0.60, -0.10, 0.10, 0.00, 0.35])
        self.declare_parameter("left_yield_joints", [0.0, -1.05, 1.40, 0.0, 0.70, 0.0])
        self.declare_parameter("right_yield_joints", [0.0, -1.05, 1.40, 0.0, 0.70, 0.0])
        self.declare_parameter("yield_timeout_s", 10.0)
        self.declare_parameter("yield_poll_hz", 20.0)

        self._shared_gate_enable = bool(self.get_parameter("shared_gate_enable").value)
        self._shared_box = list(self.get_parameter("shared_box").value)

        self._left_yield_joints = list(self.get_parameter("left_yield_joints").value)
        self._right_yield_joints = list(self.get_parameter("right_yield_joints").value)

        self._yield_timeout_s = float(self.get_parameter("yield_timeout_s").value)
        self._yield_poll_hz = float(self.get_parameter("yield_poll_hz").value)

        self._shared_gate_lock = threading.Lock()
        self._yielding = {"left": False, "right": False}
        self._yield_last_send_ts = {"left": 0.0, "right": 0.0}

        # --- place reachable policy (bin-arm policy) ---
        self.declare_parameter("bin_arm_policy_json", """
        {
        "blue_block":   ["right"],
        "yellow_block": ["right"],
        "red_block":    ["left"],
        "green_block":  ["left","right"]
        }
        """)

        self.declare_parameter("staging_box", [-0.1, 0.1, -0.1, 0.1,-0.10, 0.20])  # world xmin,xmax,ymin,ymax,zmin,zmax
        self.declare_parameter("staging_slot_step_m", 0.06)
        self.declare_parameter("staging_margin_m", 0.015)
        self._staging_box = list(self.get_parameter("staging_box").value)
        self._staging_step = float(self.get_parameter("staging_slot_step_m").value)
        self._staging_margin = float(self.get_parameter("staging_margin_m").value)

        # world 기준 handover 포인트 (양팔이 모두 도달 가능한 곳이어야 함)
        self.declare_parameter("handover_pose_world", [0.35, 0.00, 0.22])  # x,y,z
        self._handover_lock = threading.Lock()

        self._bin_arm_policy = self._load_bin_arm_policy(
            str(self.get_parameter("bin_arm_policy_json").value)
        )

        # for foundation pose #
        self.declare_parameter("foundation_pose_enable", True)
        self.declare_parameter("left_detected_bboxes_topic", "/left/detected_bboxes")
        self.declare_parameter("left_foundationpose_pose_topic", "/left/foundationpose/pose")
        
        self._foundation_enable = bool(self.get_parameter("foundation_pose_enable").value)
        self._det_topic_L = str(self.get_parameter("left_detected_bboxes_topic").value)
        self._fp_topic_L = str(self.get_parameter("left_foundationpose_pose_topic").value)

        self.declare_parameter("right_detected_bboxes_topic", "/right/detected_bboxes")
        self.declare_parameter("right_foundationpose_pose_topic", "/right/foundationpose/pose")
        
        self._det_topic_R = str(self.get_parameter("right_detected_bboxes_topic").value)
        self._fp_topic_R = str(self.get_parameter("right_foundationpose_pose_topic").value)
        
        self._det_lock = Lock()
        self._fp_pose_L: Optional[PoseStamped] = None
        self._fp_pose_R: Optional[PoseStamped] = None
        self._latest_detections_L: List[Dict[str, Any]] = []
        self._latest_detections_R: List[Dict[str, Any]] = []

        self.create_subscription(Detection2DArray, self._det_topic_L,
                             lambda m: self._on_detected_bboxes(m, side="L"), 10)
        # self.create_subscription(PoseStamped, self._fp_topic_L,
        #                         lambda m: self._on_fp_pose(m, side="L"), 10)

        self.create_subscription(Detection2DArray, self._det_topic_R,
                                lambda m: self._on_detected_bboxes(m, side="R"), 10)
        # self.create_subscription(PoseStamped, self._fp_topic_R,
        #                         lambda m: self._on_fp_pose(m, side="R"), 10)

        # ---- Yaw behavior ----
        self.declare_parameter("yaw_symmetry_deg", 90.0)      # cube symmetry
        self.declare_parameter("yaw_deadband_deg", 12.0)      # ignore tiny yaw
        self.declare_parameter("yaw_max_delta_deg", 60.0)     # protect joint
        self.declare_parameter("require_fp_for_yaw", False)

        self._yaw_symmetry_deg = float(self.get_parameter("yaw_symmetry_deg").value)
        self._yaw_deadband_deg = float(self.get_parameter("yaw_deadband_deg").value)
        self._yaw_max_delta_deg = float(self.get_parameter("yaw_max_delta_deg").value)
        self._require_fp_for_yaw = bool(self.get_parameter("require_fp_for_yaw").value)

        self.declare_parameter("joint6_min_rad", -1000.0)
        self.declare_parameter("joint6_max_rad", 1000.0)
        self._j6_min = float(self.get_parameter("joint6_min_rad").value)
        self._j6_max = float(self.get_parameter("joint6_max_rad").value)

        self._base_frame_map = {
            "left":  "left_link0",
            "right": "right_link0",
        }
        self._ee_frame_map = {
            "left":  self._ee_frame_left,   # 예: "left_ee_link" 또는 실제 EE tf 프레임
            "right": self._ee_frame_right,
        }

        # (선택) FP pose도 arm별로 보관하는 게 안전합니다.
        self._fp_pose_map = {
            "left": None,   # geometry_msgs/PoseStamped
            "right": None,
        }

        self._base_frame_left  = "left_link0"
        self._base_frame_right = "right_link0"
        self._cam_frame_left  = "left_camera_color_optical_frame"
        self._cam_frame_right = "right_camera_color_optical_frame"

        self._bin_place_count = {}  
        self._bin_slots_cache = {} 

        self._bin_fill_policy = {
            # 예시(기본): x asc -> y asc, raster
            "red_block":    {"primary":"x", "p_dir":"asc",  "secondary":"y", "s_dir":"asc",  "pattern":"raster"},
            "green_block":  {"primary":"x", "p_dir":"asc",  "secondary":"y", "s_dir":"asc",  "pattern":"raster"},
            "blue_block":   {"primary":"x", "p_dir":"asc",  "secondary":"y", "s_dir":"asc",  "pattern":"raster"},
            "yellow_block": {"primary":"x", "p_dir":"asc",  "secondary":"y", "s_dir":"asc",  "pattern":"raster"},
        }

        self._fixed_place_slots = {
        "right": [
            {"x": +0.2468, "y": -0.3362, "z": +0.0471, "qx": +0.4950, "qy": +0.5256, "qz": +0.4696, "qw": +0.5082},
            {"x": +0.2314, "y": -0.2077, "z": +0.0476, "qx": +0.5236, "qy": +0.5042, "qz": +0.4721, "qw": +0.4987},
            {"x": +0.3734, "y": -0.3312, "z": +0.0475, "qx": +0.4648, "qy": +0.5061, "qz": +0.4652, "qw": +0.5581},
            {"x": +0.3713, "y": -0.2168, "z": +0.0474, "qx": +0.4499, "qy": +0.5324, "qz": +0.4799, "qw": +0.5327},
        ],
        "left": [
            {"x": +0.3639, "y": -0.2120, "z": +0.0474, "qx": +0.4714, "qy": +0.5426, "qz": +0.4792, "qw": +0.5036},
            {"x": +0.3650, "y": -0.3414, "z": +0.0474, "qx": +0.4852, "qy": +0.5131, "qz": +0.4969, "qw": +0.5044},
            {"x": +0.2578, "y": -0.1963, "z": +0.0477, "qx": +0.5176, "qy": +0.4818, "qz": +0.5379, "qw": +0.4589},
            {"x": +0.2556, "y": -0.3365, "z": +0.0477, "qx": +0.4915, "qy": +0.4867, "qz": +0.4870, "qw": +0.5333},
        ],
        }

        # arm별 place 순번 (occupy 체크 없이 순서대로)
        self._fixed_place_count = {"left": 0, "right": 0}

        # 기존 분배 유지: left=yellow/green, right=blue/red
        self._label_to_arm = {
            "yellow_block": "left",
            "green_block": "left",
            "blue_block": "right",
            "red_block": "right",
        }


        self._abort_lock = threading.Lock()
        self._abort_req = False
        self._abort_reason = ""

    def request_stop(self, clear_queue: bool = True):
        with self._abort_lock:
            self._abort_req = True
            self._abort_reason = "user_stop"

        if clear_queue:
            try:
                while not self._cmd_queue.empty():
                    self._cmd_queue.get_nowait()
            except Exception:
                pass

        # (가능하면) action goal cancel도 여기서 시도
        try:
            self._cancel_all_goals_best_effort()
        except Exception:
            pass

        self.get_logger().warn("[STOP] stop requested (clear_queue=%s)" % clear_queue)
        return True, "stop requested"

    def _check_abort(self):
        with self._abort_lock:
            return self._abort_req

        ##  로봇팔이 테이블 위로 방지 ##
    ##  제일 중요              ##

    def _set_idle_state(self):
        with self._abort_lock:
            self._abort_req = False
            self._abort_reason = ""
        self._busy = False
        self._exec_state = "READY"
        self._exec_stage = "READY"
        self._current_target = "-"
        self._current_tool = "-"
        self._current_mode = "-"
        self.get_logger().info("[IDLE] ready for next command")


    def _guard_z(self, z: float, context: str = "") -> bool:
        z = float(z)
        if z < self._z_min:
            self.get_logger().error(
                f"[SAFETY] Abort: z<{self._z_min:.3f} (z={z:.3f}). context={context}"
            )
            return False
        if z > self._z_max:
            self.get_logger().error(
                f"[SAFETY] Abort: z>{self._z_max:.3f} (z={z:.3f}). context={context}"
            )
            return False
        return True

    def _get_tcp_z_in_base(self, arm: str) -> Optional[float]:
        base = "left_link0" if arm=="left" else "right_link0"
        ee   = self._ee_frame_left if arm=="left" else self._ee_frame_right

        # EE 프레임에서 TCP 점(예: 아래로 6cm). 실제 값으로 보정!
        tcp_offset = (0.0, 0.0, 0.0)

        try:
            tf = self._tf_buffer.lookup_transform(base, ee, rclpy.time.Time())
        except TransformException as e:
            self.get_logger().warn(f"TF failed {base}->{ee}: {e}")
            return None

        p = PointStamped()
        p.header.frame_id = ee
        p.header.stamp = self.get_clock().now().to_msg()
        p.point.x, p.point.y, p.point.z = tcp_offset

        try:
            p_base = do_transform_point(p, tf)
            return float(p_base.point.z)
        except Exception as e:
            self.get_logger().warn(f"TF point transform failed: {e}")
            return None

    def _guard_pose_z(self, pose_dict: dict, arm: str, context: str) -> bool:
        # pose_dict: {"x":..,"y":..,"z":..,"qx":..}
        z = float(pose_dict.get("z", 0.0))
        if not self._guard_z(z, context=f"{context}|arm={arm}|target_z"):
            return False

        # (추가) 현재 TCP가 이미 위험한지 1번 더 검사 (실행 직전)
        z_tcp = self._get_tcp_z_in_base(arm)
        if z_tcp is not None and (z_tcp < self._z_min):
            self.get_logger().error(
                f"[SAFETY] Abort: current tcp_z<{self._z_min:.3f} (tcp_z={z_tcp:.3f}). context={context}|arm={arm}"
            )
            return False
        return True

    def _arm_for_label(self, label: str) -> str:
        # 요구사항: red_block은 left, 나머지는 right
        if label == "red_block":
            return "left"
        return "right"

    def _arm_for_det(self, det: dict, default: str = "right") -> str:
        """
        det는 list_objects_from_dets() 결과의 각 객체(dict)
        기대 키: det["src"] == "left" or "right"
        """
        src = det.get("src", None)
        if src in ("left", "right"):
            return src
        return default

    def _other_arm(self, arm: str) -> str:
        return "right" if arm == "left" else "left"

    def _load_bin_arm_policy(self, s: str) -> dict:
        try:
            d = json.loads(s) if s else {}
            if not isinstance(d, dict):
                return {}
            out = {}
            for k, v in d.items():
                if isinstance(v, list):
                    arms = [str(a).lower() for a in v if str(a).lower() in ("left","right")]
                    out[str(k)] = arms if arms else ["left","right"]
                else:
                    out[str(k)] = ["left","right"]
            return out
        except Exception as e:
            self.get_logger().error(f"[POLICY] bin_arm_policy_json parse failed: {e}")
            return {}

    def _staging_box_dict(self):
        xmin, xmax, ymin, ymax, zmin, zmax = self._staging_box
        return {"_name":"staging", "xmin":xmin, "xmax":xmax, "ymin":ymin, "ymax":ymax}

    def _final_bin_box_world(self, label: str):
        # self._sort_bins[label] 안에 xmin/xmax/ymin/ymax가 있다고 가정
        b = self._sort_bins.get(label)
        if not b:
            return None
        return {"_name":f"final_{label}", "xmin":b["xmin"], "xmax":b["xmax"], "ymin":b["ymin"], "ymax":b["ymax"]}
    
    def _is_obj_in_staging(self, o: dict) -> bool:
        return self._is_obj_in_box_world(o, self._staging_box_dict(), margin_in=0.015, margin_out=0.03)

    def _is_obj_in_its_final_bin(self, o: dict) -> bool:
        label = o.get("label","")
        box = self._final_bin_box_world(label)
        if not box:
            return False
        return self._is_obj_in_box_world(o, box, margin_in=0.015, margin_out=0.03)
    
    def _filter_unfinished_targets(self, objs: list, *, z_max_table: float = 0.10) -> list:
        """
        이미 자기 bin 안에 들어간 물체는 제외하고 반환
        """
        out = []
        for o in objs:
            # pose 없는 건 제외(또는 유지하고 싶으면 조건 바꾸기)
            if "pose" not in o:
                continue

            # ✅ 이미 최종 bin 안이면 작업 X
            if self._is_obj_in_its_bin(o, z_max_table=z_max_table):
                continue

            out.append(o)
        return out
        
    def _mark_recently_placed(self, label: str, seconds: float = 2.5):
        if not hasattr(self, "_recently_placed_until"):
            self._recently_placed_until = {}  # label -> until_ts
        self._recently_placed_until[label] = time.time() + float(seconds)


    def _world_to_arm_base_xyz(self, xw: float, yw: float, zw: float, arm: str):
        base_frame = self._arm_base_frame(arm)  # left_link0 / right_link0
        return self._transform_xyz(xw, yw, zw, "world", base_frame)

    def _frame_for_arm(self, arm: str) -> str:
        # MoveIt frame을 arm별로 고정하고 싶으면 여기서 결정
        return "left_link0" if arm == "left" else "right_link0"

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
            # self.get_logger().info("[TICK] busy=True (queue=%d)" % self._cmd_q.qsize())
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
            self.get_logger().error(traceback.format_exc())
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

    def get_debug_detections_jpeg(self, side: str):
        with self._st_lock:
            if side == "left":
                return self._dbg_det_jpeg_L, self._dbg_det_jpeg_ts_L
            if side == "right":
                return self._dbg_det_jpeg_R, self._dbg_det_jpeg_ts_R
            # default: 최근 갱신된 쪽
            if self._dbg_det_jpeg_ts_L >= self._dbg_det_jpeg_ts_R:
                return self._dbg_det_jpeg_L, self._dbg_det_jpeg_ts_L
            return self._dbg_det_jpeg_R, self._dbg_det_jpeg_ts_R
                
    def _stamp_to_sec(self, msg: Image) -> float:
        return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
    # ---------------------------
    # ROS callbacks
    # ---------------------------
    def _on_image_L(self, msg: Image):
        self._last_img_msg_L = msg
        # self._last_img_time_L = time.time()
        self._last_img_time_L = self._stamp_to_sec(msg) 

    def _on_image_R(self, msg: Image):
        self._last_img_msg_R = msg
        # self._last_img_time_R = time.time()
        self._last_img_time_R = self._stamp_to_sec(msg) 

    def _on_depth_L(self, msg: Image):
        self._last_depth_msg_L = msg
        # self._last_depth_time_L = time.time()
        self._last_depth_time_L = self._stamp_to_sec(msg) 

    def _on_depth_R(self, msg: Image):
        self._last_depth_msg_R = msg
        # self._last_depth_time_R = time.time()
        self._last_depth_time_R = self._stamp_to_sec(msg) 

    def _on_cam_info_L(self, msg: CameraInfo):
        self._last_cam_info_L = msg

    def _on_cam_info_R(self, msg: CameraInfo):
        self._last_cam_info_R = msg

    def _imgmsg_to_bgr(self, msg: Image):
        try:
            return self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            return self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")

    def _cache_jpeg(self, img_bgr, which: str):
        now = time.time()
        ok, jpg = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return
        data = jpg.tobytes()
        with self._st_lock:
            if which == "L_bbox":
                self._fp_bbox_jpeg_L = data; self._fp_bbox_ts_L = now
            elif which == "L_pose":
                self._fp_pose_jpeg_L = data; self._fp_pose_ts_L = now
            elif which == "R_bbox":
                self._fp_bbox_jpeg_R = data; self._fp_bbox_ts_R = now
            elif which == "R_pose":
                self._fp_pose_jpeg_R = data; self._fp_pose_ts_R = now

    # def _on_fp_bbox_L(self, msg: Image):
    #     img = self._imgmsg_to_bgr(msg)
    #     if img is not None:
    #         self._cache_jpeg(img, "L_bbox")

    # def _on_fp_pose_L(self, msg: Image):
    #     img = self._imgmsg_to_bgr(msg)
    #     if img is not None:
    #         self._cache_jpeg(img, "L_pose")

    # def _on_fp_bbox_R(self, msg: Image):
    #     img = self._imgmsg_to_bgr(msg)
    #     if img is not None:
    #         self._cache_jpeg(img, "R_bbox")

    # def _on_fp_pose_R(self, msg: Image):
    #     img = self._imgmsg_to_bgr(msg)
    #     if img is not None:
    #         self._cache_jpeg(img, "R_pose")

    def _on_debug_bbox_image(self, arm: str, target:str ,bbox_xyxy):
        side = (arm or "left").lower()
        if side in ("l", "left"):
            side = "left"
            key = "L_bbox"
            base = self._bridge.imgmsg_to_cv2(self._last_img_msg_L, desired_encoding="bgr8")
        elif side in ("r", "right"):
            side = "right"
            key = "R_bbox"
            base = self._bridge.imgmsg_to_cv2(self._last_img_msg_R, desired_encoding="bgr8")
        else:
            side = "left"
            key = "L_bbox"
            base = self._bridge.imgmsg_to_cv2(self._last_img_msg_L, desired_encoding="bgr8")

        if base is None:
            return

        dbg = base.copy()
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]

        cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            dbg,
            f"{target} bbox",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        self._cache_jpeg(dbg, key)


    def _project(self, X: float, Y: float, Z: float, side:str):
        if side == "left":
            cam_info  = self._last_cam_info_L
        else:
            cam_info  = self._last_cam_info_R

    
        K = np.array(cam_info.k, dtype=np.float32).reshape(3, 3)
        fx = float(K[0, 0]); fy = float(K[1, 1])
        cx = float(K[0, 2]); cy = float(K[1, 2])
        if Z <= 1e-6:
            return None
        u = fx * (X / Z) + cx
        v = fy * (Y / Z) + cy
        return int(round(u)), int(round(v))

    def _on_debug_pose_image(self, arm: str, T_cam_obj: np.ndarray, target:str, bbox_xyxy=None):
        side = (arm or "left").lower()
        if side in ("l", "left"):
            side = "left"
            key = "L_pose"
            base = self._bridge.imgmsg_to_cv2(self._last_img_msg_L, desired_encoding="bgr8")
        elif side in ("r", "right"):
            side = "right"
            key = "R_pose"
            base = self._bridge.imgmsg_to_cv2(self._last_img_msg_R, desired_encoding="bgr8")
        else:
            side = "left"
            key = "L_pose"
            base = self._bridge.imgmsg_to_cv2(self._last_img_msg_L, desired_encoding="bgr8")


        if base is None:
            return

        dbg = base.copy()

        # bbox overlay (optional)
        if bbox_xyxy is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
            cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)

        ox, oy, oz = float(T_cam_obj[0, 3]), float(T_cam_obj[1, 3]), float(T_cam_obj[2, 3])

        # axes
        L = 0.06
        R = T_cam_obj[:3, :3].astype(np.float32)
        x_axis = R @ np.array([L, 0.0, 0.0], dtype=np.float32)
        y_axis = R @ np.array([0.0, L, 0.0], dtype=np.float32)
        z_axis = R @ np.array([0.0, 0.0, L], dtype=np.float32)

        p0 = self._project(ox, oy, oz, side)
        px = self._project(ox + float(x_axis[0]), oy + float(x_axis[1]), oz + float(x_axis[2]), side)
        py = self._project(ox + float(y_axis[0]), oy + float(y_axis[1]), oz + float(y_axis[2]), side)
        pz = self._project(ox + float(z_axis[0]), oy + float(z_axis[1]), oz + float(z_axis[2]), side)

        if p0 is not None:
            cv2.circle(dbg, p0, 4, (255, 255, 255), -1)
            if px is not None:
                cv2.line(dbg, p0, px, (0, 0, 255), 3)   # X
            if py is not None:
                cv2.line(dbg, p0, py, (0, 255, 0), 3)   # Y
            if pz is not None:
                cv2.line(dbg, p0, pz, (255, 0, 0), 3)   # Z

        # 3D cuboid wireframe
        sx, sy, sz = float(0.04), float(0.04), float(0.06)
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5

        corners_obj = np.array([
            [-hx, -hy, -hz, 1.0],
            [ hx, -hy, -hz, 1.0],
            [ hx,  hy, -hz, 1.0],
            [-hx,  hy, -hz, 1.0],
            [-hx, -hy,  hz, 1.0],
            [ hx, -hy,  hz, 1.0],
            [ hx,  hy,  hz, 1.0],
            [-hx,  hy,  hz, 1.0],
        ], dtype=np.float32)

        corners_cam = (T_cam_obj.astype(np.float32) @ corners_obj.T).T

        pts = []
        ok = True
        for i in range(8):
            X, Y, Z = float(corners_cam[i, 0]), float(corners_cam[i, 1]), float(corners_cam[i, 2])
            uv = self._project(X, Y, Z, side)
            if uv is None:
                ok = False
                break
            pts.append(uv)

        if ok:
            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            for a, b in edges:
                cv2.line(dbg, pts[a], pts[b], (0, 255, 255), 2)
            cv2.line(dbg, pts[0], pts[6], (0, 255, 255), 2)
            cv2.line(dbg, pts[1], pts[7], (0, 255, 255), 2)

        cv2.putText(
            dbg,
            f"{target}  t=({ox:.3f},{oy:.3f},{oz:.3f})m",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        self._cache_jpeg(dbg, key)


    # def _on_detected_bboxes(self, msg: Detection2DArray, side: str):
    #     objs = []
    #     for det in msg.detections:
    #         if not det.results:
    #             continue

    #         # best score 결과 선택
    #         hyp = max(det.results, key=lambda r: float(r.hypothesis.score))
    #         label = str(hyp.hypothesis.class_id)
    #         conf = float(hyp.hypothesis.score)

    #         cx = float(det.bbox.center.position.x)
    #         cy = float(det.bbox.center.position.y)
    #         w  = float(det.bbox.size_x)
    #         h  = float(det.bbox.size_y)

    #         x1 = int(cx - 0.5 * w)
    #         y1 = int(cy - 0.5 * h)
    #         x2 = int(cx + 0.5 * w)
    #         y2 = int(cy + 0.5 * h)

    #         objs.append({"label": label, "confidence": conf, "bbox_xyxy": [x1, y1, x2, y2]})

    #     objs.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)

    #     with self._det_lock:
    #         if side == "L":
    #             self._latest_detections_L = objs
    #         else:
    #             self._latest_detections_R = objs

    def _on_fp_pose(self, msg: PoseStamped, side: str):
        with self._det_lock:
            if side == "L":
                self._fp_pose_L = msg
            else:
                self._fp_pose_R = msg

    def _obj_xyz_in_frame(self, o: dict, dst_frame: str):
        """o['pose']를 dst_frame으로 변환해 (x,y,z) 반환. 실패 시 None"""
        p = o.get("pose")
        if not p:
            return None
        src = str(p.get("frame", self._base_frame))
        x, y, z = float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(p.get("z", 0.0))
        if src == dst_frame:
            return (x, y, z)
        return self._transform_xyz(x, y, z, src, dst_frame)


    def _detect_color_blocks_cv(self, img_msg: Image, min_area_px: int = 800, src: str = "left") -> Dict[str, Any]:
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
                    "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                    "src": src,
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

    def _find_service_name(self, srv_type, candidates):
        t0 = time.time()
        while time.time() - t0 < 2.0 and rclpy.ok():
            try:
                names_and_types = self.get_service_names_and_types()
            except Exception:
                names_and_types = []
            available = {n for (n, _types) in names_and_types}
            for n in candidates:
                if n in available:
                    return n
            time.sleep(0.1)

        # fallback: wait-for-service probe
        for n in candidates:
            c = self.create_client(srv_type, n)
            ok = c.wait_for_service(timeout_sec=0.5)
            c.destroy()
            if ok:
                return n
        return None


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

    def _apply_sort_rule_if_needed(self, user_command: str, target: str, dx: float, dy: float) -> (float, float):
        """
        노란=왼쪽(+y), 파란=오른쪽(-y) 분류 규칙 적용.
        - user_command에 분류/정리 키워드가 있거나,
        - 방향 단어가 없으면(=사용자가 방향을 안 줌) 자동 분류 적용
        """
        sort_offset = float(getattr(self, "_sort_offset_m", 0.08))  # 기본 8cm
        need_sort = self._command_is_sorting(user_command) or (not self._command_has_direction_words(user_command))

        if not need_sort:
            return dx, dy

        if target == "yellow_block":
            return 0.0, +abs(sort_offset)
        if target == "blue_block":
            return 0.0, -abs(sort_offset)
        return dx, dy  # red/green 등은 기존대로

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
                            occ_r: float = 0.035, step: float = 0.08, rings: int = 2,
                            exclude_near: Optional[tuple] = None) -> (float, float):
        """
        목표(x0,y0)가 점유면 주변으로 살짝 띄운 빈 자리를 찾음.
        step: 오프셋 간격(m) (기본 3cm)
        rings: 탐색 범위(반경 단계 수)
        """
        # 0) 바로 그 자리
        if not self._is_xy_occupied(objs, x0, y0, occ_r=occ_r, z_max_table=0.20):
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
            if not self._is_xy_occupied(objs, xx, yy, occ_r=occ_r, z_max_table=0.20):
                return xx, yy

        # 2) 못 찾으면 원래 자리(최후)
        return x0, y0
        
    def _obj_xyz_in_world(self, o: dict):
        p = o.get("pose")
        if not p:
            return None
        src = p.get("frame", "world")
        x, y, z = float(p["x"]), float(p["y"]), float(p["z"])
        if src == "world":
            return (x, y, z)
        return self._transform_xyz(x, y, z, src, "world")  # (x,y,z) or None


    def _is_xy_occupied_world(self, objs: list, xw: float, yw: float,
                            occ_r: float = 0.035, z_max_table: float = 0.20) -> bool:
        for o in objs:
            p = self._obj_xyz_in_world(o)
            if p is None:
                continue
            ox, oy, oz = p
            if oz > z_max_table:
                continue
            if (ox - xw) ** 2 + (oy - yw) ** 2 <= (occ_r ** 2):
                return True
        return False


    def _find_free_place_xy_world(self, objs: list, x0: float, y0: float,
                                occ_r: float = 0.035, step: float = 0.03, rings: int = 2):
        if not self._is_xy_occupied_world(objs, x0, y0, occ_r=occ_r, z_max_table=0.20):
            return x0, y0

        offsets = []
        for r in range(1, rings + 1):
            d = step * r
            offsets += [
                (0.0, +d), (0.0, -d),
                (+d, 0.0), (-d, 0.0),
                (+d, +d), (+d, -d),
                (-d, +d), (-d, -d),
            ]

        for ox, oy in offsets:
            xx, yy = x0 + ox, y0 + oy
            if not self._is_xy_occupied_world(objs, xx, yy, occ_r=occ_r, z_max_table=0.20):
                return xx, yy

        return x0, y0
    
    def _publish_detection_overlay(self, det: Dict[str, Any]):
        import cv2

        if self._last_img_msg_L is None and self._last_img_msg_R is None:
            return

        def draw(img, objs):
            for o in objs:
                bbox = o.get("bbox_xyxy")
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
            return img

        # 1) 원본 이미지 변환
        imgL = None
        imgR = None
        try:
            if self._last_img_msg_L is not None:
                imgL = self._bridge.imgmsg_to_cv2(self._last_img_msg_L, desired_encoding="bgr8")
            if self._last_img_msg_R is not None:
                imgR = self._bridge.imgmsg_to_cv2(self._last_img_msg_R, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"overlay: cv_bridge failed: {e}")
            return

        # 2) det를 좌/우로 분리
        objs = det.get("objects", [])
        objsL = [o for o in objs if o.get("src") == "left"]
        objsR = [o for o in objs if o.get("src") == "right"]

        # 3) draw 결과를 좌/우 각각 유지 (중요: 원본을 건드리지 않도록 copy)
        imgL_draw = draw(imgL.copy(), objsL) if imgL is not None else None
        imgR_draw = draw(imgR.copy(), objsR) if imgR is not None else None

        # 4) (선택) 퍼블리시용 합성 이미지 생성 (기존 _dbg_det_pub 유지하고 싶을 때)
        img_any = None
        header_any = None

        if imgL_draw is not None and imgR_draw is not None:
            h = max(imgL_draw.shape[0], imgR_draw.shape[0])

            def pad_to_h(im):
                if im.shape[0] == h:
                    return im
                pad = h - im.shape[0]
                return cv2.copyMakeBorder(im, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))

            img_any = cv2.hconcat([pad_to_h(imgL_draw), pad_to_h(imgR_draw)])
            header_any = self._last_img_msg_L.header  # 아무거나
        elif imgL_draw is not None:
            img_any = imgL_draw
            header_any = self._last_img_msg_L.header
        elif imgR_draw is not None:
            img_any = imgR_draw
            header_any = self._last_img_msg_R.header

        # 5) (선택) 합성 overlay 토픽 publish
        if img_any is not None:
            try:
                out = self._bridge.cv2_to_imgmsg(img_any, encoding="bgr8")
                out.header = header_any
                self._dbg_det_pub.publish(out)
            except Exception as e:
                self.get_logger().warn(f"overlay: publish failed: {e}")

        # 6) 여기서 바로 좌/우 JPEG 저장 (웹에서 /left, /right로 제공)
        now = time.time()

        if imgL_draw is not None:
            okL, jpgL = cv2.imencode(".jpg", imgL_draw)
            if okL:
                with self._st_lock:
                    self._dbg_det_jpeg_L = jpgL.tobytes()
                    self._dbg_det_jpeg_ts_L = now

        if imgR_draw is not None:
            okR, jpgR = cv2.imencode(".jpg", imgR_draw)
            if okR:
                with self._st_lock:
                    self._dbg_det_jpeg_R = jpgR.tobytes()
                    self._dbg_det_jpeg_ts_R = now

        # 7) (선택) 기존 any도 유지하고 싶으면 저장
        if img_any is not None:
            okA, jpgA = cv2.imencode(".jpg", img_any)
            if okA:
                with self._st_lock:
                    self._dbg_det_jpeg = jpgA.tobytes()
                    self._dbg_det_jpeg_ts = now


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

    def bbox_to_base_xyz(self, bbox_xyxy, side: str = "left"):
        if side == "left":
            depth_msg = self._last_depth_msg_L
            cam_info  = self._last_cam_info_L
            dst_frame = "left_link0"
        else:
            depth_msg = self._last_depth_msg_R
            cam_info  = self._last_cam_info_R
            dst_frame = "right_link0"

        if depth_msg is None or cam_info is None:
            return None

        depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        depth_m = self._depth_to_meters(depth, depth_msg.encoding)

        Z = self._median_depth_in_bbox(depth_m, bbox_xyxy)
        if Z is None:
            return None

        x1, y1, x2, y2 = bbox_xyxy
        u = int((x1 + x2) * 0.5)
        v = int((y1 + y2) * 0.5)

        K = cam_info.k
        fx, fy, cx, cy = K[0], K[4], K[2], K[5]
        if fx == 0.0 or fy == 0.0:
            return None

        # camera coords
        Yc = - (u - cx) / fx * Z
        Xc =   (v - cy) / fy * Z
        Zc = Z


        ps = PointStamped()
        ps.header = depth_msg.header  # 보통 frame_id가 *_depth_optical_frame
        ps.point.x = float(Xc)
        ps.point.y = float(Yc)
        ps.point.z = float(Zc)

        try:
            tf = self._tf_buffer.lookup_transform(dst_frame, ps.header.frame_id, rclpy.time.Time())
            # tf = self._tf_buffer.lookup_transform(self._base_frame, ps.header.frame_id, rclpy.time.Time())
            out = do_transform_point(ps, tf)
            return (out.point.x, out.point.y, out.point.z, dst_frame)  
        except TransformException as e:
            self.get_logger().warn(f"TF failed {ps.header.frame_id} -> {dst_frame}: {e}")
            return None

    def _on_joint_states(self, msg: JointState):
        self._last_js = msg
        # name/position 매핑
        if msg.name and msg.position and len(msg.name) == len(msg.position):
            self._last_js_map = {n: float(p) for n, p in zip(msg.name, msg.position)}
            self._js_event.set()

    def _mk_step(self, stage: str, tool: str, args: dict, arm: str = "left") -> dict:
        return {
            "stage": stage,
            "arm": arm,
            "tool_name": tool,
            "args_json": json.dumps(args, ensure_ascii=False),
        }
        
    def _make_wrist_yaw_step(self, arm: str, fp_yaw: float) -> Optional[dict]:
        ee_cur = self._get_ee_yaw_in_base(arm)   # arm별로
        if ee_cur is None: return None
        if not self._last_js_map or ("joint6" not in self._last_js_map): return None

        fp_cmd = self._snap_fp_yaw_by_symmetry(fp_yaw, ee_cur)
        delta = wrap_pi(fp_cmd - ee_cur)
        delta_deg = math.degrees(delta)
        if abs(delta_deg) <= self._yaw_deadband_deg:
            return None

        maxd = float(self._yaw_max_delta_deg)
        if abs(delta_deg) > maxd:
            delta = math.radians(math.copysign(maxd, delta_deg))

        j6_cur = float(self._last_js_map["joint6"])
        j6_goal = max(self._j6_min, min(self._j6_max, j6_cur + delta))

        goal_positions = [float(self._last_js_map[j]) for j in self._joint_names]
        goal_positions[self._joint_names.index("joint6")] = float(j6_goal)

        return self._mk_step(
            "PICK", "move_joints",
            {"joint_names": list(self._joint_names),
            "joint_positions": goal_positions,
            "speed_level": 1,
            "planning_time_s": 2.5},
            arm=arm
        )


    def _gen_pick_step(self, _obj: dict, arm: str, pick: tuple, pose: Optional[PoseStamped]):
        """Generate pick steps.

        Policy (matches your known-good single-arm script):
          1) depth projection provides XYZ (pick tuple)
          2) move to z_pre using q_down (no FP yaw yet)
          3) apply FP yaw by rotating joint6 once (optional)
          4) keep a fixed quaternion q_pose (q_down roll/pitch + FP yaw) for ALL subsequent move_ee_pose calls
             so the wrist does not 'return'
        """
        x_pick, y_pick, z_pick = pick
        lbl = _obj.get("label", "")

        if arm == "left":
            base_frame = "left_link0"
            gripper_joint = "left_rh_r1_joint"
        else:
            base_frame = "right_link0"
            gripper_joint = "right_rh_r1_joint"
        frame = base_frame

        # -------- z policy --------
        z_pre = z_pick + 0.10
        z_grasp = z_pick + 0.005  # small down offset; your safety clamps below still apply
        if z_pre > 0.5 or z_pre < 0.01:
            z_pre = 0.10
        if z_grasp > 0.04 or z_grasp < 0.01:
            z_grasp = 0.035

        if not self._guard_z(z_pre,   context=f"z_pre arm={arm} label={lbl}"):
            return []
        if not self._guard_z(z_grasp, context=f"z_grasp arm={arm} label={lbl}"):
            return []

        # -------- FP yaw extraction (base frame) --------
        fp_yaw = None
        if pose is not None:
            try:
                fp_pose_base = pose
                if fp_pose_base.header.frame_id and fp_pose_base.header.frame_id != base_frame:
                    tf = self._tf_buffer.lookup_transform(base_frame, fp_pose_base.header.frame_id, rclpy.time.Time())
                    fp_pose_base = do_transform_pose_stamped(fp_pose_base, tf)
                q = fp_pose_base.pose.orientation
                fp_yaw = quat_to_yaw_xyzw(float(q.x), float(q.y), float(q.z), float(q.w))
            except Exception as e:
                self.get_logger().warn(f"[PICK] FP yaw TF/parse failed arm={arm} label={lbl}: {e}")
                fp_yaw = None

        # -------- quaternion targets --------
        q_down = {"qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419}

        # desired quaternion AFTER yaw alignment
        q_pose = q_down
        wrist_step = None
        if fp_yaw is None:
            if self._require_fp_for_yaw:
                self.get_logger().error(f"[PICK] FP yaw unavailable and require_fp_for_yaw=True -> abort (arm={arm} label={lbl})")
                return []
        else:
            ee_cur = self._get_ee_yaw_in_base(arm)
            fp_cmd = self._snap_fp_yaw_by_symmetry(fp_yaw, ee_cur if ee_cur is not None else fp_yaw)
            roll0, pitch0, _ = quat_to_rpy_xyzw(q_down["qx"], q_down["qy"], q_down["qz"], q_down["qw"])
            q_pose = rpy_to_quat_xyzw(roll0, pitch0, fp_cmd)
            wrist_step = self._make_wrist_yaw_step(arm=arm, fp_yaw=fp_cmd)

        steps = []

        # (A) open gripper
        steps.append(self._mk_step(
            "PICK", "set_gripper_joint",
            {"joint_name": gripper_joint, "position": 0.0, "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0},
            arm=arm
        ))

        # (B) go to pre-grasp with q_down (no yaw change yet)
        steps.append(self._mk_step(
            "PICK", "move_ee_pose",
            {"frame": frame, "pose": {"x": x_pick, "y": y_pick, "z": z_pre, **q_down}, "speed_level": 1, "planning_time_s": 3.0},
            arm=arm
        ))

        # (C) rotate wrist to FP yaw at z_pre (optional)
        if wrist_step is not None:
            steps.append(wrist_step)

        steps.append(self._mk_step(
            "PICK", "set_gripper_joint",
            {"joint_name": gripper_joint, "position": 0.4, "tolerance": 0.01, "speed_level": 2, "planning_time_s": 2.0},
            arm=arm
        ))

        # (D) descend with q_pose (holds yaw; prevents returning)
        steps.append(self._mk_step(
            "PICK", "move_ee_pose",
            {"frame": frame, "pose": {"x": x_pick, "y": y_pick, "z": z_grasp, **q_pose}, "speed_level": 1, "planning_time_s": 3.0},
            arm=arm
        ))

        # (E) close gripper
        steps.append(self._mk_step(
            "PICK", "set_gripper_joint",
            {"joint_name": gripper_joint, "position": 0.80, "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0},
            arm=arm
        ))

        # (F) lift back to z_pre with q_pose
        steps.append(self._mk_step(
            "PICK", "move_ee_pose",
            {"frame": frame, "pose": {"x": x_pick, "y": y_pick, "z": z_pre, **q_pose}, "speed_level": 1, "planning_time_s": 3.0},
            arm=arm
        ))
        return steps

    def _gen_place_step(self, _obj: dict, arm: str, goal: tuple):
        # arm별 설정 (환경에 맞게 joint/frame 이름만 조정)
        
        x_goal, y_goal, z_goal = goal
        
        if arm == "left":
            base_frame = "left_link0"
            # base_frame = "world"
            gripper_joint = "left_rh_r1_joint"
            gripper_open_pos = 0.0   # 열림 값(환경에 맞게)
        else:
            base_frame = "right_link0"
            # base_frame = "world"
            gripper_joint = "right_rh_r1_joint"
            gripper_open_pos = 0.0   # 열림 값(환경에 맞게)

        frame = base_frame

        # 테이블 기준 높이(데모용)
        z = 0.03
        z_pre = z + 0.10
        z_release = z + 0.01

        if z_pre > 0.5 or z_pre < 0.01:
            z_pre = 0.10

        if z_release > 0.04 or z_release < 0.01:
            z_release = 0.035

        q = {"qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419}

        return [
            self._mk_step("PLACE", "move_ee_pose",
                        {"frame": frame, "pose": {"x": x_goal, "y": y_goal, "z": z_pre, **q},
                        "speed_level": 1, "planning_time_s": 3.0}, arm=arm),

            self._mk_step("PLACE", "move_ee_pose",
                        {"frame": frame, "pose": {"x": x_goal, "y": y_goal, "z": z_release, **q},
                        "speed_level": 1, "planning_time_s": 3.0}, arm=arm),

            self._mk_step("PLACE", "set_gripper_joint",
                        {"joint_name": gripper_joint, "position": 0.5,
                        "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}, arm=arm),

            self._mk_step("PLACE", "move_ee_pose",
                        {"frame": frame, "pose": {"x": x_goal, "y": y_goal, "z": z_pre, **q},
                        "speed_level": 1, "planning_time_s": 3.0}, arm=arm),

            self._mk_step("PLACE", "set_gripper_joint",
                        {"joint_name": gripper_joint, "position": gripper_open_pos,
                        "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}, arm=arm),
        ]

    def _reset_fixed_place_counts(self):
        self._fixed_place_count = {"left": 0, "right": 0}
        self.get_logger().info("[FIXED_PLACE] counts reset")


    def _gen_place_steps_fixed_pose(self, arm: str, frame: str, place_pose: dict,
                                z_pre: float = 0.10) -> list:
        """
        place_pose: {"x","y","z","qx","qy","qz","qw"} in given frame
        """
        pre = dict(place_pose)
        pre["z"] = float(place_pose["z"]) + float(z_pre)

        if arm == "left":
            base_frame = "left_link0"
            # base_frame = "world"
            gripper_joint = "left_rh_r1_joint"
            gripper_open_pos = 0.0   # 열림 값(환경에 맞게)
        else:
            base_frame = "right_link0"
            # base_frame = "world"
            gripper_joint = "right_rh_r1_joint"
            gripper_open_pos = 0.0   # 열림 값(환경에 맞게)


        return [
            self._mk_step("PLACE", "move_ee_pose",
                        {"frame": frame, "pose": pre,
                        "speed_level": 1, "planning_time_s": 3.0}, arm=arm),

            self._mk_step("PLACE", "move_ee_pose",
                        {"frame": frame, "pose":place_pose,
                        "speed_level": 1, "planning_time_s": 3.0}, arm=arm),

            self._mk_step("PLACE", "set_gripper_joint",
                        {"joint_name": gripper_joint, "position": 0.5,
                        "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}, arm=arm),

            self._mk_step("PLACE", "move_ee_pose",
                        {"frame": frame, "pose": pre,
                        "speed_level": 1, "planning_time_s": 3.0}, arm=arm),

            self._mk_step("PLACE", "set_gripper_joint",
                        {"joint_name": gripper_joint, "position": gripper_open_pos,
                        "tolerance": 0.05, "speed_level": 2, "planning_time_s": 2.0}, arm=arm),
        ]

    def _best_obj_in_zone(self, objs: list, zone: str = "staging"):
        # zone 중심 기준 tie-break
        if zone == "staging":
            xmin, xmax, ymin, ymax, *_ = self._staging_box
        else:
            xmin, xmax, ymin, ymax = -0.1, 0.1, -0.1, 0.1

        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)

        scored = []
        for o in objs:
            pw = self._obj_xyz_in_world(o)
            if pw is None:
                continue
            xw, yw, zw = pw
            conf = float(o.get("confidence", 0.0))
            d = math.hypot(xw - cx, yw - cy)
            scored.append((o, conf, d))

        if not scored:
            return None
        scored.sort(key=lambda t: (-t[1], t[2]))
        return scored[0][0]

    def _wait_new_rgbd_both(self, t0: float, timeout: float = 1.0, eps: float = 0.02) -> bool:
    
        now = self.get_clock().now().nanoseconds * 1e-9
        end = now + timeout

        while rclpy.ok() and self.get_clock().now().nanoseconds * 1e-9 < end:
            # 콜백 갱신 보장(단일 스레드/커맨드 스레드에서 기다릴 때 중요)
            rclpy.spin_once(self, timeout_sec=0.05)

            okL = (
                (self._last_img_msg_L is not None) and
                (self._last_depth_msg_L is not None) and
                (self._last_img_time_L >= (t0 - eps)) and
                (self._last_depth_time_L >= (t0 - eps))
            )
            okR = (
                (self._last_img_msg_R is not None) and
                (self._last_depth_msg_R is not None) and
                (self._last_img_time_R >= (t0 - eps)) and
                (self._last_depth_time_R >= (t0 - eps))
            )

            if okL and okR:
                return True

        return False

    def _wait_new_rgbd(self, t0: float, timeout: float = 2.0) -> bool:
        end = time.time() + timeout
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

            left_ready = (self._last_img_msg_L is not None and self._last_depth_msg_L is not None and self._last_img_time_L >= t0)
            right_ready = (self._last_img_msg_R is not None and self._last_depth_msg_R is not None and self._last_img_time_R >= t0)

            if left_ready or right_ready:
                return True
        return False

    def _quat_xyzw_to_R(self, qx, qy, qz, qw):
        # normalized quaternion -> rotation matrix
        n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        if n < 1e-12:
            return np.eye(3, dtype=np.float64)
        qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n

        xx, yy, zz = qx*qx, qy*qy, qz*qz
        xy, xz, yz = qx*qy, qx*qz, qy*qz
        wx, wy, wz = qw*qx, qw*qy, qw*qz

        R = np.array([
            [1 - 2*(yy + zz),     2*(xy - wz),       2*(xz + wy)],
            [2*(xy + wz),         1 - 2*(xx + zz),   2*(yz - wx)],
            [2*(xz - wy),         2*(yz + wx),       1 - 2*(xx + yy)]
        ], dtype=np.float64)
        return R

    def _R_to_quat_xyzw(self, R):
        # rotation matrix -> quaternion (xyzw)
        tr = float(R[0,0] + R[1,1] + R[2,2])
        if tr > 0.0:
            S = math.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * S
            qx = (R[2,1] - R[1,2]) / S
            qy = (R[0,2] - R[2,0]) / S
            qz = (R[1,0] - R[0,1]) / S
        else:
            if (R[0,0] > R[1,1]) and (R[0,0] > R[2,2]):
                S = math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2.0
                qw = (R[2,1] - R[1,2]) / S
                qx = 0.25 * S
                qy = (R[0,1] + R[1,0]) / S
                qz = (R[0,2] + R[2,0]) / S
            elif R[1,1] > R[2,2]:
                S = math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2.0
                qw = (R[0,2] - R[2,0]) / S
                qx = (R[0,1] + R[1,0]) / S
                qy = 0.25 * S
                qz = (R[1,2] + R[2,1]) / S
            else:
                S = math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2.0
                qw = (R[1,0] - R[0,1]) / S
                qx = (R[0,2] + R[2,0]) / S
                qy = (R[1,2] + R[2,1]) / S
                qz = 0.25 * S
        # normalize
        n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        return (qx/n, qy/n, qz/n, qw/n)

    def _tf_to_T(self, tf_msg):
        t = tf_msg.transform.translation
        q = tf_msg.transform.rotation
        R = self._quat_xyzw_to_R(q.x, q.y, q.z, q.w)
        T = np.eye(4, dtype=np.float64)
        T[:3,:3] = R
        T[:3, 3] = np.array([t.x, t.y, t.z], dtype=np.float64)
        return T

    def _lookup_T(self, target_frame: str, source_frame: str) -> np.ndarray:
        # returns T_target_source (target <- source)
        tf = self._tf_buffer.lookup_transform(target_frame, source_frame, rclpy.time.Time())
        return self._tf_to_T(tf)

    def _make_T_base_cam_topdown(self, x, y, z, height=0.22, yaw_deg=0.0) -> np.ndarray:
        """
        base frame에서 camera optical frame을 '수직(top-down)'으로 만들기.
        - camera optical Z(forward)가 base -Z 방향(아래)을 보도록.
        - yaw_deg로 base Z축 기준 회전(수직 유지한 채로 화면 방향만 회전)
        """
        yaw = math.radians(float(yaw_deg))
        c, s = math.cos(yaw), math.sin(yaw)

        # base 좌표계에서 카메라 축(컬럼이 camera x,y,z)
        x_cam = np.array([c, s, 0.0], dtype=np.float64)          # 화면 오른쪽 방향(원하는 yaw)
        z_cam = np.array([0.0, 0.0, -1.0], dtype=np.float64)     # optical Z forward가 아래(-Z)
        y_cam = np.cross(z_cam, x_cam)                           # right-handed 보장

        R = np.stack([x_cam, y_cam, z_cam], axis=1)              # columns
        T = np.eye(4, dtype=np.float64)
        T[:3,:3] = R
        T[:3, 3] = np.array([float(x), float(y), float(z) + float(height)], dtype=np.float64)
        return T

    def _frames_for_arm(self, arm: str):
        arm = (arm or "left").lower()
        if arm == "right":
            return self._base_frame_right, self._ee_frame_right, self._cam_frame_right
        return self._base_frame_left, self._ee_frame_left, self._cam_frame_left

    def _goto_overhead_by_camera(self, arm: str, pick_b: tuple, height=0.22, yaw_deg=0.0) -> bool:
        """
        pick_b: (x,y,z) in arm base frame.
        TF에서 T_cam_ee를 읽어와서, 목표 카메라 자세를 만족하는 EE pose를 역산 후 move_ee_pose.
        """
        base_f, ee_f, cam_f = self._frames_for_arm(arm)
        x, y, z = map(float, pick_b)

        # 1) 목표 카메라 포즈(수직)
        T_base_cam_des = self._make_T_base_cam_topdown(x, y, z, height=height, yaw_deg=yaw_deg)

        # 2) TF로 cam <- ee (T_cam_ee) 얻기
        try:
            T_cam_ee = self._lookup_T(cam_f, ee_f)   # cam <- ee
        except TransformException as e:
            self.get_logger().warn(f"[PREVIEW] TF lookup failed: {cam_f} <- {ee_f}: {e}")
            return False

        # 3) EE 목표: T_base_ee = T_base_cam_des * T_cam_ee
        T_base_ee_des = T_base_cam_des @ T_cam_ee

        # Use the EE target pose (not the camera target pose)
        R = T_base_ee_des[:3, :3]
        t = T_base_ee_des[:3, 3]
        qx, qy, qz, qw = self._R_to_quat_xyzw(R)


        self.get_logger().info(
            f"[PREVIEW] arm={arm} base={base_f} cam={cam_f} ee={ee_f} "
            f"cam_des_t=({T_base_cam_des[0,3]:.3f},{T_base_cam_des[1,3]:.3f},{T_base_cam_des[2,3]:.3f}) "
            f"ee_des_t=({t[0]:.3f},{t[1]:.3f},{t[2]:.3f})"
        )

        if t[2] < 0.01:
            return False

        ok = self._dispatch_move_ee_pose_guarded(
            arm=arm,
            frame=self._frame_for_arm(arm),
            pose={"x": t[0], "y": t[1], "z": t[2],  "qx": float(qx), "qy": float(qy), "qz": float(qz), "qw": float(qw)},
            speed_level=1,
            planning_time_s=5.0,
            context="HANDOVER_TO_LIFT",
            bypass_gate=False,
        )
        if not ok:
            return False

        return True

        # ok = self.dispatch(
        #     "move_ee_pose",
        #     {
        #         "frame": base_f,
        #         "pose": {"x": float(t[0]), "y": float(t[1]), "z": float(t[2]),
        #                 "qx": float(qx), "qy": float(qy), "qz": float(qz), "qw": float(qw)},
        #         "speed_level": 1,
        #         "planning_time_s": 3.0,
        #     },
        #     arm=arm,
        # )
        # return bool(ok)

    def list_objects_from_dets(self, det: Dict[str, Any], max_items=10, min_confidence=0.5):
        dets = det.get("objects", [])
        out = []
        for o in dets:
            if o.get("confidence", 0.0) < min_confidence:
                continue
            bbox = o.get("bbox_xyxy")
            src = o.get("src", "left") 
            if bbox is not None:
                xyzf = self.bbox_to_base_xyz(bbox, side=src)
                if xyzf is not None:
                    x, y, z, frame  = xyzf
                    o = dict(o)
                    # o["pose"] = {"frame": self._base_frame, "x": x, "y": y, "z": z}
                    o["pose"] = {"frame": frame, "x": x, "y": y, "z": z}
            out.append(o)
            if len(out) >= max_items:
                break
        self.get_logger().info(f"list_objects_from_dets -> {out}")
        return out


    def _refresh_scene_objects(self) -> list:
        # 최신 프레임 기다림(필요하면 L/R 각각 timestamp 비교)
        return self._refresh_scene_objects_cv()
        if self._foundation_enable:
            try:
                det = self._run_foundation_detection()
                self._vision_state = det if det else {"objects": []}

                # foundation 결과를 list 형태로 정규화 (det["objects"]가 이미 표준 포맷이라면 그대로 사용)
                objs = self.list_objects_from_dets(self._vision_state, max_items=10, min_confidence=0.01)
                if not objs:
                    raise RuntimeError("Foundation returned empty objects")
                return objs

            except Exception as e:
                # rclpy는 warning()이 안전합니다 (warn() 없는 버전 많음)
                try:
                    self.get_logger().warning(f"Foundation detection failed -> fallback to CV. reason={e}")
                except Exception:
                    self.get_logger().info(f"Foundation detection failed -> fallback to CV. reason={e}")

                return self._refresh_scene_objects_cv()

        # foundation 미사용이면 CV
        return self._refresh_scene_objects_cv()

    def _refresh_scene_objects_cv(self) -> list:
        # t0 = time.time()
        t0 = self.get_clock().now().nanoseconds * 1e-9
        # self._wait_new_rgbd(t0, timeout=2.0)
        self._wait_new_rgbd_both(t0, timeout=5.0)

        det_all = {"objects": []}

        # --- LEFT ---
        if self._last_img_msg_L is not None and self._last_img_time_L >= t0:
            t_det0 = time.time()
            detL = self._detect_color_blocks_cv(self._last_img_msg_L, src="left")
            t_det1 = time.time()

            self._vision_state_L = detL
            det_all["objects"].extend(detL.get("objects", []))

            self.get_logger().info(
                f"[VISION][L] PASS last={self._last_img_time_L:.3f} t0={t0:.3f} "
                f"det_dt={(t_det1-t_det0)*1000:.1f}ms n={len(detL.get('objects',[]))}"
            )
        else:
            self.get_logger().warn(
                f"[VISION][L] SKIP msg={'Y' if self._last_img_msg_L else 'N'} "
                f"last={getattr(self,'_last_img_time_L',-1):.3f} t0={t0:.3f} "
                f"(need last>=t0)"
            )

        # --- RIGHT ---
        if self._last_img_msg_R is not None and self._last_img_time_R >= t0:
            t_det0 = time.time()
            detR = self._detect_color_blocks_cv(self._last_img_msg_R, src="right")
            t_det1 = time.time()

            self._vision_state_R = detR
            det_all["objects"].extend(detR.get("objects", []))

            self.get_logger().info(
                f"[VISION][R] PASS last={self._last_img_time_R:.3f} t0={t0:.3f} "
                f"det_dt={(t_det1-t_det0)*1000:.1f}ms n={len(detR.get('objects',[]))}"
            )
        else:
            self.get_logger().warn(
                f"[VISION][R] SKIP msg={'Y' if self._last_img_msg_R else 'N'} "
                f"last={getattr(self,'_last_img_time_R',-1):.3f} t0={t0:.3f} "
                f"(need last>=t0)"
            )

        self._vision_state = det_all
        objs = self.list_objects_from_dets(det_all, max_items=10, min_confidence=0.01)
        self._publish_detection_overlay(self._vision_state)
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
                    "frame": "world",  
                    "xmin": float(box["xmin"]), "xmax": float(box["xmax"]),
                    "ymin": float(box["ymin"]), "ymax": float(box["ymax"]),
                }
            return out
        except Exception as e:
            self.get_logger().error(f"[BINS] sort_bins_json parse failed: {e}")
            return {}


    def _sort_slots_by_policy(self, slots: list, policy: dict) -> list:
        if not slots:
            return slots

        primary = policy.get("primary", "x")
        secondary = policy.get("secondary", "y")
        p_dir = policy.get("p_dir", "asc")
        s_dir = policy.get("s_dir", "asc")
        pattern = policy.get("pattern", "raster")

        def get_axis(s, axis):
            # s: (xw, yw)
            return s[0] if axis == "x" else s[1]

        # 1) 전체를 (primary, secondary)로 정렬
        p_rev = (p_dir == "desc")
        s_rev = (s_dir == "desc")

        sorted_all = sorted(
            slots,
            key=lambda s: (get_axis(s, primary), get_axis(s, secondary)),
            reverse=False
        )

        # reverse를 각각 축에 독립적으로 적용하려면 아래처럼 변환
        # (파이썬 sort는 축별 reverse를 직접 지원하지 않아서 부호를 활용)
        def key2(s):
            pv = get_axis(s, primary)
            sv = get_axis(s, secondary)
            pv = -pv if p_rev else pv
            sv = -sv if s_rev else sv
            return (pv, sv)

        sorted_all = sorted(slots, key=key2)

        # 2) pattern이 serpentine이면 "primary 값이 같은 줄" 단위로 secondary 방향을 번갈아 뒤집기
        if pattern != "serpentine":
            return sorted_all

        # primary가 같은 것끼리 그룹화(슬롯 생성이 격자라면 값이 정확히 같지 않을 수 있어 rounding)
        # 격자 step이 일정하다면 1e-4~1e-3 정도로 라운딩하면 안정적입니다.
        def p_group_val(s):
            return round(get_axis(s, primary), 4)

        groups = {}
        for s in sorted_all:
            groups.setdefault(p_group_val(s), []).append(s)

        # 그룹 키(=primary)도 policy 방향대로 정렬되어야 함
        group_keys = sorted(groups.keys(), reverse=p_rev)

        out = []
        flip = False
        for k in group_keys:
            row = groups[k]
            # row는 key2로 이미 secondary 정렬이 반영되어 있으니,
            # serpentine은 줄마다 순서만 뒤집으면 됩니다.
            if flip:
                row = list(reversed(row))
            out.extend(row)
            flip = not flip

        return out

    def _get_bin_slots_world(self, label: str) -> list:
        if label in self._bin_slots_cache:
            return self._bin_slots_cache[label]

        box = self._sort_bins.get(label)
        if not box:
            return []

        slots = list(self._iter_bin_slots_world(box))  # (xw, yw)

        policy = self._bin_fill_policy.get(label, {"primary":"x","p_dir":"asc","secondary":"y","s_dir":"asc","pattern":"raster"})
        slots = self._sort_slots_by_policy(slots, policy)

        self._bin_slots_cache[label] = slots
        return slots

    def _pick_slot_by_place_count_world_no_occ(self, label: str) -> tuple | None:
        slots = self._get_bin_slots_world(label)
        if not slots:
            return None

        cnt = int(self._bin_place_count.get(label, 0))
        idx = cnt % len(slots)
        return slots[idx]

    def _pick_slot_by_place_count_world(self, label: str, objs: list) -> Optional[tuple]:
            slots = self._get_bin_slots_world(label)
            if not slots:
                return None

            start = int(self._bin_place_count.get(label, 0))
            n = len(slots)

            occ_r = float(getattr(self, "_place_occ_r_m", 0.035))

            # start index부터 원형으로 한 바퀴 돌며 빈 자리 탐색
            for k in range(n):
                idx = (start + k) % n
                xw, yw = slots[idx]
                if not self._is_xy_occupied_world(objs, xw, yw, occ_r=occ_r, z_max_table=0.20):
                    return (xw, yw)

            return None

    def _iter_bin_slots_world(self, box: dict):
        step = float(self._bin_slot_step)
        m = float(self._bin_margin)

        xmin, xmax = box["xmin"] + m, box["xmax"] - m
        ymin, ymax = box["ymin"] + m, box["ymax"] - m

        x = xmin
        while x <= xmax + 1e-9:
            y = ymin
            while y <= ymax + 1e-9:
                yield (x, y)
                y += step
            x += step

    def _pick_free_slot_in_bin_world(self, bin_label: str, objs: list, prefer_xy: tuple = None) -> Optional[tuple]:
        box = self._sort_bins.get(bin_label)
        if not box:
            return None
        if box.get("frame", "world") != "world":
            self.get_logger().warn(f"[BINS] bin '{bin_label}' frame is not world. Recommend frame='world'.")
            # 여기서는 world라고 가정하고 진행(필요하면 변환 로직 추가)
        slots = list(self._iter_bin_slots_world(box))
        if not slots:
            return None

        if prefer_xy is not None:
            px, py = prefer_xy
            slots.sort(key=lambda s: (s[0]-px)**2 + (s[1]-py)**2)

        occ_r = float(getattr(self, "_place_occ_r_m", 0.035))

        for (xw, yw) in slots:
            if self._is_xy_occupied_world(objs, xw, yw, occ_r=occ_r, z_max_table=0.20):
                continue

            z_goal_w = 0.03
            z_pre_w  = z_goal_w + 0.10
            base_frame = self._arm_base_frame(arm)

            goal_b = self._transform_xyz(xw, yw, z_goal_w, "world", base_frame)
            pre_b  = self._transform_xyz(xw, yw, z_pre_w,  "world", base_frame)
            if goal_b is None or pre_b is None:
                continue

            q = {"qx": 0.492453, "qy": 0.492437, "qz": 0.507466, "qw": 0.507419}
            ok1, _ = self._ik_precheck(arm, base_frame, {"x": pre_b[0],  "y": pre_b[1],  "z": pre_b[2],  **q})
            ok2, _ = self._ik_precheck(arm, base_frame, {"x": goal_b[0], "y": goal_b[1], "z": goal_b[2], **q})
            if ok1 and ok2:
                return (xw, yw)

        return None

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
            

    def _iter_staging_slots_world(self):
        xmin, xmax, ymin, ymax, zmin, zmax = self._staging_box
        m = self._staging_margin
        step = self._staging_step

        x = xmin + m
        while x <= (xmax - m) + 1e-9:
            y = ymin + m
            while y <= (ymax - m) + 1e-9:
                yield (x, y)
                y += step
            x += step

    def _pick_free_staging_slot_world(self, objs: list, prefer_xy=None):
        slots = list(self._iter_staging_slots_world())
        if prefer_xy is not None:
            px, py = prefer_xy
            slots.sort(key=lambda s: (s[0]-px)**2 + (s[1]-py)**2)

        occ_r = float(getattr(self, "_place_occ_r_m", 0.035))
        for (xw, yw) in slots:
            if not self._is_xy_occupied_world(objs, xw, yw, occ_r=occ_r, z_max_table=0.20):
                return (xw, yw)
        return None


    def _is_obj_in_its_bin(self, o: dict, *, z_max_table: float = 0.10) -> bool:
        label = o.get("label", "")
        box = self._sort_bins.get(label)
        if not box:
            return False  # bin 정의 없으면 스킵 판단 불가 → 일단 대상으로 둠

        dst_frame = str(box.get("frame", self._base_frame))
        xyz = self._obj_xyz_in_frame(o, dst_frame)
        if xyz is None:
            return False

        x, y, z = xyz
        if z > z_max_table:
            # 들려있는 물체/손 주변 잡음은 bin-in 판단에서 제외(안전)
            return False

        return (box["xmin"] <= x <= box["xmax"]) and (box["ymin"] <= y <= box["ymax"])


    def _final_place_arm_for_label(self, label: str) -> str:
        if label in ("blue_block", "red_block"):
            return "right"
        if label in ("yellow_block", "green_block"):
            return "left"
        return "right"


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

    def _zones_for_arm(self, arm: str) -> List[dict]:
        prefix = "LEFT_" if arm == "left" else "RIGHT_"
        return [z for z in self._forbidden_zones if str(z.get("name", "")).startswith(prefix)]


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

    def _get_current_ee_xyz_in_base(self, arm: str = "left"):
        """현재 EE 위치를 TF에서 읽어 base_frame 좌표로 반환. 실패 시 None"""
        ee = self._ee_frame_left if arm == "left" else self._ee_frame_right
        try:
            # tf = self._tf_buffer.lookup_transform(self._base_frame, self._ee_frame, rclpy.time.Time())
            tf = self._tf_buffer.lookup_transform(self._base_frame, ee, rclpy.time.Time())
            t = tf.transform.translation
            return (float(t.x), float(t.y), float(t.z))
        except Exception as e:
            self.get_logger().warn(f"[SAFETY] current EE TF failed {ee}->{self._base_frame}: {e}")
            return None

    def _check_forbidden(self, frame: str, pose_xyz: tuple, *, arm: str = "left",
                      sample_from_current: bool = True, samples: int = 15):
        """
        pose_xyz (x,y,z)가 금지영역에 들어가면 (True, reason) 반환.
        sample_from_current=True면 현재 EE->목표를 직선 샘플링해서 '경로 통과'도 검사.
        """
        if not self._safety_enabled or not self._forbidden_zones:
            return (False, "")

        x, y, z = pose_xyz
        zones = self._zones_for_arm(arm)
        if not zones:
            return (False, "")

        # 1) 목표점 검사: zone frame 기준으로 변환해서 체크
        for zone in zones:
            zf = zone["frame"]
            p = (x, y, z) if frame == zf else self._transform_xyz(x, y, z, frame, zf)
            if p is None:
                continue
            if self._point_in_zone(p[0], p[1], p[2], zone):
                return (True, f"target enters forbidden zone '{zone['name']}' (frame={zf})")

        # 2) (선택) 현재 EE->목표 직선 샘플링 검사
        if sample_from_current:
            cur = self._get_current_ee_xyz_in_base(arm=arm)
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
                        for zone in zones:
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

    def _in_shared_box(self, p_xyz):
        """p_xyz=(x,y,z) in world 기준 공유박스 내부인지"""
        if p_xyz is None:
            return False
        x, y, z = p_xyz
        xmin, xmax, ymin, ymax, zmin, zmax = self._shared_box
        return (xmin <= x <= xmax) and (ymin <= y <= ymax) and (zmin <= z <= zmax)

    def _get_link_world_xyz(self, link_name: str):
        """TF로 world<-link 변환을 가져와 link 원점의 world xyz를 반환"""
        try:
            tf = self._tf_buffer.lookup_transform(
                "world", link_name, rclpy.time.Time()
            )
            t = tf.transform.translation
            return (float(t.x), float(t.y), float(t.z))
        except Exception as e:
            # TransformException 포함
            self.get_logger().warn(f"TF failed {link_name} -> world: {e}")
            return None

    def _ee_frame_for_arm(self, arm: str) -> str:
        return self._ee_frame_left if arm == "left" else self._ee_frame_right

    def _get_arm_ee_world_xyz(self, arm: str):
        ee = self._ee_frame_for_arm(arm)
        return self._get_link_world_xyz(ee)   # 이미 구현해둔 TF lookup 사용

    def _yield_joint_names(self, arm: str):
        return self._left_arm_joint_names if arm == "left" else self._right_arm_joint_names

    def _yield_joint_positions(self, arm: str):
        return self._left_yield_joints if arm == "left" else self._right_yield_joints

    def _send_arm_to_yield_pose(self, arm: str) -> bool:
        names = self._yield_joint_names(arm)
        pos   = self._yield_joint_positions(arm)

        if len(names) != 6:
            self.get_logger().error(f"{arm}_arm_joint_names must have 6 joints")
            return False
        if len(pos) != 6:
            self.get_logger().error(f"{arm}_yield_joints must have 6 values")
            return False

        args = {
            "joint_names": list(names),
            "joint_positions": [float(x) for x in pos],
            "speed_level": 1,
            "planning_time_s": 5.0,
        }

        try:
            # _dispatch_impl(tool_name, args, arm, bypass_gate)
            return bool(self._dispatch_impl("move_joints", args, arm, True))
        except Exception as e:
            self.get_logger().error(f"send_{arm}_to_yield_pose failed: {e}")
            return False


    def _send_left_to_yield_pose(self) -> bool:
        if len(self._left_arm_joint_names) != 6:
            self.get_logger().error("left_arm_joint_names must have 6 joints")
            return False
        if len(self._left_yield_joints) != 6:
            self.get_logger().error("left_yield_joint_positions must have 6 values")
            return False

        args = {
            "joint_names": list(self._left_arm_joint_names),
            "joint_positions": [float(x) for x in self._left_yield_joints],
            "speed_level": 2,
            "planning_time_s": 2.0,
        }

        try:
            return bool(self._dispatch_impl("move_joints", args, "left", True))
        except Exception as e:
            self.get_logger().error(f"send_left_to_yield_pose failed: {e}")
            return False

    def _ensure_other_yields(self, requester_arm: str, timeout_s: float = None) -> bool:
        """
        requester_arm이 공유공간을 쓰려는 시점에 호출.
        other_arm EE가 shared_box 밖으로 나가게 보장.
        """
        if not self._shared_gate_enable:
            return True

        other = "right" if requester_arm == "left" else "left"

        if timeout_s is None:
            timeout_s = self._yield_timeout_s

        poll_dt = 1.0 / max(1.0, self._yield_poll_hz)
        resend_cooldown_s = float(getattr(self, "_yield_resend_cooldown_s", 1.0))
        t0 = time.time()

        # ✅ 게이트는 한 번에 하나만 처리 (양쪽 동시 요청시 꼬임 방지)
        with self._shared_gate_lock:
            while True:
                other_xyz = self._get_arm_ee_world_xyz(other)

                if other_xyz is None:
                    if time.time() - t0 > timeout_s:
                        self.get_logger().error(f"TF unavailable for {other} EE. Blocking {requester_arm} pass (timeout).")
                        return False
                    time.sleep(poll_dt)
                    continue

                # 상대가 이미 shared 밖이면 통과
                if not self._in_shared_box(other_xyz):
                    self._yielding[other] = False
                    return True

                # shared 안이면 yield pose 명령 (너무 자주 보내지 않기)
                now = time.time()
                should_send = False

                if (not self._yielding[other]) or ((now - self._yield_last_send_ts[other]) > resend_cooldown_s):
                    self._yielding[other] = True
                    self._yield_last_send_ts[other] = now
                    should_send = True

                if should_send:
                    self.get_logger().warn(
                        f"{requester_arm} pass requested. {other} in shared zone -> sending yield pose..."
                    )
                    ok = self._send_arm_to_yield_pose(other)
                    if not ok:
                        return False

                if time.time() - t0 > timeout_s:
                    self.get_logger().error(f"{other} did not yield in time for {requester_arm} pass.")
                    return False

                time.sleep(poll_dt)

    def _ensure_left_yields_for_right(self, timeout_s: float = None) -> bool:
        """right가 공유공간을 쓰기 전에 left EE가 shared_box 밖으로 나가게 보장"""
        if not self._right_priority:
            return True

        if timeout_s is None:
            timeout_s = self._yield_timeout_s

        poll_dt = 1.0 / max(1.0, self._yield_poll_hz)
        resend_cooldown_s = 0.5
        t0 = time.time()

        while True:
            left_xyz = self._get_left_ee_world_xyz()
            if left_xyz is None:
                # TF가 잠깐 끊길 수 있으니 조금 기다렸다가 재시도 (안전우선이면 즉시 False로 바꿔도 됨)
                if time.time() - t0 > timeout_s:
                    self.get_logger().error("TF unavailable for left EE. Blocking right pass (timeout).")
                    return False
                time.sleep(poll_dt)
                continue

            # 이미 비켜 있으면 통과
            if not self._in_shared_box(left_xyz):
                with self._right_gate_lock:
                    self._left_yielding = False
                return True

            # shared box 안이면 yield pose 명령 발행(너무 자주 보내지 않기)
            now = time.time()
            should_send = False
            with self._right_gate_lock:
                if (not self._left_yielding) or (now - self._left_yield_last_send_ts > resend_cooldown_s):
                    self._left_yielding = True
                    self._left_yield_last_send_ts = now
                    should_send = True

            if should_send:
                self.get_logger().warn("Right pass requested. Left in shared zone -> sending yield pose...")
                ok = self._send_left_to_yield_pose()
                if not ok:
                    return False

            if time.time() - t0 > timeout_s:
                self.get_logger().error("Left did not yield in time for right pass.")
                return False

            time.sleep(poll_dt)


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


    def _ik_precheck(self, arm: str, frame: str, pose: dict,
                    *, group_name: str = None,
                    avoid_collisions: bool = True,
                    timeout_s: float = 1.0) -> (bool, str):
        """
        pose: {"x","y","z","qx","qy","qz","qw"}
        return: (ok, reason)
        """
        if not hasattr(self, "_ik_cli") or (self._ik_cli is None):
            return (True, "no_ik_client")  # 서비스 없으면 스킵

        if group_name is None:
            # 환경에 맞게 정확한 move_group planning group 이름으로 바꾸십시오.
            group_name = "left_arm" if arm == "left" else "right_arm"

        req = GetPositionIK.Request()
        req.ik_request = PositionIKRequest()
        req.ik_request.group_name = group_name
        req.ik_request.avoid_collisions = bool(avoid_collisions)

        ps = PoseStamped()
        ps.header.frame_id = frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(pose["x"])
        ps.pose.position.y = float(pose["y"])
        ps.pose.position.z = float(pose["z"])
        ps.pose.orientation.x = float(pose["qx"])
        ps.pose.orientation.y = float(pose["qy"])
        ps.pose.orientation.z = float(pose["qz"])
        ps.pose.orientation.w = float(pose["qw"])
        req.ik_request.pose_stamped = ps

        fut = self._ik_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=float(timeout_s))
        if not fut.done() or fut.result() is None:
            return (False, "ik_service_timeout")

        res = fut.result()
        code = int(res.error_code.val)
        if code == int(MoveItErrorCodes.SUCCESS):
            return (True, "ok")

        return (False, f"ik_error_code={code}")



    def _lookup_home(self, name: str) -> float:
        # left_joint1 / right_joint1 -> joint1 로 정규화
        key = name
        if key.startswith("left_"):
            key = key[len("left_"):]
        if key.startswith("right_"):
            key = key[len("right_"):]
        if key not in self._home_joints:
            raise KeyError(f"home joint not defined: {name} (normalized='{key}')")
        return float(self._home_joints[key])

    def _go_home_arm(self, arm: str):
        # 1) gripper open(또는 초기 위치)
        #
        if arm == "left":
            # base_frame = "left_link0"
            base_frame = "world"
            gripper_joint = "left_rh_r1_joint"
            joint_names = self._left_arm_joint_names 
        else:
            # base_frame = "right_link0"
            base_frame = "world"
            gripper_joint = "right_rh_r1_joint"  
            joint_names = self._right_arm_joint_names 

        self._dispatch_impl("set_gripper_joint", {
            "joint_name": gripper_joint, 
            "position": 0.0,
            "tolerance": 0.05,
            "speed_level": 2,
            "planning_time_s": 2.0,
        }, arm=arm, bypass_gate=True)

        # 2) arm home joints
        self._dispatch_impl("move_joints", {
            "joint_names": joint_names,
            "joint_positions": [self._lookup_home(n) for n in joint_names],
            "speed_level": 1,
            "planning_time_s": 10.0,
        }, arm=arm, bypass_gate=True)

    def _find_obj_in_staging(self, objs: list, label: str):
        xmin, xmax, ymin, ymax, zmin, zmax = self._staging_box

        # 경계/노이즈 대비: 박스를 살짝 줄여서(안쪽으로) 판정
        m_xy = 0.010   # 1cm
        m_z  = 0.010   # 1cm
        xmin_i, xmax_i = xmin + m_xy, xmax - m_xy
        ymin_i, ymax_i = ymin + m_xy, ymax - m_xy
        zmin_i, zmax_i = zmin + m_z,  zmax - m_z

        # staging 중심 (tie-breaker용)
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)

        cand = []
        for o in objs:
            if o.get("label") != label:
                continue
            if "pose" not in o:
                continue

            # (중요) bin 안에 있으면 staging 후보에서 제외
            # - stage_bin까지 포함해서 “bin류 영역”을 모두 배제하는 helper를 쓰는 게 가장 안전
            if hasattr(self, "_is_obj_in_any_bin") and self._is_obj_in_any_bin(o):
                continue

            p = self._obj_xyz_in_world(o)
            if p is None:
                continue
            xw, yw, zw = p

            # staging 박스 내부(줄인 박스) + 높이 범위까지 체크
            if (xmin_i <= xw <= xmax_i) and (ymin_i <= yw <= ymax_i) and (zmin_i <= zw <= zmax_i):
                conf = float(o.get("confidence", 0.0))
                d = math.hypot(xw - cx, yw - cy)  # 중심에 가까울수록 안정적
                cand.append((o, conf, d))

        if not cand:
            return None

        # 우선순위: confidence 높음 -> 중심에 가까움
        cand.sort(key=lambda t: (-t[1], t[2]))
        return cand[0][0]


    def _is_obj_in_any_bin(self, o) -> bool:
        # 1) 최종 컬러 bin들
        if self._is_obj_in_its_bin(o):
            return True

        # 2) stage_bin(공유 staging bin / shared bin)도 있으면 포함
        if hasattr(self, "_is_obj_in_staging_bin") and self._is_obj_in_staging_bin(o):
            return True

        return False

    def _verify_staging_drop(self, label: str, staging_w: tuple,
                         tries: int = 8, dt: float = 0.12,
                         occ_r: float = 0.06, z_max: float = 0.10) -> bool:
        xw, yw, _ = staging_w
        seen_any = 0
        seen_label = 0

        for _ in range(tries):
            objs = self._refresh_scene_objects()
            for o in objs:
                pw = self._obj_xyz_in_world(o)
                if pw is None:
                    continue
                ox, oy, oz = pw
                if oz > z_max:
                    continue
                if (ox - xw) ** 2 + (oy - yw) ** 2 <= occ_r ** 2:
                    seen_any += 1
                    if o.get("label") == label:
                        seen_label += 1
            time.sleep(dt)

            # ✅ 안전 우선: "근처에 물체가 존재"하면 통과(라벨은 참고값)
            #   (라벨이 0번이면 색 분류가 실패했거나 가려진 것)
        if seen_any >= 2:
            if seen_label == 0:
                self.get_logger().warn(f"[STAGING] detected near staging but label mismatch/uncertain (label={label}). allow for safety.")
            return True
        return False


    def _staging_fetch_and_place_obj(self, obj: dict, place_arm: str):
        
        self._go_home_arm(place_arm)
        label = obj.get("label", "")
        pw = self._obj_xyz_in_world(obj)
        if pw is None:
            raise RuntimeError("[STAGING] obj world pose missing")
        xw, yw, zw = pw

        arms_to_try = [place_arm, self._other_arm(place_arm)]
        last_err = None

        success_this_obj = False
        for arm_try in arms_to_try:
            has_grasp = False
            try:
                self.get_logger().info("[STAGING] STARTING!!" )
                base_frame = self._arm_base_frame(arm_try)  # frame 통일: base_frame만 사용
                pick_b = self._transform_xyz(xw, yw, zw, "world", base_frame)
                if pick_b is None:
                    raise RuntimeError("[STAGING] TF failed staging pick (world->base)")

                # 3) 최종 bin 슬롯 결정 (bin 기반 처리 강제)
                time.sleep(1.0)
                objs2 = self._refresh_scene_objects()
                # slot = self._pick_free_slot_in_bin_world(label, objs2, prefer_xy=(xw, yw))
                slot = self._pick_slot_by_place_count_world(label, objs2)
                if slot is None:
                    raise RuntimeError(f"[BINS] no free slot for {label} (count-based)")

                x_goal_w, y_goal_w = slot

                # 안전/가시성: approach 높이(위)와 place 높이(아래) 분리
                z_place_w = 0.020
                z_approach_w = z_place_w + 0.070  # “장면 잘 보이게 + 충돌 여유”

                goal_place_b = self._transform_xyz(x_goal_w, y_goal_w, z_place_w, "world", base_frame)
                goal_app_b   = self._transform_xyz(x_goal_w, y_goal_w, z_approach_w, "world", base_frame)
                if goal_place_b is None or goal_app_b is None:
                    raise RuntimeError("[BINS] TF failed world->base (goal)")

                if not self._guard_z(pick_b[2], context=f"pick_b arm={arm_try} label={label}"):
                    # 안전하게 홈으로 보내고 이번 오브젝트 스킵
                    self._go_home_arm(arm_try)
                    continue
                if not self._guard_z(z_place_w, context=f"pick_b arm={arm_try} label={label}"):
                    # 안전하게 홈으로 보내고 이번 오브젝트 스킵
                    self._go_home_arm(arm_try)
                    continue

                # 4) pick(place_arm) -> place(place_arm)
                self._set_stage("STAGE_FETCH", target=label)
                fp_pose_for_yaw = None
                try:
                    # Use the SAME method you already use elsewhere in dual run:
                    # call FP for this label + this arm side
                    res = self._call_fp(objs2, label, side=arm_try, timeout_s=30.0)
                    if (res is not None) and getattr(res, "ok", False):
                        # Prefer pose already expressed in this arm base frame
                        fp_pose_for_yaw = getattr(res, "pose_base", None)
                except Exception as e:
                    self.get_logger().warn(f"[STAGING][FP] query failed arm={arm_try} label={label}: {e}")
                    fp_pose_for_yaw = None
                p0 = obj["pose"]

                time.sleep(1.0)                                
                self._goto_overhead_by_camera(arm_try, pick_b, height=0.25, yaw_deg=0.0)

                # (권장) 약간 기다리고 최신 장면 다시 읽기
                time.sleep(5.0)
                objs_retry = self._refresh_scene_objects()
                cand_retry = [o for o in objs_retry if (o.get("label") == label) and ("pose" in o)]
                cand_retry = self._filter_unfinished_targets(cand_retry, z_max_table=0.10)

                if not cand_retry:
                    self.get_logger().info(f"[SKIP] {label}: already in its bin (or no valid pose).")
                    continue

                cand_retry.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
                obj = cand_retry[0]

                if self._foundation_enable:
                    try:
                        res = self._call_fp(cand_retry, label, side=arm_try, timeout_s=30.0)
                        if (res is not None) and res.ok:
                            # yaw-only: keep depth XYZ, use FP only for yaw
                            fp_pose_for_yaw = res.pose_base  # geometry_msgs/PoseStamped
                        else:
                            self.get_logger().warning(f"FP returned not-ok for label={label}: {getattr(res,'message','')}")
                    except Exception as e:
                        self.get_logger().warning(f"FP query failed for label={label}: {e}")
                
                
                src_frame = p0.get("frame", "world")
                if src_frame != "world":
                    pick_w = self._transform_xyz(float(p0["x"]), float(p0["y"]), float(p0["z"]), src_frame, "world")
                else:
                    pick_w = (float(p0["x"]), float(p0["y"]), float(p0["z"]))
                if pick_w is None:
                    self.get_logger().warn("Skip: TF transform failed to world (pick).")
                    continue

                x_pick_w, y_pick_w, z_pick_w = pick_w

                # ✅ pick_arm 기준 base로 변환
                pick_base_frame = self._arm_base_frame(arm_try)
                pick_b = self._transform_xyz(x_pick_w, y_pick_w, z_pick_w, "world", pick_base_frame)
                if pick_b is None:
                    self.get_logger().warn("Skip: TF world->pick_arm_base failed.")
                    continue

                pick_steps = self._gen_pick_step(obj, arm=arm_try, pick=pick_b, pose=fp_pose_for_yaw)
                for st in pick_steps:
                    tool = st["tool_name"]
                    args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                    if tool == "move_ee_pose":
                        args["frame"] = base_frame  # frame 통일
                    self.dispatch(tool, args, arm=arm_try)
                has_grasp = True
                # 5) place 전 “보이게/안전하게” 먼저 approach 위치로 이동

                # (기존 q 유지) - roll 미세조정은 아래 별도 함수로 처리 권장
                q = {"qx": 0.4698510, "qy": 0.4698329, "qz": 0.5284628, "qw": 0.5284166}


                arm_fixed, goal_pose, slot_idx = self._pick_fixed_place_goal(label)

                # # arm_try 결정 로직이 있다면(좌/우 번갈아 시도 등) 여기서는 고정 arm을 강제
                # arm_try = arm_fixed


                place_base_frame = self._arm_base_frame(arm_try)

                # b = self._sort_bins.get(label)
                # if not b:
                #     return None

                # xmin, xmax = b["xmin"], b["xmax"]
                # ymin, ymax = b["ymin"], b["ymax"]

                # cx = 0.5 * (xmin + xmax)
                # cy = 0.5 * (ymin + ymax)

                # slot_bin = (float(cx), float(cy), float(0.10))
                # time.sleep(1.0)                                
                # self._goto_overhead_by_camera(arm_try, slot_bin, height=0.25, yaw_deg=0.0)
                # # (권장) 약간 기다리고 최신 장면 다시 읽기
                # time.sleep(1.0)
                # objs_retry = self._refresh_scene_objects()

                # occ_r = float(getattr(self, "_place_occ_r_m", 0.035))
                # occupied = self._is_xy_occupied_world(objs_retry, x_goal_w, y_goal_w, occ_r=occ_r, z_max_table=0.20)
                # if occupied:
                #     x_free_w, y_free_w = self._find_free_place_xy_world(
                #         objs_retry, x_goal_w, y_goal_w,
                #         occ_r=occ_r,
                #         step=float(getattr(self, "_place_search_step_m", 0.03)),
                #         rings=2,
                #     )
                #     x_goal_w, y_goal_w = x_free_w, y_free_w

                # z_goal_w = 0.03
                # # 5) 확정된 goal_w를 base로 변환해서 “실제 이동” 수행
                # goal_b = self._transform_xyz(x_goal_w, y_goal_w, z_goal_w, "world", place_base_frame)
                
                # self.get_logger().info(
                #     f"[TF] goal_w=({x_goal_w:.3f},{y_goal_w:.3f},{z_goal_w:.3f}) -> "
                #     f"goal_b=({goal_b[0]:.3f},{goal_b[1]:.3f},{goal_b[2]:.3f}) frame={place_base_frame}"
                # )

                # if goal_b is None:
                #     self.get_logger().warn("Skip: TF world->base failed for place.")
                #     continue

                # x_goal_b, y_goal_b, z_goal_b = goal_b
                # z_pre_b = z_goal_b + 0.10

                # ok = self._dispatch_move_ee_pose_guarded(
                #     arm=arm_try,
                #     frame=self._frame_for_arm(place_base_frame),
                #     pose={"x": x_goal_b, "y": y_goal_b, "z": z_pre_b, **q},
                #     speed_level=1,
                #     planning_time_s=3.0,
                #     context="HANDOVER_FROM_PRE",
                #     bypass_gate=True,
                # )
                # if not ok:
                #     self._recover_after_ik_fail(arm=arm_try, has_grasp=has_grasp)
                #     continue
                    
                self._set_stage("PLACE", target=label)

                place_steps = self._gen_place_steps_fixed_pose(
                    arm=arm_try,
                    frame=place_base_frame,
                    place_pose=goal_pose,
                    z_pre=0.10,   # 필요 시 조정
                )

                for st in place_steps:
                    tool = st["tool_name"]
                    args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                    self.dispatch(tool, args, arm=arm_try)  # 기존 dispatch 시그니처에 맞게


                # place_steps = self._gen_place_step(obj, arm=arm_try, goal=goal_b)
                # for st in place_steps:
                #     tool = st["tool_name"]
                #     args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                #     if tool == "move_ee_pose":
                #         args["frame"] = base_frame  # 프레임 통일
                #     self.dispatch(tool, args, arm=arm_try)
                has_grasp = False
                # 7) 안정성: 방금 place한 라벨은 짧게 후보에서 제외(재픽 방지)
                if hasattr(self, "_mark_recently_placed"):
                    self._mark_recently_placed(label, seconds=2.5)

                self._go_home_arm(arm_try)
                self._bin_place_count[label] = int(self._bin_place_count.get(label, 0)) + 1
                self._commit_fixed_place_success(arm_try)
                self.get_logger().info(f"[FIXED_PLACE] {label} -> {arm_try} slot#{slot_idx} count={self._fixed_place_count[arm_try]}")
                success_this_obj = True
                break  
                
            except IKFailed as e:
                last_err = e
                self.get_logger().error(f"[STAGING][IK FAIL] arm={e.arm} tool={e.tool} msg={e.message}")

                # 실패한 팔 recovery: (가능하면) 놓고, joint-home으로 복귀
                self._recover_after_ik_fail(arm=arm_try, has_grasp=has_grasp)
                continue

        if not success_this_obj:
            self.get_logger().error(f"[FAIL] cannot handle {label} with either arm (IK failed). skipping this object.")
        

    def _recover_after_ik_fail(self, arm: str, has_grasp: bool):
        try:
            # 1) 가능하면 내려놓기(스테이징 위에서 실패했다고 가정)
            if has_grasp:
                try:
                    self.dispatch("open_gripper", {}, arm=arm, bypass_gate=True)
                except Exception as ex:
                    self.get_logger().warn(f"[RECOVER] open_gripper failed: {ex}")

            # 2) IK 대신 joint home으로 복귀 (충돌 위험은 환경에 맞게 home 자세를 안전하게 설계 필요)
            try:
                self._go_home_arm(arm)  # 내부가 move_joints면 IK 안탐
            except Exception as ex:
                self.get_logger().warn(f"[RECOVER] go_home failed: {ex}")

            # 3) (선택) yield pose까지
            try:
                self._send_arm_to_yield_pose(arm)
            except Exception:
                pass

        except Exception as ex:
            self.get_logger().warn(f"[RECOVER] exception: {ex}")
            

    def _obj_world_xyz(self, o: dict):
        p = o.get("pose")
        if not p:
            return None
        src = str(p.get("frame", self._base_frame))
        x, y, z = float(p["x"]), float(p["y"]), float(p["z"])
        if src == "world":
            return (x, y, z)
        return self._transform_xyz(x, y, z, src, "world")  # None 가능

    def _in_aabb_xy(self, x: float, y: float, box: dict, margin: float = 0.0) -> bool:
        return (box["xmin"] - margin <= x <= box["xmax"] + margin and
                box["ymin"] - margin <= y <= box["ymax"] + margin)

    def _is_obj_in_box_world(self, o: dict, box: dict, *, margin_in=0.01, margin_out=0.02) -> bool:
        """
        히스테리시스:
        - 이미 'in' 상태면 margin_out으로 조금 더 넓게 잡아서 밖으로 잘 안 나가게
        - 아직 'out'이면 margin_in으로만 들어오게 (더 엄격)
        """
        key = (o.get("label",""), box.get("_name","box"))
        if not hasattr(self, "_in_box_state"):
            self._in_box_state = {}  # key -> bool

        p = self._obj_world_xyz(o)
        if p is None:
            return False
        xw, yw, _ = p

        was_in = bool(self._in_box_state.get(key, False))
        m = margin_out if was_in else margin_in
        now_in = self._in_aabb_xy(xw, yw, box, margin=m)

        self._in_box_state[key] = now_in
        return now_in

    def _arm_base_frame(self, arm: str) -> str:
        return "left_link0" if arm == "left" else "right_link0"


    def _run_foundation_detection(self,
                             max_items_per_side: int = 20,
                             min_conf: float = 0.0) -> Dict[str, Any]:
        # 콜백에서 누적된 최신 det 스냅샷
        with self._det_lock:
            detL = deepcopy(self._latest_detections_L)
            detR = deepcopy(self._latest_detections_R)

        # src 정규화 + confidence 필터
        def _norm_side(dets: List[Dict[str, Any]], side: str) -> List[Dict[str, Any]]:
            src = "left" if side == "L" else "right"
            out = []
            for o in dets:
                conf = float(o.get("confidence", 0.0))
                if conf < min_conf:
                    continue
                oo = dict(o)
                oo["confidence"] = conf
                oo["src"] = src              # ✅ list_objects_from_dets()가 기대하는 값
                # bbox_xyxy는 이미 콜백에서 만들고 있으니 그대로 사용
                out.append(oo)

            out.sort(key=lambda x: float(x.get("confidence", 0.0)), reverse=True)
            return out[:max_items_per_side]

        objsL = _norm_side(detL, "L")
        objsR = _norm_side(detR, "R")

        # 전체도 한 번 더 confidence 기준으로 정렬(좌/우 섞인 상태에서 top-N을 쓰고 싶을 때 유리)
        objs_all = objsL + objsR
        objs_all.sort(key=lambda x: float(x.get("confidence", 0.0)), reverse=True)

        return {
            "objects": objs_all,
            "meta": {
                "source": "foundation_subscriptions",
                "num_L": len(objsL),
                "num_R": len(objsR),
            }
        }
        
    def find_src_by_exact_bbox(self, objects, bbox_xyxy):
        if not bbox_xyxy or len(bbox_xyxy) != 4:
            return None

        key = tuple(int(v) for v in bbox_xyxy)

        best = None
        best_conf = -1.0

        for o in objects:
            b = o.get("bbox_xyxy", None)
            if not b or len(b) != 4:
                continue

            if tuple(int(v) for v in b) == key:
                conf = float(o.get("confidence", 0.0))
                if conf > best_conf:
                    best_conf = conf
                    best = o

        if best is None:
            return None
        return best.get("src")

    def _call_fp(self, objs: dict , target: str, side: str, timeout_s: float = 30.0):
        """
        side: 'left' or 'right' (또는 'L','R')
        서비스 이름: /left/foundationpose/query, /right/foundationpose/query
        """
        s = (side or "left").lower()
        if s in ("l", "left"):
            ns = "left"
        elif s in ("r", "right"):
            ns = "right"
        else:
            ns = "left"  # 안전 기본값

        srv_name = f"/{ns}/foundationpose/query"

        objs = self._filter_unfinished_targets(objs, z_max_table=0.10)
        # cand_ = [o for o in objs if (o.get("label") == target) and ("pose" in o)]
        # cand_.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
        # obj = cand_[0]

        # if not cand_:
        #     self.get_logger().info(f"[SKIP] All blocks already in its bin (or no valid pose).")
    
        # ---- side별 client 캐시
        if not hasattr(self, "_fp_cli_map"):
            self._fp_cli_map = {}

        if srv_name not in self._fp_cli_map:
            self._fp_cli_map[srv_name] = self.create_client(FoundationPoseQuery, srv_name)

        cli = self._fp_cli_map[srv_name]

        # ---- (1) call start log
        self.get_logger().info(
            f"[FP] call start: target={target} side={side} -> ns={ns} srv={srv_name} timeout_s={float(timeout_s):.1f}"
        )

        # ---- (2) wait service log
        if not cli.wait_for_service(timeout_sec=10.0):
            self.get_logger().warning(f"[FP] service not available: {srv_name}")
            raise RuntimeError(f"{srv_name} service not available")

        req = FoundationPoseQuery.Request()
        req.target_class = target
        req.timeout_s = float(timeout_s)
        req.iteration_override = -1

        try:
            req.objects_json = json.dumps(objs, ensure_ascii=False)
        except Exception:
        # JSON 직렬화 실패 대비
            req.objects_json = "[]"


        # ---- (3) call + timing
        t0 = self.get_clock().now().nanoseconds
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout_s + 0.5)
        dt_ms = (self.get_clock().now().nanoseconds - t0) / 1e6

        if fut.result() is None:
            self.get_logger().warning(f"[FP] call timeout/fail: srv={srv_name} dt={dt_ms:.1f}ms")
            raise RuntimeError(f"{srv_name} call failed/timeout")

        res = fut.result()

        # ---- (4) success / not-ok log
        if getattr(res, "ok", False):
            try:
                ps = res.pose_base  # PoseStamped
                p = ps.pose.position
                frame = ps.header.frame_id
                bbox = list(getattr(res, "bbox_xyxy", []))
                conf = float(getattr(res, "confidence", 0.0))
                msg = str(getattr(res, "message", "ok"))

                self.get_logger().info(
                    f"[FP] OK: target={target} ns={ns} dt={dt_ms:.1f}ms "
                    f"frame={frame} pos=({p.x:.3f},{p.y:.3f},{p.z:.3f}) "
                    f"bbox={bbox} conf={conf:.3f} msg='{msg}'"
                )
                src = self.find_src_by_exact_bbox(objs, bbox)
                if bbox and len(bbox) == 4:
                    self._on_debug_bbox_image(src, target, bbox)

                # T가 준비되어 있을 때만 (변수명은 실제 사용 중인 것으로)
                # 예: T_cam_obj = T
                pose_cam = res.pose_cam
                T = self._T_from_pose(pose_cam)
                if T is not None:
                    self._on_debug_pose_image(src, T, target, bbox_xyxy=(bbox if len(bbox) == 4 else None))

            except Exception as e:
                self.get_logger().info(
                    f"[FP] OK: target={target} ns={ns} dt={dt_ms:.1f}ms (log parse failed: {e})"
                )
        else:
            msg = str(getattr(res, "message", "not-ok"))
            self.get_logger().warning(
                f"[FP] NOT-OK: target={target} ns={ns} dt={dt_ms:.1f}ms msg='{msg}'"
            )

        return res

    def _T_from_pose(self, pose_msg) -> np.ndarray:
        # pose_msg: Pose 또는 PoseStamped
        pose = pose_msg.pose if hasattr(pose_msg, "pose") else pose_msg

        tx = float(pose.position.x)
        ty = float(pose.position.y)
        tz = float(pose.position.z)

        qx = float(pose.orientation.x)
        qy = float(pose.orientation.y)
        qz = float(pose.orientation.z)
        qw = float(pose.orientation.w)

        # quaternion -> rotation matrix
        # (x,y,z,w) convention
        xx, yy, zz = qx*qx, qy*qy, qz*qz
        xy, xz, yz = qx*qy, qx*qz, qy*qz
        wx, wy, wz = qw*qx, qw*qy, qw*qz

        R = np.array([
            [1 - 2*(yy + zz),     2*(xy - wz),       2*(xz + wy)],
            [2*(xy + wz),         1 - 2*(xx + zz),   2*(yz - wx)],
            [2*(xz - wy),         2*(yz + wx),       1 - 2*(xx + yy)],
        ], dtype=np.float32)

        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[0, 3] = tx
        T[1, 3] = ty
        T[2, 3] = tz
        return T
        # ---------------------------
    # TF: current EE quat/yaw in base
    # ---------------------------
    def _get_ee_quat_in_base(self, arm: str) -> Optional[Dict[str, float]]:
        base_frame = self._base_frame_map.get(arm)
        ee_frame = self._ee_frame_map.get(arm)

        if not base_frame or not ee_frame:
            self.get_logger().warn(f"EE frame/base frame not set for arm={arm}")
            return None

        try:
            tf = self._tf_buffer.lookup_transform(base_frame, ee_frame, rclpy.time.Time())
        except TransformException as e:
            self.get_logger().warn(f"TF failed {base_frame} -> {ee_frame}: {e}")
            return None

        q = tf.transform.rotation
        return {"qx": float(q.x), "qy": float(q.y), "qz": float(q.z), "qw": float(q.w)}

    def _get_ee_yaw_in_base(self, arm: str) -> Optional[float]:
        q = self._get_ee_quat_in_base(arm)
        if q is None:
            return None
        return quat_to_yaw_xyzw(q["qx"], q["qy"], q["qz"], q["qw"])


    def _snap_fp_yaw_by_symmetry(self, fp_yaw: float, ee_cur_yaw: float) -> float:
        sym_deg = float(self._yaw_symmetry_deg)
        if sym_deg <= 0.0:
            return fp_yaw
        step = math.radians(sym_deg)
        candidates = [fp_yaw + k * step for k in [-4, -3, -2, -1, 0, 1, 2, 3, 4]]
        best = min(candidates, key=lambda y: abs(wrap_pi(y - ee_cur_yaw)))
        return float(best)

    def _pick_fixed_place_goal(self, label: str) -> tuple[str, dict, int]:
        """
        return: (arm, goal_pose_dict, slot_index)
        """
        arm = self._label_to_arm.get(label)
        if arm is None:
            raise RuntimeError(f"unknown label for fixed place: {label}")

        slots = self._fixed_place_slots.get(arm, [])
        if not slots:
            raise RuntimeError(f"no fixed place slots for arm={arm}")

        cnt = int(self._fixed_place_count.get(arm, 0))
        idx = cnt % len(slots)
        return arm, slots[idx], idx
            
    def _commit_fixed_place_success(self, arm: str):
        self._fixed_place_count[arm] = int(self._fixed_place_count.get(arm, 0)) + 1

    def _dbg_rgbd_state(self, t0: float):
        now = time.time()

        def fmt(msg, t):
            if t <= 0:
                return f"msg={'Y' if msg is not None else 'N'} last=-1"
            ok = (t >= t0)
            return (
                f"msg={'Y' if msg is not None else 'N'} "
                f"last={t:.3f} age={(now - t):.3f} ok={'OK' if ok else 'NO'}"
            )

        L_img = getattr(self, "_last_img_msg_L", None)
        R_img = getattr(self, "_last_img_msg_R", None)
        L_dep = getattr(self, "_last_depth_msg_L", None)
        R_dep = getattr(self, "_last_depth_msg_R", None)

        tL  = float(getattr(self, "_last_img_time_L", -1.0))
        tR  = float(getattr(self, "_last_img_time_R", -1.0))
        tLd = float(getattr(self, "_last_depth_time_L", -1.0))
        tRd = float(getattr(self, "_last_depth_time_R", -1.0))

        self.get_logger().error(
            "[RGBD_WAIT_FAIL] "
            f"t0={t0:.3f} now={now:.3f} | "
            f"L_img: {fmt(L_img, tL)} | R_img: {fmt(R_img, tR)} | "
            f"L_dep: {fmt(L_dep, tLd)} | R_dep: {fmt(R_dep, tRd)}"
        )




    def run(self, user_command: str):
        # 0) home 이동
        self.get_logger().info("Going home (start)...")
        self._go_home_arm("left")
        self._go_home_arm("right")
        time.sleep(1.0)

        # t0 = time.time()
        t0 = self.get_clock().now().nanoseconds * 1e-9
        # ok = self._wait_new_rgbd(t0, timeout=1.0)   # 이미 구현돼 있음
        ok = self._wait_new_rgbd_both(t0, timeout=5.0)   # 이미 구현돼 있음
        self._dbg_rgbd_state(t0)
        if not ok:
            raise RuntimeError("No camera RGBD received (left/right image+depth not ready)")

        # 첫 검출(상태 UI용)
        objs = self._refresh_scene_objects()
        if not objs:
            raise RuntimeError("No objects/camera frames available (both cameras empty)")

        det = self._vision_state
        # self._publish_detection_overlay(det)
        summary = [
            {"label": o.get("label", ""), "confidence": float(o.get("confidence", 0.0))}
            for o in objs
        ]
        self.set_objects_summary(summary)

        # 2) GPT 파싱 (멀티 타겟)
        cmd = self._parse_cmd_openai(user_command)
        mode = cmd.get("mode", "move")
        self._current_mode = mode
        targets = cmd.get("targets", [])
        dx0 = float(cmd.get("dx", 0.0))
        dy0 = float(cmd.get("dy", -0.05))
        apply_to_all = bool(cmd.get("apply_to_all", False))
        sort_rule = cmd.get("sort_rule", "none")
        self._reset_fixed_place_counts()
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
            self._go_home_arm("left")
            self._go_home_arm("right")
            if self._check_abort():
                self.get_logger().warn("[STOP] aborted during steps")
                self._set_idle_state()
                break

            # move 모드 + apply_to_all=False면 1개만 처리하고 종료
            if mode == "move" and not apply_to_all and it > 1:
                break

            time.sleep(2.0)

            objs = self._refresh_scene_objects()
            cand_all = [o for o in objs if (o.get("label") in targets) and ("pose" in o)]

            if mode == "sort":
                cand = self._filter_unfinished_targets(cand_all, z_max_table=0.10)
                if not cand:
                    self.get_logger().info(f"[SKIP] All blocks already in its bin (or no valid pose).")
                    continue

            else:
                cand = cand_all

            if not cand:
                self.get_logger().info("[DONE] no more candidates.")
                break

            # 가장 신뢰도 높은 것부터
            cand.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
            obj = cand[0]
            
            label = obj.get("label", "unknown")
            self._set_stage("PLANNING", target=label)  # 또는 PARSE 완료 후

            p0 = obj.get("pose", None)
            fp_pose_for_yaw = None
            
            pick_arm0 = self._arm_for_det(obj)  # src 기반 (left/right)

            if self._foundation_enable:
                try:
                    res = self._call_fp(cand, label, side=pick_arm0, timeout_s=30.0)
                    if (res is not None) and res.ok:
                        # ✅ yaw-only: keep depth XYZ, use FP only for yaw
                        fp_pose_for_yaw = res.pose_base  # geometry_msgs/PoseStamped
                    else:
                        self.get_logger().warning(f"FP returned not-ok for label={label}: {getattr(res,'message','')}")
                except Exception as e:
                    self.get_logger().warning(f"FP query failed for label={label}: {e}")

            if not p0:
                self.get_logger().warning("Skip: no pose available for target.")
                continue
  
            x_pick, y_pick, z_pick = float(p0["x"]), float(p0["y"]), float(p0["z"])
            src_frame = p0.get("frame", "world")


            x0, y0, z0 = float(p0["x"]), float(p0["y"]), float(p0["z"])

            self.get_logger().info(
                f"[PICK] src_frame={src_frame} p_src=({x0:.3f},{y0:.3f},{z0:.3f})"
            )

            if src_frame != "world":
                pick_w = self._transform_xyz(x0, y0, z0, src_frame, "world")
            else:
                pick_w = (x0, y0, z0)

            if pick_w is None:
                self.get_logger().warn(
                    f"[PICK] TF FAILED: {src_frame} -> world  p_src=({x0:.3f},{y0:.3f},{z0:.3f})"
                )
                continue

            x_pick_w, y_pick_w, z_pick_w = map(float, pick_w)

            if src_frame != "world":
                dx = x_pick_w - x0
                dy = y_pick_w - y0
                dz = z_pick_w - z0
                self.get_logger().info(
                    f"[PICK] TF OK: {src_frame}->world  p_world=({x_pick_w:.3f},{y_pick_w:.3f},{z_pick_w:.3f}) "
                    f"delta=({dx:.3f},{dy:.3f},{dz:.3f})"
                )
            else:
                self.get_logger().info(
                    f"[PICK] world direct: p_world=({x_pick_w:.3f},{y_pick_w:.3f},{z_pick_w:.3f})"
                )

            # 2) world 기준 목표 생성 (사용자 명령 dx/dy 그대로 world)

            if mode == "sort":
                # 최신 장면 기준으로 빈 슬롯 탐색 (world 점유 검사)
                objs_for_occ = self._refresh_scene_objects()

                # slot = self._pick_free_slot_in_bin_world(
                #     bin_label=label,                       # bin이 색상별이면 label 그대로 사용
                #     objs=objs_for_occ,
                #     prefer_xy=(x_pick_w, y_pick_w)         # 현재 위치 근처 슬롯 우선
                # )
                # if slot is None:
                #     self.get_logger().error(f"[BINS] No free slot in bin for {label}. Skip.")
                #     continue

                # slot = self._pick_slot_by_place_count_world(label, objs2)
                # if slot is None:
                #     raise RuntimeError(f"[BINS] no free slot for {label} (count-based)")
                # slot = self._pick_slot_by_place_count_world_no_occ(label)
                # if slot is None:
                #     raise RuntimeError(f"[BINS] no slot for {label} (count-based)")

                arm_fixed, goal_pose, slot_idx = self._pick_fixed_place_goal(label)
                pick_arm0 = arm_fixed
                z_goal_w = 0.03 
            else:
                dx, dy = dxdy_for_label(label)
                x_goal_w = x_pick_w + dx
                y_goal_w = y_pick_w + dy
                z_goal_w = z_pick_w

                pick_arm0 = self._arm_for_det(obj)  # src 기반 (left/right)
            # arm = self._arm_for_label(label)
            # pick_arm0 = self._arm_for_det(obj)  # src 기반 (left/right)
            
            arms_to_try = [pick_arm0, self._other_arm(pick_arm0)]  # ✅ 1차 실패 시 반대팔

            success_this_obj = False
            
            for pick_arm in arms_to_try:
                try:
                    # (선택) 재시도 전에 항상 안전자세로 리셋 권장
                    self.get_logger().warn(f"[RETRY] try pick_arm={pick_arm} for label={label}")
                    self._go_home_arm("left")
                    self._go_home_arm("right")
                    time.sleep(2.0)

                    # 최신 장면으로 다시 잡기(권장: 물체가 조금 움직였을 수 있음)
                    objs_retry = self._refresh_scene_objects()
                    cand_retry = [o for o in objs_retry if (o.get("label") == label) and ("pose" in o)]
                    cand_retry = self._filter_unfinished_targets(cand_retry, z_max_table=0.10)

                    if not cand_retry:
                        self.get_logger().info(f"[SKIP] {label}: already in its bin (or no valid pose).")
                        continue

                    cand_retry.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
                    
                    chk = self._find_obj_in_staging(objs_retry, label)
                    if chk is not None:
                        obj = chk
                    else: 
                        obj = cand_retry[0]
                    if obj is None:
                        self.get_logger().warn(f"[STAGING] {label}: no candidate found (retry)")
                        continue 

                    label = obj.get("label", "unknown")
                    # ---- 여기부터는 기존 로직 그대로인데, pick_arm만 바뀐 상태로 수행 ----
                    # place_arm 결정(기존 정책 유지)
                    if mode == "sort":
                        place_arm = self._final_place_arm_for_label(label)
                    else:
                        place_arm = pick_arm

                    # world pick 좌표 계산(기존 코드 유지)
                    p0 = obj["pose"]

                    if self._foundation_enable:
                        try:
                            res = self._call_fp(objs_retry, label, side=pick_arm, timeout_s=30.0)
                            if (res is not None) and res.ok:
                                # yaw-only: keep depth XYZ, use FP only for yaw
                                fp_pose_for_yaw = res.pose_base  # geometry_msgs/PoseStamped
                            else:
                                self.get_logger().warning(f"FP returned not-ok for label={label}: {getattr(res,'message','')}")
                        except Exception as e:
                            self.get_logger().warning(f"FP query failed for label={label}: {e}")

                    src_frame = p0.get("frame", "world")
                    if src_frame != "world":
                        pick_w = self._transform_xyz(float(p0["x"]), float(p0["y"]), float(p0["z"]), src_frame, "world")
                    else:
                        pick_w = (float(p0["x"]), float(p0["y"]), float(p0["z"]))
                    if pick_w is None:
                        self.get_logger().warn("Skip: TF transform failed to world (pick).")
                        continue

                    x_pick_w, y_pick_w, z_pick_w = pick_w

                    #  pick_arm 기준 base로 변환
                    pick_base_frame = self._arm_base_frame(pick_arm)
                    pick_b = self._transform_xyz(x_pick_w, y_pick_w, z_pick_w, "world", pick_base_frame)
                    if pick_b is None:
                        self.get_logger().warn("Skip: TF world->pick_arm_base failed.")
                        continue

                    time.sleep(2.0)                                
                    self._goto_overhead_by_camera(pick_arm, pick_b, height=0.25, yaw_deg=0.0)

                    # (권장) 약간 기다리고 최신 장면 다시 읽기
                    time.sleep(5.0)
                    objs_retry = self._refresh_scene_objects()

                    cand_retry = [o for o in objs_retry if (o.get("label") == label) and ("pose" in o)]
                    cand_retry = self._filter_unfinished_targets(cand_retry, z_max_table=0.10)

                    if not cand_retry:
                        self.get_logger().info(f"[SKIP] {label}: already in its bin (or no valid pose).")
                        continue

                    cand_retry.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
                    obj = cand_retry[0]

                    if self._foundation_enable:
                        try:
                            res = self._call_fp(cand_retry, label, side=pick_arm, timeout_s=30.0)
                            if (res is not None) and res.ok:
                                # ✅ yaw-only: keep depth XYZ, use FP only for yaw
                                fp_pose_for_yaw = res.pose_base  # geometry_msgs/PoseStamped
                            else:
                                self.get_logger().warning(f"FP returned not-ok for label={label}: {getattr(res,'message','')}")
                        except Exception as e:
                            self.get_logger().warning(f"FP query failed for label={label}: {e}")
                    
                    src_frame = p0.get("frame", "world")
                    if src_frame != "world":
                        pick_w = self._transform_xyz(float(p0["x"]), float(p0["y"]), float(p0["z"]), src_frame, "world")
                    else:
                        pick_w = (float(p0["x"]), float(p0["y"]), float(p0["z"]))
                    if pick_w is None:
                        self.get_logger().warn("Skip: TF transform failed to world (pick).")
                        continue

                    x_pick_w, y_pick_w, z_pick_w = pick_w

                    # pick_arm 기준 base로 변환
                    pick_base_frame = self._arm_base_frame(pick_arm)
                    pick_b = self._transform_xyz(x_pick_w, y_pick_w, z_pick_w, "world", pick_base_frame)
                    if pick_b is None:
                        self.get_logger().warn("Skip: TF world->pick_arm_base failed.")
                        continue

                    # ---- PICK ----
                    pick_steps = self._gen_pick_step(obj, arm=pick_arm, pick=pick_b, pose=fp_pose_for_yaw)
                    for st in pick_steps:
                        tool = st["tool_name"]
                        args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                        if tool == "move_ee_pose":
                            args["frame"] = self._frame_for_arm(pick_arm)
                        self.dispatch(tool, args, arm=pick_arm)

                    time.sleep(2.0)
                    if mode == "sort" and pick_arm != place_arm:
                        objs2 = self._refresh_scene_objects()
                        slot = self._pick_free_staging_slot_world(objs2, prefer_xy=(x_pick_w, y_pick_w))
                        if slot is None:
                            self.get_logger().error("[STAGING] no free slot. abort for safety.")
                            return

                        x_stage_w, y_stage_w = slot
                        z_stage_w = 0.03  # 테이블 기준 고정(안전)

                        base_frame_pick = self._arm_base_frame(pick_arm)
                        stage_b = self._transform_xyz(x_stage_w, y_stage_w, z_stage_w, "world", base_frame_pick)
                        if stage_b is None:
                            self.get_logger().error("[STAGING] TF failed world->base.")
                            return
                        # staging에 place (pick_arm으로 place 수행)
                        self._set_stage("STAGE_DROP", target=label)


                        place_steps_stage = self._gen_place_step(obj, arm=pick_arm, goal=stage_b)
                        for st in place_steps_stage:
                            tool = st["tool_name"]
                            args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                            if tool == "move_ee_pose":
                                args["frame"] = self._frame_for_arm(pick_arm)
                            self.dispatch(tool, args, arm=pick_arm)

                        # pick_arm은 홈으로 빼기(충돌/간섭 최소화)
                        self._send_arm_to_yield_pose(pick_arm)
                        self._go_home_arm(place_arm)
                        time.sleep(2.0)

                        ok = self._verify_staging_drop(label, (x_stage_w, y_stage_w, z_stage_w))
                        if not ok:
                            self.get_logger().error(f"[STAGING] drop verify failed: {label} not detected near staging. abort for safety.")
                            
                        # ok_found = False
                        # for _ in range(8):  # 약 0.8초
                        #     objs_check = self._refresh_scene_objects()
                        #     chk = self._find_obj_in_staging(objs_check, label)
                        #     if chk is not None:
                        #         ok_found = True
                        #         break
                        #     time.sleep(0.1)
                        time.sleep(2.0)
                        cand_retry = [o for o in objs_retry if (o.get("label") == label) and ("pose" in o)]
                        cand_retry = self._filter_unfinished_targets(cand_retry, z_max_table=0.10)
                        if not cand_retry:
                            self.get_logger().info(f"[SKIP] {label}: already in its bin (or no valid pose).")
                            continue
                        cand_retry.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
                        obj = cand_retry[0]

                        # if not ok_found:
                        #     self.get_logger().error(f"[STAGING] drop verify failed: {label} not detected in staging. abort for safety.")
                        #     return
                        # 이제 place_arm(right)가 staging에서 다시 pick해서 최종 bin으로
                        self._staging_fetch_and_place_obj(obj=obj, place_arm=place_arm)
                        self._go_home_arm(pick_arm)
                        break

                    arm_for_place = pick_arm
                    # ---- PLACE 직전: 다시 depth 포함 재검출해서 점유 확인 ----
                    place_base_frame = self._arm_base_frame(arm_for_place)

                    if mode ==  "sort":
                        place_steps = self._gen_place_steps_fixed_pose(
                            arm=arm_for_place,
                            frame=place_base_frame,
                            place_pose=goal_pose,
                            z_pre=0.10,   # 필요 시 조정
                        )

                        for st in place_steps:
                            tool = st["tool_name"]
                            args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                            self.dispatch(tool, args, arm=arm_for_place)  # 기존 dispatch 시그니처에 맞게
                    else:

                        q = {"qx": 0.4698510, "qy": 0.4698329, "qz": 0.5284628, "qw": 0.5284166}
                        self.dispatch("move_ee_pose", {
                            "frame": place_base_frame,
                            "pose": {"x": x_goal_w-0.01, "y": y_goal_w, "z": 0.20, **q},
                            "speed_level": 1,
                            "planning_time_s": 3.0,
                        }, arm=arm_for_place)

                        time.sleep(2.0)
                        objs2 = self._refresh_scene_objects()
                        occ_r = float(getattr(self, "_place_occ_r_m", 0.035))

                        occupied = self._is_xy_occupied_world(objs2, x_goal_w, y_goal_w, occ_r=occ_r, z_max_table=0.20)
                        if occupied:
                            x_free_w, y_free_w = self._find_free_place_xy_world(
                                objs2, x_goal_w, y_goal_w,
                                occ_r=occ_r,
                                step=float(getattr(self, "_place_search_step_m", 0.03)),
                                rings=2,
                            )
                            x_goal_w, y_goal_w = x_free_w, y_free_w

                        # 5) 확정된 goal_w를 base로 변환해서 “실제 이동” 수행
                        goal_b2 = self._transform_xyz(x_goal_w, y_goal_w, z_goal_w, "world", place_base_frame)
                        
                        self.get_logger().info(
                            f"[TF] goal_w=({x_goal_w:.3f},{y_goal_w:.3f},{z_goal_w:.3f}) -> "
                            f"goal_b=({goal_b2[0]:.3f},{goal_b2[1]:.3f},{goal_b2[2]:.3f}) frame={place_base_frame}"
                        )

                        if goal_b2 is None:
                            self.get_logger().warn("Skip: TF world->base failed for final place.")
                            continue

                        x_goal_b, y_goal_b, z_goal_b = goal_b2
                        z_pre_b = z_goal_b + 0.10

                        q = {"qx": 0.4698510, "qy": 0.4698329, "qz": 0.5284628, "qw": 0.5284166}

                        self.dispatch("move_ee_pose", {
                            "frame": place_base_frame,
                            "pose": {"x": x_goal_b, "y": y_goal_b, "z": z_pre_b, **q},
                            "speed_level": 1,
                            "planning_time_s": 5.0,
                        }, arm=arm_for_place)

                        # ---- PLACE ----
                        self.get_logger().info("Place step start!")
                        place_steps = self._gen_place_step(obj, arm=arm_for_place, goal=goal_b2)
                        for st in place_steps:
                            stage = st.get("stage", "PLACE")
                            tool = st["tool_name"]
                            self._set_stage(stage, target=label, tool=tool)
                            args = normalize_step(tool, parse_args_json(st.get("args_json", "{}")))
                            if tool == "move_ee_pose":
                                args["frame"] = self._frame_for_arm(arm_for_place)
                            self.dispatch(tool, args, arm=arm_for_place)

                    self._commit_fixed_place_success(arm_for_place)
                    self.get_logger().info(f"[FIXED_PLACE] {label} -> {arm_for_place} slot#{slot_idx} count={self._fixed_place_count[arm_for_place]}")


                    self._mark_recently_placed(label, seconds=2.5)
                    self.get_logger().info("Plan finished. Returning home (done)...")
                    self._go_home_arm(arm=pick_arm)
                    self._go_home_arm(arm=arm_for_place)
                    success_this_obj = True
                    self._bin_place_count[label] = int(self._bin_place_count.get(label, 0)) + 1
                    break  

                except IKFailed as e:
                    self.get_logger().error(f"[IK FAIL] arm={e.arm} tool={e.tool} msg={e.message}")
                    # 실패한 팔 안전 처리
                    try:
                        self._go_home_arm(e.arm)
                        self._send_arm_to_yield_pose(e.arm)
                    except Exception:
                        pass
                    continue  # 반대팔로 재시도

            if not success_this_obj:
                self.get_logger().error(f"[FAIL] cannot handle {label} with either arm (IK failed). skipping this object.")
                continue


        self.get_logger().info("Plan finished. Returning home (done)...!!")
        self._go_home_arm("left")
        self._go_home_arm("right")

    def _dispatch_move_ee_pose_guarded(
        self,
        arm: str,
        frame: str,
        pose: dict,
        speed_level: int = 1,
        planning_time_s: float = 3.0,
        context: str = "",
        bypass_gate: bool = False,
    ):
        # bypass_gate 여부와 상관없이 SAFETY는 무조건 적용
        if not self._guard_pose_z(pose, arm=arm, context=context):
            return False
        bad, reason = self._check_forbidden(frame, (pose["x"], pose["y"], pose["z"]), arm=arm)
        if bad:
            raise IKFailed(arm, "move_ee_pose", f"forbidden: {reason} ({context})")

        # IK pre-check 추가 (가장 중요)
        ok_ik, why = self._ik_precheck(arm, frame, pose, avoid_collisions=True, timeout_s=0.8)
        if not ok_ik:
            raise IKFailed(arm, "move_ee_pose", f"precheck_failed: {why} ({context})")


        return self.dispatch(
            "move_ee_pose",
            {
                "frame": frame,
                "pose": pose,
                "speed_level": speed_level,
                "planning_time_s": planning_time_s,
            },
            arm=arm,
            bypass_gate=bypass_gate,  # 게이트만 우회
        )



    def dispatch(self, tool_name: str, args: dict, arm: str = "left", bypass_gate: bool = False) -> bool:
        sensitive = {
            "move_ee_pose",
            "move_joints",
            "open_gripper",
            "close_gripper",
            "set_gripper_joint",
        }

        if (not bypass_gate) and (tool_name in sensitive):
            ok = self._ensure_other_yields(arm)
            if not ok:
                raise RuntimeError(f"{arm} action blocked: other arm could not yield / TF unavailable")

        return self._dispatch_impl(tool_name, args, arm, bypass_gate=bypass_gate)


    # Tool dispatch
    # ---------------------------
    def _dispatch_impl(self, tool_name: str, args: dict, arm: str, bypass_gate: bool = False) -> bool:
        tool = tool_name
        if arm == "left":
            ac_move = self._ac_move_L
            ac_movej = self._ac_movej_L
            ac_set_gripper = self._ac_set_gripper_L
            frame = "left_link0"
            # frame = "world"
            gripper_joint = "left_rh_r1_joint"
        else:
            ac_move = self._ac_move_R
            ac_movej = self._ac_movej_R
            ac_set_gripper = self._ac_set_gripper_R
            # frame = "world"
            frame = "right_link0"
            gripper_joint = "right_rh_r1_joint"

        stage = None
        if tool_name in ("move_ee_pose", "move_joints"):
            stage = "MOVING"
        elif tool_name in ("open_gripper", "close_gripper"):
            stage = "GRIPPER"


        if stage:
            self._set_stage(stage, tool=tool_name)

        if tool == "move_ee_pose":
            # frame = args.get("frame", "link0")
            pose = args.get("pose", None)
            if pose is None:
                self.get_logger().error("move_ee_pose missing pose")
                return False
            try:
                px = float(pose.get("x", 0.0))
                py = float(pose.get("y", 0.0))
                pz = float(pose.get("z", 0.0))
                blocked, reason = self._check_forbidden(frame, (px, py, pz), arm=arm, sample_from_current=True, samples=15)
                if blocked:
                    self.get_logger().error(f"[SAFETY] blocked move_ee_pose ({arm}): {reason}")
                    with self._st_lock:
                        self._last_error = f"[SAFETY] {reason}"
                        self._exec_state = "ERROR"
                        self._exec_stage = "ERROR"
                    return False
            except Exception as e:
                self.get_logger().warn(f"[SAFETY] check_forbidden failed (ignored): {e}")

            goal = MoveEePose.Goal()
            goal.target = to_pose_stamped(frame, pose)
            goal.speed_level = int(args.get("speed_level", 1))
            goal.planning_time_s = float(args.get("planning_time_s", 3.0))

            gh = ac_move.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, gh)
            goal_handle = gh.result()
            if not goal_handle.accepted:
                self.get_logger().error("move_ee_pose goal rejected")
                return False

            rf = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, rf)
            result = rf.result().result
            self.get_logger().info(f"move_ee_pose result: success={result.success} msg={result.message}")

            if (not bool(result.success)) and _is_ik_failed_msg(getattr(result, "message", "")):
                # ✅ IK 실패는 상위(run)에서 arm 교체 재시도를 하도록 예외로 전달
                raise IKFailed(arm=arm, tool="move_ee_pose", message=str(result.message))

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
            gh = ac_movej.send_goal_async(goal)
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
            goal.joint_name = gripper_joint
            goal.position = float(args["position"])
            goal.tolerance = float(args.get("tolerance", 0.01))
            goal.planning_time_s = float(args.get("planning_time_s", 2.0))

            gh = ac_set_gripper.send_goal_async(goal)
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
                "current_mode": self._current_mode,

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
    # try:
    #     exec_.spin()
    # finally:
    #     node.destroy_node()
    #     try:
    #         if rclpy.ok():          #  이미 shutdown 되었는지 체크
    #             rclpy.shutdown()
    #     except Exception:
    #         pass
    #     # rclpy.shutdown()

    try:
        exec_.spin()
    except KeyboardInterrupt:
        node.get_logger().info("SIGINT received, shutting down.")
    finally:
        exec_.remove_node(node)
        node.destroy_node()
        try:
            if rclpy.ok():          #  이미 shutdown 되었는지 체크
                rclpy.shutdown()
        except Exception:
            pass
        # rclpy.shutdown()


if __name__ == "__main__":
    main()