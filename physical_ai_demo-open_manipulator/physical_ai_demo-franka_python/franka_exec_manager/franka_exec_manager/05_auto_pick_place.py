#!/usr/bin/env python3
import os
import json
import re
import time
import math
import threading
from threading import Event
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.action import ActionClient

from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from sensor_msgs.msg import Image, CameraInfo, JointState
from geometry_msgs.msg import PoseStamped, PointStamped
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from franka_msgs.action import MoveEePose, OpenGripper, MoveJoints, SetGripperJoint

from tf2_ros import TransformException
import tf2_ros

try:
    from tf2_geometry_msgs import do_transform_point
except Exception:
    from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point


# OpenAI Responses API endpoint
OPENAI_URL = "https://api.openai.com/v1/responses"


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


def wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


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
        args.setdefault("speed_level", 1)
        args.setdefault("planning_time_s", 3.0)
    if tool == "open_gripper":
        args.setdefault("width_mm", 60.0)
    if tool == "set_gripper_joint":
        args.setdefault("joint_name", "rh_r1_joint")
        args.setdefault("tolerance", 0.01)
        args.setdefault("speed_level", 2)
        args.setdefault("planning_time_s", 2.0)
    if tool == "move_joints":
        args.setdefault("speed_level", 1)
        args.setdefault("planning_time_s", 3.0)
    return args


class OmyExecManager(Node):
    def __init__(self):
        super().__init__("franka_exec_manager")
        self.get_logger().info(f"EXECUTING FILE: {os.path.abspath(__file__)}")

        # UI error publish + auto-clear
        self._ui_error_pub = self.create_publisher(String, "/franka/ui_error", 10)
        self._ui_error_timer = None

        # Reentrant so callbacks + action completions can proceed while worker waits
        self._cbg = ReentrantCallbackGroup()

        # ---- Busy / worker thread control ----
        self._is_busy = False
        self._worker_thread: Optional[threading.Thread] = None
        self._worker_lock = threading.Lock()

        # ---- FP gating ----
        self._fp_yaw_for_cmd: Optional[float] = None
        self._fp_recv_ns_latest: Optional[int] = None
        self.declare_parameter("fp_wait_retries", 2)          # total attempts
        self.declare_parameter("fp_wait_retry_delay_s", 0.2)  # small pause before retry
        self.declare_parameter("fp_min_new_msgs", 1)          # 1 if FP is slow
        self._fp_wait_retries = int(self.get_parameter("fp_wait_retries").value)
        self._fp_wait_retry_delay_s = float(self.get_parameter("fp_wait_retry_delay_s").value)
        self._fp_min_new_msgs = int(self.get_parameter("fp_min_new_msgs").value)

        self.declare_parameter("fp_wait_timeout_s", 8.0)
        self._fp_wait_timeout_s = float(self.get_parameter("fp_wait_timeout_s").value)

        self._fp_pose_latest: Optional[PoseStamped] = None
        self._fp_pose_stamp_ns: Optional[int] = None
        self._fp_pose_recv_time: Optional[rclpy.time.Time] = None
        self._fp_pose_event = Event()

        # cache latest FP yaw (as published in fp pose)
        self._fp_yaw_latest: Optional[float] = None

        # ---- command topic ----
        self.declare_parameter("user_command_topic", "/franka/user_command")
        self._user_command_topic = str(self.get_parameter("user_command_topic").value)

        # ---- LLM command parsing (optional fallback) ----
        self.declare_parameter("llm_parse_enabled", True)
        self.declare_parameter("openai_model", "gpt-4o-mini")
        self.declare_parameter("llm_parse_timeout_s", 10.0)

        self._llm_parse_enabled = bool(self.get_parameter("llm_parse_enabled").value)
        self._openai_model = str(self.get_parameter("openai_model").value)
        self._llm_parse_timeout_s = float(self.get_parameter("llm_parse_timeout_s").value)

        self._openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if self._llm_parse_enabled and not self._openai_api_key:
            self.get_logger().warn("OPENAI_API_KEY is not set. LLM command parsing will be disabled.")
            self._llm_parse_enabled = False

        self._cmd_sub = self.create_subscription(
            String,
            self._user_command_topic,
            self._on_user_command,
            10,
            callback_group=self._cbg,
        )

        # ---- Topics ----
        self.declare_parameter("camera_image_topic", "/camera/camera/color/image_rect_raw")
        self.declare_parameter("detected_bboxes_topic", "/detected_bboxes")
        self.declare_parameter("foundationpose_pose_topic", "/foundationpose/pose")
        self.declare_parameter("depth_image_topic", "/camera/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("depth_info_topic", "/camera/camera/aligned_depth_to_color/camera_info")

        self._img_topic = str(self.get_parameter("camera_image_topic").value)
        self._det_topic = str(self.get_parameter("detected_bboxes_topic").value)
        self._fp_topic = str(self.get_parameter("foundationpose_pose_topic").value)
        self._depth_topic = str(self.get_parameter("depth_image_topic").value)
        self._depth_info_topic = str(self.get_parameter("depth_info_topic").value)

        # ---- Frames ----
        self.declare_parameter("base_frame", "link0")
        self._base_frame = str(self.get_parameter("base_frame").value)
        self.declare_parameter("ee_frame", "link6")
        self._ee_frame = str(self.get_parameter("ee_frame").value)

        # ---- Slot behavior ----
        # NOTE: to match your launch file naming, support both "default_slot_id" and "place_slot_id"
        self.declare_parameter("default_slot_id", 1)
        self.declare_parameter("place_slot_id", 1)  # alias
        self.declare_parameter("place_pre_lift_m", 0.10)
        self.declare_parameter("pick_pre_lift_m", 0.10)
        self.declare_parameter("pick_lower_m", 0.022)
        self.declare_parameter("place_raise_m", 0.015)
        self.declare_parameter("proceed_to_place_on_close_fail", True)

        # choose default_slot_id; if not set meaningfully, use place_slot_id
        try:
            ds = int(self.get_parameter("default_slot_id").value)
        except Exception:
            ds = 1
        try:
            ps = int(self.get_parameter("place_slot_id").value)
        except Exception:
            ps = 1
        self._default_slot_id = int(ds if ds is not None else ps)
        if self._default_slot_id <= 0:
            self._default_slot_id = int(ps if ps > 0 else 1)

        self._place_pre_lift_m = float(self.get_parameter("place_pre_lift_m").value)
        self._pick_pre_lift_m = float(self.get_parameter("pick_pre_lift_m").value)
        self._pick_lower_m = float(self.get_parameter("pick_lower_m").value)
        self._place_raise_m = float(self.get_parameter("place_raise_m").value)
        self._proceed_to_place_on_close_fail = bool(self.get_parameter("proceed_to_place_on_close_fail").value)

        # ---- Timing ----
        self.declare_parameter("tf_timeout_s", 0.15)
        self._tf_timeout_s = float(self.get_parameter("tf_timeout_s").value)

        self.declare_parameter("depth_fresh_timeout_s", 2.0)
        self._depth_fresh_timeout_s = float(self.get_parameter("depth_fresh_timeout_s").value)

        self.declare_parameter("det_fresh_timeout_s", 1.2)
        self.declare_parameter("det_min_conf", 0.01)
        self.declare_parameter("settle_after_yaw_s", 0.25)
        self._det_fresh_timeout_s = float(self.get_parameter("det_fresh_timeout_s").value)
        self._det_min_conf = float(self.get_parameter("det_min_conf").value)
        self._settle_after_yaw_s = float(self.get_parameter("settle_after_yaw_s").value)

        # depth sampling robustness
        self.declare_parameter("depth_patch_radius_px", 5)
        self.declare_parameter("depth_min_valid", 18)
        self.declare_parameter("depth_bbox_shrink", 0.45)
        self._depth_patch_radius_px = int(self.get_parameter("depth_patch_radius_px").value)
        self._depth_min_valid = int(self.get_parameter("depth_min_valid").value)
        self._depth_bbox_shrink = float(self.get_parameter("depth_bbox_shrink").value)

        # grasp point in bbox
        self.declare_parameter("grasp_v_ratio", 0.62)
        self._grasp_v_ratio = float(self.get_parameter("grasp_v_ratio").value)

        # base-frame grasp offset
        self.declare_parameter("grasp_base_x_offset_m", -0.002)
        self.declare_parameter("grasp_base_y_offset_m", 0.015)
        self._grasp_base_x_offset_m = float(self.get_parameter("grasp_base_x_offset_m").value)
        self._grasp_base_y_offset_m = float(self.get_parameter("grasp_base_y_offset_m").value)

        # yaw behavior
        self.declare_parameter("yaw_symmetry_deg", 90.0)
        self.declare_parameter("yaw_deadband_deg", 12.0)
        self.declare_parameter("yaw_max_delta_deg", 60.0)
        self.declare_parameter("require_fp_for_yaw", False)
        self._yaw_symmetry_deg = float(self.get_parameter("yaw_symmetry_deg").value)
        self._yaw_deadband_deg = float(self.get_parameter("yaw_deadband_deg").value)
        self._yaw_max_delta_deg = float(self.get_parameter("yaw_max_delta_deg").value)
        self._require_fp_for_yaw = bool(self.get_parameter("require_fp_for_yaw").value)

        self.declare_parameter("joint6_min_rad", -1000.0)
        self.declare_parameter("joint6_max_rad", 1000.0)
        self._j6_min = float(self.get_parameter("joint6_min_rad").value)
        self._j6_max = float(self.get_parameter("joint6_max_rad").value)

        # grasp-only FP yaw
        self.declare_parameter("use_fp_yaw_grasp_only", True)
        self._use_fp_yaw_grasp_only = bool(self.get_parameter("use_fp_yaw_grasp_only").value)

        # ---- caches ----
        self._last_depth_msg: Optional[Image] = None
        self._last_cam_info: Optional[CameraInfo] = None
        self._last_depth_stamp_ns: Optional[int] = None
        self._last_img_msg: Optional[Image] = None

        self._latest_detections: List[Dict[str, Any]] = []
        self._det_seq = 0
        self._last_det_stamp_ns: Optional[int] = None

        # ---- TF ----
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self, spin_thread=True)

        # ---- Subscriptions ----
        img_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, self._img_topic, self._on_image, img_qos, callback_group=self._cbg)
        self.create_subscription(CameraInfo, self._depth_info_topic, self._on_cam_info, 10, callback_group=self._cbg)
        self.create_subscription(Image, self._depth_topic, self._on_depth, img_qos, callback_group=self._cbg)
        self.create_subscription(Detection2DArray, self._det_topic, self._on_detected_bboxes, 10, callback_group=self._cbg)

        fp_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(PoseStamped, self._fp_topic, self._on_fp_pose, fp_qos, callback_group=self._cbg)

        # ---- FP target publisher (latched) ----
        self._fp_target_pub = None
        self._init_fp_target_pub()

        # ---- Action clients ----
        self._ac_move = ActionClient(self, MoveEePose, "/franka/move_ee_pose", callback_group=self._cbg)
        self._ac_open = ActionClient(self, OpenGripper, "/franka/open_gripper", callback_group=self._cbg)
        self._ac_movej = ActionClient(self, MoveJoints, "/franka/move_joints", callback_group=self._cbg)
        self._ac_set_gripper = ActionClient(self, SetGripperJoint, "/franka/set_gripper_joint", callback_group=self._cbg)

        self.get_logger().info("Waiting for action servers...")
        self._ac_move.wait_for_server()
        self._ac_open.wait_for_server()
        self._ac_movej.wait_for_server()
        self._ac_set_gripper.wait_for_server()
        self.get_logger().info("Action servers are ready.")

        # ---- Joint states ----
        self._last_js_map: Dict[str, float] = {}
        self._joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10, callback_group=self._cbg)

        # Known-good IK quaternion (downwards)
        self._q_down = quat_normalize_xyzw([0.492453, 0.492437, 0.507466, 0.507419])

        # ---- Joint presets ----
        self._home_joints = {
            "joint1": -0.2699326817682514,
            "joint2": 0.15615445051679613,
            "joint3": 1.0076575984921912,
            "joint4": 0.3785816647602141,
            "joint5": 1.5793770318271318,
            "joint6": 0.2681350480324479,
        }

        self._place_joints = {
            "joint1": 1.050165644231491,
            "joint2": 0.1014944007234648,
            "joint3": 1.2268730404609736,
            "joint4": 0.2270531250568856,
            "joint5": 1.5454976280196888,
            "joint6": -1.051879388392957,
        }

        self._place_slots_xyz: Dict[int, Dict[str, float]] = {
            1: {"x": 0.3787, "y": 0.1758, "z": 0.0257},
            2: {"x": 0.3808, "y": 0.2574, "z": 0.0248},
            3: {"x": 0.3783, "y": 0.3270, "z": 0.0217},
            4: {"x": 0.2986, "y": 0.1720, "z": 0.0215},
            5: {"x": 0.2998, "y": 0.2482, "z": 0.0303},
            6: {"x": 0.3017, "y": 0.3310, "z": 0.0356},
            7: {"x": 0.2235, "y": 0.1721, "z": 0.0204},
            8: {"x": 0.2215, "y": 0.2489, "z": 0.0315},
            9: {"x": 0.2208, "y": 0.3295, "z": 0.0383},
        }

    # ---------------------------
    # Worker-safe future waiting (NO spin_until_future_complete)
    # ---------------------------
    def _wait_future(self, fut, timeout_s: float):
        done = Event()

        def _done_cb(_):
            done.set()

        fut.add_done_callback(_done_cb)
        if not done.wait(timeout=float(timeout_s)):
            return None
        return fut.result()

    # ---------------------------
    # FP target publisher (latched)
    # ---------------------------
    def _init_fp_target_pub(self):
        if self._fp_target_pub is not None:
            return
        qos = QoSProfile(depth=1)
        qos.reliability = ReliabilityPolicy.RELIABLE
        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        qos.history = HistoryPolicy.KEEP_LAST
        self._fp_target_pub = self.create_publisher(String, "/fp/target_class", qos)
        self.get_logger().info("[FP_TARGET] publisher ready (TRANSIENT_LOCAL) on /fp/target_class")

    # ---------------------------
    # Callbacks
    # ---------------------------
    def _notify_slot_event(self, slot_id: int, ok: bool, reason: str = ""):
        try:
            url = "http://127.0.0.1:8000/api/slot_event"
            requests.post(url, json={"slot": int(slot_id), "ok": bool(ok), "reason": reason}, timeout=0.2)
        except Exception:
            pass

    def _publish_ui_error(self, msg: str, clear_after_s: float = 10.0):
        """Publish UI error and auto-clear it after N seconds."""
        try:
            m = String()
            m.data = str(msg)
            self._ui_error_pub.publish(m)

            if self._ui_error_timer is not None:
                self._ui_error_timer.cancel()
                self._ui_error_timer = None

            if msg:
                self._ui_error_timer = self.create_timer(clear_after_s, self._clear_ui_error_once)
        except Exception:
            pass

    def _clear_ui_error_once(self):
        try:
            m = String()
            m.data = ""
            self._ui_error_pub.publish(m)
            if self._ui_error_timer is not None:
                self._ui_error_timer.cancel()
                self._ui_error_timer = None
        except Exception:
            pass

    def _on_user_command(self, msg: String):
        text = (msg.data or "").strip()
        if not text:
            return

        with self._worker_lock:
            if self._is_busy:
                self.get_logger().warn(f"Ignoring command while busy: {text}")
                return
            self._is_busy = True

        expanded = self.expand_short_command(text)

        # Parse target early (for FP gating)
        target = ""
        try:
            parsed0 = self.parse_command_kr_simple(expanded)
            target = str(parsed0.get("target", "")).strip().lower()
        except Exception:
            target = ""

        self._worker_thread = threading.Thread(
            target=self._command_worker,
            args=(expanded, target),
            daemon=True,
        )
        self._worker_thread.start()

    def _on_fp_pose(self, msg: PoseStamped):
        now = self.get_clock().now()
        self._fp_pose_latest = msg
        self._fp_pose_stamp_ns = self._stamp_to_ns(msg.header.stamp)
        self._fp_pose_recv_time = now
        self._fp_recv_ns_latest = int(now.nanoseconds)
        self._fp_pose_event.set()

        q = msg.pose.orientation
        self._fp_yaw_latest = quat_to_yaw_xyzw(q.x, q.y, q.z, q.w)

    def _on_image(self, msg: Image):
        self._last_img_msg = msg

    def _on_detected_bboxes(self, msg: Detection2DArray):
        objs: List[Dict[str, Any]] = []
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0]
            label = str(hyp.hypothesis.class_id)
            conf = float(hyp.hypothesis.score)

            cx = float(det.bbox.center.position.x)
            cy = float(det.bbox.center.position.y)
            w = float(det.bbox.size_x)
            h = float(det.bbox.size_y)

            x1 = int(cx - 0.5 * w)
            y1 = int(cy - 0.5 * h)
            x2 = int(cx + 0.5 * w)
            y2 = int(cy + 0.5 * h)

            objs.append({"label": label, "confidence": conf, "bbox_xyxy": [x1, y1, x2, y2]})

        objs.sort(key=lambda o: float(o.get("confidence", 0.0)), reverse=True)
        self._latest_detections = objs
        self._det_seq += 1
        self._last_det_stamp_ns = self._stamp_to_ns(msg.header.stamp)

    def _on_depth(self, msg: Image):
        self._last_depth_msg = msg
        self._last_depth_stamp_ns = self._stamp_to_ns(msg.header.stamp)

    def _on_cam_info(self, msg: CameraInfo):
        self._last_cam_info = msg

    def _on_joint_states(self, msg: JointState):
        if msg.name and msg.position and len(msg.name) == len(msg.position):
            self._last_js_map = {n: float(p) for n, p in zip(msg.name, msg.position)}

    # ---------------------------
    # Worker body (runs in a thread)
    # ---------------------------
    def _command_worker(self, expanded: str, target: str):
        try:
            # 1) ALWAYS go home first
            self._go_home_only()

            # 2) Hard FP gate if target parsed
            if target and target != "unknown":
                self._fp_yaw_for_cmd = None  # frozen yaw for this command

                ok = False
                last_err = ""
                for attempt in range(1, self._fp_wait_retries + 1):
                    cmd_recv_ns = int(self.get_clock().now().nanoseconds)
                    self._fp_pose_event.clear()

                    self.get_logger().info(f"[CMD] (attempt {attempt}/{self._fp_wait_retries}) set FP target -> '{target}'")
                    self._fp_target_pub.publish(String(data=target))

                    fp_pose = self._wait_fresh_fp_pose(
                        cmd_recv_ns,
                        timeout_s=self._fp_wait_timeout_s,
                        min_new_msgs=self._fp_min_new_msgs,
                    )

                    if fp_pose is not None:
                        q = fp_pose.pose.orientation
                        self._fp_yaw_for_cmd = quat_to_yaw_xyzw(q.x, q.y, q.z, q.w)

                        self.get_logger().info(
                            f"[FP] fresh OK on attempt {attempt}: frame={fp_pose.header.frame_id} "
                            f"yaw_deg={math.degrees(self._fp_yaw_for_cmd):.1f}"
                        )
                        ok = True
                        break

                    last_err = f"no fresh /foundationpose/pose within {self._fp_wait_timeout_s:.1f}s"
                    self.get_logger().warn(f"[FP] attempt {attempt} failed: {last_err}")
                    time.sleep(float(self._fp_wait_retry_delay_s))

                if not ok:
                    self.get_logger().error(f"[FP] ABORT: {last_err} after {self._fp_wait_retries} attempts (target='{target}')")
                    self._publish_ui_error(
                        f'오류: "{target}" FoundationPose를 받지 못했습니다.\nError: no fresh FoundationPose for "{target}".'
                    )
                    return

            # 3) Run the main pipeline
            self.run(expanded)

        except Exception as e:
            self.get_logger().error(f"[WORKER] Exception: {e}")
        finally:
            with self._worker_lock:
                self._is_busy = False

    # ---------------------------
    # Home only (no perception)
    # ---------------------------
    def _go_home_only(self):
        self.get_logger().info("[HOME] Going home (pre-gate)...")
        self.dispatch(
            "move_joints",
            {
                "joint_names": list(self._joint_names),
                "joint_positions": [self._home_joints[n] for n in self._joint_names],
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        )
        time.sleep(0.25)

    # ---------------------------
    # FP wait (receive time must be after cmd_recv_ns)
    # ---------------------------
    def _wait_fresh_fp_pose(self, cmd_recv_ns: int, timeout_s: float, min_new_msgs: int = 2) -> Optional[PoseStamped]:
        """
        Wait until we have received at least `min_new_msgs` FP pose messages AFTER cmd_recv_ns,
        using LOCAL receive time (same clock domain as cmd).
        """
        deadline = time.time() + float(timeout_s)
        new_count = 0
        last_seen_recv_ns = None

        while time.time() < deadline:
            recv_ns = int(self._fp_recv_ns_latest or 0)
            if recv_ns > cmd_recv_ns:
                if last_seen_recv_ns is None or recv_ns != last_seen_recv_ns:
                    new_count += 1
                    last_seen_recv_ns = recv_ns

                if new_count >= int(min_new_msgs) and self._fp_pose_latest is not None:
                    return self._fp_pose_latest

            time.sleep(0.01)

        return None

    # ---------------------------
    # Utility
    # ---------------------------
    def _stamp_to_ns(self, stamp) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _wait_for_depth_and_info(self, timeout_s: float = 2.0) -> bool:
        t0 = time.time()
        while (self._last_depth_msg is None or self._last_cam_info is None) and (time.time() - t0) < timeout_s:
            time.sleep(0.02)
        return (self._last_depth_msg is not None) and (self._last_cam_info is not None)

    def _get_current_joint_positions(self) -> List[float]:
        out = []
        for jn in self._joint_names:
            if jn in self._last_js_map:
                out.append(float(self._last_js_map[jn]))
            else:
                out.append(float(self._home_joints.get(jn, 0.0)))
        return out

    def _get_ee_quat_in_base(self) -> Optional[Dict[str, float]]:
        """
        Read current EE quaternion from TF: base_frame -> ee_frame.
        Used to "hold" orientation so it doesn't revert.
        """
        timeout = Duration(seconds=float(self._tf_timeout_s))
        now = self.get_clock().now().to_msg()
        stamp_time = Time.from_msg(now)
        try:
            if not self._tf_buffer.can_transform(self._base_frame, self._ee_frame, stamp_time, timeout=timeout):
                tf = self._tf_buffer.lookup_transform(self._base_frame, self._ee_frame, Time(), timeout=timeout)
            else:
                tf = self._tf_buffer.lookup_transform(self._base_frame, self._ee_frame, stamp_time, timeout=timeout)

            q = tf.transform.rotation
            return {"qx": float(q.x), "qy": float(q.y), "qz": float(q.z), "qw": float(q.w)}
        except Exception as e:
            self.get_logger().warn(f"[TF] failed to get ee quat {self._base_frame}->{self._ee_frame}: {e}")
            return None

    # ---------------------------
    # FP yaw -> joint6 target (GRASP ONLY)
    # ---------------------------
    def _compute_fp_yaw_delta_rad(self) -> Optional[float]:
        """
        Returns a yaw delta (rad) to add to joint6 for GRASP phase.
        If require_fp_for_yaw=True and FP yaw is missing -> returns None.
        """
        if not self._use_fp_yaw_grasp_only:
            return 0.0

        if self._fp_yaw_latest is None:
            if self._require_fp_for_yaw:
                return None
            return 0.0

        yaw_src = self._fp_yaw_for_cmd if self._fp_yaw_for_cmd is not None else self._fp_yaw_latest
        if yaw_src is None:
            if self._require_fp_for_yaw:
                return None
            return 0.0

        yaw = float(yaw_src)
        yaw = wrap_pi(yaw)

        # deadband
        if abs(math.degrees(yaw)) < float(self._yaw_deadband_deg):
            yaw = 0.0

        # symmetry snapping
        sym = float(self._yaw_symmetry_deg)
        if sym > 1e-3:
            step = math.radians(sym)
            yaw = wrap_pi(round(yaw / step) * step)

        # clamp max delta
        maxd = math.radians(float(self._yaw_max_delta_deg))
        yaw = max(-maxd, min(maxd, yaw))

        return float(yaw)

    def _set_joint6(self, j6_target: float, speed_level: int = 1, planning_time_s: float = 3.0) -> bool:
        j6_target = float(max(self._j6_min, min(self._j6_max, j6_target)))

        cur = self._get_current_joint_positions()
        for i, jn in enumerate(self._joint_names):
            if jn == "joint6":
                cur[i] = float(j6_target)

        ok = self.dispatch(
            "move_joints",
            {
                "joint_names": list(self._joint_names),
                "joint_positions": cur,
                "speed_level": int(speed_level),
                "planning_time_s": float(planning_time_s),
            },
        )
        time.sleep(float(self._settle_after_yaw_s))
        return bool(ok)

    # ---------------------------
    # Parsing
    # ---------------------------
    def parse_command_kr_simple(self, user_command: str) -> Dict[str, Any]:
        s = (user_command or "").strip().lower()

        if ("빨강" in s) or ("빨간" in s) or ("red" in s):
            target = "red"
        elif ("파랑" in s) or ("파란" in s) or ("blue" in s):
            target = "blue"
        elif ("초록" in s) or ("green" in s):
            target = "green"
        elif ("노랑" in s) or ("노란" in s) or ("yellow" in s):
            target = "yellow"
        elif ("검정" in s) or ("검은" in s) or ("블랙" in s) or ("black" in s):
            target = "black"
        else:
            target = "unknown"

        slot_id: Optional[int] = None
        matched_by = "none"

        m = re.findall(r"(?:슬롯|slot)\s*([1-9])", s)
        if m:
            slot_id = int(m[-1])
            matched_by = "slot_keyword"

        if slot_id is None:
            m = re.findall(r"([1-9])\s*(?:번|칸)", s)
            if m:
                slot_id = int(m[-1])
                matched_by = "num_suffix"

        if slot_id is None:
            m = re.findall(r"(?<!\d)([1-9])(?!\d)", s)
            if m:
                slot_id = int(m[-1])
                matched_by = "standalone_digit"

        if slot_id is None:
            slot_id = int(self._default_slot_id)
            matched_by = "default"

        if slot_id not in self._place_slots_xyz:
            self.get_logger().warn(
                f"Requested slot {slot_id} not in slot library -> using default {self._default_slot_id}"
            )
            slot_id = int(self._default_slot_id)
            matched_by = "default_fallback"

        self.get_logger().info(
            f"[PARSE] raw='{user_command}' -> target={target}, slot_id={slot_id} (matched_by={matched_by})"
        )
        return {"target": target, "slot_id": slot_id}

    def _parse_command_openai(self, user_command: str) -> Optional[Dict[str, Any]]:
        """
        Use OpenAI Responses API to robustly parse {target, slot_id} from free-form user text.

        Expected JSON:
          {"target":"red|green|blue|yellow|black|unknown", "slot_id": 0..9}
        """
        if not self._llm_parse_enabled:
            return None
        if not self._openai_api_key:
            return None

        prompt = f"""You are a command parser for a robot pick-and-place demo.
Extract the target block color and destination slot number from the user command.

Return ONLY valid JSON with this schema:
{{"target":"red|green|blue|yellow|black|unknown","slot_id":1}}

Rules:
- If the color is not clearly specified, use target=unknown.
- slot_id must be an integer from 1 to 9. If missing/ambiguous, use slot_id=0.
- Accept Korean and English color words.

Examples:
- "빨간 2번" -> {{"target":"red","slot_id":2}}
- "파란 블록을 7번에" -> {{"target":"blue","slot_id":7}}
- "2번에 옮겨줘" -> {{"target":"unknown","slot_id":2}}
- "빨강" -> {{"target":"red","slot_id":0}}

User command: {user_command}
"""

        payload = {
            "model": self._openai_model,
            "reasoning": {"effort": "minimal"},
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        }
        headers = {
            "Authorization": f"Bearer {self._openai_api_key}",
            "Content-Type": "application/json",
        }

        try:
            r = requests.post(
                OPENAI_URL,
                headers=headers,
                json=payload,
                timeout=float(self._llm_parse_timeout_s),
            )
            r.raise_for_status()
            j = r.json()
            txt = j.get("output_text", "") or ""

            # sometimes the model returns extra whitespace; keep it robust
            txt = txt.strip()
            out = json.loads(txt)
        except Exception as e:
            self.get_logger().warn(f"[LLM_PARSE] failed: {e}")
            return None

        target = str(out.get("target", "unknown")).strip().lower()
        slot_id = out.get("slot_id", 0)

        allowed = {"red", "green", "blue", "yellow", "black", "unknown"}
        if target not in allowed:
            target = "unknown"

        try:
            slot_id = int(slot_id)
        except Exception:
            slot_id = 0

        return {"target": target, "slot_id": slot_id}

    def parse_command(self, user_command: str) -> Dict[str, Any]:
        """
        Primary command parser:
        1) deterministic Korean/regex parser (fast)
        2) LLM fallback if target=unknown or slot looks missing/invalid
        """
        cmd = self.parse_command_kr_simple(user_command)
        target = str(cmd.get("target", "unknown")).strip().lower()
        slot_id = int(cmd.get("slot_id", self._default_slot_id))

        need_llm = (target == "unknown") or (slot_id not in self._place_slots_xyz)

        if need_llm:
            llm_cmd = self._parse_command_openai(user_command)
            if llm_cmd is not None:
                llm_target = str(llm_cmd.get("target", "unknown")).strip().lower()
                llm_slot = int(llm_cmd.get("slot_id", 0))

                if llm_target != "unknown":
                    target = llm_target
                if llm_slot in self._place_slots_xyz:
                    slot_id = llm_slot

                self.get_logger().info(
                    f"[LLM_PARSE] raw='{user_command}' -> target={target}, slot_id={slot_id}"
                )

        if slot_id not in self._place_slots_xyz:
            slot_id = int(self._default_slot_id)

        return {"target": target, "slot_id": slot_id}

    def expand_short_command(self, cmd: str) -> str:
        s = (cmd or "").strip().lower()
        if ("블록" in s) or ("집어" in s) or ("pick" in s) or ("place" in s):
            return cmd

        has_slot = bool(
            re.search(r"(?:슬롯|slot)\s*([1-9])", s)
            or re.search(r"([1-9])\s*(?:번|칸)", s)
        )

        if "red" in s or "빨강" in s or "빨간" in s:
            color_kr = "빨간"
        elif "blue" in s or "파랑" in s or "파란" in s:
            color_kr = "파란"
        elif "green" in s or "초록" in s:
            color_kr = "초록"
        elif "yellow" in s or "노랑" in s or "노란" in s:
            color_kr = "노란"
        elif "black" in s or "검정" in s or "검은" in s or "블랙" in s:
            color_kr = "검은"
        else:
            return cmd

        if not has_slot:
            return f"{color_kr} 블록을 집어서 슬롯 {self._default_slot_id}번에 내려놔"
        return f"{color_kr} 블록을 집어서 {cmd}"

    # ---------------------------
    # Depth helpers
    # ---------------------------
    def _imgmsg_to_cv2_passthrough(self, msg: Image) -> np.ndarray:
        h, w = msg.height, msg.width
        if msg.encoding == "16UC1":
            return np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w)
        if msg.encoding == "32FC1":
            return np.frombuffer(msg.data, dtype=np.float32).reshape(h, w)
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w)

    def _depth_to_meters(self, depth_img: np.ndarray, encoding: str) -> np.ndarray:
        if encoding == "16UC1":
            return depth_img.astype(np.float32) * 0.001
        return depth_img.astype(np.float32)

    def _median_depth_in_patch(
        self,
        depth_m: np.ndarray,
        u: int,
        v: int,
        radius_px: int,
        z_min: float,
        z_max: float,
        min_valid: int,
    ):
        h, w = depth_m.shape[:2]
        u = int(max(0, min(w - 1, u)))
        v = int(max(0, min(h - 1, v)))

        x1 = max(0, u - radius_px)
        x2 = min(w, u + radius_px + 1)
        y1 = max(0, v - radius_px)
        y2 = min(h, v + radius_px + 1)

        patch = depth_m[y1:y2, x1:x2]
        valid = patch[np.isfinite(patch) & (patch > z_min) & (patch < z_max)]
        if valid.size < min_valid:
            return None, int(valid.size)
        return float(np.median(valid)), int(valid.size)

    def _median_depth_in_bbox(
        self,
        depth_m: np.ndarray,
        bbox_xyxy: List[int],
        shrink: float,
        z_min: float,
        z_max: float,
        min_valid: int,
    ):
        h, w = depth_m.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        x1 = int(max(0, min(w - 1, x1)))
        x2 = int(max(0, min(w, x2)))
        y1 = int(max(0, min(h - 1, y1)))
        y2 = int(max(0, min(h, y2)))
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            return None, 0

        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        hw = 0.5 * (x2 - x1) * (1.0 - shrink)
        hh = 0.5 * (y2 - y1) * (1.0 - shrink)
        sx1 = int(max(0, cx - hw))
        sx2 = int(min(w, cx + hw))
        sy1 = int(max(0, cy - hh))
        sy2 = int(min(h, cy + hh))
        if sx2 <= sx1 + 2 or sy2 <= sy1 + 2:
            return None, 0

        roi = depth_m[sy1:sy2, sx1:sx2]
        valid = roi[np.isfinite(roi) & (roi > z_min) & (roi < z_max)]
        if valid.size < min_valid:
            return None, int(valid.size)
        return float(np.median(valid)), int(valid.size)

    def _pick_uv_from_bbox(self, bbox_xyxy: List[int]) -> Tuple[int, int]:
        x1, y1, x2, y2 = bbox_xyxy
        u = int(0.5 * (x1 + x2))
        v = int(y1 + self._grasp_v_ratio * (y2 - y1))
        return u, v

    def _robust_depth_from_bbox(self, depth_m: np.ndarray, bbox_xyxy: List[int]) -> Optional[Tuple[float, int, int, str]]:
        x1, y1, x2, y2 = bbox_xyxy
        u0, v0 = self._pick_uv_from_bbox(bbox_xyxy)

        du = max(2, int(0.10 * max(1, (x2 - x1))))
        dv = max(2, int(0.10 * max(1, (y2 - y1))))

        candidates = [
            (u0, v0),
            (u0 - du, v0),
            (u0 + du, v0),
            (u0, v0 - dv),
            (u0, v0 + dv),
        ]

        best = None
        for (u, v) in candidates:
            Z, nvalid = self._median_depth_in_patch(
                depth_m,
                u,
                v,
                radius_px=self._depth_patch_radius_px,
                z_min=0.05,
                z_max=3.0,
                min_valid=self._depth_min_valid,
            )
            if Z is None:
                continue
            item = (nvalid, float(Z), int(u), int(v))
            if best is None or item[0] > best[0]:
                best = item

        if best is not None:
            nvalid, Z, u, v = best
            return float(Z), int(u), int(v), f"patch(best_valid={nvalid})"

        Z2, n2 = self._median_depth_in_bbox(
            depth_m,
            bbox_xyxy,
            shrink=self._depth_bbox_shrink,
            z_min=0.05,
            z_max=3.0,
            min_valid=max(self._depth_min_valid, 25),
        )
        if Z2 is None:
            return None
        return float(Z2), int(u0), int(v0), f"bbox_roi(valid={n2})"

    def bbox_to_base_xyz(self, bbox_xyxy: List[int]) -> Optional[Tuple[float, float, float, Dict[str, Any]]]:
        if self._last_depth_msg is None or self._last_cam_info is None:
            return None

        depth_cv = self._imgmsg_to_cv2_passthrough(self._last_depth_msg)
        depth_m = self._depth_to_meters(depth_cv, self._last_depth_msg.encoding)

        rz = self._robust_depth_from_bbox(depth_m, bbox_xyxy)
        if rz is None:
            return None
        Z, u_used, v_used, method = rz

        K = self._last_cam_info.k
        fx, fy, cx, cy = K[0], K[4], K[2], K[5]
        if fx == 0.0 or fy == 0.0:
            return None

        # mapping (your convention)
        Yc = - (u_used - cx) / fx * Z
        Xc = (v_used - cy) / fy * Z
        Zc = Z

        ps = PointStamped()
        ps.header = self._last_depth_msg.header
        ps.point.x = float(Xc)
        ps.point.y = float(Yc)
        ps.point.z = float(Zc)

        timeout = Duration(seconds=float(self._tf_timeout_s))
        stamp_time = Time.from_msg(ps.header.stamp)

        try:
            if self._tf_buffer.can_transform(self._base_frame, ps.header.frame_id, stamp_time, timeout=timeout):
                tf = self._tf_buffer.lookup_transform(self._base_frame, ps.header.frame_id, stamp_time, timeout=timeout)
                out = do_transform_point(ps, tf)
                meta = {
                    "u": u_used,
                    "v": v_used,
                    "Z_cam": float(Z),
                    "method": method,
                    "depth_stamp_ns": int(self._stamp_to_ns(ps.header.stamp)),
                    "depth_frame": str(ps.header.frame_id),
                    "tf_mode": "stamped",
                }
                return (float(out.point.x), float(out.point.y), float(out.point.z), meta)
        except TransformException as e:
            self.get_logger().warn(f"TF stamped failed {ps.header.frame_id}->{self._base_frame}: {e}")
            return None

        return None

    # ---------------------------
    # Objects
    # ---------------------------
    def list_objects(self, max_items=10, min_confidence=0.01):
        out = []
        for o in self._latest_detections:
            if o.get("confidence", 0.0) < min_confidence:
                continue
            o2 = dict(o)
            bbox = o2.get("bbox_xyxy")
            if bbox is not None:
                r = self.bbox_to_base_xyz(bbox)
                if r is not None:
                    x, y, z, meta = r
                    o2["pose"] = {"frame": self._base_frame, "x": x, "y": y, "z": z}
                    o2["meta"] = meta
            out.append(o2)
            if len(out) >= max_items:
                break
        self.get_logger().info(f"list_objects -> {out}")
        return out

    # ---------------------------
    # Base offset
    # ---------------------------
    def _apply_grasp_offset_in_base(self, x: float, y: float) -> Tuple[float, float]:
        x_cmd = float(x + self._grasp_base_x_offset_m)
        y_cmd = float(y + self._grasp_base_y_offset_m)
        self.get_logger().info(
            f"[BASE_OFFSET] base_offset=(x={self._grasp_base_x_offset_m*1000:.1f}mm, y={self._grasp_base_y_offset_m*1000:.1f}mm) "
            f"cmd_xy=({x_cmd:.4f},{y_cmd:.4f}) from ({x:.4f},{y:.4f})"
        )
        return x_cmd, y_cmd

    # ---------------------------
    # Main run
    # ---------------------------
    def run(self, user_command: str):
        self.get_logger().info("[RUN] start")

        ok = self._wait_for_depth_and_info(timeout_s=2.0)
        if not ok:
            self.get_logger().error("[RUN] no depth/info -> abort")
            self._publish_ui_error("오류: depth/camera_info를 받지 못했습니다.\nError: missing depth/camera_info.")
            return

        objs = self.list_objects(max_items=10, min_confidence=0.01)

        cmd = self.parse_command(user_command)
        target = cmd["target"]
        slot_id = int(cmd["slot_id"])

        if target == "unknown":
            self.get_logger().error("Target is unknown (no color keyword found in command).")
            self._publish_ui_error('오류: 명령에서 색상을 찾지 못했습니다.\nError: command has no target color (red/blue/green/yellow/black).')
            return

        summary = [(o.get("label"), ("pose" in o)) for o in objs]
        self.get_logger().info(f"Detections summary (label, has_pose): {summary}")
        self.get_logger().info(f"Parsed command: target={target}, slot_id={slot_id}")

        cand = [o for o in objs if o.get("label") == target and "pose" in o]
        if not cand:
            self.get_logger().error(f"No target block found with pose: {target}.")
            self._publish_ui_error(f'오류: "{target}" 객체가 감지되지 않았습니다.\nError: no "{target}" detected.')
            return

        obj = cand[0]
        ok = self._execute_pick_and_place_to_slot(obj, slot_id, target)
        if ok:
            self._notify_slot_event(slot_id, True, "placed")

        self.get_logger().info("Plan finished. Returning home (done)...")
        self.dispatch(
            "move_joints",
            {
                "joint_names": list(self._joint_names),
                "joint_positions": [self._home_joints[n] for n in self._joint_names],
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        )

    # ---------------------------
    # Pick + place (FP yaw used ONLY for grasp; then restore joint6 for placing)
    # ---------------------------
    def _execute_pick_and_place_to_slot(self, obj: dict, slot_id: int, target_label: str) -> bool:
        if slot_id not in self._place_slots_xyz:
            self.get_logger().error(f"[PLACE] slot_id={slot_id} not in slot library -> abort")
            self._publish_ui_error(f"오류: 슬롯 {slot_id}가 유효하지 않습니다.\nError: invalid slot {slot_id}.")
            return False

        bbox0 = obj.get("bbox_xyxy", None)
        p = obj.get("pose", None)
        if bbox0 is None or p is None:
            self.get_logger().error("[PICK] Object missing bbox or pose -> abort")
            self._publish_ui_error("오류: bbox/pose가 없습니다.\nError: missing bbox/pose.")
            return False

        x, y, z = float(p["x"]), float(p["y"]), float(p["z"])
        self.get_logger().info(f"[PICK] target={target_label} xyz=({x:.4f},{y:.4f},{z:.4f}) slot_id={slot_id}")

        # ---------------- PICK ----------------
        z_pre = z + float(self._pick_pre_lift_m)

        if not self.dispatch("open_gripper", {"width_mm": 60.0}):
            self.get_logger().error("[PICK] open_gripper failed")
            return False

        # 1) pre-grasp with vanilla q_down
        if not self.dispatch(
            "move_ee_pose",
            {
                "frame": self._base_frame,
                "pose": {
                    "x": x,
                    "y": y,
                    "z": z_pre,
                    "qx": float(self._q_down[0]),
                    "qy": float(self._q_down[1]),
                    "qz": float(self._q_down[2]),
                    "qw": float(self._q_down[3]),
                },
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        ):
            self.get_logger().error("[PICK] pre-grasp move failed")
            return False

        # 2) Save original wrist yaw (joint6) and quat to use for PLACE
        j6_before = float(self._last_js_map.get("joint6", self._home_joints["joint6"]))
        q_place_hold = self._get_ee_quat_in_base() or {
            "qx": float(self._q_down[0]),
            "qy": float(self._q_down[1]),
            "qz": float(self._q_down[2]),
            "qw": float(self._q_down[3]),
        }

        # 3) Apply FP yaw for GRASP ONLY (joint6 += delta), then hold quat from TF
        yaw_delta = self._compute_fp_yaw_delta_rad()
        if yaw_delta is None:
            self.get_logger().error("[YAW] require_fp_for_yaw=True but no FP yaw available -> abort")
            self._publish_ui_error("오류: FP yaw가 없습니다.\nError: missing FP yaw.")
            return False

        if abs(float(yaw_delta)) > 1e-6:
            j6_grasp = float(j6_before + float(yaw_delta))
            self.get_logger().info(
                f"[YAW] grasp-only: j6_before={math.degrees(j6_before):.1f}deg "
                f"+ delta={math.degrees(yaw_delta):.1f}deg -> j6_grasp={math.degrees(j6_grasp):.1f}deg"
            )
            if not self._set_joint6(j6_grasp, speed_level=1, planning_time_s=2.5):
                self.get_logger().warn("[YAW] joint6 rotate failed -> continuing without yaw change")
        else:
            self.get_logger().info("[YAW] yaw delta ~0 -> no wrist rotation for grasp")

        q_grasp_hold = self._get_ee_quat_in_base() or q_place_hold

        # 4) Descend / close / lift using GRASP orientation hold
        x_cmd, y_cmd = self._apply_grasp_offset_in_base(x, y)
        z_grasp = z - float(self._pick_lower_m)

        if not self.dispatch(
            "set_gripper_joint",
            {
                "joint_name": "rh_r1_joint",
                "position": 0.6,
                "tolerance": 0.01,
                "speed_level": 2,
                "planning_time_s": 2.0,
            },
        ):
            if self._proceed_to_place_on_close_fail:
                self.get_logger().warn("[PICK] close action reported failure, but proceeding to PLACE anyway.")
            else:
                self.get_logger().error("[PICK] close failed")
                return False

        if not self.dispatch(
            "move_ee_pose",
            {
                "frame": self._base_frame,
                "pose": {"x": x_cmd, "y": y_cmd, "z": z_grasp, **q_grasp_hold},
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        ):
            self.get_logger().error("[PICK] descend failed")
            return False

        if not self.dispatch(
            "set_gripper_joint",
            {
                "joint_name": "rh_r1_joint",
                "position": 0.81,
                "tolerance": 0.01,
                "speed_level": 2,
                "planning_time_s": 2.0,
            },
        ):
            if self._proceed_to_place_on_close_fail:
                self.get_logger().warn("[PICK] close action reported failure, but proceeding to PLACE anyway.")
            else:
                self.get_logger().error("[PICK] close failed")
                return False

        if not self.dispatch(
            "move_ee_pose",
            {
                "frame": self._base_frame,
                "pose": {"x": x_cmd, "y": y_cmd, "z": z_pre, **q_grasp_hold},
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        ):
            self.get_logger().error("[PICK] lift failed")
            return False

        # 5) Restore original wrist yaw for PLACE (joint6 back to j6_before), and refresh hold quat
        if abs(float(yaw_delta)) > 1e-6:
            self.get_logger().info(f"[YAW] restore for place: joint6 -> {math.degrees(j6_before):.1f}deg")
            self._set_joint6(j6_before, speed_level=1, planning_time_s=2.5)
            q_place_hold = self._get_ee_quat_in_base() or q_place_hold

        # ---------------- PLACE POSTURE ----------------
        self.get_logger().info(f"[PLACE] moving to place posture joints, then slot {slot_id}")

        ok_place_posture = self.dispatch(
            "move_joints",
            {
                "joint_names": list(self._joint_names),
                "joint_positions": [self._place_joints[n] for n in self._joint_names],
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        )
        if not ok_place_posture:
            self.get_logger().warn("[PLACE] move_joints to place posture FAILED -> will still try direct slot XYZ.")

        time.sleep(0.25)

        # ---------------- SLOT XYZ ----------------
        # ---------------- SLOT XYZ ----------------
        s = self._place_slots_xyz[int(slot_id)]
        sx, sy, sz = float(s["x"]), float(s["y"]), float(s["z"])
        z_slot_pre = sz + float(self._place_pre_lift_m)
        z_slot_place = sz + float(self._place_raise_m)

        # NEW: lift a bit after partial-open before you fully open
        lift_after_partial_open_m = 0.05
        z_slot_lift = z_slot_place + lift_after_partial_open_m

        self.get_logger().info(
            f"[PLACE] slot={slot_id} target xyz=({sx:.4f},{sy:.4f},{sz:.4f}) "
            f"pre_z={z_slot_pre:.4f} place_z={z_slot_place:.4f} lift_z={z_slot_lift:.4f}"
        )

        # 1) Move above slot
        if not self.dispatch(
            "move_ee_pose",
            {
                "frame": self._base_frame,
                "pose": {"x": sx, "y": sy, "z": z_slot_pre, **q_place_hold},
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        ):
            self.get_logger().error("[PLACE] move to slot PRE failed")
            return False

        # 2) Lower to place height
        if not self.dispatch(
            "move_ee_pose",
            {
                "frame": self._base_frame,
                "pose": {"x": sx, "y": sy, "z": z_slot_place, **q_place_hold},
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        ):
            self.get_logger().error("[PLACE] move to slot PLACE failed")
            return False

        # 3) Partial open at the slot (release without swinging wide)
        if not self.dispatch(
            "set_gripper_joint",
            {
                "joint_name": "rh_r1_joint",
                "position": 0.6,          # partial open
                "tolerance": 0.01,
                "speed_level": 2,
                "planning_time_s": 2.0,
            },
        ):
            if self._proceed_to_place_on_close_fail:
                self.get_logger().warn("[PLACE] partial open (0.6) failed, proceeding anyway.")
            else:
                self.get_logger().error("[PLACE] partial open (0.6) failed")
                return False

        time.sleep(0.15)

        # 4) Lift up 5cm (now there is space to fully open safely)
        if not self.dispatch(
            "move_ee_pose",
            {
                "frame": self._base_frame,
                "pose": {"x": sx, "y": sy, "z": z_slot_lift, **q_place_hold},
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        ):
            self.get_logger().error("[PLACE] lift-after-partial-open failed")
            return False

        # 5) Retract to pre height (this is your "near home / safe" position)
        #    If you want "even nearer home", keep this AND also open after move_joints(home) in run().
        if not self.dispatch(
            "move_ee_pose",
            {
                "frame": self._base_frame,
                "pose": {"x": sx, "y": sy, "z": z_slot_pre, **q_place_hold},
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        ):
            self.get_logger().error("[PLACE] retract to PRE failed")
            return False

        # 6) Fully open only at the safe height (near leaving / near home)
        if not self.dispatch("open_gripper", {"width_mm": 60.0}):
            self.get_logger().error("[PLACE] open_gripper failed")
            return False

        return True


    # ---------------------------
    # Dispatch (NO spin_until_future_complete)
    # ---------------------------
    def dispatch(self, tool: str, args: dict) -> bool:
        args = normalize_step(tool, args)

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

            gh_fut = self._ac_move.send_goal_async(goal)
            gh = self._wait_future(gh_fut, timeout_s=10.0)
            if gh is None or not gh.accepted:
                self.get_logger().error("move_ee_pose goal rejected/timeout")
                return False

            res_fut = gh.get_result_async()
            res = self._wait_future(res_fut, timeout_s=max(5.0, float(goal.planning_time_s) + 10.0))
            if res is None:
                self.get_logger().error("move_ee_pose result timeout")
                return False
            result = res.result
            self.get_logger().info(f"move_ee_pose result: success={result.success} msg={result.message}")
            return bool(result.success)

        if tool == "open_gripper":
            goal = OpenGripper.Goal()
            goal.width_mm = float(args.get("width_mm", 60.0))
            gh_fut = self._ac_open.send_goal_async(goal)
            gh = self._wait_future(gh_fut, timeout_s=5.0)
            if gh is None or not gh.accepted:
                self.get_logger().error("open_gripper rejected/timeout")
                return False
            res = self._wait_future(gh.get_result_async(), timeout_s=5.0)
            if res is None:
                self.get_logger().error("open_gripper result timeout")
                return False
            result = res.result
            self.get_logger().info(f"open_gripper result: success={result.success} msg={result.message}")
            return bool(result.success)

        if tool == "move_joints":
            goal = MoveJoints.Goal()
            goal.joint_names = list(args["joint_names"])
            goal.joint_positions = [float(x) for x in args["joint_positions"]]
            goal.speed_level = int(args.get("speed_level", 1))
            goal.planning_time_s = float(args.get("planning_time_s", 3.0))

            gh_fut = self._ac_movej.send_goal_async(goal)
            gh = self._wait_future(gh_fut, timeout_s=10.0)
            if gh is None or not gh.accepted:
                self.get_logger().error("move_joints rejected/timeout")
                return False
            res = self._wait_future(gh.get_result_async(), timeout_s=max(5.0, float(goal.planning_time_s) + 10.0))
            if res is None:
                self.get_logger().error("move_joints result timeout")
                return False
            result = res.result
            self.get_logger().info(f"move_joints result: success={result.success} msg={result.message}")
            return bool(result.success)

        if tool == "set_gripper_joint":
            goal = SetGripperJoint.Goal()
            goal.joint_name = str(args.get("joint_name", "rh_r1_joint"))
            goal.position = float(args["position"])
            goal.tolerance = float(args.get("tolerance", 0.01))
            goal.planning_time_s = float(args.get("planning_time_s", 2.0))

            gh_fut = self._ac_set_gripper.send_goal_async(goal)
            gh = self._wait_future(gh_fut, timeout_s=5.0)
            if gh is None or not gh.accepted:
                self.get_logger().error("set_gripper_joint rejected/timeout")
                return False
            res = self._wait_future(gh.get_result_async(), timeout_s=5.0)
            if res is None:
                self.get_logger().error("set_gripper_joint result timeout")
                return False
            result = res.result
            self.get_logger().info(f"set_gripper_joint result: success={result.success} msg={result.message}")
            return bool(result.success)

        self.get_logger().warn(f"Unsupported tool: {tool} (skipped)")
        return True


def main():
    rclpy.init()
    node = OmyExecManager()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
