#!/usr/bin/env python3
import json
import time
import math
import re
import os
from typing import Any, Dict, List, Optional
from threading import Event

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image, CameraInfo, JointState
from geometry_msgs.msg import PoseStamped, PointStamped
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from franka_msgs.action import MoveEePose, OpenGripper, CloseGripper, MoveJoints, SetGripperJoint

import numpy as np
from cv_bridge import CvBridge
import tf2_ros
from tf2_ros import TransformException

try:
    from tf2_geometry_msgs import do_transform_point
except Exception:
    from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point

try:
    from tf2_geometry_msgs import do_transform_pose_stamped
except Exception:
    from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_pose_stamped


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

        # ---- Params ----
        self.declare_parameter("startup_command", "")

        self.declare_parameter("camera_image_topic", "/camera/color/image_raw")
        self.declare_parameter("detected_bboxes_topic", "/detected_bboxes")
        self.declare_parameter("foundationpose_pose_topic", "/foundationpose/pose")

        self.declare_parameter("depth_image_topic", "/camera/camera/depth/image_rect_raw")
        self.declare_parameter("depth_info_topic", "/camera/camera/depth/camera_info")

        self.declare_parameter("base_frame", "link0")
        self._base_frame = str(self.get_parameter("base_frame").value)

        self.declare_parameter("ee_frame", "link6")
        self._ee_frame = str(self.get_parameter("ee_frame").value)

        # ---- Yaw behavior ----
        self.declare_parameter("yaw_symmetry_deg", 90.0)      # cube symmetry
        self.declare_parameter("yaw_deadband_deg", 12.0)      # ignore tiny yaw
        self.declare_parameter("yaw_max_delta_deg", 60.0)     # protect joint
        self.declare_parameter("require_fp_for_yaw", False)

        #grasp z
        self.declare_parameter("grasp_z_offset_m", -0.01)
        self._grasp_z_offset_m = float(self.get_parameter("grasp_z_offset_m").value)

        self._yaw_symmetry_deg = float(self.get_parameter("yaw_symmetry_deg").value)
        self._yaw_deadband_deg = float(self.get_parameter("yaw_deadband_deg").value)
        self._yaw_max_delta_deg = float(self.get_parameter("yaw_max_delta_deg").value)
        self._require_fp_for_yaw = bool(self.get_parameter("require_fp_for_yaw").value)

        self.declare_parameter("joint6_min_rad", -1000.0)
        self.declare_parameter("joint6_max_rad", 1000.0)
        self._j6_min = float(self.get_parameter("joint6_min_rad").value)
        self._j6_max = float(self.get_parameter("joint6_max_rad").value)

        self._bridge = CvBridge()
        self._last_depth_msg: Optional[Image] = None
        self._last_cam_info: Optional[CameraInfo] = None

        self._img_topic = str(self.get_parameter("camera_image_topic").value)
        self._det_topic = str(self.get_parameter("detected_bboxes_topic").value)
        self._fp_topic = str(self.get_parameter("foundationpose_pose_topic").value)
        self._depth_topic = str(self.get_parameter("depth_image_topic").value)
        self._depth_info_topic = str(self.get_parameter("depth_info_topic").value)

        self._latest_detections: List[Dict[str, Any]] = []
        self._fp_pose: Optional[PoseStamped] = None

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(Image, self._img_topic, self._on_image, qos)
        self.create_subscription(CameraInfo, self._depth_info_topic, self._on_cam_info, 10)
        self.create_subscription(Image, self._depth_topic, self._on_depth, qos)

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self.create_subscription(Detection2DArray, self._det_topic, self._on_detected_bboxes, 10)
        self.create_subscription(PoseStamped, self._fp_topic, self._on_fp_pose, 10)

        self.create_subscription(String, "/user_command", self._on_user_command, 10)
        self._busy = False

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

        # ---- Joint states ----
        self._last_js_map: Dict[str, float] = {}
        self._joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)

        # Known-good "down" quaternion (xyzw) that IK likes
        self._q_down = quat_normalize_xyzw([0.492453, 0.492437, 0.507466, 0.507419])

        self._home_joints = {
            "joint1": -0.06733935974319857,
            "joint2": 0.14075472151341292,
            "joint3": 1.2308278346797414,
            "joint4": 0.16945694016174193,
            "joint5": 1.572965471502766,
            "joint6": 0.06696784877113252,
        }

        self._last_img_msg: Optional[Image] = None

    # ---------------------------
    # ROS callbacks
    # ---------------------------
    def _on_user_command(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        if self._busy:
            self.get_logger().warn(f"Ignored (busy): {text}")
            return
        self.get_logger().info(f"[CMD] {text}")
        self._busy = True
        try:
            self.run(text)
        finally:
            self._busy = False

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

    def _on_fp_pose(self, msg: PoseStamped):
        self._fp_pose = msg

    def _on_depth(self, msg: Image):
        self._last_depth_msg = msg

    def _on_cam_info(self, msg: CameraInfo):
        self._last_cam_info = msg

    def _on_joint_states(self, msg: JointState):
        if msg.name and msg.position and len(msg.name) == len(msg.position):
            self._last_js_map = {n: float(p) for n, p in zip(msg.name, msg.position)}

    # ---------------------------
    # helpers: depth -> base xyz
    # ---------------------------
    def _wait_for_depth_and_info(self, timeout_s: float = 2.0) -> bool:
        t0 = time.time()
        while (self._last_depth_msg is None or self._last_cam_info is None) and (time.time() - t0) < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
        return (self._last_depth_msg is not None) and (self._last_cam_info is not None)

    def _depth_to_meters(self, depth_img: np.ndarray, encoding: str) -> np.ndarray:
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
        if self._last_depth_msg is None or self._last_cam_info is None:
            return None

        depth = self._bridge.imgmsg_to_cv2(self._last_depth_msg, desired_encoding="passthrough")
        depth_m = self._depth_to_meters(depth, self._last_depth_msg.encoding)

        x1, y1, x2, y2 = bbox_xyxy
        u = int((x1 + x2) * 0.5)
        v = int((y1 + y2) * 0.5)

        Z = self._median_depth_in_bbox(depth_m, bbox_xyxy)
        if Z is None:
            return None

        K = self._last_cam_info.k
        fx, fy, cx, cy = K[0], K[4], K[2], K[5]
        if fx == 0.0 or fy == 0.0:
            return None

        Yc = - (u - cx) / fx * Z
        Xc = (v - cy) / fy * Z
        Zc = Z

        ps = PointStamped()
        ps.header = self._last_depth_msg.header
        ps.point.x = float(Xc)
        ps.point.y = float(Yc)
        ps.point.z = float(Zc)

        try:
            tf = self._tf_buffer.lookup_transform(self._base_frame, ps.header.frame_id, rclpy.time.Time())
            out = do_transform_point(ps, tf)
            return (out.point.x, out.point.y, out.point.z)
        except TransformException as e:
            self.get_logger().warn(f"TF failed {ps.header.frame_id} -> {self._base_frame}: {e}")
            return None

    def list_objects(self, max_items=10, min_confidence=0.5):
        out = []
        for o in self._latest_detections:
            if o.get("confidence", 0.0) < min_confidence:
                continue
            o2 = dict(o)
            bbox = o2.get("bbox_xyxy")
            if bbox is not None:
                xyz = self.bbox_to_base_xyz(bbox)
                if xyz is not None:
                    x, y, z = xyz
                    o2["pose"] = {"frame": self._base_frame, "x": x, "y": y, "z": z}
            out.append(o2)
            if len(out) >= max_items:
                break
        self.get_logger().info(f"list_objects -> {out}")
        return out

    def parse_command_kr_simple(self, user_command: str):
        s = user_command.strip().lower()
        if ("빨강" in s) or ("빨간" in s):
            target = "red"
        elif ("파랑" in s) or ("파란" in s):
            target = "blue"
        elif ("초록" in s) or ("초록색" in s):
            target = "green"
        elif ("노랑" in s) or ("노란" in s) or ("노란색" in s):
            target = "yellow"
        elif ("검정" in s) or ("검은" in s) or ("블랙" in s):
            target = "black"
        else:
            target = "unknown"

        dx_dir = 0
        dy_dir = 0
        if ("위" in s) or ("상" in s):
            dx_dir += 1
        if ("아래" in s) or ("하" in s):
            dx_dir -= 1
        if ("오른쪽" in s) or ("우" in s):
            dy_dir -= 1
        if ("왼쪽" in s) or ("좌" in s):
            dy_dir += 1
        if dx_dir == 0 and dy_dir == 0:
            dy_dir = -1

        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*cm", s)
        d = float(m.group(1)) / 100.0 if m else 0.05
        norm = math.sqrt(dx_dir * dx_dir + dy_dir * dy_dir)
        dx = (dx_dir / norm) * d
        dy = (dy_dir / norm) * d
        return {"target": target, "dx": dx, "dy": dy}
    
    def expand_short_command(self, cmd: str) -> str:
        s = cmd.strip().lower()

        if "블록" in s or "집어" in s:
            return cmd

        if s in ["파란", "파랑", "blue"]:
            color = "파란"
        elif s in ["빨간", "빨강", "red"]:
            color = "빨간"
        elif s in ["초록", "green"]:
            color = "초록"
        elif s in ["노랑", "yellow"]:
            color = "노란"
        elif s in ["검정", "black"]:
            color = "검은"
        else:
            self.get_logger().warn(f"Unknown short command '{cmd}', using as-is")
            return cmd

        return f"{color} 블록을 집어서 오른쪽에 5cm 옮겨서 내려놔"


    # ---------------------------
    # TF: current EE quat/yaw in base
    # ---------------------------
    def _get_ee_quat_in_base(self) -> Optional[Dict[str, float]]:
        try:
            tf = self._tf_buffer.lookup_transform(self._base_frame, self._ee_frame, rclpy.time.Time())
        except TransformException as e:
            self.get_logger().warn(f"TF failed {self._base_frame} -> {self._ee_frame}: {e}")
            return None
        q = tf.transform.rotation
        return {"qx": float(q.x), "qy": float(q.y), "qz": float(q.z), "qw": float(q.w)}

    def _get_ee_yaw_in_base(self) -> Optional[float]:
        q = self._get_ee_quat_in_base()
        if q is None:
            return None
        return quat_to_yaw_xyzw(q["qx"], q["qy"], q["qz"], q["qw"])

    # ---------------------------
    # FP yaw in base
    # ---------------------------
    def _get_fp_yaw_in_base(self) -> Optional[float]:
        if self._fp_pose is None:
            return None
        fp_frame = self._fp_pose.header.frame_id
        try:
            if fp_frame and fp_frame != self._base_frame:
                tf = self._tf_buffer.lookup_transform(self._base_frame, fp_frame, rclpy.time.Time())
                fp_pose_base = do_transform_pose_stamped(self._fp_pose, tf)
            else:
                fp_pose_base = self._fp_pose
        except TransformException as e:
            self.get_logger().warn(f"FP TF failed {fp_frame} -> {self._base_frame}: {e}")
            return None

        q = fp_pose_base.pose.orientation
        return quat_to_yaw_xyzw(float(q.x), float(q.y), float(q.z), float(q.w))

    def _snap_fp_yaw_by_symmetry(self, fp_yaw: float, ee_cur_yaw: float) -> float:
        sym_deg = float(self._yaw_symmetry_deg)
        if sym_deg <= 0.0:
            return fp_yaw
        step = math.radians(sym_deg)
        candidates = [fp_yaw + k * step for k in [-4, -3, -2, -1, 0, 1, 2, 3, 4]]
        best = min(candidates, key=lambda y: abs(wrap_pi(y - ee_cur_yaw)))
        return float(best)

    # ---------------------------
    # Wrist yaw: rotate joint6 ONCE, then we will HOLD TF quaternion
    # ---------------------------
    def _rotate_wrist_to_fp_yaw(self, fp_yaw: float) -> bool:
        ee_cur = self._get_ee_yaw_in_base()
        if ee_cur is None:
            self.get_logger().warn("Cannot read current EE yaw from TF -> skip wrist yaw rotation")
            return False
        if not self._last_js_map or ("joint6" not in self._last_js_map):
            self.get_logger().warn("No joint6 in /joint_states yet -> skip wrist yaw rotation")
            return False

        fp_cmd = self._snap_fp_yaw_by_symmetry(fp_yaw, ee_cur)
        delta = wrap_pi(fp_cmd - ee_cur)
        delta_deg = math.degrees(delta)

        if abs(delta_deg) <= self._yaw_deadband_deg:
            self.get_logger().info(
                f"FP yaw: skip (deadband). ee_cur_deg={math.degrees(ee_cur):.1f} "
                f"fp_raw_deg={math.degrees(fp_yaw):.1f} fp_cmd_deg={math.degrees(fp_cmd):.1f} delta_deg={delta_deg:.1f}"
            )
            return True

        maxd = float(self._yaw_max_delta_deg)
        if abs(delta_deg) > maxd:
            delta_deg_cmd = math.copysign(maxd, delta_deg)
            delta = math.radians(delta_deg_cmd)
        else:
            delta_deg_cmd = delta_deg

        j6_cur = float(self._last_js_map["joint6"])
        j6_goal = j6_cur + delta
        j6_goal = max(self._j6_min, min(self._j6_max, j6_goal))

        goal_positions = []
        for j in self._joint_names:
            if j not in self._last_js_map:
                self.get_logger().warn(f"Missing joint in joint_states: {j} -> skip wrist yaw rotation")
                return False
            goal_positions.append(float(self._last_js_map[j]))

        j6_idx = self._joint_names.index("joint6")
        goal_positions[j6_idx] = float(j6_goal)

        self.get_logger().info(
            "Apply FP yaw (symmetry+safe): "
            f"ee_cur_deg={math.degrees(ee_cur):.1f} "
            f"fp_raw_deg={math.degrees(fp_yaw):.1f} fp_cmd_deg={math.degrees(fp_cmd):.1f} "
            f"delta_deg={delta_deg:.1f} cmd_delta_deg={delta_deg_cmd:.1f} "
            f"j6_cur_deg={math.degrees(j6_cur):.1f} j6_goal_deg={math.degrees(j6_goal):.1f}"
        )

        ok = self.dispatch(
            "move_joints",
            {
                "joint_names": list(self._joint_names),
                "joint_positions": goal_positions,
                "speed_level": 1,
                "planning_time_s": 2.5,
            },
        )
        return ok

    # ---------------------------
    # Pick routine (policy)
    # depth XYZ always used
    # FP yaw applied only after reaching z_pre
    # and HOLD orientation after yaw so it doesn't "return"
    # ---------------------------
    def _execute_pick_and_shift(self, obj: dict, dx: float, dy: float):
        p = obj["pose"]
        frame = p.get("frame", self._base_frame)
        x, y, z = float(p["x"]), float(p["y"]), float(p["z"])

        z_pre = z + 0.10
        z_grasp = z + self._grasp_z_offset_m

        # 1) go to z_pre with q_down (no FP yaw yet)
        self.dispatch("open_gripper", {"width_mm": 60.0})
        self.dispatch(
            "move_ee_pose",
            {
                "frame": frame,
                "pose": {"x": x, "y": y, "z": z_pre,
                         "qx": float(self._q_down[0]), "qy": float(self._q_down[1]),
                         "qz": float(self._q_down[2]), "qw": float(self._q_down[3])},
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        )

        # 2) apply FP yaw
        fp_yaw = self._get_fp_yaw_in_base()
        if fp_yaw is None:
            if self._require_fp_for_yaw:
                self.get_logger().error("FP yaw unavailable and require_fp_for_yaw=True -> abort")
                return
            self.get_logger().warn("FP yaw unavailable -> keep wrist yaw unchanged")
        else:
            self._rotate_wrist_to_fp_yaw(fp_yaw)

        # 3) IMPORTANT: hold orientation AFTER yaw from TF
        q_hold = self._get_ee_quat_in_base()
        if q_hold is None:
            # fallback only if TF fails
            q_hold = {"qx": float(self._q_down[0]), "qy": float(self._q_down[1]),
                      "qz": float(self._q_down[2]), "qw": float(self._q_down[3])}
            self.get_logger().warn("TF quat unavailable -> fallback to q_down (may allow wrist to change)")
        else:
            yaw_hold = quat_to_yaw_xyzw(q_hold["qx"], q_hold["qy"], q_hold["qz"], q_hold["qw"])
            self.get_logger().info(
                f"Hold EE quat from TF (post-yaw): yaw_deg={math.degrees(yaw_hold):.1f} "
                f"q=({q_hold['qx']:.3f},{q_hold['qy']:.3f},{q_hold['qz']:.3f},{q_hold['qw']:.3f})"
            )

        # 4) descend with q_hold (prevents “return to old wrist”)
        self.dispatch(
            "move_ee_pose",
            {"frame": frame, "pose": {"x": x, "y": y, "z": z_grasp, **q_hold}, "speed_level": 1, "planning_time_s": 3.0},
        )

        # 5) grasp
        self.dispatch(
            "set_gripper_joint",
            {"joint_name": "rh_r1_joint", "position": 0.78, "tolerance": 0.01, "speed_level": 2, "planning_time_s": 2.0},
        )

        # 6) lift
        self.dispatch(
            "move_ee_pose",
            {"frame": frame, "pose": {"x": x, "y": y, "z": z_pre, **q_hold}, "speed_level": 1, "planning_time_s": 3.0},
        )

        # 7) shift at z_pre
        self.dispatch(
            "move_ee_pose",
            {"frame": frame, "pose": {"x": x + dx, "y": y + dy, "z": z_pre, **q_hold}, "speed_level": 1, "planning_time_s": 3.0},
        )

        # 8) place
        self.dispatch(
            "move_ee_pose",
            {"frame": frame, "pose": {"x": x + dx, "y": y + dy, "z": z_grasp, **q_hold}, "speed_level": 1, "planning_time_s": 3.0},
        )

        # 9) open + retreat
        self.dispatch("open_gripper", {"width_mm": 60.0})
        self.dispatch(
            "move_ee_pose",
            {"frame": frame, "pose": {"x": x + dx, "y": y + dy, "z": z_pre, **q_hold}, "speed_level": 1, "planning_time_s": 3.0},
        )

    # ---------------------------
    # Main run
    # ---------------------------
    def run(self, user_command: str):
        self.get_logger().info("Going home (start)...")
        self.dispatch(
            "move_joints",
            {
                "joint_names": list(self._joint_names),
                "joint_positions": [self._home_joints[n] for n in self._joint_names],
                "speed_level": 1,
                "planning_time_s": 3.0,
            },
        )

        self._wait_for_depth_and_info(timeout_s=2.0)

        objs = self.list_objects(max_items=10, min_confidence=0.01)

        cmd = self.parse_command_kr_simple(user_command)
        target = cmd["target"]
        dx = cmd["dx"]
        dy = cmd["dy"]

        summary = [(o.get("label"), ("pose" in o)) for o in objs]
        self.get_logger().info(f"Detections summary (label, has_pose): {summary}")

        cand = [o for o in objs if o.get("label") == target and "pose" in o]
        if not cand:
            self.get_logger().error(f"No target block found with pose: {target}.")
            return
        obj = cand[0]

        if self._fp_pose is not None:
            self.get_logger().info(
                f"FoundationPose available: frame={self._fp_pose.header.frame_id} "
                f"pos=({self._fp_pose.pose.position.x:.3f}, {self._fp_pose.pose.position.y:.3f}, {self._fp_pose.pose.position.z:.3f})"
            )
        else:
            self.get_logger().warn("FoundationPose NOT available — yaw will not be updated")

        self._execute_pick_and_shift(obj, dx=dx, dy=dy)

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
    # Tool dispatch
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

    cmd = node.get_parameter("startup_command").value
    if isinstance(cmd, str) and cmd.strip():
        node.get_logger().info(f"Running startup_command (one-shot): {cmd}")
        expanded = node.expand_short_command(cmd)
        node.get_logger().info(f"Expanded command: '{expanded}'")
        node.run(expanded)
        node.destroy_node()
        rclpy.shutdown()
        return

    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
