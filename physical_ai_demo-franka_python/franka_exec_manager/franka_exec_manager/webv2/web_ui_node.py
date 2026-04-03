#!/usr/bin/env python3
# web_ui_node.py

import os
import json
import threading
import time
from typing import Any, Dict, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from ament_index_python.packages import get_package_share_directory

from sensor_msgs.msg import Image
from std_msgs.msg import String

import uvicorn
import cv2
from cv_bridge import CvBridge

from .web_control_server import create_app


class WebUINode(Node):
    def __init__(self):
        super().__init__("franka_web_ui")

        # -------------------------
        # UI error latch
        # -------------------------
        self._last_ui_error = ""
        self.create_subscription(String, "/franka/ui_error", self._on_ui_error, 10)

        # -------------------------
        # pose_used cache
        # IMPORTANT: subscribe with TRANSIENT_LOCAL to receive latched last value
        # -------------------------
        qos_pose_used_sub = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._pose_used_lock = threading.Lock()
        self._pose_used: Dict[str, Any] = {}
        self._pose_used_ts: float = 0.0
        self.create_subscription(String, "/franka/pose_used", self._on_pose_used, qos_pose_used_sub)

        # -------------------------
        # Parameters
        # -------------------------
        self.declare_parameter("host", "0.0.0.0")
        self.declare_parameter("port", 8000)
        self.declare_parameter("ui_dir", "")
        self.declare_parameter("input_mode", "text")

        self._host = str(self.get_parameter("host").value)
        self._port = int(self.get_parameter("port").value)

        # -------------------------
        # UI directory resolution
        # -------------------------
        ui_dir_param = str(self.get_parameter("ui_dir").value).strip()
        if ui_dir_param:
            ui_dir = ui_dir_param
        else:
            try:
                ui_dir = os.path.join(get_package_share_directory("franka_exec_manager"), "web_ui")
            except Exception:
                ui_dir = "/root/ros_ws/install/franka_exec_manager/share/franka_exec_manager/web_ui"

        if not os.path.isdir(ui_dir):
            ui_dir = "/root/ros_ws/install/franka_exec_manager/share/franka_exec_manager/web_ui"

        self._ui_dir = os.path.abspath(ui_dir)

        # -------------------------
        # Image caches
        # -------------------------
        self._bridge = CvBridge()
        self._det_jpeg: Optional[bytes] = None
        self._det_ts: float = 0.0
        self._fp_pose_jpeg: Optional[bytes] = None
        self._fp_pose_ts: float = 0.0
        self._lock = threading.Lock()

        qos_img = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(Image, "/color_block_detector/debug_image", self._on_det_img, qos_img)
        self.create_subscription(Image, "/fp_debug_pose", self._on_fp_pose, qos_img)

        # -------------------------
        # Web server thread
        # -------------------------
        self._server_thread = threading.Thread(target=self._run_server, daemon=True)
        self._server_thread.start()

        self.get_logger().info(f"[WEB_UI] Started. ui_dir={self._ui_dir}")

        # heartbeat log so you can see node is alive
        self._hb_timer = self.create_timer(5.0, self._heartbeat)

    def _heartbeat(self):
        with self._pose_used_lock:
            ts = self._pose_used_ts
        self.get_logger().info(f"[WEB_UI] alive. last pose_used age={time.time() - ts:.1f}s")

    # ============================================================
    # Callbacks
    # ============================================================
    def _on_ui_error(self, msg: String):
        try:
            self._last_ui_error = (msg.data or "").strip()
        except Exception:
            pass

    def _on_pose_used(self, msg: String):
        raw = (msg.data or "").strip()
        if not raw:
            return

        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                parsed = {"raw": raw}
        except Exception:
            parsed = {"raw": raw}

        with self._pose_used_lock:
            self._pose_used = parsed
            self._pose_used_ts = time.time()

        # log once per message (useful for debugging)
        self.get_logger().info(f"[WEB_UI] got /franka/pose_used: {raw[:120]}")

    def _on_det_img(self, msg: Image):
        try:
            cv = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ok, buf = cv2.imencode(".jpg", cv, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                with self._lock:
                    self._det_jpeg = buf.tobytes()
                    self._det_ts = time.time()
        except Exception as e:
            self.get_logger().error(f"_on_det_img error: {e}")

    def _on_fp_pose(self, msg: Image):
        try:
            cv = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ok, buf = cv2.imencode(".jpg", cv, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                with self._lock:
                    self._fp_pose_jpeg = buf.tobytes()
                    self._fp_pose_ts = time.time()
        except Exception as e:
            self.get_logger().error(f"_on_fp_pose error: {e}")

    # ============================================================
    # API helpers (used by web_control_server)
    # ============================================================
    def get_detected_box_jpeg(self) -> Tuple[Optional[bytes], float]:
        with self._lock:
            return self._det_jpeg, self._det_ts

    def get_fp_pose_jpeg(self) -> Tuple[Optional[bytes], float]:
        with self._lock:
            return self._fp_pose_jpeg, self._fp_pose_ts

    def get_pose_used_snapshot(self) -> Dict[str, Any]:
        with self._pose_used_lock:
            d = dict(self._pose_used) if isinstance(self._pose_used, dict) else {"raw": str(self._pose_used)}

            # --- build xyz from x/y/z if present ---
            if "xyz" not in d:
                try:
                    if all(k in d for k in ("x", "y", "z")):
                        d["xyz"] = [float(d["x"]), float(d["y"]), float(d["z"])]
                except Exception:
                    pass

            # --- build rpy from roll/pitch/yaw if present ---
            if "rpy" not in d:
                try:
                    if all(k in d for k in ("roll", "pitch", "yaw")):
                        d["rpy"] = [float(d["roll"]), float(d["pitch"]), float(d["yaw"])]
                except Exception:
                    pass

            # normalize for UI display only
            d.setdefault("selected", "pose_used")
            d.setdefault("source", "-")
            d.setdefault("frame", "-")
            d.setdefault("xyz", "-")
            d.setdefault("rpy", "-")
            d.setdefault("quality", "-")
            d.setdefault("joints", "-")
            d["updated_ts"] = float(self._pose_used_ts)
            return d


    def get_status_snapshot(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "input_mode": str(self.get_parameter("input_mode").value),
            "target": "-",
            "tool": "-",
            "step": "-",
            "last_error": self._last_ui_error,
            "pose_used": self.get_pose_used_snapshot(),
        }

    # ============================================================
    # Server
    # ============================================================
    def _run_server(self):
        app = create_app(self, self._ui_dir)
        config = uvicorn.Config(app, host=self._host, port=self._port, log_level="info")
        uvicorn.Server(config).run()


def main():
    rclpy.init()
    node = WebUINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
