# web_control_server.py
# Revised: Data Saving panel cleanup (no path/server/sync in /api/status)
# - log_status now exposes only: run_id (as "name" on UI), samples, saved, export
# - samples is tied to real picked samples (_pick_counter)
# - run_id is generated once (rosbag_YYYY-MM-DD_HH-MM-SS) when first sample is picked (or when sync starts)
#
# Notes:
# - Lab sync uploader endpoints remain for your internal use, but UI no longer sees sync/path fields.
# - You can delete lab sync sections later if you truly don't need them.

import os
import re
import time
import math
from typing import List, Tuple, Optional, Dict, Any
from threading import Lock

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

import rclpy
from rclpy.parameter import Parameter
from rcl_interfaces.srv import SetParameters as SetParametersSrv
from rcl_interfaces.msg import Parameter as RemoteParameter
from rcl_interfaces.msg import ParameterValue as RemoteParameterValue

from std_msgs.msg import String
from sensor_msgs.msg import JointState

import subprocess
import threading
from datetime import datetime


def _ls(path: str) -> List[str]:
    """디버깅을 위해 디렉토리 내부 파일 목록을 반환합니다."""
    try:
        if not os.path.exists(path):
            return [f"Error: Path '{path}' does not exist"]
        xs = os.listdir(path)
        xs.sort()
        return xs
    except Exception as e:
        return [f"Error listing directory: {str(e)}"]


def _quat_to_rpy_deg(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    """Quaternion -> roll/pitch/yaw (deg). Robust enough for UI display."""
    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def _extract_pose_fields(pose_used: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """
    Returns (frame, xyz_str, rpy_str, source)
    Supports:
      1) pose_used has xyz=[x,y,z], rpy=[r,p,y]  (from web_ui_node normalization)
      2) pose_used has x,y,z + roll,pitch,yaw   (your /franka/pose_used publisher)
      3) pose_used has x,y,z + qx,qy,qz,qw      (quaternion)
      4) nested pose_used["pose"] dict with any of the above
    """
    if not isinstance(pose_used, dict):
        return ("-", "-", "-", "-")

    source = str(pose_used.get("source") or pose_used.get("method") or pose_used.get("mode") or "-")
    frame = str(pose_used.get("frame") or pose_used.get("frame_id") or "-")

    # If nested "pose"
    p = pose_used.get("pose")
    d = p if isinstance(p, dict) else pose_used

    # ------------- case A: already normalized arrays -------------
    try:
        xyz_arr = d.get("xyz", None)
        if isinstance(xyz_arr, (list, tuple)) and len(xyz_arr) >= 3:
            x, y, z = float(xyz_arr[0]), float(xyz_arr[1]), float(xyz_arr[2])
            xyz = f"({x:.4f}, {y:.4f}, {z:.4f})"
        else:
            xyz = None
    except Exception:
        xyz = None

    try:
        rpy_arr = d.get("rpy", None)
        if isinstance(rpy_arr, (list, tuple)) and len(rpy_arr) >= 3:
            rr, pp, yy = float(rpy_arr[0]), float(rpy_arr[1]), float(rpy_arr[2])
            rpy = f"({rr:.1f}°, {pp:.1f}°, {yy:.1f}°)"
        else:
            rpy = None
    except Exception:
        rpy = None

    if xyz is not None and rpy is not None:
        return (frame, xyz, rpy, source)

    # ------------- case B: x,y,z + roll,pitch,yaw (DEG) -------------
    try:
        if all(k in d for k in ("x", "y", "z")):
            x, y, z = float(d.get("x")), float(d.get("y")), float(d.get("z"))
            xyz = f"({x:.4f}, {y:.4f}, {z:.4f})"
        else:
            xyz = "-"
    except Exception:
        xyz = "-"

    try:
        if all(k in d for k in ("roll", "pitch", "yaw")):
            rr, pp, yy = float(d.get("roll")), float(d.get("pitch")), float(d.get("yaw"))
            rpy = f"({rr:.1f}°, {pp:.1f}°, {yy:.1f}°)"
            return (frame, xyz, rpy, source)
    except Exception:
        pass

    # ------------- case C: x,y,z + quaternion qx,qy,qz,qw -------------
    try:
        qx = float(d.get("qx"))
        qy = float(d.get("qy"))
        qz = float(d.get("qz"))
        qw = float(d.get("qw"))
        rr, pp, yy = _quat_to_rpy_deg(qx, qy, qz, qw)
        rpy = f"({rr:.1f}°, {pp:.1f}°, {yy:.1f}°)"
        return (frame, xyz, rpy, source)
    except Exception:
        # raw mode
        if "raw" in pose_used:
            return (frame, xyz if xyz != "-" else "-", "-", source if source != "-" else "raw")
        return (frame, xyz if xyz != "-" else "-", "-", source)


def create_app(node, ui_dir: str) -> FastAPI:
    """
    FastAPI 앱 생성.
    - UI 정적 파일 서빙
    - /api/status (UI polling)
    - /api/command /api/quick
    - /api/slot_event : exec_manager가 성공/실패를 알릴 때
    - JointState subscribe -> /api/status에 joints 포함
    - last_error latch (짧은 기간 유지)
    - duration/detail/parsed 를 web server 단에서 안정적으로 계산
    - Lab sync uploader endpoints remain (optional)
    """
    app = FastAPI(title="OMY Control Server")

    # ROS2 Publisher
    pub_cmd = node.create_publisher(String, "/franka/user_command", 10)

    # -------------------------
    # Local web-side state
    # -------------------------
    _state_lock = Lock()

    _slot_occupied: Dict[int, bool] = {i: False for i in range(1, 10)}  # 1..9
    _pick_counter: int = 0

    # Active run bookkeeping (web-side)
    _run: Dict[str, Any] = {
        "active": False,
        "start_ts": 0.0,
        "end_ts": 0.0,
        "command": "",
        "parsed": "",
        "slot": None,
        "color": "",
    }

    # Execution result cache (UI-friendly)  <-- single source of truth for UI
    _exec_cache: Dict[str, Any] = {
        "status": "IDLE",          # IDLE/RUNNING/SUCCESS/FAIL
        "command": "",
        "parsed": "",
        "duration_s": 0.0,
        "detail": "",
        "updated_ts": 0.0,
    }

    # last_error latch
    _last_error: str = ""
    _last_error_ts: float = 0.0
    _LAST_ERROR_LATCH_SEC: float = 2.5

    # prevent repeated auto-fail on same error
    _prev_status_error: str = ""

    # Optional timeout for safety (seconds)
    _MAX_RUN_SEC: float = float(os.environ.get("WEB_MAX_RUN_SEC", "60.0"))

    # Logging / Data Saving (UI-facing minimal fields)
    # NOTE: We keep extra keys internally for older endpoints, but /api/status will only expose minimal schema.
    _log_cache: Dict[str, Any] = {
        "run_id": "",  # will become rosbag_YYYY-MM-DD_HH-MM-SS on first sample
        "samples": 0,  # tied to pick_counter
        "saved": "task command + rgb + bbox + pose + joint states",
        "export": "rosbag+json",
        # legacy/internal (not exposed to UI anymore):
        "path": "",
        "sync_state": "IDLE",
        "sync_server": "jairlab-server-2",
        "sync_progress": 0.0,
        "sync_message": "",
        "updated_ts": 0.0,
    }

    # -------------------------
    # Lab sync uploader (server-side) - kept, but UI no longer shows it
    # -------------------------
    LAB_SYNC_SERVER = os.environ.get("LAB_SYNC_SERVER", "jairlab-server-2")
    LAB_SYNC_DEST_ROOT = os.environ.get("LAB_SYNC_DEST_ROOT", "/data/franka_logs")  # remote folder root
    LAB_SYNC_SSH_OPTS = os.environ.get("LAB_SYNC_SSH_OPTS", "-o BatchMode=yes -o ConnectTimeout=3")
    LAB_SYNC_RSYNC = os.environ.get("LAB_SYNC_RSYNC", "rsync")

    # make sure internal cache shows configured server (UI won't display it)
    with _state_lock:
        _log_cache["sync_server"] = LAB_SYNC_SERVER

    _sync_thread: Optional[threading.Thread] = None
    _sync_stop = threading.Event()

    # JointState cache
    _joint_cache: Dict[str, Any] = {
        "names": [],
        "position": [],
        "velocity": [],
        "effort": [],
        "stamp": 0.0,
    }

    # Pose cache (UI display)
    _pose_cache: Dict[str, Any] = {
        "selected": "-",
        "source": "-",
        "frame": "-",
        "xyz": "-",
        "rpy": "-",
        "quality": "-",
        "joints": "-",
        "updated_ts": 0.0,
    }

    def _get_state_base() -> Dict[str, Any]:
        with _state_lock:
            return {
                "ok": True,
                "pick_counter": _pick_counter,
                "slot_occupied": {str(k): bool(v) for k, v in _slot_occupied.items()},
            }

    def _make_run_name(prefix: str = "rosbag") -> str:
        # Example: rosbag_2026-01-23_15-41-02
        return datetime.now().strftime(f"{prefix}_%Y-%m-%d_%H-%M-%S")

    def _ensure_log_run_name_locked():
        # Make a run name once per session (until /api/restart)
        if not str(_log_cache.get("run_id") or "").strip():
            _log_cache["run_id"] = _make_run_name("rosbag")

    def _reset_state():
        nonlocal _pick_counter, _prev_status_error
        with _state_lock:
            for i in range(1, 10):
                _slot_occupied[i] = False
            _pick_counter = 0
            _prev_status_error = ""

            _run.update(
                {"active": False, "start_ts": 0.0, "end_ts": 0.0, "command": "", "parsed": "", "slot": None, "color": ""}
            )
            _exec_cache.update(
                {"status": "IDLE", "command": "", "parsed": "", "duration_s": 0.0, "detail": "", "updated_ts": time.time()}
            )

            _pose_cache.update(
                {"selected": "-", "source": "-", "frame": "-", "xyz": "-", "rpy": "-", "quality": "-", "joints": "-", "updated_ts": time.time()}
            )

            # Data Saving resets
            _log_cache["run_id"] = ""
            _log_cache["samples"] = 0
            _log_cache["updated_ts"] = time.time()

    def _mark_slot_used(slot: int):
        nonlocal _pick_counter
        with _state_lock:
            _slot_occupied[slot] = True
            _pick_counter += 1

            # Data Saving: run name + samples track real picks
            _ensure_log_run_name_locked()
            _log_cache["samples"] = int(_pick_counter)
            _log_cache["updated_ts"] = time.time()

    def _is_slot_occupied(slot: int) -> bool:
        with _state_lock:
            return bool(_slot_occupied.get(slot, False))

    def _reject_occupied(slot: int) -> Dict[str, Any]:
        with _state_lock:
            return {
                "ok": False,
                "reason": (
                    f"슬롯 {slot}은 이미 사용 중입니다. 다른 슬롯을 선택해주세요.\n"
                    f"Slot {slot} is already occupied. Please choose another slot."
                ),
                "pick_counter": _pick_counter,
                "slot_occupied": {str(k): bool(v) for k, v in _slot_occupied.items()},
            }

    _re_slot = re.compile(r"(\d+)\s*번")

    def _extract_slot_from_text(t: str) -> Optional[int]:
        m = _re_slot.search(t or "")
        if not m:
            return None
        try:
            s = int(m.group(1))
            if 1 <= s <= 9:
                return s
        except Exception:
            return None
        return None

    # -------------------------
    # JointState subscription
    # -------------------------
    JOINT_TOPIC = os.environ.get("JOINT_STATE_TOPIC", "/joint_states")

    def _on_joint_state(msg: JointState):
        try:
            with _state_lock:
                _joint_cache["names"] = list(msg.name) if msg.name else []
                _joint_cache["position"] = list(msg.position) if msg.position else []
                _joint_cache["velocity"] = list(msg.velocity) if msg.velocity else []
                _joint_cache["effort"] = list(msg.effort) if msg.effort else []
                _joint_cache["stamp"] = time.time()
        except Exception:
            pass

    try:
        node.create_subscription(JointState, JOINT_TOPIC, _on_joint_state, 10)
        node.get_logger().info(f"[WEB] Subscribed JointState: {JOINT_TOPIC}")
    except Exception as e:
        node.get_logger().warn(f"[WEB] JointState subscribe failed: {e}")

    # -------------------------
    # FoundationPose param client
    # -------------------------
    FP_NODE_NAME = os.environ.get("FP_NODE_NAME", "/fp_bridge_node")
    fp_setparam_cli = node.create_client(SetParametersSrv, f"{FP_NODE_NAME}/set_parameters")

    COLOR_KO = {"red": "빨간", "green": "초록", "blue": "파란", "yellow": "노란", "black": "검은"}

    def _set_fp_target_class(target_class: str, timeout_sec: float = 0.3) -> Tuple[bool, str]:
        try:
            if not fp_setparam_cli.wait_for_service(timeout_sec=timeout_sec):
                return False, f"service not available: {FP_NODE_NAME}/set_parameters"

            req = SetParametersSrv.Request()
            p = RemoteParameter()
            p.name = "target_class"

            v = RemoteParameterValue()
            v.type = RemoteParameterValue.PARAMETER_STRING
            v.string_value = str(target_class)
            p.value = v

            req.parameters = [p]

            fut = fp_setparam_cli.call_async(req)
            rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout_sec)

            resp = fut.result()
            if resp is None:
                return False, "set_parameters call failed or timed out"

            ok = all(r.successful for r in resp.results)
            if not ok:
                reasons = [getattr(r, "reason", "") for r in resp.results]
                return False, f"rejected: {reasons}"
            return True, "ok"
        except Exception as e:
            return False, str(e)

    # -------------------------
    # UI dir normalize
    # -------------------------
    ui_dir = os.path.abspath(ui_dir)
    if (not os.path.isdir(ui_dir)) or (not os.path.isfile(os.path.join(ui_dir, "index.html"))):
        here = os.path.dirname(os.path.abspath(__file__))
        fallback_ui_dir = os.path.join(here, "web_ui")
        if os.path.isfile(os.path.join(fallback_ui_dir, "index.html")):
            ui_dir = fallback_ui_dir

    index_path = os.path.join(ui_dir, "index.html")

    node.get_logger().info("--- [WEB_UI PATH CHECK] ---")
    node.get_logger().info(f"UI Root Dir: {ui_dir} (Exists: {os.path.isdir(ui_dir)})")
    node.get_logger().info(f"Index HTML: {index_path} (Exists: {os.path.isfile(index_path)})")
    node.get_logger().info(f"Files in UI Dir: {_ls(ui_dir)}")
    node.get_logger().info(f"FP_NODE_NAME: {FP_NODE_NAME}")
    node.get_logger().info(f"FP set_parameters srv: {FP_NODE_NAME}/set_parameters")
    node.get_logger().info(f"JointState topic: {JOINT_TOPIC}")
    node.get_logger().info(f"WEB_MAX_RUN_SEC: {_MAX_RUN_SEC}")
    node.get_logger().info(f"LAB_SYNC_SERVER: {LAB_SYNC_SERVER}")
    node.get_logger().info(f"LAB_SYNC_DEST_ROOT: {LAB_SYNC_DEST_ROOT}")
    node.get_logger().info("---------------------------")

    # -------------------------
    # Request models
    # -------------------------
    class ModeReq(BaseModel):
        mode: str

    class CmdReq(BaseModel):
        text: str

    class QuickReq(BaseModel):
        color: str
        slot: int

    class SlotEventReq(BaseModel):
        slot: int
        ok: bool
        reason: Optional[str] = None

    class ExecEventReq(BaseModel):
        status: str
        command: Optional[str] = ""
        parsed: Optional[str] = ""
        duration_s: Optional[float] = 0.0
        detail: Optional[str] = ""
        error: Optional[str] = ""

    # legacy (still accepted; not used by UI anymore)
    class LogEventReq(BaseModel):
        run_id: Optional[str] = ""
        samples: Optional[int] = None
        path: Optional[str] = ""
        sync_state: Optional[str] = None
        sync_progress: Optional[float] = None
        sync_server: Optional[str] = None

    class SyncStartReq(BaseModel):
        path: str
        run_id: Optional[str] = ""

    # -------------------------
    # Helpers: last_error latch
    # -------------------------
    def _update_last_error(err: str):
        nonlocal _last_error, _last_error_ts
        e = (err or "").strip()
        if not e:
            return
        _last_error = e
        _last_error_ts = time.time()

    def _get_latched_last_error(preferred: str) -> str:
        p = (preferred or "").strip()
        now = time.time()
        if p:
            _update_last_error(p)
            return p
        if _last_error and (now - _last_error_ts) < _LAST_ERROR_LATCH_SEC:
            return _last_error
        return ""

    # -------------------------
    # Helpers: sync state (internal only)
    # -------------------------
    def _set_sync_state_locked(state: str, progress: Optional[float] = None, msg: str = ""):
        st = (state or "").strip().upper() or "IDLE"
        _log_cache["sync_state"] = st
        if progress is not None:
            v = float(progress)
            v = max(0.0, min(1.0, v))
            _log_cache["sync_progress"] = v
        if msg is not None:
            _log_cache["sync_message"] = str(msg)[:500]
        _log_cache["sync_server"] = LAB_SYNC_SERVER
        _log_cache["updated_ts"] = time.time()

    def _uploader_worker(src_path: str, run_id: str):
        if not src_path or not os.path.exists(src_path):
            with _state_lock:
                _set_sync_state_locked("ERROR", 0.0, f"missing path: {src_path}")
            return

        dest = f"{LAB_SYNC_SERVER}:{LAB_SYNC_DEST_ROOT.rstrip('/')}/{run_id}/"

        with _state_lock:
            _log_cache["run_id"] = run_id  # keep internal coherent
            _log_cache["path"] = src_path
            _set_sync_state_locked("UPLOADING", 0.02, "starting")

        def _progress_ramp():
            while not _sync_stop.is_set():
                with _state_lock:
                    st = str(_log_cache.get("sync_state", "")).upper()
                    p = float(_log_cache.get("sync_progress", 0.0) or 0.0)
                    if st not in ("UPLOADING", "SYNCING"):
                        return
                    if p < 0.95:
                        _log_cache["sync_progress"] = min(0.95, p + 0.01)
                        _log_cache["updated_ts"] = time.time()
                time.sleep(0.2)

        threading.Thread(target=_progress_ramp, daemon=True).start()

        cmd = [
            LAB_SYNC_RSYNC,
            "-a",
            "--delete",
            "--mkpath",
            "-e",
            f"ssh {LAB_SYNC_SSH_OPTS}",
            src_path.rstrip("/") + "/",
            dest,
        ]

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            last_line = ""
            while True:
                if _sync_stop.is_set():
                    proc.terminate()
                    with _state_lock:
                        _set_sync_state_locked("ERROR", 0.0, "cancelled")
                    return

                line = proc.stdout.readline() if proc.stdout else ""
                if line:
                    last_line = line.strip()[:200]
                    with _state_lock:
                        _log_cache["sync_message"] = last_line
                        _log_cache["updated_ts"] = time.time()

                rc = proc.poll()
                if rc is not None:
                    break

            if rc == 0:
                with _state_lock:
                    _set_sync_state_locked("DONE", 1.0, "done")
            else:
                with _state_lock:
                    _set_sync_state_locked("ERROR", 0.0, f"rsync failed rc={rc} last={last_line}")
        except Exception as e:
            with _state_lock:
                _set_sync_state_locked("ERROR", 0.0, f"exception: {e}")

    # -------------------------
    # Helpers: run + duration logic
    # -------------------------
    def _start_run(command: str, parsed: str, color: str = "", slot: Optional[int] = None):
        now = time.time()
        with _state_lock:
            _run.update(
                {"active": True, "start_ts": now, "end_ts": 0.0, "command": command, "parsed": parsed, "slot": slot, "color": color or ""}
            )
            _exec_cache.update({"status": "RUNNING", "command": command, "parsed": parsed, "duration_s": 0.0, "detail": "started", "updated_ts": now})

    def _finish_run_success(detail: str = "placed"):
        now = time.time()
        with _state_lock:
            if _run.get("active"):
                _run["active"] = False
                _run["end_ts"] = now
            _exec_cache.update({"status": "SUCCESS", "detail": detail, "updated_ts": now})

    def _finish_run_fail(detail: str):
        now = time.time()
        with _state_lock:
            if _run.get("active"):
                _run["active"] = False
                _run["end_ts"] = now
            _exec_cache.update({"status": "FAIL", "detail": detail, "updated_ts": now})

    def _update_duration_locked():
        status = str(_exec_cache.get("status") or "").upper()
        st = float(_run.get("start_ts") or 0.0)
        et = float(_run.get("end_ts") or 0.0)
        now = time.time()
        if status == "RUNNING" and st > 0.0:
            _exec_cache["duration_s"] = max(0.0, now - st)
        elif status in ("SUCCESS", "FAIL") and st > 0.0:
            end = et if et > 0.0 else now
            _exec_cache["duration_s"] = max(0.0, end - st)
        elif status == "IDLE":
            _exec_cache["duration_s"] = 0.0

    def _auto_end_on_error_locked(latest_error: str):
        nonlocal _prev_status_error
        err = (latest_error or "").strip()
        if not err:
            return
        if str(_exec_cache.get("status") or "").upper() != "RUNNING":
            return
        if err != _prev_status_error:
            _prev_status_error = err
            _run["active"] = False
            _run["end_ts"] = time.time()
            _exec_cache["status"] = "FAIL"
            _exec_cache["detail"] = err
            _exec_cache["updated_ts"] = time.time()

    def _auto_timeout_locked():
        if _MAX_RUN_SEC <= 0:
            return
        if str(_exec_cache.get("status") or "").upper() != "RUNNING":
            return
        st = float(_run.get("start_ts") or 0.0)
        if st <= 0.0:
            return
        now = time.time()
        if (now - st) > _MAX_RUN_SEC:
            _run["active"] = False
            _run["end_ts"] = now
            _exec_cache["status"] = "FAIL"
            _exec_cache["detail"] = f"timeout > {_MAX_RUN_SEC:.0f}s"
            _exec_cache["updated_ts"] = now

    # -------------------------
    # API
    # -------------------------
    @app.post("/api/restart")
    def api_restart():
        _reset_state()
        msg = String()
        msg.data = "restart"
        pub_cmd.publish(msg)
        return JSONResponse(content=_get_state_base(), headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def api_status():
        try:
            snap = node.get_status_snapshot() if hasattr(node, "get_status_snapshot") else {"ok": True}
            snap = snap or {"ok": False}

            base = _get_state_base()
            snap.setdefault("pick_counter", base["pick_counter"])
            snap.setdefault("slot_occupied", base["slot_occupied"])
            snap.setdefault("busy", False)
            snap.setdefault("queue_size", 0)

            snap["last_error"] = _get_latched_last_error(str(snap.get("last_error", "") or ""))

            pose_used = snap.get("pose_used", {}) if isinstance(snap, dict) else {}
            if isinstance(pose_used, dict) and pose_used:
                frame, xyz, rpy, source = _extract_pose_fields(pose_used)
                pose_ts = float(pose_used.get("updated_ts") or 0.0)
                now = time.time()
                age_s = (now - pose_ts) if pose_ts > 0.0 else -1.0
                with _state_lock:
                    _pose_cache.update(
                        {"selected": "pose_used", "source": source, "frame": frame, "xyz": xyz, "rpy": rpy,
                         "quality": str(pose_used.get("quality") or pose_used.get("score") or "-"),
                         "joints": str(pose_used.get("joints") or "-"),
                         "updated_ts": pose_ts, "age_s": age_s}
                    )

            with _state_lock:
                _auto_end_on_error_locked(snap["last_error"])
                _auto_timeout_locked()
                _update_duration_locked()

                snap["exec_result"] = dict(_exec_cache)
                snap["joints"] = dict(_joint_cache)
                snap["pose_used"] = dict(_pose_cache)

                # UI-facing minimal "Data Saving" schema (no path/server/sync)
                snap["log_status"] = {
                    "run_id": (str(_log_cache.get("run_id") or "").strip() or "-"),
                    "samples": int(_pick_counter),
                    "saved": _log_cache.get("saved", "task command + rgb + bbox + pose + joint states"),
                    "export": _log_cache.get("export", "rosbag+json"),
                    "updated_ts": float(_log_cache.get("updated_ts") or 0.0),
                }

            return JSONResponse(content=snap, headers={"Cache-Control": "no-store"})
        except Exception as e:
            node.get_logger().error(f"[WEB] /api/status error: {e}")
            return JSONResponse(content={"ok": False, "error": str(e)}, status_code=500)

    @app.post("/api/mode")
    def api_mode(req: ModeReq):
        mode = (req.mode or "").strip().lower()
        if mode != "text":
            mode = "text"
        try:
            node.set_parameters([Parameter("input_mode", Parameter.Type.STRING, mode)])
        except Exception as e:
            node.get_logger().error(f"[WEB] /api/mode error: {e}")
        return {"ok": True, "mode": mode}

    @app.post("/api/command")
    def api_command(req: CmdReq):
        t = (req.text or "").strip()
        if not t:
            return {"ok": False, "reason": "empty command"}

        slot = _extract_slot_from_text(t)
        if slot is not None and _is_slot_occupied(slot):
            return _reject_occupied(slot)

        msg = String()
        msg.data = t
        pub_cmd.publish(msg)

        _start_run(command=t, parsed="", color="", slot=slot)
        return {"ok": True}

    @app.post("/api/quick")
    def api_quick(req: QuickReq):
        color = (req.color or "").strip().lower()
        try:
            slot = int(req.slot)
        except Exception:
            return {"ok": False, "reason": "slot must be int"}

        if color not in COLOR_KO:
            return {"ok": False, "reason": f"invalid color: {color}"}
        if slot < 1 or slot > 9:
            return {"ok": False, "reason": f"invalid slot: {slot}"}
        if _is_slot_occupied(slot):
            return _reject_occupied(slot)

        fp_ok, fp_msg = _set_fp_target_class(color)
        if not fp_ok:
            node.get_logger().warn(f"[WEB] FP set target_class failed: {fp_msg}")

        cmd_text = f"{COLOR_KO[color]} 블록을 {slot}번 위치로 옮겨줘"
        msg = String()
        msg.data = cmd_text
        pub_cmd.publish(msg)

        parsed = f'{{"color":"{color}","slot":{slot}}}'
        _start_run(command=cmd_text, parsed=parsed, color=color, slot=slot)

        return {"ok": True, "fp_ok": fp_ok, "fp_msg": fp_msg, "sent_command": cmd_text}

    @app.post("/api/slot_event")
    def api_slot_event(req: SlotEventReq):
        nonlocal _sync_thread
        try:
            slot = int(req.slot)
        except Exception:
            return JSONResponse(content={"ok": False, "reason": "slot must be int"}, status_code=400)

        if slot < 1 or slot > 9:
            return JSONResponse(content={"ok": False, "reason": "slot must be 1..9"}, status_code=400)

        if bool(req.ok):
            _mark_slot_used(slot)
            with _state_lock:
                active = bool(_run.get("active"))
                run_slot = _run.get("slot", None)
            if (run_slot is None) or (run_slot == slot) or (not active):
                _finish_run_success(detail=f"placed (slot {slot})")

                # Optional auto sync (internal only)
                with _state_lock:
                    src_path = str(_log_cache.get("path") or "").strip()
                    st = str(_log_cache.get("sync_state") or "IDLE").upper()

                if src_path and os.path.exists(src_path) and st not in ("UPLOADING", "SYNCING"):
                    # ensure run name exists; use it as run_id for sync too
                    with _state_lock:
                        _ensure_log_run_name_locked()
                        run_id = str(_log_cache.get("run_id") or "").strip() or _make_run_name("rosbag")

                    _sync_stop.clear()
                    _sync_thread = threading.Thread(target=_uploader_worker, args=(src_path, run_id), daemon=True)
                    _sync_thread.start()
        else:
            if req.reason:
                _update_last_error(req.reason)
            _finish_run_fail(detail=req.reason or f"failed (slot {slot})")

        return JSONResponse(content=_get_state_base(), headers={"Cache-Control": "no-store"})

    @app.post("/api/exec_event")
    def api_exec_event(req: ExecEventReq):
        status = (req.status or "").strip().upper() or "IDLE"
        parsed = (req.parsed or "").strip()
        detail = (req.detail or "").strip()
        dur = float(req.duration_s or 0.0)
        cmd = (req.command or "").strip()

        with _state_lock:
            currently_running = (str(_exec_cache.get("status") or "").upper() == "RUNNING")
            run_active = bool(_run.get("active"))

            if currently_running or run_active:
                if status in ("SUCCESS", "FAIL"):
                    _exec_cache["status"] = status
                    if cmd:
                        _exec_cache["command"] = cmd
                    if parsed:
                        _exec_cache["parsed"] = parsed
                    if detail:
                        _exec_cache["detail"] = detail
                    if dur > 0.0:
                        _exec_cache["duration_s"] = dur
                    _exec_cache["updated_ts"] = time.time()

                    _run["active"] = False
                    _run["end_ts"] = time.time()
                else:
                    if cmd:
                        _exec_cache["command"] = cmd
                    if parsed:
                        _exec_cache["parsed"] = parsed
                    if detail:
                        _exec_cache["detail"] = detail
                    _exec_cache["updated_ts"] = time.time()
            else:
                _exec_cache["status"] = status
                if cmd:
                    _exec_cache["command"] = cmd
                if parsed:
                    _exec_cache["parsed"] = parsed
                if detail:
                    _exec_cache["detail"] = detail
                if status in ("SUCCESS", "FAIL") and dur > 0.0:
                    _exec_cache["duration_s"] = dur
                _exec_cache["updated_ts"] = time.time()

        if req.error:
            _update_last_error(str(req.error))

        return JSONResponse(content={"ok": True}, headers={"Cache-Control": "no-store"})

    # legacy: still accept external log events; keep internal cache coherent
    @app.post("/api/log_event")
    def api_log_event(req: LogEventReq):
        with _state_lock:
            if req.run_id is not None and str(req.run_id).strip():
                _log_cache["run_id"] = str(req.run_id).strip()
            if req.samples is not None:
                _log_cache["samples"] = int(req.samples)
            if req.path is not None and str(req.path).strip():
                _log_cache["path"] = str(req.path).strip()
            if req.sync_state is not None and str(req.sync_state).strip():
                _log_cache["sync_state"] = str(req.sync_state).strip().upper()
            if req.sync_progress is not None:
                v = float(req.sync_progress)
                v = max(0.0, min(1.0, v))
                _log_cache["sync_progress"] = v
            if req.sync_server is not None and str(req.sync_server).strip():
                _log_cache["sync_server"] = str(req.sync_server).strip()
            _log_cache["updated_ts"] = time.time()

        return JSONResponse(content={"ok": True}, headers={"Cache-Control": "no-store"})

    @app.post("/api/lab_sync/start")
    def api_lab_sync_start(req: SyncStartReq):
        nonlocal _sync_thread
        src_path = (req.path or "").strip()

        # Use provided run_id, else ensure stable generated run name
        run_id = (req.run_id or "").strip()
        with _state_lock:
            if not run_id:
                _ensure_log_run_name_locked()
                run_id = str(_log_cache.get("run_id") or "").strip() or _make_run_name("rosbag")

            st = str(_log_cache.get("sync_state", "IDLE")).upper()
            if st in ("UPLOADING", "SYNCING"):
                return JSONResponse(content={"ok": False, "reason": "sync already running"}, status_code=409)

            _sync_stop.clear()
            _log_cache["sync_server"] = LAB_SYNC_SERVER
            _log_cache["run_id"] = run_id
            _log_cache["path"] = src_path
            _log_cache["sync_state"] = "UPLOADING"
            _log_cache["sync_progress"] = 0.01
            _log_cache["sync_message"] = "starting"
            _log_cache["updated_ts"] = time.time()

        _sync_thread = threading.Thread(target=_uploader_worker, args=(src_path, run_id), daemon=True)
        _sync_thread.start()

        return JSONResponse(content={"ok": True, "run_id": run_id, "server": LAB_SYNC_SERVER}, headers={"Cache-Control": "no-store"})

    @app.post("/api/lab_sync/cancel")
    def api_lab_sync_cancel():
        _sync_stop.set()
        with _state_lock:
            _log_cache["sync_state"] = "ERROR"
            _log_cache["sync_progress"] = 0.0
            _log_cache["sync_message"] = "cancelled"
            _log_cache["updated_ts"] = time.time()
        return JSONResponse(content={"ok": True}, headers={"Cache-Control": "no-store"})

    @app.get("/api/debug/detected_box.jpg")
    def api_detected_box():
        try:
            if not hasattr(node, "get_detected_box_jpeg"):
                return Response(status_code=404)
            data, _ts = node.get_detected_box_jpeg()
            if not data or len(data) < 200:
                return Response(status_code=404)
            return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        except Exception:
            return Response(status_code=404)

    @app.get("/api/debug/fp_pose")
    def api_fp_pose():
        try:
            if not hasattr(node, "get_fp_pose_jpeg"):
                return Response(status_code=404)
            data, _ts = node.get_fp_pose_jpeg()
            if not data or len(data) < 10:
                return Response(status_code=404)
            return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        except Exception as e:
            node.get_logger().error(f"[WEB] fp_pose image error: {e}")
            return Response(status_code=404)

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    @app.get("/{path:path}")
    def catch_all(path: str):
        clean_path = (path or "").split("?")[0]

        if not clean_path or clean_path == "/":
            return FileResponse(index_path, media_type="text/html")

        if clean_path.startswith("static/"):
            clean_path = clean_path.replace("static/", "", 1)

        target_file = os.path.join(ui_dir, clean_path)
        if os.path.isfile(target_file):
            if target_file.endswith(".css"):
                return FileResponse(target_file, media_type="text/css")
            if target_file.endswith(".js"):
                return FileResponse(target_file, media_type="application/javascript")
            return FileResponse(target_file)

        return FileResponse(index_path, media_type="text/html")

    return app
