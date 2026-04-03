# web_control_server.py
import os
import threading
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from rclpy.parameter import Parameter
from std_msgs.msg import String
import requests
from fastapi import UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, Response


OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
class StopReq(BaseModel):
    scope: str = "current"         # "current" or "all"
    clear_queue: bool = True


def create_app(node, ui_dir: str):
    app = FastAPI()

    # pub = node.create_publisher(String, "/franka/user_command", 10)

    # 정적 파일: /static/style.css, /static/app.js
    app.mount("/static", StaticFiles(directory=ui_dir), name="static")

    class ModeReq(BaseModel):
        mode: str  # "text" | "voice"

    class CmdReq(BaseModel):
        text: str

    @app.get("/")
    def index():
        return FileResponse(os.path.join(ui_dir, "index.html"))

    @app.post("/api/mode")
    def set_mode(req: ModeReq):
        mode = (req.mode or "").strip().lower()
        if mode not in ("text", "voice"):
            return {"ok": False, "reason": "mode must be text|voice"}

        node.set_parameters([Parameter("input_mode", Parameter.Type.STRING, mode)])
        return {"ok": True, "mode": mode}

    @app.post("/api/command")
    def send_command(req: CmdReq):
        t = (req.text or "").strip()
        print(f"[WEB] /api/command: {t}")  # <-- 추가
        if not t:
            return {"ok": False, "reason": "empty"}
        node.enqueue_command(t)
        return {"ok": True, "queued": True}

    @app.post("/api/stop")
    def api_stop(req: StopReq):
        ok, reason = node.request_stop(clear_queue=req.clear_queue)
        return JSONResponse({"ok": ok, "reason": reason})

    @app.get("/api/status")
    def status():
        return JSONResponse(
            content=node.get_status_snapshot(),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}
        )
        
    @app.get("/api/debug/detections.jpg")
    def debug_detections_jpg():
        b = node._get_debug_detections_jpeg()
        if not b:
            return Response(status_code=204)
        return Response(content=b, media_type="image/jpeg")

    @app.get("/api/debug/left/detections.jpg")
    def det_left():
        data, ts = node.get_debug_detections_jpeg("left")
        if not data or len(data) < 200:
            return Response(status_code=404)
        return Response(content=data, media_type="image/jpeg")

    @app.get("/api/debug/right/detections.jpg")
    def det_right():
        data, ts = node.get_debug_detections_jpeg("right")
        if not data or len(data) < 200:
            return Response(status_code=404)
        return Response(content=data, media_type="image/jpeg")

    @app.get("/api/debug/fp_meta")
    def fp_meta():
        with node._st_lock:
            return JSONResponse({
                "left": {
                    "bbox_ts": float(getattr(node, "_fp_bbox_ts_L", -1.0)),
                    "pose_ts": float(getattr(node, "_fp_pose_ts_L", -1.0)),
                    "has_bbox": bool(getattr(node, "_fp_bbox_jpeg_L", None)),
                    "has_pose": bool(getattr(node, "_fp_pose_jpeg_L", None)),
                },
                "right": {
                    "bbox_ts": float(getattr(node, "_fp_bbox_ts_R", -1.0)),
                    "pose_ts": float(getattr(node, "_fp_pose_ts_R", -1.0)),
                    "has_bbox": bool(getattr(node, "_fp_bbox_jpeg_R", None)),
                    "has_pose": bool(getattr(node, "_fp_pose_jpeg_R", None)),
                },
            })
            
    @app.get("/api/debug/{side}/fp_bbox.jpg")
    def fp_bbox(side: str):
        data = None
        with node._st_lock:
            if side == "left":
                data = node._fp_bbox_jpeg_L
            elif side == "right":
                data = node._fp_bbox_jpeg_R
        if not data:
            return Response(content=b"", media_type="image/jpeg", status_code=404)
        return Response(content=data, media_type="image/jpeg")

    @app.get("/api/debug/{side}/fp_pose.jpg")
    def fp_pose(side: str):
        data = None
        with node._st_lock:
            if side == "left":
                data = node._fp_pose_jpeg_L
            elif side == "right":
                data = node._fp_pose_jpeg_R
        if not data:
            return Response(content=b"", media_type="image/jpeg", status_code=404)
        return Response(content=data, media_type="image/jpeg")

        # (선택) 기존 경로 유지: 최근 갱신된 쪽을 반환
    @app.get("/api/debug/detections.jpg")
    def det_any():
        data, ts = node.get_debug_detections_jpeg("any")
        if not data or len(data) < 200:
            return Response(status_code=404)
        return Response(content=data, media_type="image/jpeg")

    @app.post("/api/transcribe")
    def transcribe(file: UploadFile = File(...)):
        if not OPENAI_API_KEY:
            return {"ok": False, "reason": "OPENAI_API_KEY not set"}

        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
        files = {"file": (file.filename, file.file, file.content_type)}
        data = {
            "model": "gpt-4o-mini-transcribe",
            "response_format": "json",
            # "language": "ko",
        }

        try:
            r = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers=headers,
                files=files,
                data=data,
                timeout=60,
            )
            r.raise_for_status()
            j = r.json()
            return {"ok": True, "text": (j.get("text", "") or "").strip()}
        except Exception as e:
            return {"ok": False, "reason": str(e)}
            
    return app




def start_web_server_in_thread(node, host="0.0.0.0", port=8000, ui_dir=None):
    if ui_dir is None:
        ui_dir = os.path.join(os.getcwd(), "web_ui")

    if not os.path.isdir(ui_dir):
        raise RuntimeError(f"UI directory not found: {ui_dir}")

    app = create_app(node, ui_dir=ui_dir)

    def _run():
        uvicorn.run(app, host=host, port=port, log_level="warning")

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return th


