from fastapi import FastAPI
import uvicorn

app = FastAPI()

@app.get("/state_summary")
def state_summary():
    return {
        "timestamp": 1735660000.0,
        "robot_mode": "IDLE",
        "safety_mode": "normal",
        "safety_flags": {
            "in_collision": False,
            "workspace_violation": False,
            "human_nearby": False,
            "torque_overlimit": False
        },
        "ee_pose": {
            "frame": "base",
            "x": 0.20, "y": 0.00, "z": 0.20,
            "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0
        },
        "gripper": {"is_open": True, "width_mm": 40.0},
        "objects": [
            {
                "object_id": "obj_red_1",
                "class": "red_block",
                "confidence": 0.92,
                "pose": {
                    "frame": "base",
                    "x": 0.25, "y": 0.05, "z": 0.02,
                    "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0
                }
            },
            {
                "object_id": "marker_right",
                "class": "right_marker",
                "confidence": 0.99,
                "pose": {
                    "frame": "base",
                    "x": 0.35, "y": -0.15, "z": 0.02,
                    "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0
                }
            }
        ]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8081)
