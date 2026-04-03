import os
import json
import time
from typing import Any, Dict, Optional, List

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from openai import OpenAI
from jsonschema import validate as js_validate
from jsonschema.exceptions import ValidationError as JSONSchemaValidationError


# -----------------------------
# Config
# -----------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_SCHEMA_PATH = os.path.join(ROOT_DIR, "tools_schema.json")
RESPONSE_FORMAT_PATH = os.path.join(ROOT_DIR, "response_format.json")
AUDIT_LOG_PATH = os.path.join(ROOT_DIR, "logs", "audit.jsonl")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")  # docs examples use gpt-5.2
STATE_SOURCE_URL = os.getenv("STATE_SOURCE_URL", "http://127.0.0.1:8081/state_summary")
OPENAI_STORE = os.getenv("OPENAI_STORE", "false").lower() == "true"  # default false for safety


# -----------------------------
# Load schemas
# -----------------------------
def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

TOOLS_BUNDLE = _load_json(TOOLS_SCHEMA_PATH)  # {"tools":[...]}
RESPONSE_FORMAT_BUNDLE = _load_json(RESPONSE_FORMAT_PATH)  # {"name":..., "schema":...}

ALLOWLIST = {t["function"]["name"]: t["function"] for t in TOOLS_BUNDLE["tools"]}

# Response JSON schema enforced by OpenAI (Structured Outputs)
RESPONSE_SCHEMA_NAME = RESPONSE_FORMAT_BUNDLE.get("name", "franka_robot_plan_v1")
RESPONSE_SCHEMA = RESPONSE_FORMAT_BUNDLE["schema"]


# -----------------------------
# Helpers
# -----------------------------

def normalize_args(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize model-provided args into the strict tool schema.
    - move_ee_pose: accept flat x,y,z,q* and wrap into pose{}
    - speed -> speed_level mapping
    - close_gripper: accept force (0~1) -> force_level (1~3)
    """
    # Map textual speed to speed_level
    if "speed" in args and "speed_level" not in args:
        s = str(args.get("speed")).lower()
        if s in ["slow", "low"]:
            args["speed_level"] = 1
        elif s in ["medium", "mid", "normal"]:
            args["speed_level"] = 2
        elif s in ["fast", "high"]:
            args["speed_level"] = 3
        # remove unknown key
        args.pop("speed", None)

    if tool_name == "move_ee_pose":
        # If pose is missing but flat coordinates exist, wrap them
        if "pose" not in args:
            keys = ["x", "y", "z", "qx", "qy", "qz", "qw"]
            if all(k in args for k in keys):
                args["pose"] = {k: float(args[k]) for k in keys}
                for k in keys:
                    args.pop(k, None)

    if tool_name == "place":
        # If place_pose missing but flat coords exist, wrap similarly
        if "place_pose" not in args:
            keys = ["x", "y", "z", "qx", "qy", "qz", "qw"]
            if all(k in args for k in keys):
                args["place_pose"] = {k: float(args[k]) for k in keys}
                for k in keys:
                    args.pop(k, None)

    if tool_name == "close_gripper":
        # Convert force (0~1) -> force_level (1~3)
        if "force" in args and "force_level" not in args:
            try:
                f = float(args.get("force"))
                if f <= 0.35:
                    args["force_level"] = 1
                elif f <= 0.70:
                    args["force_level"] = 2
                else:
                    args["force_level"] = 3
            except Exception:
                args["force_level"] = 2
            args.pop("force", None)

    return args

def ensure_logs_dir():
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)

def audit_log(event: Dict[str, Any]):
    ensure_logs_dir()
    event["ts"] = time.time()
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")

def fetch_robot_state_summary() -> Dict[str, Any]:
    """
    Option A (recommended): Your ROS2 State Aggregator serves a small HTTP endpoint
    returning JSON. Example:
      GET http://127.0.0.1:8081/state_summary  ->  { ... RobotStateSummary ... }

    Option B: Replace this with ROS2 rclpy service call inside same process.
    """
    try:
        r = requests.get(STATE_SOURCE_URL, timeout=0.8)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        # If state is unavailable, we still can plan, but mark it degraded
        return {
            "robot_mode": "UNKNOWN",
            "safety_mode": "cautious",
            "state_source_error": str(e),
            "objects": []
        }
def validate_plan_against_tools(plan_obj: Dict[str, Any]) -> List[str]:
    """
    Server-side validation:
    - tool_name in allowlist
    - args_json is valid JSON string
    - inject defaults for missing required args
    - args follow tool parameters schema (jsonschema)
    Returns list of errors. Empty => valid.
    """
    errors: List[str] = []
    plan = plan_obj.get("plan", [])
    if not isinstance(plan, list):
        return ["plan is not an array"]

    for i, step in enumerate(plan):
        tool_name = step.get("tool_name")
        args_json = step.get("args_json", "{}")

        if tool_name not in ALLOWLIST:
            errors.append(f"[step {i}] tool_name '{tool_name}' not in allowlist")
            continue

        # 1) Parse args_json
        if not isinstance(args_json, str):
            errors.append(f"[step {i}] args_json must be a string")
            continue

        try:
            args = json.loads(args_json) if args_json.strip() else {}
        except Exception as e:
            errors.append(f"[step {i}] args_json is not valid JSON string: {e}")
            continue

        if not isinstance(args, dict):
            errors.append(f"[step {i}] args_json must decode to a JSON object")
            continue

        args = normalize_args(tool_name, args)

        # 2) Inject defaults (so required fields won't fail)
        if tool_name == "get_state_summary":
            args.setdefault("verbosity", "medium")

        if tool_name == "list_objects":
            args.setdefault("max_items", 10)
            # optional defaults
            args.setdefault("min_confidence", 0.5)

        if tool_name == "get_object_pose":
            args.setdefault("frame", "base")

        if tool_name == "move_to_named_pose":
            args.setdefault("speed_level", 1)

        if tool_name == "move_ee_pose":
            args.setdefault("speed_level", 1)
            args.setdefault("planning_time_s", 3.0)

        if tool_name == "cartesian_path":
            args.setdefault("speed_level", 1)

        # 3) Validate against per-tool schema
        tool_schema = ALLOWLIST[tool_name].get("parameters")
        if tool_schema is None:
            errors.append(f"[step {i}] tool '{tool_name}' has no parameters schema")
            continue

        try:
            js_validate(instance=args, schema=tool_schema)
        except JSONSchemaValidationError as e:
            errors.append(f"[step {i}] args schema invalid for '{tool_name}': {e.message}")
            continue

        # Optional: write back the normalized args (helps downstream execution)
        step["args_json"] = json.dumps(args, ensure_ascii=False)

    return errors


# -----------------------------
# Prompting
# -----------------------------
SYSTEM_INSTRUCTIONS = """\
You are a robot task planner for an OMY manipulator.
You must output ONLY a JSON object that matches the required JSON Schema (no extra keys, no markdown).
Use only tool_name values that exist in the allowlist given in the schema context.
Safety rules:
- Prefer cautious actions; never invent objects: use only objects listed in state_summary.objects.
- If robot_mode indicates ESTOP/ERROR, set intent=STOP and produce an empty plan.
- If uncertain, plan should start with get_state_summary or list_objects.
Planning rules:
- Keep plan length <= 8 steps whenever possible.
- For each step, choose LOW/MEDIUM/HIGH risk_level.
- If any HIGH step is needed, set requires_user_confirmation=true.
"""

def build_user_input(user_command: str, state_summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    # Responses API accepts `input` as string or an array of input items
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": f"USER_COMMAND:\n{user_command}"},
                {"type": "input_text", "text": f"STATE_SUMMARY_JSON:\n{json.dumps(state_summary, ensure_ascii=False)}"}
            ]
        }
    ]


# -----------------------------
# FastAPI models
# -----------------------------
class PlanRequest(BaseModel):
    user_command: str = Field(..., description="Natural language instruction from user.")
    previous_response_id: Optional[str] = Field(None, description="Optional: chain conversation state.")

class PlanResponse(BaseModel):
    response_id: Optional[str]
    plan: Dict[str, Any]
    validation_errors: List[str] = []
    raw_output_text: Optional[str] = None


# -----------------------------
# App
# -----------------------------
app = FastAPI(title="OMY LLM Gateway", version="0.1.0")
client = OpenAI()


@app.post("/plan", response_model=PlanResponse)
def create_plan(req: PlanRequest):
    state_summary = fetch_robot_state_summary()

    # If the robot is clearly unsafe, short-circuit to STOP plan without spending tokens.
    if str(state_summary.get("robot_mode", "")).upper() in {"ESTOP", "ERROR"}:
        stop_plan = {
            "intent": "STOP",
            "plan_id": f"plan_{int(time.time())}",
            "requires_user_confirmation": False,
            "plan": [],
            "user_message": "로봇 상태가 안전하지 않아 동작을 중단합니다.",
            "safety_notes": "ESTOP/ERROR 상태 해제 후 다시 시도하세요."
        }
        audit_log({"type": "plan", "mode": "short_circuit_stop", "req": req.model_dump(), "state": state_summary, "plan": stop_plan})
        return PlanResponse(response_id=None, plan=stop_plan, validation_errors=[])

    # Build request
    input_items = build_user_input(req.user_command, state_summary)

    # Structured Outputs in Responses API: use text.format json_schema + strict
    # (Docs: use text.format in Responses, not response_format) :contentReference[oaicite:3]{index=3}
    try:
        response = client.responses.create(
            model=OPENAI_MODEL,
            input=input_items,
            instructions=SYSTEM_INSTRUCTIONS,
            text={
                "format": {
                    "type": "json_schema",
                    "name": RESPONSE_SCHEMA_NAME,
                    "strict": True,
                    "schema": RESPONSE_SCHEMA
                }
            },
            store=OPENAI_STORE,
            previous_response_id=req.previous_response_id
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"OpenAI API error: {e}")

    # The SDK provides output_text helper (docs example) :contentReference[oaicite:4]{index=4}
    raw = getattr(response, "output_text", None)
    if raw is None:
        # fallback: best-effort
        raw = str(response)

    # Parse JSON
    try:
        plan_obj = json.loads(raw)
    except Exception as e:
        audit_log({"type": "plan_parse_fail", "req": req.model_dump(), "state": state_summary, "raw": raw, "err": str(e)})
        raise HTTPException(status_code=500, detail=f"Model output was not valid JSON: {e}")

    # Validate tool calls locally (allowlist + per-tool schema)
    validation_errors = validate_plan_against_tools(plan_obj)

    audit_log({
        "type": "plan",
        "req": req.model_dump(),
        "state": state_summary,
        "openai_response_id": getattr(response, "id", None),
        "raw_output_text": raw,
        "plan": plan_obj,
        "validation_errors": validation_errors
    })

    return PlanResponse(
        response_id=getattr(response, "id", None),
        plan=plan_obj,
        validation_errors=validation_errors,
        raw_output_text=raw
    )


@app.get("/health")
def health():
    return {"ok": True, "model": OPENAI_MODEL}
