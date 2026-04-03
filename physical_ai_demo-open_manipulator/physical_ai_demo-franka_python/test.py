#!/usr/bin/env python3
import sys
import yaml
import subprocess
import rclpy
from rclpy.node import Node
from rclpy.parameter_client import AsyncParameterClient
from rcl_interfaces.msg import ParameterType

def pv_to_py(pv):
    t = pv.type
    if t == ParameterType.PARAMETER_BOOL:
        return pv.bool_value
    if t == ParameterType.PARAMETER_INTEGER:
        return pv.integer_value
    if t == ParameterType.PARAMETER_DOUBLE:
        return pv.double_value
    if t == ParameterType.PARAMETER_STRING:
        return pv.string_value
    if t == ParameterType.PARAMETER_BYTE_ARRAY:
        return list(pv.byte_array_value)
    if t == ParameterType.PARAMETER_BOOL_ARRAY:
        return list(pv.bool_array_value)
    if t == ParameterType.PARAMETER_INTEGER_ARRAY:
        return list(pv.integer_array_value)
    if t == ParameterType.PARAMETER_DOUBLE_ARRAY:
        return list(pv.double_array_value)
    if t == ParameterType.PARAMETER_STRING_ARRAY:
        return list(pv.string_array_value)
    return None

def get_param_via_cli(node: str, param: str) -> str | None:
    """
    Robustly fetch big string params (URDF/SRDF) via ros2 CLI.
    Returns raw string value.
    """
    try:
        out = subprocess.check_output(
            ["ros2", "param", "get", node, param],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10.0,
        )
    except Exception as e:
        print(f"ERROR: ros2 param get failed for {node}:{param} -> {e}")
        return None

    # Format examples:
    # String value is: <robot ...>
    # String value is: "...."
    key = "String value is:"
    if key not in out:
        # sometimes: "Parameter not set"
        return None

    s = out.split(key, 1)[1].lstrip()
    # keep as-is (can include quotes). If it starts with a quote, strip only outer quotes.
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1]
    return s

class ParamGrabber(Node):
    def __init__(self):
        super().__init__("param_grabber")

    def list_params(self, node_name, prefixes=None, timeout=5.0):
        client = AsyncParameterClient(self, node_name)
        fut = client.list_parameters(prefixes=prefixes or [], depth=10)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        res = fut.result()
        if not res:
            return []
        return list(res.result.names)

    def get_many(self, node_name, names, chunk=80, timeout=15.0):
        client = AsyncParameterClient(self, node_name)
        out = {}
        for i in range(0, len(names), chunk):
            part = names[i:i+chunk]
            fut = client.get_parameters(part)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
            res = fut.result()
            if not res:
                continue
            for name, pv in zip(part, res.values):
                out[name] = pv_to_py(pv)
        return out

def main():
    out_yaml = sys.argv[1] if len(sys.argv) > 1 else "/tmp/franka_moveitpy_all.yaml"

    # 1) big params via CLI
    urdf = get_param_via_cli("/robot_state_publisher", "robot_description")
    if not urdf:
        print("ERROR: robot_description not found on /robot_state_publisher")
        sys.exit(1)

    srdf = get_param_via_cli("/move_group", "robot_description_semantic")
    if not srdf:
        print("ERROR: robot_description_semantic not found on /move_group")
        sys.exit(1)

    # 2) other params via param service
    rclpy.init()
    n = ParamGrabber()

    kin_names = n.list_params("/move_group", prefixes=["robot_description_kinematics"])
    kin = n.get_many("/move_group", kin_names) if kin_names else {}

    pipeline_prefixes = [
        "planning_pipelines", "default_planning_pipeline",
        "ompl", "chomp", "pilz_industrial_motion_planner", "stomp"
    ]
    pipe_names = []
    for p in pipeline_prefixes:
        pipe_names += n.list_params("/move_group", prefixes=[p])
    pipe = n.get_many("/move_group", sorted(set(pipe_names))) if pipe_names else {}

    ctrl_prefixes = ["moveit_controller_manager", "moveit_simple_controller_manager"]
    ctrl_names = []
    for p in ctrl_prefixes:
        ctrl_names += n.list_params("/move_group", prefixes=[p])
    ctrl = n.get_many("/move_group", sorted(set(ctrl_names))) if ctrl_names else {}

    params = {
        "robot_description": urdf,
        "robot_description_semantic": srdf,
    }
    params.update(kin)
    params.update(pipe)
    params.update(ctrl)

    doc = {"/**": {"ros__parameters": params}}
    with open(out_yaml, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False, width=120)

    print(f"OK: wrote {out_yaml}")
    rclpy.shutdown()

if __name__ == "__main__":
    main()
