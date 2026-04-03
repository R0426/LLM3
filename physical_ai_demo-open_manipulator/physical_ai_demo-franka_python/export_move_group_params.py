#!/usr/bin/env python3
import sys
import time
from typing import Any, Dict, List

import rclpy
from rclpy.node import Node
from rclpy.parameter_client import AsyncParameterClient
from rcl_interfaces.msg import ParameterType


try:
    import yaml
except ImportError:
    print("[ERROR] PyYAML not found. Install with: sudo apt install python3-yaml", file=sys.stderr)
    sys.exit(1)

def param_value_to_py(pv) -> Any:
    """
    Jazzy rclpy:
      - pv is rcl_interfaces/msg/ParameterValue
      - pv.type is int (ParameterType.*)
    """
    t = pv.type

    if t == ParameterType.PARAMETER_NOT_SET:
        return None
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

    # Unknown type (shouldn't happen)
    return None
class ParamExporter(Node):
    def __init__(self, target_node: str):
        super().__init__("move_group_param_exporter")
        self.client = AsyncParameterClient(self, target_node)

    def wait_services(self, timeout_sec=5.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_sec:
            # Jazzy: services_are_ready()
            if self.client.services_are_ready():
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return False

    def get_param_value(self, name: str):
        fut = self.client.get_parameters([name])
        while rclpy.ok() and not fut.done():
            rclpy.spin_once(self, timeout_sec=0.1)
        res = fut.result()
        if not res.values:
            return None
        return param_value_to_py(res.values[0])


    def list_all_params(self) -> List[str]:
        fut = self.client.list_parameters([], depth=10)
        while rclpy.ok() and not fut.done():
            rclpy.spin_once(self, timeout_sec=0.1)
        res = fut.result()
        return list(res.result.names)

    def get_params_chunk(self, names: List[str]) -> Dict[str, Any]:
        fut = self.client.get_parameters(names)
        while rclpy.ok() and not fut.done():
            rclpy.spin_once(self, timeout_sec=0.1)
        res = fut.result()
        out: Dict[str, Any] = {}
        for name, pv in zip(names, res.values):
            out[name] = param_value_to_py(pv)
        return out

def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} /move_group /tmp/move_group_params.yaml", file=sys.stderr)
        sys.exit(2)

    target_node = sys.argv[1]
    out_path = sys.argv[2]

    rclpy.init()
    node = ParamExporter(target_node)

    if not node.wait_services(timeout_sec=8.0):
        node.get_logger().error(f"Parameter service not ready for {target_node}")
        rclpy.shutdown()
        sys.exit(1)

    names = node.list_all_params()
    node.get_logger().info(f"Found {len(names)} params on {target_node}")

    # 너무 큰 응답을 피하기 위해 chunk로 가져오기
    CHUNK = 30
    params: Dict[str, Any] = {}
    for i in range(0, len(names), CHUNK):
        chunk = names[i:i+CHUNK]
        params.update(node.get_params_chunk(chunk))
        node.get_logger().info(f"Fetched {min(i+CHUNK, len(names))}/{len(names)}")
    
    
    critical = [
        "planning_pipelines",
        "default_planning_pipeline",
        "robot_description",
        "robot_description_semantic",
    ]
    for k in critical:
        v = params.get(k, None)
        if v is None:
            vv = node.get_param_value(k)
            if vv is not None:
                params[k] = vv

    # ROS2 params-file 포맷: /**: { ros__parameters: ... }
    doc = {"/**": {"ros__parameters": params}}

    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)

    node.get_logger().info(f"Wrote YAML to: {out_path}")
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
