#!/usr/bin/env python3
import math
from typing import List, Optional

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState

from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, RobotState, MotionPlanRequest
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import PositionIKRequest, Constraints, JointConstraint, RobotState
from rclpy.duration import Duration
from rclpy.time import Time

from franka_msgs.action import MoveEePose, OpenGripper, CloseGripper, MoveJoints , SetGripperJoint
import time

import json
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import CollisionObject, PlanningScene, AttachedCollisionObject
from moveit_msgs.msg import ObjectColor
from std_msgs.msg import ColorRGBA

from geometry_msgs.msg import PointStamped
from tf2_ros import TransformException
import tf2_ros
try:
    from tf2_geometry_msgs import do_transform_point
except Exception:
    from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point

from copy import deepcopy

def quat_to_rpy(qx, qy, qz, qw):
    # ZYX (roll, pitch, yaw)
    # 참고: 일반적인 ROS 관례와 동일한 수식
    sinr_cosp = 2.0 * (qw*qx + qy*qz)
    cosr_cosp = 1.0 - 2.0 * (qx*qx + qy*qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw*qy - qz*qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi/2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw*qz + qx*qy)
    cosy_cosp = 1.0 - 2.0 * (qy*qy + qz*qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def quat_from_rpy(roll, pitch, yaw):
    cr = math.cos(roll * 0.5);  sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5); sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5);   sy = math.sin(yaw * 0.5)

    qx = sr*cp*cy - cr*sp*sy
    qy = cr*sp*cy + sr*cp*sy
    qz = cr*cp*sy - sr*sp*cy
    qw = cr*cp*cy + sr*sp*sy
    return qx, qy, qz, qw



def _now0(ps: PoseStamped):
    # time=0 => latest TF / move_group current state 사용을 유도
    ps.header.stamp.sec = 0
    ps.header.stamp.nanosec = 0
    return ps
class FrankaSkillServer(Node):
    def __init__(self):
        super().__init__("franka_skill_server")
        self._cbg = ReentrantCallbackGroup()  
        cbg = self._cbg            
    
        # ---- Params ----
        self.declare_parameter("arm_group", "arm")
        self.declare_parameter("gripper_group", "gripper")
        self.declare_parameter("planning_pipeline", "ompl")
        self.declare_parameter("planner_id", "")  # empty => default
        self.declare_parameter("planning_frame", "link0")
        self.declare_parameter("ik_timeout_s", 0.5)
        self.declare_parameter(
            "arm_joints",
            ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        )

        self.declare_parameter("angle_wrap_joints", ["joint1"])
        # wrap 후보를 [-pi, pi]로 정규화해서 선택할지
        self.declare_parameter("wrap_to_pi", True)

        self._angle_wrap_joints = list(self.get_parameter("angle_wrap_joints").value)
        self._wrap_to_pi = bool(self.get_parameter("wrap_to_pi").value)


        self.arm_group = self.get_parameter("arm_group").value
        self.gripper_group = self.get_parameter("gripper_group").value
        self.pipeline = self.get_parameter("planning_pipeline").value
        self.planner_id = self.get_parameter("planner_id").value
        self.planning_frame = self.get_parameter("planning_frame").value
        self.ik_timeout_s = float(self.get_parameter("ik_timeout_s").value)
        self.ik_timeout_s = float(self.get_parameter("ik_timeout_s").value)
        self.arm_joints = self.get_parameter("arm_joints").value  # python list[str]

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)


        # ---- Joint state cache ----
        self._last_js: Optional[JointState] = None
        self._last_js_map = {}        
        self._last_js_ts = 0.0
        self._js_ready = False
        self._js_sub = self.create_subscription(
            JointState, "/joint_states", self._on_joint_states, 50, callback_group=cbg
        )
        self.declare_parameter("max_joint_jump_rad", 2.5)   # 필요시 0.8~1.5 튜닝
        self.declare_parameter("joint_goal_tol", 0.01)      # goal tolerance (rad)
        self._max_joint_jump = float(self.get_parameter("max_joint_jump_rad").value)
        self._joint_goal_tol = float(self.get_parameter("joint_goal_tol").value)


        # ---- Forbidden boxes -> PlanningScene ----
        self.declare_parameter("forbidden_boxes_json", "[]")
        self.declare_parameter("forbidden_publish_retries", 3)     # 몇 번 뿌릴지 (ROS2는 latched가 없어서)
        self.declare_parameter("forbidden_publish_period_s", 0.8)  # 간격

        self._planning_frame = str(self.get_parameter("planning_frame").value)
        self._forbidden_boxes = self._load_forbidden_boxes(str(self.get_parameter("forbidden_boxes_json").value))

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,  
        )
        self._planning_scene_pub = self.create_publisher(PlanningScene, "/planning_scene", qos)

        self._forbidden_left = int(self.get_parameter("forbidden_publish_retries").value)

        if self._forbidden_boxes:
            # move_group/PlanningSceneMonitor 구독 준비 시간을 주기 위해 timer로 N회 publish
            period = float(self.get_parameter("forbidden_publish_period_s").value)
            self._forbidden_timer = self.create_timer(period, self._publish_forbidden_boxes_timer_cb)
        else:
            self.get_logger().info("[SCENE] forbidden_boxes_json empty. skip.")


        # ---- Find + create MoveGroup action client ----
        self._move_group_action = self._find_action_server_name(
            MoveGroup, ["/move_action", "/move_group/move_action"]
        )
        if self._move_group_action is None:
            raise RuntimeError("MoveGroup action server not found. Check `ros2 action list`.")

        self._ac_movegroup = ActionClient(self, MoveGroup, self._move_group_action, callback_group=cbg)
        if not self._ac_movegroup.wait_for_server(timeout_sec=15.0):
            raise RuntimeError(f"MoveGroup action server not ready after 15s: {self._move_group_action}")


        # ---- Find + create IK service client ----
        self._ik_srv = self._find_service_name(
            GetPositionIK, ["/compute_ik", "/move_group/compute_ik"]
        )
        if self._ik_srv is None:
            raise RuntimeError("GetPositionIK service not found. Check `ros2 service list`.")

        self._ik_client = self.create_client(GetPositionIK, self._ik_srv, callback_group=cbg)
        if not self._ik_client.wait_for_service(timeout_sec=15.0):
            raise RuntimeError(f"GetPositionIK service not ready after 15s: {self._ik_srv}")

        # ---- Skill actions ----
        self._as_move = ActionServer(
            self, MoveEePose, "franka/move_ee_pose", self._handle_move_ee_pose, callback_group=cbg
        )
        self._as_open = ActionServer(
            self, OpenGripper, "franka/open_gripper", self._handle_open_gripper, callback_group=cbg
        )
        self._as_close = ActionServer(
            self, CloseGripper, "franka/close_gripper", self._handle_close_gripper, callback_group=cbg
        )
        self._as_move_j = ActionServer(
            self, MoveJoints, "franka/move_joints", self._handle_move_joints, callback_group=cbg
        )
        self._as_set_gripper = ActionServer(
            self,
            SetGripperJoint,
            "franka/set_gripper_joint",
            self._handle_set_gripper_joint,
            callback_group=cbg,
        )

        self.get_logger().info(f"Using MoveGroup action: {self._move_group_action}")
        self.get_logger().info(f"Using IK service: {self._ik_srv}")
        self.get_logger().info("franka_skill_server ready (via /move_group).")
        

    def _on_joint_states(self, msg: JointState):
        self._last_js = msg
        if msg.name and msg.position and len(msg.name) == len(msg.position):
            self._last_js_map = {n: float(p) for n, p in zip(msg.name, msg.position)}
            self._js_ready = True

    def _get_joint_pos(self, joint_name: str, timeout_s: float = 0.3):
        end = time.time() + timeout_s
        while time.time() < end:
            m = getattr(self, "_last_js_map", None) or {}
            if joint_name in m:
                return float(m[joint_name])
            time.sleep(0.01)
        return None



    def _robot_state_from_joint_states(self) -> Optional[RobotState]:
        if not self._js_ready or self._last_js is None:
            return None
        rs = RobotState()
        rs.is_diff = True
        rs.joint_state = self._last_js
        return rs


    def _find_action_server_name(self, action_type, candidates):
        # Jazzy rclpy graph: get_action_names_and_types() exists
        t0 = time.time()
        while time.time() - t0 < 10.0 and rclpy.ok():
            try:
                names_and_types = self.get_action_names_and_types()
            except Exception:
                names_and_types = []
            available = {n for (n, _types) in names_and_types}
            for n in candidates:
                if n in available:
                    return n
            time.sleep(0.1)

        # fallback: try waiting by actually creating ActionClient (stronger)
        for n in candidates:
            ac = ActionClient(self, action_type, n)
            if ac.wait_for_server(timeout_sec=0.5):
                ac.destroy()
                return n
            ac.destroy()
        return None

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

    def _transform_xyz(self, x: float, y: float, z: float, src_frame: str, dst_frame: str,
                    timeout_s: float = 0.2):
        ps = PointStamped()
        # ps.header.stamp = rclpy.time.Time().to_msg()
        ps.header.stamp = Time().to_msg() 
        ps.header.frame_id = src_frame
        ps.point.x, ps.point.y, ps.point.z = float(x), float(y), float(z)

        try:
            if not self._tf_buffer.can_transform(dst_frame, src_frame, rclpy.time.Time(),
                                                timeout=Duration(seconds=timeout_s)):
                return None
            tf = self._tf_buffer.lookup_transform(dst_frame, src_frame, rclpy.time.Time())
            from tf2_geometry_msgs import do_transform_point
            out = do_transform_point(ps, tf)
            return (float(out.point.x), float(out.point.y), float(out.point.z))
        except Exception as e:
            self.get_logger().warn(f"[SCENE] TF failed {src_frame}->{dst_frame}: {e}")
            return None


    def _norm_to_pi(self, a: float) -> float:
            # [-pi, pi]
            return math.atan2(math.sin(a), math.cos(a))

    def _wrap_goal_near_current(self, goal: float, cur: float) -> float:
        """
        goal을 cur에 가장 가까운 (goal + 2kπ) 표현으로 바꿈.
        wrap_to_pi=True이면 후보들을 [-pi, pi]로 정규화 후 선택.
        """
        two_pi = 2.0 * math.pi
        cands = [goal, goal + two_pi, goal - two_pi]

        if self._wrap_to_pi:
            cands = [self._norm_to_pi(x) for x in cands]

        # cur 기준으로 가장 가까운 후보 선택
        best = min(cands, key=lambda x: abs(x - cur))
        return best

    def _shortest_ang_dist(self, a: float, b: float) -> float:
        """
        a->b 최단 각도 거리(절댓값) 반환. (2π wrap 고려)
        """
        return abs(self._norm_to_pi(b - a))


    # ----------------- core: pose -> IK -> MoveGroup -----------------
    def _robot_state_from_joint_states(self) -> Optional[RobotState]:
        js = self._last_js
        if js is None or len(js.name) == 0:
            return None
        rs = RobotState()
        rs.is_diff = True
        rs.joint_state = js
        return rs

    def _call_ik(self, pose: PoseStamped, group_name: str) -> Optional[RobotState]:
        req = GetPositionIK.Request()
        req.ik_request.group_name = group_name
        req.ik_request.pose_stamped = _now0(pose)
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout.sec = int(self.ik_timeout_s)
        req.ik_request.timeout.nanosec = int((self.ik_timeout_s - int(self.ik_timeout_s)) * 1e9)

        # start_state를 넣어주면 IK 안정성이 올라감
        rs = self._robot_state_from_joint_states()
        if rs is not None:
            req.ik_request.robot_state = rs

        fut = self._ik_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        res = fut.result()
        if res is None:
            return None
        # error_code.val == 1 (SUCCESS) 가 정상
        if getattr(res.error_code, "val", 0) != 1:
            self.get_logger().error(f"IK failed, error_code={res.error_code.val}")
            return None
        return res.solution

    def _compute_ik_seeded(
        self,
        target_ps: PoseStamped,
        group_name: str,
        joint_names: List[str],
        timeout_s: float = 0.25,
    ) -> Optional[dict]:
        """
        return: {joint_name: position, ...} (arm 관절만)
        """
        if not self._js_ready:
            self.get_logger().warn("No joint_states yet; cannot seed IK.")
            return None

        # seed 구성
        seed = JointState()
        seed.name = []
        seed.position = []
        for jn in joint_names:
            if jn not in self._last_js_map:
                self.get_logger().warn(f"Seed joint missing: {jn}")
                return None
            seed.name.append(jn)
            seed.position.append(self._last_js_map[jn])

        req = GetPositionIK.Request()
        req.ik_request = PositionIKRequest()
        req.ik_request.group_name = group_name
        req.ik_request.pose_stamped = _now0(target_ps)  # stamp=0 => latest
        req.ik_request.robot_state = RobotState()
        req.ik_request.robot_state.joint_state = seed
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout = Duration(seconds=timeout_s).to_msg()

        fut = self._ik_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout_s + 0.3)
        if fut.result() is None:
            self.get_logger().warn("IK service call failed")
            return None

        res = fut.result()
        if res.error_code.val != 1:
            self.get_logger().warn(f"IK failed, error_code={res.error_code.val}")
            return None

        sol = res.solution.joint_state
        sol_map = {n: float(p) for n, p in zip(sol.name, sol.position)}

        out = {}
        for jn in joint_names:
            if jn not in sol_map:
                self.get_logger().warn(f"IK solution missing joint: {jn}")
                return None
            out[jn] = sol_map[jn]

        return out


    def _compute_ik_seeded_relaxed(
        self,
        target_ps: PoseStamped,
        group_name: str,
        joint_names: List[str],
        timeout_s: float = 0.25,
    ):
        """
        1) 원래 orientation으로 IK 시도
        2) 실패하면 yaw는 고정하고 roll/pitch를 몇 개 후보로 스윕해서 재시도
        """
        # 1) original
        sol = self._compute_ik_seeded(target_ps, group_name, joint_names, timeout_s=timeout_s)
        if sol is not None:
            return sol

        # 2) relax: sweep roll/pitch around current
        q = target_ps.pose.orientation
        base_r, base_p, base_y = quat_to_rpy(q.x, q.y, q.z, q.w)

        # # 너무 많이 돌릴 필요 없음 (7~13개면 충분)
        # sweep_deg = [0, 10, -10, 20, -20, 30, -30]
        # # roll/pitch 둘 다 흔들면 조합 폭발하니, 우선 pitch만 흔들고 필요시 roll도 조금
        # roll_sweep_deg = [0, 10, -10]

        sweep_deg = [0, 5, -5, 10, -10, 15, -15]     # pitch
        roll_sweep_deg = [0, 5, -5]             


        for dr in roll_sweep_deg:
            r = base_r + math.radians(dr)
            for dp in sweep_deg:
                p = base_p + math.radians(dp)
                y = base_y  # yaw 고정

                ps = deepcopy(target_ps)
                qx, qy, qz, qw = quat_from_rpy(r, p, y)
                ps.pose.orientation.x = qx
                ps.pose.orientation.y = qy
                ps.pose.orientation.z = qz
                ps.pose.orientation.w = qw

                sol = self._compute_ik_seeded(ps, group_name, joint_names, timeout_s=timeout_s)
                if sol is not None:
                    self.get_logger().warn(
                        f"[IK] relaxed orientation success (dr={dr}deg, dp={dp}deg)"
                    )
                    return sol

        return None




    def _constraints_from_robot_state(self, rs: RobotState, joint_names: List[str]) -> Constraints:
        # rs.joint_state에 모든 joint가 들어있을 수 있으니, group joint들만 골라서 목표로 만듦
        name_to_pos = {n: p for n, p in zip(rs.joint_state.name, rs.joint_state.position)}
        c = Constraints()
        for jn in joint_names:
            if jn not in name_to_pos:
                continue
            jc = JointConstraint()
            jc.joint_name = jn
            jc.position = float(name_to_pos[jn])
            
            jc.tolerance_above = 1e-3
            jc.tolerance_below = 1e-3
            jc.weight = 1.0
            c.joint_constraints.append(jc)
        return c

    def _send_movegroup_joint_goal(
        self,
        group_name: str,
        joint_goal: dict,
        planning_time_s: float,
        vel_scale: float,
        acc_scale: float,
        plan_only: bool = False,
    ) -> bool:
        # joint_goal: {"joint1": val, ...}
        c = Constraints()
        for jn, pos in joint_goal.items():
            jc = JointConstraint()
            jc.joint_name = str(jn)
            jc.position = float(pos)
            tol = float(self._joint_goal_tol)
            jc.tolerance_above = tol
            jc.tolerance_below = tol
            jc.weight = 1.0
            c.joint_constraints.append(jc)

        goal = MoveGroup.Goal()
        goal.request.group_name = group_name
        goal.request.pipeline_id = self.pipeline
        goal.request.planner_id = self.planner_id
        goal.request.allowed_planning_time = float(planning_time_s)
        goal.request.num_planning_attempts = 3
        goal.request.max_velocity_scaling_factor = float(vel_scale)
        goal.request.max_acceleration_scaling_factor = float(acc_scale)
        goal.request.goal_constraints = [c]

        rs = self._robot_state_from_joint_states()
        if rs is not None:
            goal.request.start_state = rs

        goal.planning_options.plan_only = bool(plan_only)
        goal.planning_options.look_around = False
        goal.planning_options.replan = False

        send_fut = self._ac_movegroup.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_fut, timeout_sec=5.0)
        gh = send_fut.result()
        if gh is None or not gh.accepted:
            self.get_logger().error("MoveGroup goal rejected")
            return False

        res_fut = gh.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut, timeout_sec=30.0)
        res = res_fut.result()
        if res is None:
            self.get_logger().error("MoveGroup result timeout")
            return False

        # MoveIt error_code: 1=SUCCESS
        ok = getattr(res.result.error_code, "val", 0) == 1
        self.get_logger().info(f"MoveGroup done, error_code={res.result.error_code.val}")


        return ok


    def _make_joint_constraints(self, joint_name: str, position: float, tol: float) -> Constraints:
        jc = JointConstraint()
        jc.joint_name = joint_name
        jc.position = float(position)
        jc.tolerance_above = float(tol)
        jc.tolerance_below = float(tol)
        jc.weight = 1.0

        c = Constraints()
        c.joint_constraints = [jc]
        return c


    def _build_movegroup_goal_for_joint(self, group: str, joint_name: str, position: float,
                                    tol: float, planning_time_s: float) -> MoveGroup.Goal:
        req = MotionPlanRequest()
        req.group_name = group
        req.allowed_planning_time = float(planning_time_s)

        # planning pipeline/planner 지정 (네 파라미터 그대로 사용)
        # MoveGroup 쪽 설정에 따라 아래 필드가 먹히는/안먹히는 경우가 있어도,
        # 비워두면 default pipeline 사용됨.
        if self.pipeline:
            req.pipeline_id = self.pipeline
        if self.planner_id:
            req.planner_id = self.planner_id

        req.goal_constraints = [self._make_joint_constraints(joint_name, position, tol)]

        goal = MoveGroup.Goal()
        goal.request = req
        goal.planning_options.plan_only = False
        goal.planning_options.replan = False
        return goal


    def _load_forbidden_boxes(self, s: str):
        """
        forbidden_boxes_json format:
        [
        {"id":"HUMAN_SIDE","frame":"link0",
        "xmin":..,"xmax":..,"ymin":..,"ymax":..,"zmin":..,"zmax":..},
        ...
        ]
        """
        try:
            arr = json.loads(s) if s else []
            if not isinstance(arr, list):
                return []
            out = []
            for b in arr:
                if not isinstance(b, dict):
                    continue
                out.append({
                    "id": str(b.get("id", b.get("name", "forbidden_box"))),
                    "frame": str(b.get("frame", self._planning_frame)),
                    "xmin": float(b["xmin"]), "xmax": float(b["xmax"]),
                    "ymin": float(b["ymin"]), "ymax": float(b["ymax"]),
                    "zmin": float(b["zmin"]), "zmax": float(b["zmax"]),
                })
            return out
        except Exception as e:
            self.get_logger().error(f"[SCENE] forbidden_boxes_json parse failed: {e}")
            return []

    def _aabb_to_box_pose_size(self, xmin, xmax, ymin, ymax, zmin, zmax):
        sx = float(xmax) - float(xmin)
        sy = float(ymax) - float(ymin)
        sz = float(zmax) - float(zmin)
        cx = (float(xmin) + float(xmax)) * 0.5
        cy = (float(ymin) + float(ymax)) * 0.5
        cz = (float(zmin) + float(zmax)) * 0.5

        pose = Pose()
        pose.position.x = cx
        pose.position.y = cy
        pose.position.z = cz
        pose.orientation.w = 1.0  # axis-aligned
        return pose, (sx, sy, sz)

    def publish_forbidden_boxes_once(self) -> int:
        if not self._forbidden_boxes:
            return 0

        cos = []
        ps = PlanningScene()
        ps.is_diff = True

        # (1) 먼저 필요한 TF가 다 준비됐는지 체크
        from rclpy.duration import Duration
        need_frames = sorted({b.get("frame","") for b in self._forbidden_boxes if b.get("frame","")})
        for src in need_frames:
            if src == self._planning_frame:
                continue
            ok = self._tf_buffer.can_transform(
                self._planning_frame, src, Time(), timeout=Duration(seconds=1.0)
            )
            if not ok:
                self.get_logger().warn(f"[SCENE] TF not ready yet: {src}->{self._planning_frame} (skip this round)")
                return 0  #

        # (2) 이제 변환 수행
        for b in self._forbidden_boxes:
            b2 = self._aabb_to_aabb_in_frame(b, self._planning_frame)
            if b2 is None:
                self.get_logger().warn(f"[SCENE] box '{b.get('id','?')}' TF transform failed, skipped.")
                continue

            pose, (sx, sy, sz) = self._aabb_to_box_pose_size(
                b2["xmin"], b2["xmax"], b2["ymin"], b2["ymax"], b2["zmin"], b2["zmax"]
            )
            if sx <= 0 or sy <= 0 or sz <= 0:
                continue

            prim = SolidPrimitive()
            prim.type = SolidPrimitive.BOX
            prim.dimensions = [float(sx), float(sy), float(sz)]

            obj = CollisionObject()
            obj.id = b2["id"]
            obj.header.frame_id = self._planning_frame
            obj.primitives = [prim]
            obj.primitive_poses = [pose]
            obj.operation = CollisionObject.ADD
            cos.append(obj)


        ps.object_colors = []
        for obj in cos:
            oc = ObjectColor()
            oc.id = obj.id
            oc.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.5)
            ps.object_colors.append(oc)

        ps.world.collision_objects = cos
        self._planning_scene_pub.publish(ps)

        
        self.get_logger().info(f"[SCENE] published forbidden boxes: {len(cos)} (diff)")
        return len(cos)

    def _publish_forbidden_boxes_timer_cb(self):
        if self._forbidden_left <= 0:
            try:
                self.destroy_timer(self._forbidden_timer)
            except Exception:
                pass
            return

        # 이번 라운드에서 publish가 "실제로 1개 이상" 되었을 때만 카운트 차감
        published = self.publish_forbidden_boxes_once()
        if published > 0:
            self._forbidden_left -= 1

    def _aabb_to_aabb_in_frame(self, box: dict, dst_frame: str):
        src = box.get("frame", "")
        if not src or src == dst_frame:
            # frame이 없거나 이미 dst면 그대로
            out = dict(box)
            out["frame"] = dst_frame
            return out

        xs = [float(box["xmin"]), float(box["xmax"])]
        ys = [float(box["ymin"]), float(box["ymax"])]
        zs = [float(box["zmin"]), float(box["zmax"])]

        corners = [(x, y, z) for x in xs for y in ys for z in zs]

        pts = []
        for (x, y, z) in corners:
            p = self._transform_xyz(x, y, z, src_frame=src, dst_frame=dst_frame)
            if p is None:
                return None
            pts.append(p)

        X = [p[0] for p in pts]
        Y = [p[1] for p in pts]
        Z = [p[2] for p in pts]

        out = dict(box)
        out["frame"] = dst_frame
        out["xmin"], out["xmax"] = min(X), max(X)
        out["ymin"], out["ymax"] = min(Y), max(Y)
        out["zmin"], out["zmax"] = min(Z), max(Z)
        return out


    # def add_object_box_to_world(self, obj_id: str, frame: str,
    #                         x: float, y: float, z: float,
    #                         sx: float, sy: float, sz: float):
    #     prim = SolidPrimitive()
    #     prim.type = SolidPrimitive.BOX
    #     prim.dimensions = [float(sx), float(sy), float(sz)]

    #     pose = Pose()
    #     pose.position.x = float(x)
    #     pose.position.y = float(y)
    #     pose.position.z = float(z)
    #     pose.orientation.w = 1.0

    #     co = CollisionObject()
    #     co.id = obj_id
    #     co.header.frame_id = frame
    #     co.primitives = [prim]
    #     co.primitive_poses = [pose]
    #     co.operation = CollisionObject.ADD

    #     ps = PlanningScene()
    #     ps.is_diff = True
    #     ps.world.collision_objects = [co]

    #     self._planning_scene_pub.publish(ps)
    #     self.get_logger().info(f"[SCENE] world object added: {obj_id} size=({sx:.3f},{sy:.3f},{sz:.3f})")

    # def attach_object_to_link(self, obj_id: str, link_name: str, touch_links: list):
    #     aco = AttachedCollisionObject()
    #     aco.link_name = link_name
    #     aco.object.id = obj_id
    #     aco.object.operation = CollisionObject.ADD
    #     aco.touch_links = list(touch_links)

    #     ps = PlanningScene()
    #     ps.is_diff = True
    #     ps.robot_state.attached_collision_objects = [aco]

    #     self._planning_scene_pub.publish(ps)
    #     self.get_logger().info(f"[SCENE] attached object: {obj_id} -> {link_name}")

    # ----------------- Action handlers -----------------
    async def _handle_move_ee_pose(self, goal_handle):
        req = goal_handle.request
        target: PoseStamped = req.target
        arm_joints = self.arm_joints
            # 1) seeded IK로 "현재 관절에 가까운 해" 얻기
        # ik_joint_goal = self._compute_ik_seeded(
        #     target_ps=target,
        #     group_name=self.arm_group,
        #     joint_names=arm_joints,
        #     timeout_s=self.ik_timeout_s,
        # )

        ik_joint_goal = self._compute_ik_seeded_relaxed(
            target_ps=target,
            group_name=self.arm_group,
            joint_names=arm_joints,
            timeout_s=self.ik_timeout_s,   # 여기 그대로
        )

        if ik_joint_goal is None:
            result = MoveEePose.Result()
            result.success = False
            result.message = "IK failed (seeded)"
            goal_handle.succeed()
            return result

        if self._js_ready:
                    max_jump = 0.0

                    for jn in arm_joints:
                        if jn not in self._last_js_map:
                            self.get_logger().warn(f"Current joint missing in joint_states: {jn}")
                            continue

                        c = float(self._last_js_map[jn])
                        g = float(ik_joint_goal[jn])

                        # wrap이 허용된 joint는 "현재에 가장 가까운 표현"으로 goal을 바꿔치기
                        if jn in self._angle_wrap_joints:
                            g_wrapped = self._wrap_goal_near_current(g, c)
                            ik_joint_goal[jn] = g_wrapped
                            jump = self._shortest_ang_dist(c, g_wrapped)
                        else:
                            jump = abs(g - c)

                        if jump > max_jump:
                            max_jump = jump

                    if max_jump > self._max_joint_jump:
                        result = MoveEePose.Result()
                        result.success = False
                        result.message = f"Rejected: joint jump too large ({max_jump:.3f} rad)"
                        goal_handle.succeed()
                        return result

        # 3) IK 관절해를 목표로 MoveGroup (joint constraints)
        vel_scale = 0.2 if req.speed_level <= 1 else (0.5 if req.speed_level == 2 else 1.0)
        acc_scale = vel_scale

        ok = self._send_movegroup_joint_goal(
            group_name=self.arm_group,
            joint_goal=ik_joint_goal,
            planning_time_s=req.planning_time_s if req.planning_time_s > 0.0 else 3.0,
            vel_scale=vel_scale,
            acc_scale=acc_scale,
            plan_only=False,
        )

        result = MoveEePose.Result()
        result.success = bool(ok)
        result.message = "ok" if ok else "planning/execution failed"
        goal_handle.succeed()
        return result

    async def _handle_open_gripper(self, goal_handle):
        width = float(goal_handle.request.width_mm)

        # width_mm -> joint 값 매핑은 로봇마다 다름.
        # 네 SRDF에서 gripper open=0, close=1.1 이므로 open=0로 고정.
        ok = self._send_movegroup_joint_goal(
            group_name=self.gripper_group,
            joint_goal={"rh_r1_joint": 0.0},
            planning_time_s=2.0,
            vel_scale=1.0,
            acc_scale=1.0,
            plan_only=False,
        )

        result = OpenGripper.Result()
        result.success = bool(ok)
        result.message = f"open(width_mm={width})"
        goal_handle.succeed()
        return result

    async def _handle_close_gripper(self, goal_handle):
        level = int(goal_handle.request.force_level)

        # force_level -> close angle (임시 맵)
        close_pos = 0.6 if level <= 1 else (0.9 if level == 2 else 1.1)

        ok = self._send_movegroup_joint_goal(
            group_name=self.gripper_group,
            joint_goal={"rh_r1_joint": close_pos},
            planning_time_s=2.0,
            vel_scale=1.0,
            acc_scale=1.0,
            plan_only=False,
        )

        result = CloseGripper.Result()
        result.success = bool(ok)
        result.message = f"close(force_level={level})"
        goal_handle.succeed()
        return result

    async def _handle_move_joints(self, goal_handle):
        goal = goal_handle.request
        names = list(goal.joint_names)
        pos = list(goal.joint_positions)

        if len(names) == 0 or len(names) != len(pos):
            goal_handle.abort()
            result = MoveJoints.Result()
            result.success = False
            result.message = "invalid joint list"
            return result

        # MoveGroup goal 구성 (joint constraints)
        mg_goal = MoveGroup.Goal()
        mg_goal.request.group_name = self.arm_group

        c = Constraints()
        c.name = "home_joints"
        for n, p in zip(names, pos):
            jc = JointConstraint()
            jc.joint_name = n
            jc.position = float(p)
            jc.tolerance_above = 1e-3
            jc.tolerance_below = 1e-3
            jc.weight = 1.0
            c.joint_constraints.append(jc)

        mg_goal.request.goal_constraints = [c]
        mg_goal.request.allowed_planning_time = float(goal.planning_time_s)
        mg_goal.request.num_planning_attempts = 1
        mg_goal.request.max_velocity_scaling_factor = self._speed_to_vel(float(goal.speed_level))
        mg_goal.request.max_acceleration_scaling_factor = self._speed_to_acc(float(goal.speed_level))

        # pipeline/planner
        mg_goal.request.pipeline_id = self.pipeline
        if self.planner_id:
            mg_goal.request.planner_id = self.planner_id

        # send
        # client = ActionClient(self, MoveGroup, self._move_group_action, callback_group=self._cbg)
        client = self._ac_movegroup
        if not client.wait_for_server(timeout_sec=2.0):
            goal_handle.abort()
            result = MoveJoints.Result()
            result.success = False
            result.message = "move_group action not ready"
            return result

        fut = client.send_goal_async(mg_goal)
        await fut
        gh = fut.result()
        if not gh.accepted:
            goal_handle.abort()
            result = MoveJoints.Result()
            result.success = False
            result.message = "move_group rejected"
            return result

        rf = gh.get_result_async()
        await rf
        res = rf.result().result

        ok = (res.error_code.val == 1)
        if ok:
            goal_handle.succeed()
        else:
            goal_handle.abort()

        result = MoveJoints.Result()
        result.success = bool(ok)
        result.message = f"MoveGroup done, error_code={res.error_code.val}"
        return result

    def _speed_to_vel(self, speed_level: float) -> float:
        # 1/2/3 => 0.2/0.5/0.8 같은 식 (원하면 조정)
        if speed_level <= 1:
            return 0.2
        if speed_level <= 2:
            return 0.5
        return 0.8

    def _speed_to_acc(self, speed_level: float) -> float:
        if speed_level <= 1:
            return 0.2
        if speed_level <= 2:
            return 0.5
        return 0.8

    async def _handle_set_gripper_joint(self, goal_handle):
        goal = goal_handle.request

        joint_name = goal.joint_name if goal.joint_name else "rh_r1_joint"
        position = float(goal.position)
        tol = float(goal.tolerance) if goal.tolerance > 0.0 else 0.01
        planning_time_s = float(goal.planning_time_s) if goal.planning_time_s > 0.0 else 2.0

        # (안전) 범위 클램프: SRDF 기준 open=0, close=1.1
        position = max(0.0, min(1.1, position))

        # joint_name / planning_time_s 제대로 사용
        ok_plan = self._send_movegroup_joint_goal(
            group_name=self.gripper_group,
            joint_goal={joint_name: position},
            planning_time_s=planning_time_s,
            vel_scale=1.0,
            acc_scale=1.0,
            plan_only=False,
        )

        ok = bool(ok_plan)
        result = SetGripperJoint.Result()
        result.success = ok
        result.message = f"gripper set joint (ok_plan={ok_plan})"
        goal_handle.succeed()
        return result


def main():
    rclpy.init()
    node = FrankaSkillServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():          #  이미 shutdown 되었는지 체크
                rclpy.shutdown()
        except Exception:
            pass

if __name__ == "__main__":
    main()
