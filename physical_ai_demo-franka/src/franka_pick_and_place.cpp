
#include <Eigen/Geometry>
#include <librealsense2/rs.hpp>
#include <iostream>
#include <unistd.h>     // UNIX Standard Definitions
#include <fcntl.h>      // File Control Definitions
#include <termios.h>    // POSIX Terminal Control Definitions
#include <string>
#include <sstream>
#include <iomanip>
#include <cstring>
#include <vector>
#include <cctype>
#include <cstdlib>

#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2/exceptions.h>

#include "yolo_msgs/msg/detection_info.hpp"

#define PI 3.141592

using namespace std::chrono_literals; // For using milliseconds
using namespace std;


// pixel 좌표를 camera coordinate로 변환하는 함수
Eigen::Vector3d pixel_to_camera_coordinates(int x_pixel, int y_pixel, double depth, double fx, double fy, const Eigen::Vector2d& image_center) {
    double x_camera = (x_pixel - image_center.x()) * depth / fx;
    double y_camera = (y_pixel - image_center.y()) * depth / fy;
    double z_camera = depth;

    return Eigen::Vector3d(x_camera, y_camera, z_camera);
}

// 쿼터니언을 rpy로 변환해주는 함수
Eigen::Vector3d quaternion_to_rpy(const Eigen::Quaterniond& quaternion) {
    Eigen::Vector3d rpy = quaternion.toRotationMatrix().eulerAngles(0, 1, 2);
    return rpy;
}

// 쿼터니언에 해당하는 rotation matrix를 생성하는 함수
Eigen::Matrix3d quaternion_to_rotation_matrix(const Eigen::Quaterniond& quaternion) {
    Eigen::Matrix3d rotation_matrix = quaternion.toRotationMatrix();
    return rotation_matrix;
}

// rpy에 해당하는 rotation matrix를 생성하는 함수
Eigen::Matrix3d rpy_to_rotation_matrix(const Eigen::Vector3d& rpy) {
    Eigen::AngleAxisd rollAngle(rpy.x(), Eigen::Vector3d::UnitX());
    Eigen::AngleAxisd pitchAngle(rpy.y(), Eigen::Vector3d::UnitY());
    Eigen::AngleAxisd yawAngle(rpy.z(), Eigen::Vector3d::UnitZ());

    Eigen::Quaternion<double> q = yawAngle * pitchAngle * rollAngle;
    Eigen::Matrix3d rotation_matrix = q.matrix();
    return rotation_matrix;
}

// rotation matrix와 camera position, camera coordintate를 이용하여 real coordinate 위치로 변환하는 함수  
Eigen::Vector3d translate_to_world(const Eigen::Vector3d& camera_position, const Eigen::Quaterniond& camera_orientation_quaternion, const Eigen::Vector3d& object_position_camera_frame) {

    Eigen::Matrix3d R = quaternion_to_rotation_matrix(camera_orientation_quaternion);

    Eigen::Vector3d object_position_world_frame = R * object_position_camera_frame + camera_position;
    //Eigen::Vector3d object_position_world_frame = R * object_position_camera_frame;
    return object_position_world_frame;
}

/* ------------------------------------ Gripper Function -------------------------------------*/

// 입력된 속도에 대해 16진수 명령을 유도하는 함수
string VelToHex(int velocity) {
    stringstream ss;
    if (-127 <= velocity && velocity <= 127) {
        int adjusted_val = velocity;
        
        if (velocity < 0) {
            adjusted_val = 128 + abs(velocity); // 음수 값을 변환
        }
        ss << setw(2) << setfill('0') << hex << adjusted_val;
    }
    else {
        throw invalid_argument("Wrong Velocity");
    }
    return ss.str();
}

// 입력된 각도에 대해 16진수 명령을 유도하는 함수
string AngToHex(int angle) {
    double increment_per_degree = (0x00000C80 - 0x00000000) / 360.0;
    int hex_value = static_cast<int>(increment_per_degree * angle);
    stringstream ss;
    ss << setw(8) << setfill('0') << uppercase << hex << hex_value;
    return ss.str();
}

// 16진수 문자열을 바이트 배열로 변환하는 함수
vector<unsigned char> HexStringToBytes(const string& hex) {
    vector<unsigned char> bytes;

    for (size_t i = 0; i < hex.length(); i += 2) {
        string byteString = hex.substr(i, 2);
        unsigned char byte = static_cast<unsigned char>(strtol(byteString.c_str(), nullptr, 16));
        bytes.push_back(byte);
    }

    return bytes;
}

// 16진수 데이터의 check Sum을 계산하는 함수
unsigned char CheckSum(const vector<unsigned char>& data) {
    unsigned int sum = 0;
    for (size_t i = 0; i < data.size(); i++) {
        sum += data[i];
    }
    return static_cast<unsigned char>(sum % 256);
}

// 시리얼 포트로 데이터를 전송하는 함수
void TxSerial(int serial_port, const string& data_hex) {
    cout << data_hex << "\n";
    vector<unsigned char> data = HexStringToBytes(data_hex);
    unsigned char checksum = CheckSum(data);
    data.push_back(checksum); // 체크섬 바이트 추가
    write(serial_port, data.data(), data.size());
}

/*
class CameraInfoListener : public rclcpp::Node
{
public:
    CameraInfoListener() : Node("camera_info_listener")
    {
        subscription_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            "/camera/camera/depth/camera_info", 10,
            std::bind(&CameraInfoListener::camera_info_callback, this, std::placeholders::_1));
    }
    // pixel 좌표를 camera coordinate로 변환하는 함수
    Eigen::Vector3d pixel_to_camera_coordinates(int x_pixel, int y_pixel, double depth) {
        double x_camera = (x_pixel - image_center_.x()) * depth / focal_length_x_;
        double y_camera = (y_pixel - image_center_.y()) * depth / focal_length_y_;
        double z_camera = depth;
        return Eigen::Vector3d(x_camera, y_camera, z_camera);
    }
private:
    void camera_info_callback(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
    {
        focal_length_x_ = msg->k[0]; // X 축 초점 거리
        focal_length_y_ = msg->k[4]; // Y 축 초점 거리
        image_center_ = Eigen::Vector2d(msg->k[2], msg->k[5]); // 이미지 중심 (cx, cy)
    }
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr subscription_;
    double focal_length_x_, focal_length_y_;
    Eigen::Vector2d image_center_; // 이미지 중심 (cx, cy)
};
*/

/* ------------------------------------ Main Function -------------------------------------*/

int main(int argc, char * argv[])
{


  // Create a ROS logger
  auto const LOGGER = rclcpp::get_logger("omy_pick_and_place");
  
  int img_center_x, img_center_y;
  double img_depth;
  double height;

  double box_center_x, box_center_y, box_center_z;
  bool non_detected = true;

  rclcpp::init(argc, argv);
  rclcpp::NodeOptions node_options;
  node_options.automatically_declare_parameters_from_overrides(true);
  auto move_group_node =
      rclcpp::Node::make_shared("omy_pick_and_place", node_options);

    tf2_ros::Buffer tf_buffer(move_group_node->get_clock());
    tf2_ros::TransformListener tf_listener(tf_buffer);

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(move_group_node);
    std::thread([&executor]() { executor.spin(); }).detach();

    // planning group 이름(= SRDF에 정의된 그룹 이름) 파라미터로 받기
    const std::string planning_group_arm =
        move_group_node->declare_parameter<std::string>("planning_group_arm", "arm");

    const std::string planning_group_gripper =
        move_group_node->declare_parameter<std::string>("planning_group_gripper", "gripper");

    // Arm / Gripper 각각 MoveGroupInterface 생성 (중복 선언 제거!)
    moveit::planning_interface::MoveGroupInterface move_group_arm(move_group_node, planning_group_arm);
    moveit::planning_interface::MoveGroupInterface move_group_gripper(move_group_node, planning_group_gripper);

const moveit::core::JointModelGroup* joint_model_group_arm =
  move_group_arm.getCurrentState()->getJointModelGroup(planning_group_arm);


  // ---------------------- Make plane to appropriate path planning --------------------------------------

  moveit::planning_interface::PlanningSceneInterface planning_scene_interface;
  moveit_msgs::msg::CollisionObject collision_object;
  collision_object.header.frame_id = move_group_arm.getPlanningFrame();
  collision_object.id = "ground";

  shape_msgs::msg::Plane plane_z;
  //shape_msgs::msg::Plane plane_x, plane_y, plane_z;
  //plane_x.coef = {1, 0, 0, -0.2}; // Equation of plane x = -0.1
  //plane_z.coef = {0, 1, 0, -0.2}; // Equation of plane y = -0.1
  plane_z.coef = {0, 0, 1, 0}; // Equation of plane z = 0

  geometry_msgs::msg::Pose ground_pose;
  ground_pose.orientation.w = 1.0;
  ground_pose.position.z = -0.01; // z position

  //collision_object.planes.push_back(plane_x);
  //collision_object.planes.push_back(plane_y);
  collision_object.planes.push_back(plane_z);
  collision_object.plane_poses.push_back(ground_pose);

  collision_object.operation = collision_object.ADD;

  std::vector<moveit_msgs::msg::CollisionObject> collision_objects;
  collision_objects.push_back(collision_object);
  planning_scene_interface.addCollisionObjects(collision_objects);


  
  geometry_msgs::msg::Pose home_pose;
  home_pose.position.x = 0.364080;
  home_pose.position.y = -0.137346;
  home_pose.position.z = 0.219179;

  home_pose.orientation.x = 0.492453;
  home_pose.orientation.y = 0.492437;
  home_pose.orientation.z = 0.507466;
  home_pose.orientation.w = 0.507419;


  auto go_home = [&]() {
  move_group_arm.setStartStateToCurrentState();
  move_group_arm.setPoseTarget(home_pose);
  

  moveit::planning_interface::MoveGroupInterface::Plan plan;
  auto res = move_group_arm.plan(plan);
  if (static_cast<bool>(res)) {
    move_group_arm.execute(plan);
    return true;
  } else {
    RCLCPP_ERROR(LOGGER, "Failed to plan to home_pose");
    return false;
  }
  };

    std::vector<double> home_q = move_group_arm.getCurrentJointValues();

  // ------------------------------- End of plane making ---------------------------------------------------


  // ------------------------------- Go to initial state ---------------------------------------------------

  // Get Current State

    // ARM
moveit::core::RobotStatePtr current_state_arm = move_group_arm.getCurrentState(10);
std::vector<double> q_arm;
current_state_arm->copyJointGroupPositions(joint_model_group_arm, q_arm);
move_group_arm.setStartStateToCurrentState();

// GRIPPER
moveit::core::RobotStatePtr current_state_gripper = move_group_gripper.getCurrentState(10);
const moveit::core::JointModelGroup* jmg_gripper =
    current_state_gripper->getJointModelGroup(planning_group_gripper);

std::vector<double> q_gripper;
current_state_gripper->copyJointGroupPositions(jmg_gripper, q_gripper);
move_group_gripper.setStartStateToCurrentState();




  moveit::planning_interface::MoveGroupInterface::Plan my_plan_arm1;
  // bool success = (move_group_arm.plan(my_plan_arm1) == moveit::planning_interface::MoveItErrorCode::SUCCESS);
  auto result = move_group_arm.plan(my_plan_arm1);
  bool success = (result == moveit::core::MoveItErrorCode::SUCCESS);

  // Pregrasp - Move to Picking Point
  RCLCPP_INFO(LOGGER, "Pregrasp Position");
  current_state_arm = move_group_arm.getCurrentState();
  geometry_msgs::msg::Pose start_pose = move_group_arm.getCurrentPose().pose;

  // Make waypoint vector
  std::vector<geometry_msgs::msg::Pose> waypoints;
  waypoints.push_back(start_pose); // Push start position

  // Set Target Position
  tf2::Quaternion orientation;
  orientation.setRPY(0, -PI, 0.75*PI); // Set Rotation Roll Pitch Yaw
  geometry_msgs::msg::Quaternion ros_orientation;
  ros_orientation = tf2::toMsg(orientation);  // tf2 Quaternion -> ROS msg
  geometry_msgs::msg::Pose target_pose;   // Assign Quaternion
  // target_pose.orientation = ros_orientation; 
  target_pose.orientation = home_pose.orientation;

  // target_pose.position.x = -0.230; // X 좌표
  // target_pose.position.y = 0.230;  // Y 좌표
  // target_pose.position.z = 0.350;  // Z 좌표
  // waypoints.push_back(target_pose); // Push target position

  RCLCPP_INFO(LOGGER, "Go Home Pose");
  go_home();

  // Cartesian Path planning
  moveit_msgs::msg::RobotTrajectory trajectory;
  const double eef_step = 0.01;  // 엔드 이펙터가 한 번에 이동할 최대 거리 (미터)
  const double jump_threshold = 0.0;  // 조인트가 허용하는 최대 거리, 0은 비활성화
  // double fraction = move_group_arm.computeCartesianPath(waypoints, eef_step, jump_threshold, trajectory);
  double fraction;
  // if (fraction > 0.0) {
  //   // 계획된 경로를 실행합니다.
  //   moveit::planning_interface::MoveGroupInterface::Plan my_plan;
  //   my_plan.trajectory = trajectory;
  //   move_group_arm.execute(my_plan);
    
  // }
  rclcpp::sleep_for(std::chrono::seconds(5));


  static const std::string CAMERA_LINK = "end_effector_link";

  //yolo node subscription
  auto detection_info_subscriber = move_group_node->create_subscription<yolo_msgs::msg::DetectionInfo>(
    "/yolo/detection_info", 10, [&LOGGER, &img_center_x, &img_center_y, &img_depth, &non_detected](const yolo_msgs::msg::DetectionInfo::SharedPtr msg) {
        
        img_center_x = msg->center_x;
        img_center_y = msg->center_y;
        img_depth = msg->average_depth;

        if (img_center_x != 0) non_detected = false;

    });
    
//   while (rclcpp::ok()) {
    
  // Get position and quaternion of camera
    while (rclcpp::ok()) {

if (!non_detected) {

  // ===== Intrinsics (너가 올린 CameraInfo.k 사용) =====
  const double fx = 434.19647216796875;
  const double fy = 433.62017822265625;
  const double cx = 419.5125732421875;
  const double cy = 236.25692749023438;

  // detection pixel center
  const double u = static_cast<double>(img_center_x);
  const double v = static_cast<double>(img_center_y);

  // depth (img_depth가 이미 0.376 같은 값이면 "m"로 보임)
  double z = img_depth;
  if (z > 10.0) {  // 혹시 mm로 들어오면
    z = z / 1000.0;
  }

  // ===== camera optical frame에서의 3D =====
  // camera_color_optical_frame: x right, y down, z forward
  const double x_cam = (u - cx) * z / fx;
  const double y_cam = (v - cy) * z / fy;

  geometry_msgs::msg::PointStamped p_cam;
  p_cam.header.stamp = rclcpp::Time(0);
//   p_cam.header.stamp = move_group_node->now();
  p_cam.header.frame_id = "camera_color_optical_frame"; // 너 CameraInfo frame_id와 동일
  p_cam.point.x = x_cam;
  p_cam.point.y = y_cam;
  p_cam.point.z = z;

  // ===== TF로 planning frame으로 변환 =====
  const std::string planning_frame = move_group_arm.getPlanningFrame(); // 보통 base_link/world
  geometry_msgs::msg::PointStamped p_base;

  try {
    p_base = tf_buffer.transform(p_cam, planning_frame, tf2::durationFromSec(0.2));
  } catch (const tf2::TransformException &ex) {
    RCLCPP_WARN(move_group_node->get_logger(), "TF transform failed: %s", ex.what());
    non_detected = true;
    rclcpp::sleep_for(std::chrono::milliseconds(50));
    continue;
  }

  RCLCPP_INFO(move_group_node->get_logger(),
              "Object in %s: (%.4f, %.4f, %.4f)",
              planning_frame.c_str(), p_base.point.x, p_base.point.y, p_base.point.z);
              RCLCPP_INFO(LOGGER, "Planning frame: %s", move_group_arm.getPlanningFrame().c_str());
RCLCPP_INFO(LOGGER, "EEF link: %s", move_group_arm.getEndEffectorLink().c_str());

    // ===== target_pose 생성 (물체 위로 접근) =====
    // orientation 유지 (home_pose.orientation 사용중)
    geometry_msgs::msg::Pose target_pose_local = target_pose;

    // 여기서부터가 “진짜 world 좌표”
    target_pose_local.position.x = p_base.point.x;
    target_pose_local.position.y = p_base.point.y;

    // z는 물체 “위”로 10cm 띄워서 pregrasp
    target_pose_local.position.z = p_base.point.z + 0.03;

    // (선택) TCP 오프셋/카메라 오프셋이 있으면 여기서 적용
    // target_pose_local.position.x += tcp_offset_x;
    // target_pose_local.position.y += tcp_offset_y;
    // target_pose_local.position.z += tcp_offset_z;

    move_group_arm.setStartStateToCurrentState();
    move_group_arm.setPositionTarget(
        target_pose_local.position.x,
        target_pose_local.position.y,
        target_pose_local.position.z
        );
    // move_group_arm.setPoseTarget(target_pose_local);


    // moveit::core::RobotStatePtr st = move_group_arm.getCurrentState(1.0);
    // const auto* jmg = st->getJointModelGroup(planning_group);

    // bool ik_ok = st->setFromIK(jmg, target_pose_local, 0.2);
    // RCLCPP_WARN(LOGGER, "IK %s", ik_ok ? "OK" : "FAILED");
        auto ee = move_group_arm.getCurrentPose().pose;
        RCLCPP_INFO(LOGGER, "EE now: (%.3f %.3f %.3f)",
        ee.position.x, ee.position.y, ee.position.z);

        double dx = p_base.point.x - ee.position.x;
        double dy = p_base.point.y - ee.position.y;
        double dz = p_base.point.z - ee.position.z;
        RCLCPP_INFO(LOGGER, "Delta to target: (%.3f %.3f %.3f), dist=%.3f",
        dx, dy, dz, std::sqrt(dx*dx+dy*dy+dz*dz));




    auto ee_now = move_group_arm.getCurrentPose().pose;
    target_pose_local.orientation = ee_now.orientation;

    moveit::core::RobotStatePtr st = move_group_arm.getCurrentState(1.0);
    const auto* jmg = st->getJointModelGroup(planning_group_arm);

    bool ik_ok = st->setFromIK(jmg, target_pose_local, 0.5);
    RCLCPP_WARN(LOGGER, "IK test (use current orientation): %s", ik_ok ? "OK" : "FAILED");


    moveit::planning_interface::MoveGroupInterface::Plan plan_to_target;
    auto res2 = move_group_arm.plan(plan_to_target);

    if (static_cast<bool>(res2)) {
        move_group_arm.execute(plan_to_target);

        // 이후 Approach/Retreat에서 이 pose 기준으로 z만 내리게 하려면 갱신
        target_pose = target_pose_local;

        rclcpp::sleep_for(std::chrono::seconds(1));
        non_detected = true;   // 다음 루프에서 새 detection 기다리게
        break;                // detection 처리 루프 탈출
    } else {
        RCLCPP_WARN(LOGGER, "Plan to target_pose failed");
        non_detected = true;
        continue;
    }
    }
}


    // Approach - Get close to object along the Cartesian Path
    RCLCPP_INFO(LOGGER, "Approach to object!");

    std::vector<geometry_msgs::msg::Pose> approach_waypoints1;
    target_pose.position.z -= 0.02;
    approach_waypoints1.push_back(target_pose);

    target_pose.position.z -= 0.02;
    approach_waypoints1.push_back(target_pose);

    moveit_msgs::msg::RobotTrajectory trajectory_approach1;

    fraction = move_group_arm.computeCartesianPath(
        approach_waypoints1, eef_step, jump_threshold, trajectory_approach1);

    move_group_arm.execute(trajectory_approach1);

    rclcpp::sleep_for(std::chrono::seconds(3));

    // Grasp - Add Grasping action here
    // string data_hex = "e0fd" + VelToHex(-15) + AngToHex(1440);
    // TxSerial(serial_port, data_hex);

    move_group_gripper.setStartStateToCurrentState();
    move_group_gripper.setJointValueTarget({{"rh_r1_joint", 0.5}});
    moveit::planning_interface::MoveGroupInterface::Plan gplan;
    if (move_group_gripper.plan(gplan)) move_group_gripper.execute(gplan);
    rclcpp::sleep_for(std::chrono::seconds(2));


    // Retreat - Lift up the object along the Cartesian Path
    RCLCPP_INFO(LOGGER, "Retreat from object!");

    std::vector<geometry_msgs::msg::Pose> retreat_waypoints1;
    target_pose.position.z += 0.02;
    retreat_waypoints1.push_back(target_pose);

    target_pose.position.z += 0.02;
    retreat_waypoints1.push_back(target_pose);

    moveit_msgs::msg::RobotTrajectory trajectory_retreat1;

    fraction = move_group_arm.computeCartesianPath(
        retreat_waypoints1, eef_step, jump_threshold, trajectory_retreat1);

    move_group_arm.execute(trajectory_retreat1);
    
    rclcpp::sleep_for(std::chrono::seconds(3));

    // Carry - Move to Placing Point

    // Make waypoint vector

    RCLCPP_INFO(LOGGER, "Move to Placing Point");

    std::vector<geometry_msgs::msg::Pose> end_waypoints;

    // Set Target Position
    target_pose.position.x = 0.400; // X 좌표
    target_pose.position.y = -0.160;  // Y 좌표
    target_pose.position.z = -0.070;  // Z 좌표
    end_waypoints.push_back(target_pose); // Push target position

    // Cartesian Path planning
    moveit_msgs::msg::RobotTrajectory trajectory_end;
    fraction = move_group_arm.computeCartesianPath(end_waypoints, eef_step, jump_threshold, trajectory_end);

    move_group_arm.execute(trajectory_end);

    rclcpp::sleep_for(std::chrono::seconds(5));

    RCLCPP_INFO(LOGGER, "Approach to place!");

    std::vector<geometry_msgs::msg::Pose> approach_waypoints2;
    target_pose.position.z -= 0.02;
    approach_waypoints2.push_back(target_pose);

    target_pose.position.z -= 0.02;
    approach_waypoints2.push_back(target_pose);

    moveit_msgs::msg::RobotTrajectory trajectory_approach2;

    fraction = move_group_arm.computeCartesianPath(
        approach_waypoints2, eef_step, jump_threshold, trajectory_approach2);

    move_group_arm.execute(trajectory_approach2);

    rclcpp::sleep_for(std::chrono::seconds(3));


    move_group_gripper.setStartStateToCurrentState();
    move_group_gripper.setNamedTarget("open"); 
    if (move_group_gripper.plan(gplan)) move_group_gripper.execute(gplan);
    rclcpp::sleep_for(std::chrono::seconds(2));

    // Retreat - Lift up the object along the Cartesian Path
    RCLCPP_INFO(LOGGER, "Retreat from object!");

    std::vector<geometry_msgs::msg::Pose> retreat_waypoints2;
    target_pose.position.z += 0.02;
    retreat_waypoints2.push_back(target_pose);

    target_pose.position.z += 0.02;
    retreat_waypoints2.push_back(target_pose);

    moveit_msgs::msg::RobotTrajectory trajectory_retreat2;

    fraction = move_group_arm.computeCartesianPath(
        retreat_waypoints2, eef_step, jump_threshold, trajectory_retreat2);

    move_group_arm.execute(trajectory_retreat2);
    
    rclcpp::sleep_for(std::chrono::seconds(3));


    // home 위치로 복귀
    // target_pose.position.x = -0.230; // X 좌표
    // target_pose.position.y = 0.230;  // Y 좌표
    // target_pose.position.z = 0.350;  // Z 좌표
    // waypoints.push_back(target_pose); // Push target position

    // fraction = move_group_arm.computeCartesianPath(waypoints, eef_step, jump_threshold, trajectory);
    RCLCPP_INFO(LOGGER, "Go Home Pose");
    move_group_arm.setStartStateToCurrentState();
    move_group_arm.setJointValueTarget(home_q);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    if (move_group_arm.plan(plan)) move_group_arm.execute(plan);

    // move_group_arm.execute(trajectory);
    rclcpp::sleep_for(std::chrono::seconds(4));
//   }

  // Shutdown ROS
  rclcpp::shutdown();
  return 0;
  
}


