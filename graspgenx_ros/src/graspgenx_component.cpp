// SPDX-License-Identifier: Apache-2.0
#include "grasp_geometry.hpp"
#include "grasp_markers.hpp"
#include "python_backend.hpp"

#include <grasp_pose_detection_interfaces/msg/grasp_array.hpp>
#include <grasp_pose_detection_interfaces/msg/object_array.hpp>
#include <grasp_pose_detection_interfaces/srv/generate_grasps.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace graspgenx_ros
{

namespace
{

using geometry::GraspVolume;
using geometry::Mat4;
using geometry::PlaneDecision;
using geometry::identity;
using geometry::pose_from_matrix;

struct Point
{
  float x;
  float y;
  float z;
};

struct Candidate
{
  Mat4 pose;
  double score;
  double width{0.0};
};

geometry_msgs::msg::PoseStamped stamped_pose(
  const Mat4 & matrix, const std::string & frame_id, const rclcpp::Time & stamp)
{
  geometry_msgs::msg::PoseStamped message;
  message.header.frame_id = frame_id;
  message.header.stamp = stamp;
  message.pose = pose_from_matrix(matrix);
  return message;
}

// ROS frame ids are compared literally, but an empty id and a stray leading
// slash are common in perception messages and must not turn a usable cloud
// into a frame mismatch.
std::string normalized_frame(const std::string & frame)
{
  if (frame.empty()) {
    return frame;
  }
  std::size_t start = 0;
  while (start + 1 < frame.size() && frame[start] == '/') {
    ++start;
  }
  return frame.substr(start);
}

bool frame_matches(const std::string & frame, const std::string & expected)
{
  const std::string actual = normalized_frame(frame);
  return actual.empty() || actual == normalized_frame(expected);
}

float read_component(
  const std::uint8_t * pointer, std::uint8_t datatype, bool big_endian)
{
  if (datatype == sensor_msgs::msg::PointField::FLOAT32) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, pointer, sizeof(bits));
    if (big_endian) {
      bits = __builtin_bswap32(bits);
    }
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
  if (datatype == sensor_msgs::msg::PointField::FLOAT64) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, pointer, sizeof(bits));
    if (big_endian) {
      bits = __builtin_bswap64(bits);
    }
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<float>(value);
  }
  throw std::runtime_error("PointCloud2 x/y/z fields must be float32 or float64");
}

const sensor_msgs::msg::PointField * find_field(
  const sensor_msgs::msg::PointCloud2 & cloud, const std::string & name)
{
  for (const auto & field : cloud.fields) {
    if (field.name == name) {
      return &field;
    }
  }
  return nullptr;
}

std::size_t field_size(std::uint8_t datatype)
{
  switch (datatype) {
    case sensor_msgs::msg::PointField::INT8:
    case sensor_msgs::msg::PointField::UINT8:
      return 1;
    case sensor_msgs::msg::PointField::INT16:
    case sensor_msgs::msg::PointField::UINT16:
      return 2;
    case sensor_msgs::msg::PointField::INT32:
    case sensor_msgs::msg::PointField::UINT32:
    case sensor_msgs::msg::PointField::FLOAT32:
      return 4;
    case sensor_msgs::msg::PointField::FLOAT64:
      return 8;
    default:
      return 0;
  }
}

std::vector<Point> extract_points(const sensor_msgs::msg::PointCloud2 & cloud)
{
  const auto * x_field = find_field(cloud, "x");
  const auto * y_field = find_field(cloud, "y");
  const auto * z_field = find_field(cloud, "z");
  if (x_field == nullptr || y_field == nullptr || z_field == nullptr) {
    throw std::runtime_error("PointCloud2 is missing x, y or z fields");
  }
  if (cloud.point_step == 0) {
    throw std::runtime_error("PointCloud2 has point_step == 0");
  }
  for (const auto * field : {x_field, y_field, z_field}) {
    const std::size_t size = field_size(field->datatype);
    if (size == 0) {
      throw std::runtime_error(
        "PointCloud2 x/y/z fields must be numeric");
    }
    if (
      static_cast<std::size_t>(field->offset) + size >
      static_cast<std::size_t>(cloud.point_step))
    {
      throw std::runtime_error(
        "PointCloud2 x/y/z field offset exceeds point_step");
    }
  }

  const std::size_t width = static_cast<std::size_t>(cloud.width);
  const std::size_t height = static_cast<std::size_t>(cloud.height);
  const std::size_t point_count = width * height;
  const std::size_t row_step =
    cloud.row_step > 0 ? static_cast<std::size_t>(cloud.row_step) :
    width * static_cast<std::size_t>(cloud.point_step);
  if (row_step < width * cloud.point_step) {
    throw std::runtime_error("PointCloud2 row_step is shorter than width * point_step");
  }
  if (cloud.data.size() < height * row_step) {
    throw std::runtime_error("PointCloud2 data is shorter than height * row_step");
  }

  const bool big_endian = cloud.is_bigendian != 0;
  std::vector<Point> points;
  points.reserve(point_count);
  for (std::size_t row_index = 0; row_index < height; ++row_index) {
    const std::uint8_t * row_base = cloud.data.data() + row_index * row_step;
    for (std::size_t col = 0; col < width; ++col) {
      const std::uint8_t * base = row_base + col * cloud.point_step;
      const Point point{
        read_component(base + x_field->offset, x_field->datatype, big_endian),
        read_component(base + y_field->offset, y_field->datatype, big_endian),
        read_component(base + z_field->offset, z_field->datatype, big_endian),
      };
      if (
        std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z))
      {
        points.push_back(point);
      }
    }
  }
  return points;
}

std::vector<std::array<float, 3>> to_float_arrays(const std::vector<Point> & points)
{
  std::vector<std::array<float, 3>> result;
  result.reserve(points.size());
  for (const auto & point : points) {
    result.push_back({point.x, point.y, point.z});
  }
  return result;
}

}  // namespace

class GraspGenXComponent : public rclcpp::Node
{
public:
  explicit GraspGenXComponent(const rclcpp::NodeOptions & options)
  : Node("graspgenx", options)
  {
    declare_parameters();

    service_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    service_ = create_service<grasp_pose_detection_interfaces::srv::GenerateGrasps>(
      "~/generate_grasps",
      std::bind(
        &GraspGenXComponent::handle_generate_grasps, this,
        std::placeholders::_1, std::placeholders::_2),
      rclcpp::ServicesQoS(), service_group_);
    hand_publisher_ =
      create_publisher<visualization_msgs::msg::MarkerArray>("~/hand", 10);
    // GPD contract: `~/grasps` is the GraspArray of predicted poses, and the
    // first pose is mirrored on the single-pose topics.
    grasps_publisher_ =
      create_publisher<grasp_pose_detection_interfaces::msg::GraspArray>(
      "~/grasps",
      rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local());
    markers_publisher_ =
      create_publisher<visualization_msgs::msg::MarkerArray>("~/markers", 10);
    grasp_pub_ =
      create_publisher<geometry_msgs::msg::PoseStamped>("~/grasp", 10);
    pre_grasp_pub_ =
      create_publisher<geometry_msgs::msg::PoseStamped>("~/pre_grasp", 10);
    retreat_pub_ =
      create_publisher<geometry_msgs::msg::PoseStamped>("~/retreat_grasp", 10);

    // Optional live pad frames: the hand marker can follow the measured jaw
    // instead of a fixed open width. A component that does not configure them
    // keeps the previous open-width behaviour.
    if (!hand_pad_frames_.empty()) {
      tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
      tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_, this);
    }

    // `~/hand` is the gripper model at the grasp frame origin, exactly like
    // GPD's hand marker. It is published continuously; the frame carries the
    // live end-effector motion. `~/grasps` carries the predicted poses.
    if (!hand_frame_.empty() && hand_publish_rate_hz_ > 0.0) {
      hand_timer_ = create_wall_timer(
        std::chrono::duration<double>(1.0 / hand_publish_rate_hz_),
        std::bind(&GraspGenXComponent::publish_current_hand, this));
    }

    // A VOLATILE subscriber is compatible with BOTH a VOLATILE and a
    // TRANSIENT_LOCAL publisher. Requesting TRANSIENT_LOCAL (the previous
    // behaviour) is incompatible with a VOLATILE GPD publisher and silently
    // yields no objects at all. The component is loaded at bringup, before
    // perception starts, so it does not need the latched sample; the parameter
    // exists for a component loaded into an already-running pipeline.
    rclcpp::QoS objects_qos(1);
    objects_qos.reliable();
    if (objects_transient_local_) {
      objects_qos.transient_local();
    }
    std::string topic = objects_topic_;
    if (topic.empty()) {
      topic = "objects";
    }
    if (topic.front() != '/' && topic.rfind("~", 0) != 0) {
      topic = "~/" + topic;
    }
    objects_subscription_ =
      create_subscription<grasp_pose_detection_interfaces::msg::ObjectArray>(
      topic, objects_qos,
      [this](
        const grasp_pose_detection_interfaces::msg::ObjectArray::SharedPtr message)
      {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        objects_ = message;
      });

    std::string scene_topic = scene_cloud_topic_;
    if (scene_topic.empty()) {
      scene_topic = "filtered_cloud";
    }
    if (scene_topic.front() != '/' && scene_topic.rfind("~", 0) != 0) {
      scene_topic = "~/" + scene_topic;
    }
    rclcpp::QoS cloud_qos(1);
    cloud_qos.best_effort();
    scene_cloud_subscription_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      scene_topic, cloud_qos,
      [this](const sensor_msgs::msg::PointCloud2::SharedPtr message)
      {
        std::lock_guard<std::mutex> lock(cloud_mutex_);
        scene_cloud_ = message;
      });

    RCLCPP_INFO(
      get_logger(),
      "GraspGenX service ready on %s, objects %s (%s), filtered cloud %s, "
      "frame %s",
      service_->get_service_name(), objects_subscription_->get_topic_name(),
      objects_transient_local_ ? "reliable/transient_local" : "reliable/volatile",
      scene_cloud_subscription_->get_topic_name(), frame_id_.c_str());
    RCLCPP_INFO(
      get_logger(), "checkpoint '%s', gripper '%s', assets '%s', colmesh '%s'",
      checkpoint_dir_.c_str(), gripper_name_.c_str(), gripper_assets_dir_.c_str(),
      gripper_colmesh_.c_str());
    if (use_fast_inference_) {
      RCLCPP_WARN(
        get_logger(),
        "use_fast_inference uses fixed candidate counts (100 diffusion / 50 OBB); "
        "num_grasps is clamped to the native runtime count");
    }
    if (warmup_) {
      std::string error;
      if (!backend_.ensure_initialized(backend_settings(), error)) {
        RCLCPP_ERROR(get_logger(), "GraspGenX warmup failed: %s", error.c_str());
      } else {
        RCLCPP_INFO(
          get_logger(), "GPU memory after GraspGenX load: %s",
          backend_.memory_info().c_str());
        std::vector<std::array<float, 3>> points;
        points.reserve(216);
        for (int x = -2; x <= 3; ++x) {
          for (int y = -2; y <= 3; ++y) {
            for (int z = -2; z <= 3; ++z) {
              points.push_back(
                {0.01F * static_cast<float>(x), 0.01F * static_cast<float>(y),
                  0.01F * static_cast<float>(z)});
            }
          }
        }
        RawGrasps raw;
        std::string warning;
        // The warmup has no scene, so skip the collision filter for this one
        // inference (the backend was still initialized with the real setting).
        BackendSettings warmup_settings = backend_settings();
        warmup_settings.filter_collisions = false;
        if (!backend_.run(
            warmup_settings, points, {}, raw, warning, error))
        {
          RCLCPP_WARN(get_logger(), "GraspGenX warmup inference failed: %s", error.c_str());
        } else {
          RCLCPP_INFO(get_logger(), "GraspGenX warmup inference complete");
        }
      }
    }
  }

private:
  std::vector<Point> crop_object_cloud(
    const visualization_msgs::msg::Marker & obb)
  {
    if (
      obb.type != visualization_msgs::msg::Marker::CUBE ||
      !(obb.scale.x > 0.0) || !(obb.scale.y > 0.0) || !(obb.scale.z > 0.0) ||
      !std::isfinite(obb.scale.x) || !std::isfinite(obb.scale.y) ||
      !std::isfinite(obb.scale.z))
    {
      RCLCPP_WARN(
        get_logger(),
        "Object OBB is not a non-zero CUBE (type=%d, scale=%.3f/%.3f/%.3f); "
        "cannot crop the scene cloud",
        static_cast<int>(obb.type), obb.scale.x, obb.scale.y, obb.scale.z);
      return {};
    }
    sensor_msgs::msg::PointCloud2::SharedPtr scene;
    {
      std::lock_guard<std::mutex> lock(cloud_mutex_);
      scene = scene_cloud_;
    }
    if (!scene) {
      RCLCPP_WARN(
        get_logger(),
        "Object cloud is empty and no filtered cloud has been received on %s; "
        "cannot reconstruct it from the OBB",
        scene_cloud_subscription_->get_topic_name());
      return {};
    }
    if (!frame_matches(obb.header.frame_id, frame_id_)) {
      RCLCPP_WARN(
        get_logger(),
        "Object box frame_id '%s' does not match frame_id '%s'",
        obb.header.frame_id.c_str(), frame_id_.c_str());
      return {};
    }
    if (!frame_matches(scene->header.frame_id, frame_id_)) {
      RCLCPP_WARN(
        get_logger(),
        "Filtered cloud frame_id '%s' does not match frame_id '%s'; refusing "
        "to crop it as %s",
        scene->header.frame_id.c_str(), frame_id_.c_str(), frame_id_.c_str());
      return {};
    }
    const auto points = extract_points(*scene);
    const double qx = obb.pose.orientation.x;
    const double qy = obb.pose.orientation.y;
    const double qz = obb.pose.orientation.z;
    const double qw = obb.pose.orientation.w;
    const double norm = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    if (norm < 1e-9) {
      return {};
    }
    const double x = qx / norm, y = qy / norm, z = qz / norm, w = qw / norm;
    const std::array<std::array<double, 3>, 3> rotation{{
      {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)}},
      {{2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)}},
      {{2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}},
    }};
    const std::array<double, 3> center{
      obb.pose.position.x, obb.pose.position.y, obb.pose.position.z};
    const double margin = 0.005;
    const std::array<double, 3> half{
      0.5 * obb.scale.x + margin,
      0.5 * obb.scale.y + margin,
      0.5 * obb.scale.z + margin};
    std::vector<Point> cropped;
    cropped.reserve(points.size() / 50);
    for (const auto & point : points) {
      const double dx = point.x - center[0];
      const double dy = point.y - center[1];
      const double dz = point.z - center[2];
      const double local[3] = {
        rotation[0][0] * dx + rotation[1][0] * dy + rotation[2][0] * dz,
        rotation[0][1] * dx + rotation[1][1] * dy + rotation[2][1] * dz,
        rotation[0][2] * dx + rotation[1][2] * dy + rotation[2][2] * dz,
      };
      if (
        std::abs(local[0]) <= half[0] && std::abs(local[1]) <= half[1] &&
        std::abs(local[2]) <= half[2] && local[2] >= -half[2] + 0.005)
      {
        cropped.push_back(point);
      }
    }
    RCLCPP_INFO(
      get_logger(), "Object cloud from scene: %zu of %zu point(s)",
      cropped.size(), points.size());
    return cropped;
  }

  void declare_parameters()
  {
    frame_id_ = declare_parameter<std::string>("frame_id", "base_footprint");
    objects_topic_ = declare_parameter<std::string>("objects_topic", "objects");
    scene_cloud_topic_ =
      declare_parameter<std::string>("cloud_topic", "filtered_cloud");
    checkpoint_dir_ = declare_parameter<std::string>("checkpoint_dir", "");
    gripper_name_ = declare_parameter<std::string>("gripper_name", "");
    gripper_assets_dir_ =
      declare_parameter<std::string>("gripper_assets_dir", "/opt/graspgenx/assets");

    declare_parameter<std::vector<double>>(
      "sweep_extents_open", std::vector<double>{0.08, 0.02, 0.06});
    declare_parameter<std::vector<double>>(
      "sweep_offset_open", std::vector<double>{0.0, 0.0, 0.05});
    declare_parameter<std::vector<double>>(
      "sweep_extents_mid", std::vector<double>{0.04, 0.02, 0.06});
    declare_parameter<std::vector<double>>(
      "sweep_offset_mid", std::vector<double>{0.0, 0.0, 0.05});
    sweep_extents_open_ = get_vector3("sweep_extents_open", {0.08, 0.02, 0.06});
    sweep_offset_open_ = get_vector3("sweep_offset_open", {0.0, 0.0, 0.05});
    sweep_extents_mid_ = get_vector3("sweep_extents_mid", {0.04, 0.02, 0.06});
    sweep_offset_mid_ = get_vector3("sweep_offset_mid", {0.0, 0.0, 0.05});
    grasp_volume_.extents = sweep_extents_open_;
    grasp_volume_.offset = sweep_offset_open_;
    // Optional pad volume at full closure. A four-bar pad advances along the
    // approach while closing, so the support-plane check and the object
    // depth target need it; all-zero (the default) keeps the old behaviour
    // for grippers whose pads do not advance.
    declare_parameter<std::vector<double>>(
      "sweep_extents_closed", std::vector<double>{0.0, 0.0, 0.0});
    declare_parameter<std::vector<double>>(
      "sweep_offset_closed", std::vector<double>{0.0, 0.0, 0.0});
    grasp_volume_.closed_extents =
      get_vector3("sweep_extents_closed", {0.0, 0.0, 0.0});
    grasp_volume_.closed_offset =
      get_vector3("sweep_offset_closed", {0.0, 0.0, 0.0});

    gripper_type_ = declare_parameter<int>("gripper_type", 0);
    fingertip_depth_ = declare_parameter<double>("fingertip_depth", 0.0);

    objects_transient_local_ =
      declare_parameter<bool>("objects_transient_local", false);
    marker_use_latest_stamp_ =
      declare_parameter<bool>("marker_use_latest_stamp", true);
    // Preview-only cap for `~/markers`: draw at most this many leading
    // candidates in planner order. `~/grasps` and the service response keep
    // the full ranked pool, so ranking/selection is unaffected. <=0 draws all.
    candidate_marker_limit_ =
      declare_parameter<int>("candidate_marker_limit", 3);
    hand_frame_ = declare_parameter<std::string>("hand_frame", "");
    hand_publish_rate_hz_ =
      declare_parameter<double>("hand_publish_rate_hz", 10.0);
    hand_open_width_ = declare_parameter<double>("hand_open_width", 0.0);
    // Optional generic live-jaw measurement. Two pad-link frames are looked up
    // relative to `hand_frame`; the closing axis is expressed in the marker
    // (tool) frame. Empty pad frames keep the configured open-width marker.
    hand_pad_frames_ = declare_parameter<std::vector<std::string>>(
      "hand_pad_frames", std::vector<std::string>{});
    hand_closing_axis_ = get_vector3(
      "hand_closing_axis", std::array<double, 3>{0.0, 1.0, 0.0});
    if (!hand_pad_frames_.empty() && hand_pad_frames_.size() != 2) {
      RCLCPP_WARN(
        get_logger(),
        "hand_pad_frames must contain exactly [first, second] pad frames; "
        "got %zu, falling back to the configured open width",
        hand_pad_frames_.size());
      hand_pad_frames_.clear();
    }
    hand_geometry_.pad_length = declare_parameter<double>(
      "hand_pad_length", hand_geometry_.pad_length);
    hand_geometry_.pad_width = declare_parameter<double>(
      "hand_pad_width", hand_geometry_.pad_width);
    hand_geometry_.pad_thickness = declare_parameter<double>(
      "hand_pad_thickness", hand_geometry_.pad_thickness);
    hand_geometry_.pad_x = declare_parameter<double>(
      "hand_pad_x", hand_geometry_.pad_x);
    hand_geometry_.pad_advance = declare_parameter<double>(
      "hand_pad_advance", hand_geometry_.pad_advance);
    hand_geometry_.palm_x = declare_parameter<double>(
      "hand_palm_x", hand_geometry_.palm_x);
    hand_geometry_.palm_width = declare_parameter<double>(
      "hand_palm_width", hand_geometry_.palm_width);
    hand_geometry_.palm_thickness = declare_parameter<double>(
      "hand_palm_thickness", hand_geometry_.palm_thickness);
    hand_geometry_.back_x = declare_parameter<double>(
      "hand_back_x", hand_geometry_.back_x);
    plane_clamp_min_approach_z_ =
      declare_parameter<double>("plane_clamp_min_approach_z", 0.5);
    require_jaw_inliers_ = declare_parameter<bool>("require_jaw_inliers", true);
    jaw_center_tolerance_ = declare_parameter<double>("jaw_center_tolerance", 0.015);

    declare_parameter<std::vector<double>>(
      "grasp_to_tool", std::vector<double>{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0});
    declare_parameter<std::vector<double>>(
      "retreat_axis", std::vector<double>{-1.0, 0.0, 0.0});
    grasp_to_tool_ = get_vector16("grasp_to_tool", identity());
    retreat_axis_ = get_vector3("retreat_axis", {-1.0, 0.0, 0.0});

    planner_ = declare_parameter<std::string>("planner", "diffusion");
    score_threshold_ = declare_parameter<double>("score_threshold", -1.0);
    num_grasps_ = declare_parameter<int>("num_grasps", 100);
    obb_grasps_ = declare_parameter<int>("obb_grasps", 50);
    max_candidates_ = declare_parameter<int>("max_candidates", 0);
    pre_grasp_dist_ = declare_parameter<double>("pre_grasp_dist", 0.1);
    retreat_dist_ = declare_parameter<double>("retreat_dist", 0.1);
    filter_collisions_ = declare_parameter<bool>("filter_collisions", false);
    collision_threshold_ = declare_parameter<double>("collision_threshold", 0.02);
    collision_batch_size_ = declare_parameter<int>("collision_batch_size", 0);
    collision_samples_ = declare_parameter<int>("collision_samples", 1000);
    gripper_colmesh_ = declare_parameter<std::string>("gripper_colmesh", "");
    use_fast_inference_ = declare_parameter<bool>("use_fast_inference", false);
    warmup_ = declare_parameter<bool>("warmup", false);

    frame_id_ = normalized_frame(frame_id_);
    if (frame_id_.empty()) {
      config_error_ = "frame_id must not be empty";
    } else if (!geometry::is_rigid_transform(grasp_to_tool_)) {
      config_error_ =
        "grasp_to_tool is not a rigid 4x4 transform (rotation must be "
        "orthonormal with det=+1 and the bottom row must be [0,0,0,1])";
    } else if (planner_ != "diffusion" && planner_ != "graspmoe") {
      config_error_ =
        "planner must be 'diffusion' or 'graspmoe', got '" + planner_ + "'";
    }
    if (!config_error_.empty()) {
      RCLCPP_ERROR(get_logger(), "Invalid GraspGenX configuration: %s", config_error_.c_str());
    }
    if (!GraspVolume{sweep_extents_open_, sweep_offset_open_}.valid()) {
      RCLCPP_WARN(
        get_logger(),
        "sweep_extents_open/sweep_offset_open are not a valid volume; using "
        "the gripper asset geometry when available");
    }
  }

  std::array<double, 3> get_vector3(
    const std::string & name, const std::array<double, 3> & fallback)
  {
    std::vector<double> values;
    if (!get_parameter(name, values) || values.size() != 3) {
      RCLCPP_ERROR(
        get_logger(), "Parameter %s must have exactly 3 elements; using default",
        name.c_str());
      return fallback;
    }
    return {values[0], values[1], values[2]};
  }

  Mat4 get_vector16(const std::string & name, const Mat4 & fallback)
  {
    std::vector<double> values;
    if (!get_parameter(name, values) || values.size() != 16) {
      RCLCPP_ERROR(
        get_logger(), "Parameter %s must have exactly 16 elements; using identity",
        name.c_str());
      return fallback;
    }
    Mat4 result{};
    std::copy(values.begin(), values.end(), result.begin());
    return result;
  }

  BackendSettings backend_settings() const
  {
    BackendSettings settings;
    settings.checkpoint_dir = checkpoint_dir_;
    settings.gripper_name = gripper_name_;
    settings.gripper_assets_dir = gripper_assets_dir_;
    settings.sweep_extents_open = sweep_extents_open_;
    settings.sweep_offset_open = sweep_offset_open_;
    settings.sweep_extents_mid = sweep_extents_mid_;
    settings.sweep_offset_mid = sweep_offset_mid_;
    settings.gripper_type = gripper_type_;
    settings.fingertip_depth = fingertip_depth_;
    settings.use_fast_inference = use_fast_inference_;
    settings.diffusion_grasps = use_fast_inference_ ? 100 : std::max(1, num_grasps_);
    settings.obb_grasps = std::max(1, obb_grasps_);
    settings.num_grasps = settings.diffusion_grasps;
    settings.planner = planner_;
    settings.score_threshold = score_threshold_;
    settings.filter_collisions = filter_collisions_;
    settings.collision_threshold = collision_threshold_;
    settings.collision_batch_size = collision_batch_size_;
    settings.collision_samples = std::max(1, collision_samples_);
    settings.gripper_colmesh = gripper_colmesh_;
    return settings;
  }

  void handle_generate_grasps(
    const std::shared_ptr<grasp_pose_detection_interfaces::srv::GenerateGrasps::Request>
    request,
    std::shared_ptr<grasp_pose_detection_interfaces::srv::GenerateGrasps::Response>
    response)
  {
    std::lock_guard<std::mutex> inference_lock(inference_mutex_);
    // Clear the previous result first: a failed or empty request must not leave
    // the last object's hand floating in RViz.
    clear_markers();
    try {
      if (!config_error_.empty()) {
        response->success = false;
        response->message = "Invalid GraspGenX configuration: " + config_error_;
        return;
      }

      grasp_pose_detection_interfaces::msg::ObjectArray::SharedPtr objects;
      {
        std::lock_guard<std::mutex> cache_lock(cache_mutex_);
        objects = objects_;
      }

      if (!objects) {
        response->success = false;
        response->message = std::string("No ObjectArray received on ") +
          objects_subscription_->get_topic_name() + "; is perception running?";
        return;
      }
      if (objects->objects.empty()) {
        response->success = false;
        response->message = std::string("ObjectArray on ") +
          objects_subscription_->get_topic_name() + " contains no objects";
        return;
      }
      if (
        request->object_index < 0 ||
        static_cast<std::size_t>(request->object_index) >= objects->objects.size())
      {
        response->success = false;
        response->message =
          "Invalid object index " + std::to_string(request->object_index) +
          " for " + std::to_string(objects->objects.size()) + " object(s)";
        return;
      }

      const auto & object =
        objects->objects[static_cast<std::size_t>(request->object_index)];
      const auto & cloud = object.cloud;
      std::vector<Point> object_points;
      if (!cloud.data.empty() && !cloud.fields.empty()) {
        if (!frame_matches(cloud.header.frame_id, frame_id_)) {
          RCLCPP_ERROR(
            get_logger(),
            "Object %d cloud frame_id '%s' does not match frame_id '%s'; "
            "refusing to treat it as %s without a TF transform",
            request->object_index, cloud.header.frame_id.c_str(),
            frame_id_.c_str(), frame_id_.c_str());
          response->success = false;
          response->message =
            "Object cloud frame_id '" + cloud.header.frame_id +
            "' does not match frame_id '" + frame_id_ + "'";
          return;
        }
        if (normalized_frame(cloud.header.frame_id).empty()) {
          RCLCPP_WARN_ONCE(
            get_logger(),
            "Object cloud has an empty frame_id; assuming '%s'",
            frame_id_.c_str());
        }
        try {
          object_points = extract_points(cloud);
        } catch (const std::exception & exc) {
          RCLCPP_WARN(
            get_logger(),
            "Object %d cloud is malformed (%s); trying the OBB-scene crop",
            request->object_index, exc.what());
        }
      }
      if (object_points.empty()) {
        object_points = crop_object_cloud(object.obb);
      }
      if (object_points.empty()) {
        response->success = false;
        response->message =
          "Object " + std::to_string(request->object_index) +
          " has no usable cloud (cloud empty/malformed and the OBB crop failed)";
        return;
      }

      const auto & obb = object.obb;
      const bool obb_usable =
        obb.type == visualization_msgs::msg::Marker::CUBE &&
        std::isfinite(obb.scale.x) && std::isfinite(obb.scale.y) &&
        std::isfinite(obb.scale.z) && obb.scale.x > 0.0 && obb.scale.y > 0.0 &&
        obb.scale.z > 0.0 && frame_matches(obb.header.frame_id, frame_id_);
      if (!obb_usable) {
        RCLCPP_WARN(
          get_logger(),
          "Object %d OBB is missing/invalid (type=%d, scale=%.3f/%.3f/%.3f, "
          "frame='%s'); using the lowest object point as the support floor",
          request->object_index, static_cast<int>(obb.type), obb.scale.x,
          obb.scale.y, obb.scale.z, obb.header.frame_id.c_str());
      }

      const BackendSettings settings = backend_settings();
      std::vector<std::array<float, 3>> scene_points;
      if (settings.filter_collisions && mesh_available()) {
        for (std::size_t i = 0; i < objects->objects.size(); ++i) {
          if (static_cast<int>(i) == request->object_index) {
            continue;
          }
          const auto & other = objects->objects[i];
          if (!frame_matches(other.cloud.header.frame_id, frame_id_)) {
            RCLCPP_WARN(
              get_logger(),
              "Skipping object %zu in collision scene: frame_id '%s' != '%s'",
              i, other.cloud.header.frame_id.c_str(), frame_id_.c_str());
            continue;
          }
          try {
            const auto points = to_float_arrays(extract_points(other.cloud));
            scene_points.insert(scene_points.end(), points.begin(), points.end());
          } catch (const std::exception & exc) {
            RCLCPP_WARN(
              get_logger(), "Skipping object %zu in collision scene: %s", i,
              exc.what());
          }
        }
      }

      std::string error;
      std::string warning;
      if (!backend_.ensure_initialized(settings, error)) {
        response->success = false;
        response->message = error;
        RCLCPP_ERROR(get_logger(), "GraspGenX initialization failed:\n%s", error.c_str());
        return;
      }
      refresh_gripper_geometry();
      if (!reported_memory_) {
        RCLCPP_INFO(
          get_logger(), "GPU memory after GraspGenX init: %s",
          backend_.memory_info().c_str());
        reported_memory_ = true;
      }

      RawGrasps raw;
      if (
        !backend_.run(
          settings, to_float_arrays(object_points), scene_points, raw, warning, error))
      {
        response->success = false;
        response->message = error;
        RCLCPP_ERROR(get_logger(), "GraspGenX inference failed:\n%s", error.c_str());
        return;
      }
      if (!warning.empty()) {
        RCLCPP_WARN(get_logger(), "%s", warning.c_str());
      }

      const std::size_t count = std::min(raw.poses.size(), raw.scores.size());
      std::vector<Candidate> candidates;
      candidates.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        if (
          !geometry::finite(raw.poses[i]) ||
          !geometry::is_rigid_transform(raw.poses[i], 1e-4) ||
          !std::isfinite(raw.scores[i]))
        {
          continue;
        }
        if (settings.score_threshold > 0.0 && raw.scores[i] < settings.score_threshold) {
          continue;
        }
        candidates.push_back({raw.poses[i], raw.scores[i]});
      }
      std::sort(
        candidates.begin(), candidates.end(),
        [](const Candidate & lhs, const Candidate & rhs) {
          return lhs.score > rhs.score;
        });

      // Support floor. GPD's `min_distance_to_plane` offsets the plane upwards;
      // the orchestrator passes (plane_z + margin - object_bottom), so adding
      // it to the object bottom yields the requested physical floor.
      // The request value is an offset of the plane, so a negative value is
      // meaningful: the orchestrator computes `plane_z + margin - object_bottom`
      // and gets a negative number when the OBB floats above the support plane.
      // Only NaN/inf is unusable.
      double plane_clearance = static_cast<double>(request->min_distance_to_plane);
      if (!std::isfinite(plane_clearance)) {
        RCLCPP_WARN(get_logger(), "min_distance_to_plane is not finite; using 0");
        plane_clearance = 0.0;
      }
      double plane_floor = 0.0;
      if (obb_usable) {
        const double qn = std::sqrt(
          obb.pose.orientation.x * obb.pose.orientation.x +
          obb.pose.orientation.y * obb.pose.orientation.y +
          obb.pose.orientation.z * obb.pose.orientation.z +
          obb.pose.orientation.w * obb.pose.orientation.w);
        const double qx = obb.pose.orientation.x / (qn > 1e-9 ? qn : 1.0);
        const double qy = obb.pose.orientation.y / (qn > 1e-9 ? qn : 1.0);
        const double qz = obb.pose.orientation.z / (qn > 1e-9 ? qn : 1.0);
        const double qw = obb.pose.orientation.w / (qn > 1e-9 ? qn : 1.0);
        const double half_z = 0.5 * (
          std::abs(2.0 * (qx * qz - qw * qy)) * obb.scale.x +
          std::abs(2.0 * (qy * qz + qw * qx)) * obb.scale.y +
          std::abs(1.0 - 2.0 * (qx * qx + qy * qy)) * obb.scale.z);
        plane_floor = obb.pose.position.z - half_z + plane_clearance;
      } else {
        double lowest = std::numeric_limits<double>::infinity();
        for (const auto & point : object_points) {
          lowest = std::min(lowest, static_cast<double>(point.z));
        }
        plane_floor = lowest + plane_clearance;
      }

      // Reject grasps whose open finger volume would sit in the support plane,
      // or whose gripper base is below it. A top-down grasp is backed off along
      // its own approach (fingers stay on the object; the grasp is just
      // shallower). A side grasp cannot be lifted vertically without missing
      // the object, so it is dropped instead of being translated into the
      // table. The old code translated every candidate by world +Z, which is
      // exactly why side grasps kept closing above their object.
      std::size_t plane_rejected = 0;
      std::size_t plane_shifted = 0;
      std::size_t jaw_rejected = 0;
      std::vector<Candidate> filtered;
      filtered.reserve(candidates.size());
      const std::size_t needed = std::max<std::size_t>(
        15, object_points.size() / 50);
      for (auto & candidate : candidates) {
        // Centre the object between the pads along the approach before the
        // plane check: the network's depth is object-size dependent, and this
        // is what keeps a tab and a can both sitting correctly in the jaws.
        if (!object_points.empty()) {
          double depth_min = std::numeric_limits<double>::infinity();
          double depth_max = -std::numeric_limits<double>::infinity();
          double close_min = std::numeric_limits<double>::infinity();
          double close_max = -std::numeric_limits<double>::infinity();
          for (const auto & point : object_points) {
            const auto local = geometry::to_grasp_local(
              candidate.pose, point.x, point.y, point.z);
            depth_min = std::min(depth_min, local[2]);
            depth_max = std::max(depth_max, local[2]);
            close_min = std::min(close_min, local[0]);
            close_max = std::max(close_max, local[0]);
          }
          // The pad centre moves along the approach between the open and mid
          // sweep volumes. Center the object on the volume that matches its
          // measured close-axis span, then let the plane check decide how far
          // that can go near a support surface.
          const double open_width = std::max(1.0e-6, sweep_extents_open_[0]);
          const double width = std::isfinite(close_min) && std::isfinite(close_max) ?
            std::max(0.0, close_max - close_min) : open_width;
          const double closed_depth = grasp_volume_.has_closed() ?
            grasp_volume_.closed_depth_center() :
            std::numeric_limits<double>::quiet_NaN();
          const double target_depth = geometry::interpolated_depth(
            open_width, sweep_offset_open_[2],
            sweep_extents_mid_[0], sweep_offset_mid_[2], width, closed_depth);
          geometry::center_depth(
            candidate.pose, depth_min, depth_max, grasp_volume_, target_depth);
        }
        const auto adjustment = geometry::adjust_for_plane(
          candidate.pose, plane_floor, grasp_volume_, grasp_to_tool_,
          plane_clamp_min_approach_z_);
        if (adjustment.decision == PlaneDecision::kRejected) {
          ++plane_rejected;
          continue;
        }
        if (adjustment.decision == PlaneDecision::kTranslated) {
          ++plane_shifted;
          RCLCPP_DEBUG(
            get_logger(), "Grasp backed off %.3f m to clear the support floor",
            std::abs(adjustment.shift));
        }

        const Mat4 & g = candidate.pose;
        std::size_t inside = 0;
        double min_x = 1e9, max_x = -1e9;
        for (const auto & point : object_points) {
          const auto local = geometry::to_grasp_local(
            g, point.x, point.y, point.z);
          // Same predicate the unit tests cover: the depth window is the
          // gripper asset's sweep volume, not [0, ...].
          if (geometry::local_point_in_jaw(grasp_volume_, local, 0.0)) {
            ++inside;
            min_x = std::min(min_x, local[0]);
            max_x = std::max(max_x, local[0]);
          }
        }
        const double centre = 0.5 * (min_x + max_x);
        const double width = max_x - min_x;
        if (
          inside < needed || min_x > -0.003 || max_x < 0.003 ||
          std::abs(centre) > jaw_center_tolerance_ ||
          width > grasp_volume_.extents[0] + 1e-6)
        {
          ++jaw_rejected;
          continue;
        }
        candidate.width = width;
        filtered.push_back(candidate);
      }

      if (filtered.empty() && !require_jaw_inliers_ && !candidates.empty()) {
        // Explicit opt-out for a known-bad calibration: keep the plane-valid
        // candidates even though no object point was found between the jaws.
        RCLCPP_WARN(
          get_logger(),
          "No grasp has object points between the jaws; keeping %zu "
          "plane-valid candidate(s) because require_jaw_inliers=false",
          candidates.size() - plane_rejected);
        for (auto & candidate : candidates) {
          if (
            geometry::adjust_for_plane(
              candidate.pose, plane_floor, grasp_volume_, grasp_to_tool_,
              plane_clamp_min_approach_z_).decision != PlaneDecision::kRejected)
          {
            filtered.push_back(candidate);
          }
        }
      }

      RCLCPP_INFO(
        get_logger(),
        "Grasp filter for object %d: %zu raw, %zu plane-rejected, %zu "
        "plane-shifted, %zu without object between jaws, %zu kept",
        request->object_index, candidates.size(), plane_rejected, plane_shifted,
        jaw_rejected, filtered.size());

      if (filtered.empty()) {
        response->success = true;
        response->message =
          "No usable grasp for object " + std::to_string(request->object_index) +
          ": " + std::to_string(candidates.size()) + " raw, " +
          std::to_string(plane_rejected) + " rejected by the support plane, " +
          std::to_string(jaw_rejected) + " with no object between the jaws";
        return;
      }

      // Rank exactly as the orchestrator's planner does: descending approach
      // first (tool +X world-Z ascending), then score. Apply the request's
      // candidate cap AFTER ranking so a low-score side candidate cannot push
      // a descending top grasp out of the returned set.
      std::sort(
        filtered.begin(), filtered.end(),
        [this](const Candidate & lhs, const Candidate & rhs) {
          return geometry::planner_precedes(
            lhs.pose, lhs.score, rhs.pose, rhs.score, grasp_to_tool_);
        });

      const int requested_cap =
        request->num_grasps_selected > 0 ? request->num_grasps_selected :
        settings.num_grasps;
      const int candidate_cap =
        max_candidates_ > 0 ? std::min(requested_cap, max_candidates_) : requested_cap;
      if (candidate_cap > 0 && filtered.size() > static_cast<std::size_t>(candidate_cap)) {
        filtered.resize(static_cast<std::size_t>(candidate_cap));
      }

      const double pre_distance =
        std::isfinite(request->pre_grasp_dist) && request->pre_grasp_dist > 0.0F ?
        request->pre_grasp_dist : pre_grasp_dist_;
      const double retreat_distance =
        std::isfinite(request->retreat_dist) && request->retreat_dist > 0.0F ?
        request->retreat_dist : retreat_dist_;
      const double grasp_width =
        grasp_volume_.valid() ? grasp_volume_.extents[0] : sweep_extents_open_[0];
      const rclcpp::Time stamp = now();
      const rclcpp::Time marker_stamp = marker_time();

      // pre_grasp is along the tool approach. This pipeline defines the arm
      // tool frame as GPD's hand frame (+X approach), which `retreat_axis`
      // also assumes. `grasp_to_tool` maps the GraspGenX approach (+Z) onto
      // that +X, so -X is a true retrace.
      response->grasps.reserve(filtered.size());
      for (const auto & candidate : filtered) {
        // Rebuild from the FINAL pose: a plane correction has already moved
        // `candidate.pose`, so a pre-grasp/retreat derived from the original
        // prediction would point at where the grasp used to be.
        const auto frames = geometry::build_grasp_frames(
          candidate.pose, grasp_to_tool_, pre_distance, retreat_axis_,
          retreat_distance);

        grasp_pose_detection_interfaces::msg::Grasp message;
        message.pre_grasp = stamped_pose(frames.pre_grasp, frame_id_, stamp);
        message.grasp = stamped_pose(frames.grasp, frame_id_, stamp);
        message.retreat = stamped_pose(frames.retreat, frame_id_, stamp);
        message.score = candidate.score;
        message.is_full_antipodal = false;
        message.is_half_antipodal = false;
        message.grasp_width =
          candidate.width > 0.0 ? candidate.width : grasp_width;
        response->grasps.push_back(std::move(message));
      }

      // `~/grasps` carries every candidate in planner order. `~/hand` is the
      // live end effector (TF-driven), never a candidate, so it cannot drift
      // away from where the robot actually is.
      publish_grasp_poses(response->grasps, marker_stamp);

      response->success = true;
      response->message = "Generated " + std::to_string(response->grasps.size()) +
        " grasp(s) for object " + std::to_string(request->object_index);
    } catch (const py::error_already_set & exc) {
      py::gil_scoped_acquire gil;
      const std::string message = exc.what();
      response->success = false;
      response->message = message;
      RCLCPP_ERROR(get_logger(), "GraspGenX Python error:\n%s", message.c_str());
    } catch (const std::exception & exc) {
      response->success = false;
      response->message = exc.what();
      RCLCPP_ERROR(get_logger(), "GenerateGrasps failed: %s", exc.what());
    } catch (...) {
      response->success = false;
      response->message = "Unknown error in GenerateGrasps";
      RCLCPP_ERROR(get_logger(), "GenerateGrasps failed with an unknown error");
    }
  }

  rclcpp::Time marker_time() const
  {
    // A component loaded into a container does not inherit the container's
    // `use_sim_time` parameter. If that is missed, a wall-clock stamp makes
    // RViz look up a TF at epoch seconds and the markers never appear. Time
    // zero means "latest transform" to tf2/RViz and is clock-agnostic.
    if (marker_use_latest_stamp_) {
      return rclcpp::Time(0, 0, get_clock()->get_clock_type());
    }
    return now();
  }

  double max_open_width() const
  {
    return std::max(0.02, grasp_volume_.extents[0]);
  }

  void clear_markers()
  {
    // GPD contract: a new/empty perception result publishes an empty
    // GraspArray so consumers never keep the previous object's poses.
    grasp_pose_detection_interfaces::msg::GraspArray message;
    message.header.frame_id = frame_id_;
    message.header.stamp = marker_time();
    grasps_publisher_->publish(message);
    visualization_msgs::msg::MarkerArray markers;
    markers::append_clear(markers, "hand", frame_id_, marker_time());
    markers::append_clear(markers, "approach", frame_id_, marker_time());
    markers_publisher_->publish(markers);
  }

  void publish_current_hand()
  {
    if (hand_frame_.empty()) {
      return;
    }
    geometry_msgs::msg::Pose identity;
    identity.orientation.w = 1.0;
    double width = hand_open_width_ > 0.0 ?
      hand_open_width_ : max_open_width();
    // Per-call copy: only the LIVE marker follows the measured pads. Candidate
    // markers keep using the predicted width and the configured open/advance.
    markers::HandGeometry live_geometry = hand_geometry_;
    if (hand_pad_frames_.size() == 2 && tf_buffer_) {
      try {
        const auto first = tf_buffer_->lookupTransform(
          hand_frame_, hand_pad_frames_[0], tf2::TimePointZero);
        const auto second = tf_buffer_->lookupTransform(
          hand_frame_, hand_pad_frames_[1], tf2::TimePointZero);
        const std::array<double, 3> first_center{
          first.transform.translation.x,
          first.transform.translation.y,
          first.transform.translation.z};
        const std::array<double, 3> second_center{
          second.transform.translation.x,
          second.transform.translation.y,
          second.transform.translation.z};
        const auto live = geometry::measure_live_pads(
          first_center, second_center, hand_closing_axis_,
          hand_geometry_.pad_thickness);
        if (live.valid) {
          width = live.width;
          live_geometry.pad_x = live.pad_x;
          // The measured pad centres already include the four-bar advance.
          live_geometry.pad_advance = 0.0;
        }
      } catch (const tf2::TransformException & exc) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Live hand marker: cannot look up pad frames '%s'/'%s' in '%s' "
          "(%s); using the configured open width",
          hand_pad_frames_[0].c_str(), hand_pad_frames_[1].c_str(),
          hand_frame_.c_str(), exc.what());
      }
    }
    visualization_msgs::msg::MarkerArray array;
    markers::append_hand_cubes(
      array, identity, width, 0, hand_frame_, marker_time(), max_open_width(),
      live_geometry);
    hand_publisher_->publish(array);
  }

  // GPD contract: `~/grasps` is the GraspArray of candidate poses, and the
  // first pose is mirrored on `~/grasp`, `~/pre_grasp`, `~/retreat_grasp`.
  void publish_grasp_poses(
    const std::vector<grasp_pose_detection_interfaces::msg::Grasp> & grasps,
    const rclcpp::Time & stamp)
  {
    grasp_pose_detection_interfaces::msg::GraspArray message;
    message.header.frame_id = frame_id_;
    message.header.stamp = stamp;
    message.grasps = grasps;
    grasps_publisher_->publish(message);

    // `~/grasps` above keeps the full ranked pool. `~/markers` is only the
    // RViz preview and draws the leading `candidate_marker_limit` candidates
    // in the same planner order.
    auto markers = markers::build_candidate_markers(
      grasps, frame_id_, stamp, max_open_width(), candidate_marker_limit_,
      hand_geometry_);
    markers_publisher_->publish(markers);

    if (grasps.empty()) {
      return;
    }
    const auto & first = grasps.front();
    grasp_pub_->publish(first.grasp);
    pre_grasp_pub_->publish(first.pre_grasp);
    retreat_pub_->publish(first.retreat);
  }

  bool mesh_available()
  {
    if (gripper_colmesh_.empty()) {
      if (!warned_missing_mesh_) {
        RCLCPP_WARN(
          get_logger(),
          "filter_collisions is true but gripper_colmesh is empty; "
          "passing an empty scene so nothing is filtered");
        warned_missing_mesh_ = true;
      }
      return false;
    }
    if (!std::filesystem::is_regular_file(gripper_colmesh_)) {
      if (!warned_missing_mesh_) {
        RCLCPP_WARN(
          get_logger(),
          "filter_collisions is true but gripper_colmesh '%s' does not exist; "
          "passing an empty scene so nothing is filtered",
          gripper_colmesh_.c_str());
        warned_missing_mesh_ = true;
      }
      return false;
    }
    return true;
  }

  // Prefer the geometry the model actually conditioned on: the named gripper
  // asset's sweep volume. The YAML values are a fallback for the sweep-volume
  // path and for a backend that cannot answer (not initialized yet).
  void refresh_gripper_geometry()
  {
    if (gripper_geometry_loaded_) {
      return;
    }
    GripperGeometry geometry;
    std::string error;
    if (backend_.gripper_geometry(geometry, error)) {
      grasp_volume_.extents = geometry.extents_open;
      grasp_volume_.offset = geometry.offset_open;
      RCLCPP_INFO(
        get_logger(),
        "Grasp volume from the gripper asset: extents %.3f/%.3f/%.3f m, "
        "offset %.3f/%.3f/%.3f m, fingertip %.3f m",
        grasp_volume_.extents[0], grasp_volume_.extents[1],
        grasp_volume_.extents[2], grasp_volume_.offset[0],
        grasp_volume_.offset[1], grasp_volume_.offset[2],
        geometry.fingertip_depth);
      if (grasp_volume_.has_closed()) {
        RCLCPP_INFO(
          get_logger(),
          "Closed pad volume (from config): extents %.3f/%.3f/%.3f m, "
          "offset %.3f/%.3f/%.3f m; depth window %.3f..%.3f m",
          grasp_volume_.closed_extents[0], grasp_volume_.closed_extents[1],
          grasp_volume_.closed_extents[2], grasp_volume_.closed_offset[0],
          grasp_volume_.closed_offset[1], grasp_volume_.closed_offset[2],
          grasp_volume_.sweep_depth_min(), grasp_volume_.sweep_depth_max());
      }
    } else {
      RCLCPP_WARN(
        get_logger(),
        "Could not read the gripper asset geometry (%s); using the configured "
        "sweep volume %.3f/%.3f/%.3f m at %.3f/%.3f/%.3f m",
        error.c_str(), grasp_volume_.extents[0], grasp_volume_.extents[1],
        grasp_volume_.extents[2], grasp_volume_.offset[0],
        grasp_volume_.offset[1], grasp_volume_.offset[2]);
    }
    gripper_geometry_loaded_ = true;
  }

  std::string frame_id_;
  std::string objects_topic_;
  std::string scene_cloud_topic_;
  std::string checkpoint_dir_;
  std::string gripper_name_;
  std::string gripper_assets_dir_;
  std::array<double, 3> sweep_extents_open_{};
  std::array<double, 3> sweep_offset_open_{};
  std::array<double, 3> sweep_extents_mid_{};
  std::array<double, 3> sweep_offset_mid_{};
  GraspVolume grasp_volume_{};
  bool gripper_geometry_loaded_ = false;
  int gripper_type_ = 0;
  double fingertip_depth_ = 0.0;
  Mat4 grasp_to_tool_ = identity();
  std::array<double, 3> retreat_axis_{-1.0, 0.0, 0.0};
  std::string planner_ = "diffusion";
  double score_threshold_ = -1.0;
  int num_grasps_ = 100;
  int obb_grasps_ = 50;
  int max_candidates_ = 0;
  int candidate_marker_limit_ = 3;
  double pre_grasp_dist_ = 0.1;
  double retreat_dist_ = 0.1;
  bool filter_collisions_ = false;
  double collision_threshold_ = 0.02;
  int collision_batch_size_ = 0;
  int collision_samples_ = 1000;
  std::string gripper_colmesh_;
  bool use_fast_inference_ = false;
  bool warmup_ = false;
  bool objects_transient_local_ = false;
  bool marker_use_latest_stamp_ = true;
  double plane_clamp_min_approach_z_ = 0.5;
  bool require_jaw_inliers_ = true;
  double jaw_center_tolerance_ = 0.015;
  std::string config_error_;

  GraspGenXBackend backend_;
  std::mutex inference_mutex_;
  std::mutex cache_mutex_;
  std::mutex cloud_mutex_;
  grasp_pose_detection_interfaces::msg::ObjectArray::SharedPtr objects_;
  sensor_msgs::msg::PointCloud2::SharedPtr scene_cloud_;
  rclcpp::CallbackGroup::SharedPtr service_group_;
  rclcpp::Service<grasp_pose_detection_interfaces::srv::GenerateGrasps>::SharedPtr
    service_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
    hand_publisher_;
  rclcpp::Publisher<grasp_pose_detection_interfaces::msg::GraspArray>::SharedPtr
    grasps_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
    markers_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr grasp_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pre_grasp_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr retreat_pub_;
  std::string hand_frame_;
  double hand_publish_rate_hz_ = 10.0;
  markers::HandGeometry hand_geometry_;
  double hand_open_width_ = 0.0;
  std::vector<std::string> hand_pad_frames_;
  std::array<double, 3> hand_closing_axis_{0.0, 1.0, 0.0};
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::TimerBase::SharedPtr hand_timer_;
  rclcpp::Subscription<
    grasp_pose_detection_interfaces::msg::ObjectArray>::SharedPtr
    objects_subscription_;
  rclcpp::Subscription<
    sensor_msgs::msg::PointCloud2>::SharedPtr scene_cloud_subscription_;
  bool warned_missing_mesh_ = false;
  bool reported_memory_ = false;
};

}  // namespace graspgenx_ros

RCLCPP_COMPONENTS_REGISTER_NODE(graspgenx_ros::GraspGenXComponent)
