// SPDX-License-Identifier: Apache-2.0
#ifndef GRASPGENX_ROS__GRASP_MARKERS_HPP_
#define GRASPGENX_ROS__GRASP_MARKERS_HPP_

// MarkerArray construction shared by the component and its unit tests.

#include "grasp_geometry.hpp"

#include <grasp_pose_detection_interfaces/msg/grasp.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace graspgenx_ros
{
namespace markers
{

struct HandGeometry
{
  double pad_length = 0.08;
  double pad_width = 0.05;
  double pad_thickness = 0.023;
  double pad_x = 0.04;
  double pad_advance = 0.0;
  double palm_x = -0.01;
  double palm_width = 0.14;
  double palm_thickness = 0.02;
  double back_x = -0.05;
};

struct HandCube
{
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  std::array<double, 3> scale{{0.0, 0.0, 0.0}};
  std::array<float, 3> rgb{{0.0F, 0.0F, 0.0F}};
};

// The four cubes of the schematic hand: left pad, right pad, palm bar, back
// cube. `width` is the jaw opening (pad face separation) to draw; it is
// clamped to [0, max_open_width] so a wide stroke is not truncated and a
// closed grasp reaches the fully-advanced pad position.
inline std::array<HandCube, 4> hand_cubes(
  double width, double max_open_width,
  const HandGeometry & geometry = HandGeometry{})
{
  const double & kPadLen = geometry.pad_length;      // tool +X (approach)
  const double & kPadWidth = geometry.pad_width;    // tool +Z (palm normal)
  const double & kPadThick = geometry.pad_thickness;  // tool +Y (close axis)
  const double max_opening = std::max(0.02, max_open_width);
  const double requested = std::isfinite(width) ? width : max_opening;
  const double opening = std::clamp(requested, 0.0, max_opening);
  // Pads may advance along the approach as the jaws close (four-bar or
  // similar). The advance is a configured HandGeometry value; zero means the
  // pads do not move along the approach.
  // Four schematic cubes in the tool frame. All extents and offsets come from
  // HandGeometry (robot configuration); this layout only fixes their meaning:
  // pad_length along the approach, pad_thickness along the closing axis,
  // pad_width across the palm normal.
  const double closed = std::clamp(
    1.0 - opening / max_opening, 0.0, 1.0);
  const double pad_x = geometry.pad_x + geometry.pad_advance * closed;
  const double finger_y = 0.5 * opening + 0.5 * kPadThick;

  return {{
    {pad_x, -finger_y, 0.0, {kPadLen, kPadThick, kPadWidth},
      {0.0F, 0.0F, 1.0F}},
    {pad_x, finger_y, 0.0, {kPadLen, kPadThick, kPadWidth},
      {1.0F, 0.0F, 0.0F}},
    {geometry.palm_x, 0.0, 0.0,
      {geometry.palm_thickness, geometry.palm_width, kPadWidth},
      {0.0F, 1.0F, 0.0F}},
    {geometry.back_x, 0.0, 0.0,
      {kPadLen, kPadThick, kPadWidth},
      {1.0F, 1.0F, 0.0F}},
  }};
}

// GPD-style hand: two finger pads, a palm bar and a back pad, as solid cubes
// in the tool frame. Same shape and colours as GPD's `hand` markers.
inline void append_hand_cubes(
  visualization_msgs::msg::MarkerArray & array,
  const geometry_msgs::msg::Pose & tool_pose, double width, int base_id,
  const std::string & frame_id, const builtin_interfaces::msg::Time & stamp,
  double max_open_width, const HandGeometry & geometry = HandGeometry{})
{
  const auto cubes = hand_cubes(width, max_open_width, geometry);

  for (std::size_t i = 0; i < cubes.size(); ++i) {
    const auto & cube = cubes[i];
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = frame_id;
    marker.header.stamp = stamp;
    marker.ns = "hand";
    marker.id = base_id + static_cast<int>(i);
    marker.type = visualization_msgs::msg::Marker::CUBE;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.scale.x = cube.scale[0];
    marker.scale.y = cube.scale[1];
    marker.scale.z = cube.scale[2];
    marker.color.r = cube.rgb[0];
    marker.color.g = cube.rgb[1];
    marker.color.b = cube.rgb[2];
    marker.color.a = 0.8F;
    marker.pose = geometry::pose_from_matrix(
      geometry::multiply(
        geometry::matrix_from_pose(tool_pose),
        geometry::translation(cube.x, cube.y, cube.z)));
    array.markers.push_back(std::move(marker));
  }
}

inline void append_clear(
  visualization_msgs::msg::MarkerArray & array, const std::string & name,
  const std::string & frame_id, const builtin_interfaces::msg::Time & stamp)
{
  visualization_msgs::msg::Marker marker;
  marker.header.frame_id = frame_id;
  marker.header.stamp = stamp;
  marker.ns = name;
  marker.id = 0;
  marker.action = visualization_msgs::msg::Marker::DELETEALL;
  array.markers.push_back(std::move(marker));
}

// Number of candidates the preview may draw. `limit <= 0` means "no cap".
// The caller still passes the full ranked vector; only this many leading
// entries are drawn, so the preview follows the generator's planner order.
inline std::size_t preview_candidate_count(std::size_t candidates, int limit)
{
  if (limit <= 0) {
    return candidates;
  }
  return std::min(candidates, static_cast<std::size_t>(limit));
}

// Candidate hands for `~/markers` (GPD contract). `~/grasps` stays the pose
// array; this is the RViz-able MarkerArray. Only the leading
// `candidate_marker_limit` candidates (planner order) are drawn; the caller's
// vector and the published GraspArray are never truncated. A limit <= 0 draws
// every candidate.
inline visualization_msgs::msg::MarkerArray build_candidate_markers(
  const std::vector<grasp_pose_detection_interfaces::msg::Grasp> & grasps,
  const std::string & frame_id, const builtin_interfaces::msg::Time & stamp,
  double max_open_width, int candidate_marker_limit = 0,
  const HandGeometry & geometry = HandGeometry{})
{
  const std::size_t drawn =
    preview_candidate_count(grasps.size(), candidate_marker_limit);
  visualization_msgs::msg::MarkerArray array;
  array.markers.reserve(drawn * 4 + 2);
  append_clear(array, "hand", frame_id, stamp);
  append_clear(array, "approach", frame_id, stamp);
  for (std::size_t i = 0; i < drawn; ++i) {
    append_hand_cubes(
      array, grasps[i].grasp.pose, grasps[i].grasp_width,
      static_cast<int>(i) * 4, frame_id, stamp, max_open_width, geometry);
  }
  return array;
}

}  // namespace markers
}  // namespace graspgenx_ros

#endif  // GRASPGENX_ROS__GRASP_MARKERS_HPP_
