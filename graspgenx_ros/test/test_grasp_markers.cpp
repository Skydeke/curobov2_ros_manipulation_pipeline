// SPDX-License-Identifier: Apache-2.0
#include "grasp_markers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <set>
#include <vector>

namespace
{
using graspgenx_ros::markers::append_hand_cubes;
using graspgenx_ros::markers::HandGeometry;
using graspgenx_ros::markers::hand_cubes;
using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;

constexpr const char * kFrame = "tool_frame";
constexpr double kStroke = 0.125;
constexpr double kPadThickness = 0.0075;   // tool +Y (closing axis)
constexpr double kPadLength = 0.065;       // tool +X (approach)
constexpr double kPadWidth = 0.027;        // tool +Z (palm normal)
constexpr double kPadXOpen = 0.009;
constexpr double kPadAdvance = 0.0235;

HandGeometry handGeometry()
{
  HandGeometry geometry;
  geometry.pad_length = kPadLength;
  geometry.pad_width = kPadWidth;
  geometry.pad_thickness = kPadThickness;
  geometry.pad_x = kPadXOpen;
  geometry.pad_advance = kPadAdvance;
  geometry.palm_x = -0.040;
  geometry.palm_width = 0.130;
  geometry.palm_thickness = 0.020;
  geometry.back_x = -0.080;
  return geometry;
}

geometry_msgs::msg::Pose identity_pose()
{
  geometry_msgs::msg::Pose pose;
  pose.orientation.w = 1.0;
  return pose;
}

builtin_interfaces::msg::Time zero_stamp()
{
  return builtin_interfaces::msg::Time();
}
}  // namespace

TEST(HandMarkers, PadCubesUseApproachLengthCloseThicknessPalmWidth)
{
  // The pad box is 27 x 65 x 7.5 mm in its link frame, but the link axes map
  // to TCP +Z/+X/+Y; in the tool frame that is 65 mm along +X, 7.5 mm along
  // +Y and 27 mm along +Z.
  const auto cubes = hand_cubes(kStroke, kStroke, handGeometry());
  ASSERT_EQ(cubes.size(), 4u);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_NEAR(cubes[i].scale[0], kPadLength, 1e-12);
    EXPECT_NEAR(cubes[i].scale[1], kPadThickness, 1e-12);
    EXPECT_NEAR(cubes[i].scale[2], kPadWidth, 1e-12);
    EXPECT_NEAR(cubes[i].z, 0.0, 1e-12);
  }
}

TEST(HandMarkers, OpenPadsMatchTheConfiguredGeometry)
{
  MarkerArray array;
  append_hand_cubes(
    array, identity_pose(), kStroke, 0, kFrame, zero_stamp(), kStroke,
    handGeometry());

  ASSERT_EQ(array.markers.size(), 4u);
  for (std::size_t i = 0; i < array.markers.size(); ++i) {
    const auto & marker = array.markers[i];
    EXPECT_EQ(marker.ns, "hand");
    EXPECT_EQ(marker.id, static_cast<int>(i));
    EXPECT_EQ(marker.type, Marker::CUBE);
    EXPECT_EQ(marker.action, Marker::ADD);
    EXPECT_EQ(marker.header.frame_id, kFrame);
  }
  // Left pad: pad centre +X = pad_x (open), y = -(opening/2 + thickness/2).
  const auto & left = array.markers[0];
  EXPECT_NEAR(left.pose.position.x, kPadXOpen, 1e-12);
  EXPECT_NEAR(left.pose.position.y, -(0.5 * kStroke + 0.5 * kPadThickness), 1e-12);
  EXPECT_NEAR(left.pose.position.z, 0.0, 1e-12);
  EXPECT_NEAR(left.scale.x, kPadLength, 1e-12);
  EXPECT_NEAR(left.scale.y, kPadThickness, 1e-12);
  EXPECT_NEAR(left.scale.z, kPadWidth, 1e-12);

  const auto & right = array.markers[1];
  EXPECT_NEAR(right.pose.position.x, kPadXOpen, 1e-12);
  EXPECT_NEAR(right.pose.position.y, 0.5 * kStroke + 0.5 * kPadThickness, 1e-12);
  EXPECT_NEAR(right.pose.position.z, 0.0, 1e-12);
  EXPECT_NEAR(right.scale.x, kPadLength, 1e-12);
  EXPECT_NEAR(right.scale.y, kPadThickness, 1e-12);
  EXPECT_NEAR(right.scale.z, kPadWidth, 1e-12);
}

TEST(HandMarkers, ClosedPadsAdvanceToTheMeasuredCentre)
{
  MarkerArray array;
  append_hand_cubes(
    array, identity_pose(), 0.0, 0, kFrame, zero_stamp(), kStroke,
    handGeometry());

  // Full close: pad centre = pad_x + pad_advance = 0.0325, faces touching.
  const auto & left = array.markers[0];
  EXPECT_NEAR(left.pose.position.x, kPadXOpen + kPadAdvance, 1e-12);
  EXPECT_NEAR(left.pose.position.y, -0.5 * kPadThickness, 1e-12);
  EXPECT_NEAR(left.pose.position.z, 0.0, 1e-12);
  const auto & right = array.markers[1];
  EXPECT_NEAR(right.pose.position.x, kPadXOpen + kPadAdvance, 1e-12);
  EXPECT_NEAR(right.pose.position.y, 0.5 * kPadThickness, 1e-12);
}

TEST(HandMarkers, PalmStaysBehindTheTcpAndSpansTheJaw)
{
  MarkerArray array;
  append_hand_cubes(
    array, identity_pose(), kStroke, 0, kFrame, zero_stamp(), kStroke,
    handGeometry());

  const auto & palm = array.markers[2];
  EXPECT_LT(palm.pose.position.x, 0.0);
  EXPECT_NEAR(palm.pose.position.x, -0.040, 1e-12);
  EXPECT_NEAR(palm.pose.position.y, 0.0, 1e-12);
  EXPECT_NEAR(palm.pose.position.z, 0.0, 1e-12);
  // Spans at least the full 125 mm stroke across +Y.
  EXPECT_GE(palm.scale.y, kStroke);
  EXPECT_NEAR(palm.scale.y, 0.130, 1e-12);
  EXPECT_NEAR(palm.scale.x, 0.020, 1e-12);
  EXPECT_NEAR(palm.scale.z, kPadWidth, 1e-12);

  // Back cube is behind the palm.
  const auto & back = array.markers[3];
  EXPECT_LT(back.pose.position.x, palm.pose.position.x);
  EXPECT_NEAR(back.pose.position.x, -0.080, 1e-12);
  EXPECT_NEAR(back.scale.y, 0.130, 1e-12);
}

TEST(HandMarkers, ToolPoseOffsetsTheCubes)
{
  auto pose = identity_pose();
  pose.position.x = 1.0;
  pose.position.y = -0.5;
  pose.position.z = 0.25;
  MarkerArray array;
  append_hand_cubes(
    array, pose, kStroke, 0, kFrame, zero_stamp(), kStroke,
    handGeometry());

  const auto & left_pad = array.markers[0];
  EXPECT_NEAR(left_pad.pose.position.x, 1.0 + kPadXOpen, 1e-12);
  EXPECT_NEAR(
    left_pad.pose.position.y,
    -0.5 - (0.5 * kStroke + 0.5 * kPadThickness), 1e-12);
  EXPECT_NEAR(left_pad.pose.position.z, 0.25, 1e-12);
}

TEST(HandMarkers, OpeningIsCappedAtTheGripperStroke)
{
  MarkerArray array;
  append_hand_cubes(
    array, identity_pose(), 0.50, 0, kFrame, zero_stamp(), kStroke,
    handGeometry());
  // Pad centres cannot exceed half the 12.5 cm stroke plus half the pad
  // thickness along the closing axis.
  const auto & left_pad = array.markers[0];
  EXPECT_NEAR(
    left_pad.pose.position.y,
    -(0.5 * kStroke + 0.5 * kPadThickness), 1e-12);
}

TEST(HandMarkers, FourCubesPerHandWithStableIds)
{
  MarkerArray array;
  append_hand_cubes(
    array, identity_pose(), kStroke, 4, kFrame, zero_stamp(), kStroke,
    handGeometry());
  ASSERT_EQ(array.markers.size(), 4u);
  for (std::size_t i = 0; i < array.markers.size(); ++i) {
    EXPECT_EQ(array.markers[i].id, 4 + static_cast<int>(i));
  }
}

namespace
{
using grasp_pose_detection_interfaces::msg::Grasp;

std::vector<Grasp> candidate_grasps(std::size_t count)
{
  std::vector<Grasp> grasps;
  grasps.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    Grasp grasp;
    grasp.grasp.pose = identity_pose();
    grasp.grasp.pose.position.x = 0.01 * static_cast<double>(i);
    grasp.grasp_width = kStroke;
    grasps.push_back(grasp);
  }
  return grasps;
}

std::vector<const Marker *> added_cubes(const MarkerArray & array)
{
  std::vector<const Marker *> cubes;
  for (const auto & marker : array.markers) {
    if (marker.ns == "hand" && marker.type == Marker::CUBE &&
      marker.action == Marker::ADD)
    {
      cubes.push_back(&marker);
    }
  }
  return cubes;
}
}  // namespace

TEST(HandMarkers, CandidatePreviewKeepsPlannerOrderAndUniqueIds)
{
  const auto grasps = candidate_grasps(10);
  const auto array = graspgenx_ros::markers::build_candidate_markers(
    grasps, kFrame, zero_stamp(), kStroke, 3, handGeometry());

  const auto cubes = added_cubes(array);
  ASSERT_EQ(cubes.size(), 12u);
  std::set<int> ids;
  for (const auto * cube : cubes) {
    ids.insert(cube->id);
  }
  EXPECT_EQ(ids.size(), cubes.size());
  EXPECT_EQ(ids.count(12), 0u);  // candidate index 3 is not drawn

  // The first three candidates are drawn in their original (planner) order.
  EXPECT_NEAR(cubes[0]->pose.position.x, kPadXOpen, 1e-12);
  EXPECT_NEAR(cubes[4]->pose.position.x, 0.01 + kPadXOpen, 1e-12);
  EXPECT_NEAR(cubes[8]->pose.position.x, 0.02 + kPadXOpen, 1e-12);
  // The preview must not truncate the caller's pool.
  EXPECT_EQ(grasps.size(), 10u);
}

TEST(HandMarkers, CandidatePreviewLimitZeroOrLargeDrawsEverything)
{
  const auto grasps = candidate_grasps(10);

  const auto all = graspgenx_ros::markers::build_candidate_markers(
    grasps, kFrame, zero_stamp(), kStroke, 0, handGeometry());
  EXPECT_EQ(added_cubes(all).size(), 40u);

  const auto larger_than_pool = graspgenx_ros::markers::build_candidate_markers(
    grasps, kFrame, zero_stamp(), kStroke, 100, handGeometry());
  EXPECT_EQ(added_cubes(larger_than_pool).size(), 40u);
}

TEST(HandMarkers, CandidatePreviewLimitSmallerThanPoolKeepsIdsUnique)
{
  const auto grasps = candidate_grasps(4);
  const auto array = graspgenx_ros::markers::build_candidate_markers(
    grasps, kFrame, zero_stamp(), kStroke, 1, handGeometry());
  const auto cubes = added_cubes(array);
  ASSERT_EQ(cubes.size(), 4u);
  std::set<int> ids;
  for (const auto * cube : cubes) {
    ids.insert(cube->id);
  }
  EXPECT_EQ(ids.size(), 4u);
  EXPECT_EQ(*ids.begin(), 0);
  EXPECT_EQ(*ids.rbegin(), 3);
}
