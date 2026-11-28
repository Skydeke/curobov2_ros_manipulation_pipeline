// SPDX-License-Identifier: Apache-2.0
#include "grasp_geometry.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace
{

using graspgenx_ros::geometry::GraspVolume;
using graspgenx_ros::geometry::Mat4;
using graspgenx_ros::geometry::PlaneDecision;

constexpr double kPi = 3.14159265358979323846;

Mat4 graspToTool()
{
  return {
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    1.0, 0.0, 0.0, 0.168,
    0.0, 0.0, 0.0, 1.0,
  };
}

Mat4 rotation_from_columns(
  const std::array<double, 3> & x, const std::array<double, 3> & y,
  const std::array<double, 3> & z, double tx = 0.0, double ty = 0.0,
  double tz = 0.0)
{
  Mat4 m = graspgenx_ros::geometry::identity();
  m[0] = x[0]; m[1] = y[0]; m[2] = z[0];
  m[4] = x[1]; m[5] = y[1]; m[6] = z[1];
  m[8] = x[2]; m[9] = y[2]; m[10] = z[2];
  m[3] = tx; m[7] = ty; m[11] = tz;
  return m;
}

GraspVolume volume()
{
  GraspVolume volume;
  volume.extents = {0.125, 0.032, 0.062};
  volume.offset = {0.0, 0.0, 0.175};
  return volume;
}

// Same gripper with the pad volume at full closure. The values are the
GraspVolume volumeWithClosed()
{
  GraspVolume volume = volume();
  volume.closed_extents = {0.030, 0.032, 0.065};
  volume.closed_offset = {0.0, 0.0, 0.2005};
  return volume;
}

}  // namespace

TEST(GraspGeometry, QuaternionRoundTrip)
{
  const Mat4 rotation = rotation_from_columns(
    {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 0.1, -0.2, 0.3);
  const auto pose = graspgenx_ros::geometry::pose_from_matrix(rotation);
  const Mat4 round_trip = graspgenx_ros::geometry::matrix_from_pose(pose);
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_NEAR(rotation[i], round_trip[i], 1e-12) << "element " << i;
  }
}

TEST(GraspGeometry, RigidTransformValidation)
{
  EXPECT_TRUE(graspgenx_ros::geometry::is_rigid_transform(graspToTool()));

  Mat4 scaled = graspgenx_ros::geometry::identity();
  scaled[0] = 1.01;
  EXPECT_FALSE(graspgenx_ros::geometry::is_rigid_transform(scaled));

  Mat4 reflected = graspgenx_ros::geometry::identity();
  reflected[0] = -1.0;
  EXPECT_FALSE(graspgenx_ros::geometry::is_rigid_transform(reflected));

  Mat4 bad_bottom = graspgenx_ros::geometry::identity();
  bad_bottom[15] = 2.0;
  EXPECT_FALSE(graspgenx_ros::geometry::is_rigid_transform(bad_bottom));
}

TEST(GraspGeometry, ToolApproachIsToolX)
{
  // A canonical top-down grasp: +Z (approach) points to world -Z.
  const Mat4 top_down = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}, 0.4, 0.0, 0.3);
  EXPECT_NEAR(
    graspgenx_ros::geometry::tool_approach_world_z(top_down, graspToTool()),
    -1.0, 1e-12);

  // The 0.168 m tool offset must move the commanded tool frame TOWARDS the
  // object along the approach, not away from it.
  const Mat4 tool = graspgenx_ros::geometry::multiply(
    top_down, graspToTool());
  EXPECT_NEAR(tool[11], 0.3 - 0.168, 1e-12);
  EXPECT_NEAR(tool[3], 0.4, 1e-12);

  // A canonical side grasp: +Z points to world -Y.
  const Mat4 side = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, -1.0, 0.0}, 0.4, 0.0, 0.1);
  EXPECT_NEAR(
    graspgenx_ros::geometry::tool_approach_world_z(side, graspToTool()),
    0.0, 1e-12);
}

TEST(GraspGeometry, TopDownGraspIsBackedOffAlongApproach)
{
  Mat4 pose = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}, 0.4, 0.0, 0.18);
  const GraspVolume volume = volume();
  const double floor = 0.02;

  const auto result = graspgenx_ros::geometry::adjust_for_plane(
    pose, floor, volume, graspToTool());
  EXPECT_EQ(result.decision, PlaneDecision::kTranslated);
  EXPECT_LT(result.shift, 0.0);  // backed off opposite the down approach
  EXPECT_NEAR(pose[3], 0.4, 1e-12);
  EXPECT_NEAR(pose[7], 0.0, 1e-12);
  EXPECT_NEAR(pose[11], 0.18 + (0.02 + 0.206 - 0.18), 1e-9);
  // The lowest volume corner is now exactly on the floor.
  const double lowest = pose[11] - 0.206;
  EXPECT_NEAR(lowest, floor, 1e-9);
}

TEST(GraspGeometry, SideGraspWithVerticalCloseIsRejectedNotLifted)
{
  // Canonical +X (close) points world +Z, +Z (approach) points world -X.
  Mat4 pose = rotation_from_columns(
    {0.0, 0.0, 1.0}, {0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}, 0.5, 0.0, 0.03);
  const Mat4 before = pose;
  const auto result = graspgenx_ros::geometry::adjust_for_plane(
    pose, 0.02, volume(), graspToTool());
  EXPECT_EQ(result.decision, PlaneDecision::kRejected);
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_DOUBLE_EQ(before[i], pose[i]) << "rejected pose must not move, element " << i;
  }
}

TEST(GraspGeometry, SideGraspWithHorizontalCloseKeepsItsHeight)
{
  // Close axis world +X, palm normal world +Z, approach world -Y. The pad
  // thickness along the palm normal is the only vertical extent.
  Mat4 high = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, -1.0, 0.0}, 0.5, 0.0, 0.05);
  auto result = graspgenx_ros::geometry::adjust_for_plane(
    high, 0.02, volume(), graspToTool());
  EXPECT_EQ(result.decision, PlaneDecision::kKeep);

  Mat4 low = high;
  low[11] = 0.03;
  result = graspgenx_ros::geometry::adjust_for_plane(
    low, 0.02, volume(), graspToTool());
  EXPECT_EQ(result.decision, PlaneDecision::kRejected);
}

TEST(GraspGeometry, BottomGraspIsRejected){
  // Approach is straight up: the gripper would come through the table.
  Mat4 pose = graspgenx_ros::geometry::identity();
  pose[11] = 0.01;
  const auto result = graspgenx_ros::geometry::adjust_for_plane(
    pose, 0.02, volume(), graspToTool());
  EXPECT_EQ(result.decision, PlaneDecision::kRejected);
}

TEST(GraspGeometry, SideGraspTiltedWithinSixtyDegreesOfHorizontalIsKept)
{
  // Side grasp approaching 5.7 deg below horizontal (well inside 60 deg of
  // horizontal) at the mid-height of an 8 cm object standing on a 2 cm floor.
  // The palm normal is vertical, so only the 3.2 cm pad thickness is vertical.
  const double approach_z = -0.1;
  const double approach_x = std::sqrt(1.0 - approach_z * approach_z);
  const std::array<double, 3> close{0.0, 1.0, 0.0};
  const std::array<double, 3> approach{approach_x, 0.0, approach_z};
  // palm = approach x close (columns are close, palm, approach).
  const std::array<double, 3> palm{0.1, 0.0, approach_x};
  Mat4 pose = rotation_from_columns(close, palm, approach, 0.5, 0.0, 0.06);
  const Mat4 before = pose;

  const auto result = graspgenx_ros::geometry::adjust_for_plane(
    pose, 0.02, volume(), graspToTool());
  EXPECT_EQ(result.decision, PlaneDecision::kKeep);
  EXPECT_DOUBLE_EQ(result.shift, 0.0);
  EXPECT_GE(result.min_z, 0.02);
  // "Not lifted": the grasp height must be exactly the predicted mid-height.
  EXPECT_NEAR(pose[11], 0.06, 1e-12);
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_DOUBLE_EQ(before[i], pose[i]) << "kept pose moved, element " << i;
  }
}

TEST(GraspGeometry, SideGraspWithOpenJawInPlaneIsRejectedNotTranslated)
{
  // Side grasp at the same mid-height, but closing vertically: the open jaw
  // spans +/-6.25 cm around a base 6 cm up, so the lower finger is 6 cm below
  // the table. The old code translated this by world +Z into the table; it
  // must be dropped at the predicted pose instead.
  const double approach_z = -0.3;
  const double approach_x = std::sqrt(1.0 - approach_z * approach_z);
  const std::array<double, 3> close{0.0, 0.0, 1.0};
  const std::array<double, 3> approach{approach_x, 0.0, approach_z};
  const std::array<double, 3> palm{0.0, -approach_x, 0.0};
  Mat4 pose = rotation_from_columns(close, palm, approach, 0.5, 0.0, 0.06);
  const Mat4 before = pose;

  const auto result = graspgenx_ros::geometry::adjust_for_plane(
    pose, 0.02, volume(), graspToTool());
  EXPECT_EQ(result.decision, PlaneDecision::kRejected);
  EXPECT_LT(result.min_z, 0.02);
  EXPECT_DOUBLE_EQ(result.shift, 0.0);
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_DOUBLE_EQ(before[i], pose[i]) << "rejected pose moved, element " << i;
  }
}

TEST(GraspGeometry, TiltedTopGraspIsBackedOffAlongItsOwnApproach)
{
  // 20 deg from vertical. The correction must retrace the canonical approach,
  // not move straight up: a vertical-only shift changes the finger line.
  const double angle = 20.0 * kPi / 180.0;
  const std::array<double, 3> approach{std::sin(angle), 0.0, -std::cos(angle)};
  const std::array<double, 3> close{0.0, 1.0, 0.0};
  const std::array<double, 3> palm{
    std::cos(angle), 0.0, std::sin(angle)};
  Mat4 pose = rotation_from_columns(close, palm, approach, 0.4, 0.0, 0.15);
  const Mat4 before = pose;

  const auto result = graspgenx_ros::geometry::adjust_for_plane(
    pose, 0.02, volume(), graspToTool());
  EXPECT_EQ(result.decision, PlaneDecision::kTranslated);
  EXPECT_LT(result.shift, 0.0);

  // Orientation is untouched and the base moved exactly shift * approach.
  for (std::size_t i = 0; i < 12; ++i) {
    if (i % 4 == 3) {
      continue;
    }
    EXPECT_DOUBLE_EQ(before[i], pose[i]) << "rotation element " << i;
  }
  EXPECT_NEAR(pose[3], before[3] + result.shift * approach[0], 1e-12);
  EXPECT_NEAR(pose[7], before[7] + result.shift * approach[1], 1e-12);
  EXPECT_NEAR(pose[11], before[11] + result.shift * approach[2], 1e-12);
  // min_z is reported for the pose as it arrived; the lowest corner after the
  // retrace sits exactly on the floor.
  EXPECT_LT(result.min_z, 0.02);
  EXPECT_NEAR(result.min_z + result.shift * approach[2], 0.02, 1e-12);
}

TEST(GraspGeometry, OffsetsAreRebuiltFromTheCorrectedPose)
{
  const Mat4 grasp_to_tool = graspToTool();
  Mat4 pose = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}, 0.4, 0.0, 0.18);
  const auto stale = graspgenx_ros::geometry::build_grasp_frames(
    pose, grasp_to_tool, 0.12, {-1.0, 0.0, 0.0}, 0.03);

  const auto adjustment = graspgenx_ros::geometry::adjust_for_plane(
    pose, 0.02, volume(), grasp_to_tool);
  ASSERT_EQ(adjustment.decision, PlaneDecision::kTranslated);
  const auto corrected = graspgenx_ros::geometry::build_grasp_frames(
    pose, grasp_to_tool, 0.12, {-1.0, 0.0, 0.0}, 0.03);

  // The grasp is the corrected base pose in the tool frame.
  const Mat4 expected_grasp =
    graspgenx_ros::geometry::multiply(pose, grasp_to_tool);
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_NEAR(expected_grasp[i], corrected.grasp[i], 1e-12);
  }

  // pre-grasp and retreat follow the correction by the same amount; both stay
  // exactly pre/retreat distance from the corrected grasp along -tool X,
  // i.e. straight up for this top grasp.
  EXPECT_NEAR(corrected.pre_grasp[11] - corrected.grasp[11], 0.12, 1e-12);
  EXPECT_NEAR(corrected.retreat[11] - corrected.grasp[11], 0.03, 1e-12);
  EXPECT_NEAR(corrected.pre_grasp[3], corrected.grasp[3], 1e-12);
  EXPECT_NEAR(corrected.pre_grasp[7], corrected.grasp[7], 1e-12);
  // The corrected pre-grasp moved with the base: stale - corrected == shift
  // (negative for a top grasp, i.e. the stale pre-grasp was lower).
  const double stale_offset = stale.pre_grasp[11] - corrected.pre_grasp[11];
  EXPECT_NEAR(stale_offset, adjustment.shift, 1e-9);
}

TEST(GraspGeometry, SideGraspOffsetsAreNotLifted)
{
  // A horizontal side grasp must keep pre-grasp and retreat at the grasp
  // height. A +Z retreat fallback (the palm normal) would lift them.
  const Mat4 pose = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, -1.0, 0.0}, 0.5, 0.0, 0.05);
  const auto frames = graspgenx_ros::geometry::build_grasp_frames(
    pose, graspToTool(), 0.12, {0.0, 0.0, 0.0}, 0.03);
  EXPECT_NEAR(frames.pre_grasp[11], frames.grasp[11], 1e-12);
  EXPECT_NEAR(frames.retreat[11], frames.grasp[11], 1e-12);
  // Zero axis falls back to -X (retrace), so both sit behind the grasp along
  // the approach, at different distances.
  EXPECT_NEAR(frames.pre_grasp[7] - frames.grasp[7], 0.12, 1e-12);
  EXPECT_NEAR(frames.retreat[7] - frames.grasp[7], 0.03, 1e-12);
}

TEST(GraspGeometry, PlannerOrderIsSteepestDescentThenScore)
{
  // The orchestrator re-ranks with the same rule (descending first, then
  // in-plane), so response[0] is what it plans first.
  const Mat4 grasp_to_tool = graspToTool();
  const Mat4 top = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}, 0.4, 0.0, 0.3);
  const Mat4 side = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, -1.0, 0.0}, 0.4, 0.0, 0.1);
  EXPECT_TRUE(graspgenx_ros::geometry::planner_precedes(
    top, 0.1, side, 10.0, grasp_to_tool));
  EXPECT_FALSE(graspgenx_ros::geometry::planner_precedes(
    side, 10.0, top, 0.1, grasp_to_tool));
  // Equal approach: the score decides.
  EXPECT_TRUE(graspgenx_ros::geometry::planner_precedes(
    side, 0.9, side, 0.1, grasp_to_tool));
  EXPECT_FALSE(graspgenx_ros::geometry::planner_precedes(
    side, 0.1, side, 0.9, grasp_to_tool));
}

TEST(GraspGeometry, JawDepthWindowMatchesTheSweepVolume)
{
  const GraspVolume volume = volume();
  const Mat4 pose = rotation_from_columns(
    {1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}, 0.0, 0.0, 0.0);

  // 0.175 m in front of the base is between the fingers.
  EXPECT_TRUE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume, 0.0, 0.0, 0.0, -0.175));
  // 0.10 m is behind the finger sweep (the old depth_min=0 accepted it).
  EXPECT_FALSE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume, 0.0, 0.0, 0.0, -0.10));
  // The window comes from the asset: offset_z +/- extent_z/2 = [0.144, 0.206].
  EXPECT_FALSE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume, 0.0, 0.0, 0.0, -0.143));
  EXPECT_TRUE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume, 0.0, 0.0, 0.0, -0.145));
  EXPECT_TRUE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume, 0.0, 0.0, 0.0, -0.205));
  EXPECT_FALSE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume, 0.0, 0.0, 0.0, -0.207));
  // 0.08 m to the side is outside the 12.5 cm opening.
  EXPECT_FALSE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume, 0.0, 0.08, 0.0, -0.175));
  // Half the opening is fine.
  EXPECT_TRUE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume, 0.0, 0.06, 0.0, -0.175));
}

TEST(GraspGeometry, CentersObjectDepthInThePads)
{
  GraspVolume volume;
  volume.extents = {0.12, 0.03, 0.06};
  volume.offset = {0.0, 0.0, 0.17};
  // A downward approach: canonical +Z is world -Z.
  const Mat4 pose = rotation_from_columns(
    {0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0});
  Mat4 adjusted = pose;
  const double shift = graspgenx_ros::geometry::center_depth(
    adjusted, 0.10, 0.18, volume);
  EXPECT_NEAR(shift, 0.14 - volume.offset[2], 1e-12);
  // The base moves opposite the approach, i.e. up in world Z.
  EXPECT_NEAR(adjusted[11], (0.14 - volume.offset[2]) * -1.0, 1e-12);

  // Already centred: no motion.
  Mat4 centred = pose;
  EXPECT_NEAR(
    graspgenx_ros::geometry::center_depth(
      centred, 0.14, 0.20, volume),
    0.0, 1e-12);
  EXPECT_NEAR(centred[11], 0.0, 1e-12);
}

TEST(GraspGeometry, CentersAlongASideApproachToo)
{
  GraspVolume volume;
  volume.extents = {0.12, 0.03, 0.06};
  volume.offset = {0.0, 0.0, 0.17};
  // Approach along world +X (canonical +Z -> tool/world +X).
  const Mat4 pose = rotation_from_columns(
    {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0});
  Mat4 adjusted = pose;
  const double shift = graspgenx_ros::geometry::center_depth(
    adjusted, 0.10, 0.18, volume);
  EXPECT_NEAR(adjusted[3], shift, 1e-12);
  EXPECT_NEAR(adjusted[7], 0.0, 1e-12);
  EXPECT_NEAR(adjusted[11], 0.0, 1e-12);
}

TEST(GraspGeometry, IgnoresAnImplausibleDepthCorrection)
{
  GraspVolume volume;
  volume.extents = {0.12, 0.03, 0.06};
  volume.offset = {0.0, 0.0, 0.17};
  Mat4 pose = rotation_from_columns(
    {0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0});
  const Mat4 before = pose;
  EXPECT_NEAR(
    graspgenx_ros::geometry::center_depth(
      pose, -0.30, 0.10, volume),
    0.0, 1e-12);
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_NEAR(pose[i], before[i], 1e-12) << "element " << i;
  }
}

TEST(GraspGeometry, CentersOnTheDepthForTheMeasuredOpening)
{
  GraspVolume volume;
  volume.extents = {0.12, 0.03, 0.06};
  volume.offset = {0.0, 0.0, 0.17};
  const Mat4 pose = rotation_from_columns(
    {0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0});
  Mat4 adjusted = pose;
  const double shift = graspgenx_ros::geometry::center_depth(
    adjusted, 0.16, 0.20, volume, 0.19);
  EXPECT_NEAR(shift, 0.18 - 0.19, 1e-12);
  EXPECT_NEAR(adjusted[11], (0.18 - 0.19) * -1.0, 1e-12);
}

TEST(GraspGeometry, InterpolatesDepthBetweenOpenAndMidVolumes)
{
  using graspgenx_ros::geometry::interpolated_depth;
  EXPECT_NEAR(interpolated_depth(0.12, 0.17, 0.06, 0.19, 0.12), 0.17, 1e-12);
  EXPECT_NEAR(interpolated_depth(0.12, 0.17, 0.06, 0.19, 0.06), 0.19, 1e-12);
  EXPECT_NEAR(interpolated_depth(0.12, 0.17, 0.06, 0.19, 0.09), 0.18, 1e-12);
  // Outside the configured range: clamp to the matching volume.
  EXPECT_NEAR(interpolated_depth(0.12, 0.17, 0.06, 0.19, 0.20), 0.17, 1e-12);
  EXPECT_NEAR(interpolated_depth(0.12, 0.17, 0.06, 0.19, 0.01), 0.19, 1e-12);
  // Invalid configuration falls back to the open depth.
  EXPECT_NEAR(interpolated_depth(0.0, 0.17, 0.06, 0.19, 0.09), 0.17, 1e-12);
}

TEST(GraspGeometry, ClosedSampleInterpolatesThinObjectDepth)
{
  using graspgenx_ros::geometry::interpolated_depth;
  // Open 125 mm -> 0.175, mid 66 mm -> 0.195, closed (0 mm) -> 0.2005.
  // A 20 mm object is no longer clamped at the mid sample: it lands on the
  // pad centre where a four-bar actually closes.
  EXPECT_NEAR(
    interpolated_depth(0.125, 0.175, 0.066, 0.195, 0.020, 0.2005),
    0.198833, 1e-6);
  EXPECT_NEAR(
    interpolated_depth(0.125, 0.175, 0.066, 0.195, 0.010, 0.2005),
    0.199667, 1e-6);
  // Wider than mid: the open/mid interpolation is unchanged.
  EXPECT_NEAR(
    interpolated_depth(0.125, 0.175, 0.066, 0.195, 0.080, 0.2005),
    0.190254, 1e-6);
  // Without a closed sample the historic clamp applies.
  EXPECT_NEAR(
    interpolated_depth(0.125, 0.175, 0.066, 0.195, 0.020), 0.195, 1e-12);
}

TEST(GraspGeometry, ClosedPadSweepExtendsTheJawWindow)
{
  // Top-down: canonical +Z is world -Z, base at the origin.
  const Mat4 pose = rotation_from_columns(
    {0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0});
  // 0.22 m in front of the base is beyond the OPEN pad tips (0.206) but
  // inside the CLOSED pad tips (0.233): the close sweeps it into the jaws.
  EXPECT_FALSE(graspgenx_ros::geometry::point_in_jaw(
    pose, volume(), 0.0, 0.0, 0.0, -0.22));
  EXPECT_TRUE(graspgenx_ros::geometry::point_in_jaw(
    pose, volumeWithClosed(), 0.0, 0.0, 0.0, -0.22));
  // Behind the near edge, neither volume holds anything.
  EXPECT_FALSE(graspgenx_ros::geometry::point_in_jaw(
    pose, volumeWithClosed(), 0.0, 0.0, 0.0, -0.14));
}

TEST(GraspGeometry, PlaneClampKeepsTheClosedPadTipsAboveTheFloor)
{
  const Mat4 open_only = rotation_from_columns(
    {0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0});
  Mat4 open_adjusted = open_only;
  const auto open = graspgenx_ros::geometry::adjust_for_plane(
    open_adjusted, 0.004, volume(),
    graspgenx_ros::geometry::identity(), 0.5);
  EXPECT_EQ(open.decision, PlaneDecision::kTranslated);
  // Open pad tip is 0.206 m from the base.
  EXPECT_NEAR(open_adjusted[11], 0.004 + 0.206, 1e-6);

  Mat4 closed_adjusted = open_only;
  const auto closed = graspgenx_ros::geometry::adjust_for_plane(
    closed_adjusted, 0.004, volumeWithClosed(),
    graspgenx_ros::geometry::identity(), 0.5);
  EXPECT_EQ(closed.decision, PlaneDecision::kTranslated);
  // Closed pad tip is 0.233 m from the base; the extra 27 mm is what stops
  // the closing pads from sweeping ~2 cm into the table under a top grasp.
  EXPECT_NEAR(closed_adjusted[11], 0.004 + 0.233, 1e-6);
}

TEST(GraspGeometry, LivePadMeasurementTracksAClosedJaw)
{
  using graspgenx_ros::geometry::measure_live_pads;
  // Measured at finger_joint = 0.70: both pad origins 0.03266 m ahead of the
  // TCP and only 3.66 mm either side. Centre separation 7.32 mm is less than
  // one 7.5 mm pad, so the drawn faces are closed (gap 0), not the 125 mm open
  // width that the old marker used forever.
  const auto closed = measure_live_pads(
    {0.03266, -0.00366, 0.0}, {0.03266, 0.00366, 0.0},
    {0.0, 1.0, 0.0}, 0.0075);
  ASSERT_TRUE(closed.valid);
  EXPECT_NEAR(closed.width, 0.0, 1e-12);
  EXPECT_NEAR(closed.pad_x, 0.03266, 1e-12);
}

TEST(GraspGeometry, LivePadMeasurementComputesTheOpenGapAndMeanOffset)
{
  using graspgenx_ros::geometry::measure_live_pads;
  // Open: centres +/-66.25 mm (125 mm face gap + one 7.5 mm pad). A small
  // asymmetry in approach must average, not take one finger.
  const auto open = measure_live_pads(
    {0.008, -0.06625, 0.0}, {0.010, 0.06625, 0.0},
    {0.0, 1.0, 0.0}, 0.0075);
  ASSERT_TRUE(open.valid);
  EXPECT_NEAR(open.width, 0.125, 1e-12);
  EXPECT_NEAR(open.pad_x, 0.009, 1e-12);
}

TEST(GraspGeometry, LivePadMeasurementNormalizesTheClosingAxis)
{
  using graspgenx_ros::geometry::measure_live_pads;
  // A non-unit axis must not scale the measured separation.
  const auto scaled = measure_live_pads(
    {0.009, -0.06625, 0.0}, {0.009, 0.06625, 0.0},
    {0.0, 2.0, 0.0}, 0.0075);
  ASSERT_TRUE(scaled.valid);
  EXPECT_NEAR(scaled.width, 0.125, 1e-12);

  const auto zero_axis = measure_live_pads(
    {0.009, -0.06625, 0.0}, {0.009, 0.06625, 0.0},
    {0.0, 0.0, 0.0}, 0.0075);
  EXPECT_FALSE(zero_axis.valid);

  const auto non_finite = measure_live_pads(
    {0.009, std::nan(""), 0.0}, {0.009, 0.06625, 0.0},
    {0.0, 1.0, 0.0}, 0.0075);
  EXPECT_FALSE(non_finite.valid);
}
