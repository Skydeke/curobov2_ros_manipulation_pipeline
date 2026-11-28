// SPDX-License-Identifier: Apache-2.0
// Cartesian planner: a single-pose Cartesian leg must become an ORDERED
// straight-line waypoint path interpolated from FK(start), not a free-space
// pose solve that merely ends at the goal. No GPU, no ROS graph.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "curobo_core/planners/cartesian_planner.hpp"
#include "curobo_runtime/fake_bridge.hpp"

namespace
{

//: Records the request the planner forwards to the bridge. FakeBridge grants a
//: successful plan without touching CUDA.
class CapturingBridge : public curobo_runtime::FakeBridge
{
public:
  curobo_runtime::PlanOutcome plan_pose(
    curobo_runtime::RobotHandle,
    const curobo_runtime::PlanRequest & request) override
  {
    last_request = request;
    plan_pose_calls++;
    curobo_runtime::PlanOutcome out;
    out.success = true;
    out.feasible = true;
    out.status = "success";
    out.positions.shape = {2, static_cast<std::int64_t>(request.start.size())};
    out.positions.data = request.start;
    out.positions.data.insert(
      out.positions.data.end(), request.start.begin(), request.start.end());
    // End the fake trajectory at the FINAL ordered target: the planner's
    // verification checks the endpoint, so "stay at the start" must not pass.
    const std::vector<float> * rows = nullptr;
    if (!request.waypoints.data.empty()) {
      rows = &request.waypoints.data;
    } else if (!request.tool_waypoints.data.empty()) {
      rows = &request.tool_waypoints.data;
    }
    if (rows != nullptr && !rows->empty()) {
      const std::size_t tools = request.tool_frames.empty() ? 1 :
        request.tool_frames.size();
      const std::size_t final_row = rows->size() / 7 - tools;
      float * last = out.positions.data.data() + request.start.size();
      last[0] = (*rows)[final_row * 7 + 0];
      if (request.start.size() > 1) {
        last[1] = (*rows)[final_row * 7 + 1];
      }
      if (request.start.size() > 2) {
        last[2] = (*rows)[final_row * 7 + 2];
      }
    }
    return out;
  }

  //: FK for the verification pass: joint row -> tool pose (first three joints
  //: are x/y/z, identity rotation). Frame j is offset by j * 0.2 m in y so one
  //: fake joint trajectory can represent two tools' parallel paths.
  curobo_runtime::LinkPosesOutcome link_poses(
    curobo_runtime::RobotHandle, const curobo_runtime::TensorF32 & q,
    const std::vector<std::string> & link_names) override
  {
    const std::int64_t n = q.shape.empty() ? 0 : q.shape[0];
    const std::int64_t dof = q.shape.size() > 1 ? q.shape[1] : 0;
    const auto l = static_cast<std::int64_t>(link_names.size());
    curobo_runtime::LinkPosesOutcome out;
    out.link_names = link_names;
    out.poses.shape = {n, l, 7};
    out.poses.data.assign(
      static_cast<std::size_t>(n * l) * 7, 0.0f);
    for (std::int64_t i = 0; i < n; ++i) {
      const float * row = q.data.data() + i * dof;
      for (std::int64_t j = 0; j < l; ++j) {
        float * dst = out.poses.data.data() + (i * l + j) * 7;
        dst[0] = row[0];
        dst[1] = (dof > 1 ? row[1] : 0.0f) + 0.2f * static_cast<float>(j);
        dst[2] = dof > 2 ? row[2] : 0.0f;
        dst[3] = 1.0f;
      }
    }
    return out;
  }

  curobo_runtime::PlanRequest last_request;
  int plan_pose_calls = 0;
};

//: FK that cannot answer (a bridge without a kinematics model).
class NoFkBridge : public CapturingBridge
{
public:
  curobo_runtime::TensorF32 fk(
    curobo_runtime::RobotHandle, const curobo_runtime::TensorF32 &) override
  {
    throw std::runtime_error("robot model not built");
  }
};

//: Start joints {0, 0, 0.5} -> FakeBridge FK reads them as the tool position
//: (0, 0, 0.5). The goal is (0.1, 0, 0.5), a pure +x move.
curobo_runtime::PlanRequest cartesian_request()
{
  curobo_runtime::PlanRequest request;
  request.start = {0.0f, 0.0f, 0.5f};
  request.goalset.shape = {1, 7};
  request.goalset.data = {0.1f, 0.0f, 0.5f, 1.0f, 0.0f, 0.0f, 0.0f};
  return request;
}

const float * waypoint_at(
  const curobo_runtime::PlanRequest & request, std::size_t index)
{
  return request.waypoints.data.data() + index * 7;
}

}  // namespace

TEST(CartesianPlanner, InterpolatesACollinearWaypointPathToTheGoal)
{
  CapturingBridge bridge;
  curobo_core::CartesianPlanner planner(&bridge, 1, {"j1", "j2", "j3"});

  curobo_runtime::PlanRequest request = cartesian_request();
  request.cartesian_step_size = 0.01;
  const auto result = planner.plan(request);

  EXPECT_TRUE(result.success);
  EXPECT_EQ(result.planner_type, "cartesian");
  ASSERT_EQ(bridge.plan_pose_calls, 1);

  const auto & sent = bridge.last_request;
  // The candidate goal pose was replaced by the ordered path: the bridge must
  // solve waypoints, not a single free-space pose.
  EXPECT_TRUE(sent.goalset.data.empty());
  ASSERT_FALSE(sent.waypoints.data.empty());
  ASSERT_EQ(sent.waypoints.shape.size(), 2u);
  ASSERT_EQ(sent.waypoints.shape[1], 7);
  const std::int64_t count = sent.waypoints.shape[0];
  ASSERT_GE(count, 5);
  EXPECT_EQ(sent.waypoint_count, count);

  double previous_x = -1.0;
  for (std::int64_t i = 0; i < count; ++i) {
    const float * row = waypoint_at(sent, static_cast<std::size_t>(i));
    // Collinear: every waypoint is on the segment, y and z pinned to 0 and 0.5.
    EXPECT_NEAR(row[1], 0.0, 1e-6);
    EXPECT_NEAR(row[2], 0.5, 1e-6);
    EXPECT_GE(row[0], 0.0 - 1e-6);
    EXPECT_LE(row[0], 0.1 + 1e-6);
    // Monotonic, and strictly ahead of the previous sample.
    EXPECT_GT(row[0], previous_x);
    if (i > 0) {
      // Spacing respects the requested step size.
      EXPECT_LE(row[0] - previous_x, 0.02 + 1e-6);
    }
    previous_x = row[0];
    // Orientation constant (identity) along a pure translation.
    EXPECT_NEAR(row[3], 1.0, 1e-6);
    EXPECT_NEAR(row[4], 0.0, 1e-6);
    EXPECT_NEAR(row[5], 0.0, 1e-6);
    EXPECT_NEAR(row[6], 0.0, 1e-6);
  }
  // The LAST waypoint is exactly the requested goal.
  const float * last = waypoint_at(sent, static_cast<std::size_t>(count - 1));
  EXPECT_NEAR(last[0], 0.1, 1e-7);
  EXPECT_NEAR(last[1], 0.0, 1e-7);
  EXPECT_NEAR(last[2], 0.5, 1e-7);
  EXPECT_NEAR(last[3], 1.0, 1e-7);
}

TEST(CartesianPlanner, ClampsTheStepSizeAndSamplesTheWholeSegment)
{
  // An unset step size must not collapse to one waypoint (a single waypoint is
  // again "reach this pose however you like").
  CapturingBridge bridge;
  curobo_core::CartesianPlanner planner(&bridge, 1, {"j1", "j2", "j3"});
  curobo_runtime::PlanRequest request = cartesian_request();
  request.cartesian_step_size = 0.0;
  ASSERT_TRUE(planner.plan(request).success);
  const std::int64_t default_count = bridge.last_request.waypoints.shape[0];
  EXPECT_GE(default_count, 10);   // 0.1 m at the 5 mm default
  EXPECT_LE(default_count, 100);  // ... but not the 2 mm floor either

  // An absurdly coarse step is clamped to 20 mm, so the line is still sampled.
  CapturingBridge coarse_bridge;
  curobo_core::CartesianPlanner coarse(&coarse_bridge, 1, {"j1", "j2", "j3"});
  request.cartesian_step_size = 5.0;
  ASSERT_TRUE(coarse.plan(request).success);
  const std::int64_t coarse_count =
    coarse_bridge.last_request.waypoints.shape[0];
  EXPECT_GE(coarse_count, 5);  // 0.1 m at the 20 mm clamp
  EXPECT_LE(coarse_count, 6);
}

TEST(CartesianPlanner, FollowsSeveralGoalsetPosesInOrder)
{
  CapturingBridge bridge;
  curobo_core::CartesianPlanner planner(&bridge, 1, {"j1", "j2", "j3"});
  curobo_runtime::PlanRequest request = cartesian_request();
  request.cartesian_step_size = 0.01;
  // A CartesianPath request may carry an ordered target list: 0.1 then back to
  // 0.0. The forwarded path must visit both, ending at the LAST pose.
  request.goalset.shape = {2, 7};
  request.goalset.data = {
    0.1f, 0.0f, 0.5f, 1.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.5f, 1.0f, 0.0f, 0.0f, 0.0f};
  ASSERT_TRUE(planner.plan(request).success);
  const auto & sent = bridge.last_request;
  const std::int64_t count = sent.waypoints.shape[0];
  ASSERT_GE(count, 10);
  float peak = -1.0f;
  for (std::int64_t i = 0; i < count; ++i) {
    peak = std::max(peak, waypoint_at(sent, static_cast<std::size_t>(i))[0]);
  }
  EXPECT_NEAR(peak, 0.1, 1e-6);
  const float * last = waypoint_at(sent, static_cast<std::size_t>(count - 1));
  EXPECT_NEAR(last[0], 0.0, 1e-6);
}

TEST(CartesianPlanner, FailsMeaningfullyWhenFkIsUnavailable)
{
  NoFkBridge bridge;
  curobo_core::CartesianPlanner planner(&bridge, 1, {"j1", "j2", "j3"});
  const auto result = planner.plan(cartesian_request());
  EXPECT_FALSE(result.success);
  EXPECT_NE(result.message.find("FK"), std::string::npos)
    << "the failure must name the missing start pose, got: " << result.message;
  EXPECT_EQ(bridge.plan_pose_calls, 0);
}

TEST(CartesianPlanner, MultiToolGoalBecomesACommonOrderedPath)
{
  CapturingBridge bridge;
  curobo_core::CartesianPlanner planner(&bridge, 1, {"j1", "j2", "j3"});
  curobo_runtime::PlanRequest request;
  request.start = {0.0f, 0.0f, 0.5f};
  request.tool_frames = {"left_tool", "right_tool"};
  request.tool_poses.shape = {2, 7};
  request.tool_poses.data = {
    0.1f, 0.0f, 0.5f, 1.0f, 0.0f, 0.0f, 0.0f,
    0.1f, 0.2f, 0.5f, 1.0f, 0.0f, 0.0f, 0.0f};
  request.cartesian_step_size = 0.01;

  ASSERT_TRUE(planner.plan(request).success);
  const auto & sent = bridge.last_request;
  EXPECT_TRUE(sent.tool_poses.data.empty());
  ASSERT_FALSE(sent.tool_waypoints.data.empty());
  ASSERT_EQ(sent.tool_waypoints.shape.size(), 2u);
  const std::int64_t count = sent.waypoint_count;
  ASSERT_GE(count, 5);
  // Waypoint-major: K * 2 rows of 7.
  EXPECT_EQ(sent.tool_waypoints.shape[0], count * 2);
  EXPECT_EQ(sent.tool_waypoints.data.size(), static_cast<std::size_t>(count * 2 * 7));
  EXPECT_EQ(sent.tool_frames, (std::vector<std::string>{"left_tool", "right_tool"}));
  // Both tools end exactly at their own goal.
  const std::size_t last_row = static_cast<std::size_t>((count - 1) * 2);
  EXPECT_NEAR(sent.tool_waypoints.data[last_row * 7 + 0], 0.1, 1e-6);
  EXPECT_NEAR(sent.tool_waypoints.data[last_row * 7 + 1], 0.0, 1e-6);
  EXPECT_NEAR(sent.tool_waypoints.data[(last_row + 1) * 7 + 0], 0.1, 1e-6);
  EXPECT_NEAR(sent.tool_waypoints.data[(last_row + 1) * 7 + 1], 0.2, 1e-6);
}
