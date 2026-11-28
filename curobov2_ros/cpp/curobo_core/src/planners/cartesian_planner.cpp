// SPDX-License-Identifier: Apache-2.0
// PORT: curobov2_ros/planners/cartesian_planner.py (min_fraction machinery
// removed - see the header and docs/port_progress.md round 31/32).
#include "curobo_core/planners/cartesian_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "curobo_core/planners/multipoint_planner.hpp"

namespace curobo_core
{

namespace
{

//: Interpolation resolution bounds [m] for a straight Cartesian segment. The
//: wire's cartesian_step_size controls the spacing; these keep an unset value
//: usable and an absurd one from generating thousands of waypoints.
constexpr double kMinCartesianStep = 0.002;
constexpr double kMaxCartesianStep = 0.02;
constexpr double kDefaultCartesianStep = 0.005;
//: Hard ceiling on one segment's waypoint count (2 m at the finest step).
constexpr int kMaxSegmentWaypoints = 2000;

//: Wire pose row: [x, y, z, qw, qx, qy, qz] (the layout every Goalset field
//: uses; the quaternion is W-FIRST here, unlike the internal [x,y,z,w]).
using PoseRow = std::array<double, 7>;

double cartesian_step(double requested)
{
  if (!std::isfinite(requested) || requested <= 0.0) {
    return kDefaultCartesianStep;
  }
  return std::min(kMaxCartesianStep, std::max(kMinCartesianStep, requested));
}

PoseRow pose_row(const curobo_runtime::TensorF32 & tensor, std::size_t index)
{
  PoseRow row{};
  const std::size_t base = index * 7;
  for (std::size_t i = 0; i < 7; ++i) {
    row[i] = static_cast<double>(tensor.data[base + i]);
  }
  return row;
}

//: [qw, qx, qy, qz] -> [x, y, z, w], normalized. A zero quaternion becomes
//: identity so a malformed goal cannot produce NaNs in the path.
std::array<double, 4> quat_xyzw(const PoseRow & row)
{
  std::array<double, 4> q{row[4], row[5], row[6], row[3]};
  double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!std::isfinite(n) || n < 1e-12) {
    return {0.0, 0.0, 0.0, 1.0};
  }
  for (double & v : q) {
    v /= n;
  }
  return q;
}

//: Shortest-arc SLERP between two [x,y,z,w] quaternions. Equal quaternions
//: (the descend case: orientation constant) return that quaternion unchanged.
std::array<double, 4> slerp(
  const std::array<double, 4> & a, const std::array<double, 4> & b, double t)
{
  double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  std::array<double, 4> end = b;
  if (dot < 0.0) {
    dot = -dot;
    for (double & v : end) {
      v = -v;
    }
  }
  if (dot > 0.9995) {
    std::array<double, 4> out{};
    for (std::size_t i = 0; i < 4; ++i) {
      out[i] = a[i] + t * (end[i] - a[i]);
    }
    double n = std::sqrt(
      out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
    if (n > 1e-12) {
      for (double & v : out) {
        v /= n;
      }
    }
    return out;
  }
  const double theta = std::acos(std::min(1.0, std::max(-1.0, dot)));
  const double sin_theta = std::sin(theta);
  const double wa = std::sin((1.0 - t) * theta) / sin_theta;
  const double wb = std::sin(t * theta) / sin_theta;
  return {
    wa * a[0] + wb * end[0], wa * a[1] + wb * end[1],
    wa * a[2] + wb * end[2], wa * a[3] + wb * end[3]};
}

//: Waypoints for ONE straight segment, EXCLUDING `from` (the start pose is the
//: measured state, not a target) and ending at `to` exactly. Positions
//: interpolate linearly; orientations SLERP, so a constant-orientation leg
//: (every grasp descend) stays exactly constant.
std::vector<PoseRow> segment_waypoints(
  const PoseRow & from, const PoseRow & to, double step, int fixed_count = 0)
{
  const double dx = to[0] - from[0];
  const double dy = to[1] - from[1];
  const double dz = to[2] - from[2];
  const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);

  int count = fixed_count;
  if (count <= 0) {
    count = static_cast<int>(std::ceil(distance / step));
    count = std::max(1, std::min(kMaxSegmentWaypoints, count));
  }

  const std::array<double, 4> qa = quat_xyzw(from);
  const std::array<double, 4> qb = quat_xyzw(to);
  std::vector<PoseRow> out;
  out.reserve(static_cast<std::size_t>(count));
  for (int k = 1; k <= count; ++k) {
    const double t = static_cast<double>(k) / static_cast<double>(count);
    const std::array<double, 4> q = slerp(qa, qb, t);
    PoseRow row{
      from[0] + t * dx, from[1] + t * dy, from[2] + t * dz,
      q[3], q[0], q[1], q[2]};
    out.push_back(row);
  }
  // Exact goal: float accumulation must not move the endpoint.
  out.back() = to;
  return out;
}

void fill_waypoint_tensor(
  curobo_runtime::TensorF32 & tensor,
  const std::vector<PoseRow> & rows)
{
  tensor.shape = {static_cast<std::int64_t>(rows.size()), 7};
  tensor.data.clear();
  tensor.data.reserve(rows.size() * 7);
  for (const PoseRow & row : rows) {
    for (double v : row) {
      tensor.data.push_back(static_cast<float>(v));
    }
  }
}

PlannerResult failure(const std::string & message)
{
  PlannerResult result;
  result.planner_type = "cartesian";
  result.success = false;
  result.message = message;
  return result;
}

}  // namespace

// PORT: cartesian_planner.CartesianPlanner._is_cartesian_request
bool CartesianPlanner::is_cartesian_request(const curobo_runtime::PlanRequest & request)
{
  // PORT: _is_cartesian_request - ONE goalset holding >= 1 pose OR a
  // multi-tool goalset (parallel tool_frames/tool_poses), no joint target. The
  // comparison is on the GOALSET count (the request's first segment's poses
  // are what `goalset` carries); requiring exactly one POSE wrongly refused
  // MTC CartesianPath legs, which send several candidate goal poses.
  const bool has_pose_goal = !request.goalset.data.empty() ||
    !request.tool_poses.data.empty();
  return request.goalset_count == 1 && has_pose_goal &&
         request.joint_target.empty();
}

// A genuinely Cartesian leg: interpolate the ordered tool poses from the
// CURRENT tool pose (FK of request.start) at cartesian_step_size and hand the
// result to the MULTIPOINT planner. The bridge's plan_pose dispatches to
// plan_pose_waypoints when `waypoints`/`tool_waypoints` are present, so the
// solver must follow the line (within the request's path tolerance) instead of
// solving a free-space pose path to the same endpoint.
PlannerResult CartesianPlanner::plan(const curobo_runtime::PlanRequest & request)
{
  if (!is_cartesian_request(request)) {
    // Keep the reference's wording: the node's failure log/classification is
    // keyed on it, and a CartesianPath with a joint target is "not solvable
    // here", not an internal error.
    return failure(
      "Planning failed: no solution found (plan_pose returned None)");
  }

  const bool multi_tool =
    !request.tool_frames.empty() && !request.tool_poses.data.empty() &&
    request.goalset.data.empty();

  // The measured start pose. `request.start` has already been lifted onto a
  // valid continuous-joint branch by the request adapter (a whole-turn shift
  // never changes the physical pose), so FK of it is the tool pose the plan
  // begins from -- the same frame the goalset poses are expressed in.
  curobo_runtime::TensorF32 q_start;
  q_start.shape = {1, static_cast<std::int64_t>(request.start.size())};
  q_start.data = request.start;

  // Target rows in order. `goalset` several poses = the MTC CartesianPath's
  // ordered target list; each consecutive pair becomes one straight segment.
  std::vector<PoseRow> goals;
  if (multi_tool) {
    goals.reserve(request.tool_frames.size());
    for (std::size_t i = 0; i < request.tool_frames.size(); ++i) {
      goals.push_back(pose_row(request.tool_poses, i));
    }
  } else {
    const std::int64_t rows = request.goalset.shape.empty() ?
      static_cast<std::int64_t>(request.goalset.data.size() / 7) :
      request.goalset.shape[0];
    if (rows <= 0 || request.goalset.data.size() <
      static_cast<std::size_t>(rows) * 7)
    {
      return failure(
        "Cartesian Motion Generation: the request has no goal pose to "
        "interpolate to (goalset is empty)");
    }
    goals.reserve(static_cast<std::size_t>(rows));
    for (std::int64_t i = 0; i < rows; ++i) {
      goals.push_back(pose_row(request.goalset, static_cast<std::size_t>(i)));
    }
  }

  const double step = cartesian_step(request.cartesian_step_size);

  curobo_runtime::PlanRequest cartesian = request;
  // Superseded by the ordered path; leaving them set would also make the
  // forwarded request ambiguous for a reader.
  cartesian.goalset = curobo_runtime::TensorF32{};
  cartesian.tool_poses = curobo_runtime::TensorF32{};

  if (multi_tool) {
    curobo_runtime::LinkPosesOutcome here;
    try {
      here = bridge_->link_poses(handle_, q_start, request.tool_frames);
    } catch (const std::exception & e) {
      return failure(
        std::string("Cartesian Motion Generation: cannot read the current tool "
        "poses from FK (") + e.what() + "); a straight-line path needs them");
    }
    if (here.link_names != request.tool_frames ||
      here.poses.data.size() < request.tool_frames.size() * 7)
    {
      return failure(
        "Cartesian Motion Generation: FK returned no pose for every requested "
        "tool frame; a straight-line path needs the current pose of each tool");
    }
    // One path length for every tool: the longest segment decides the count,
    // and every tool is sampled at that same resolution (waypoint-major wire).
    std::vector<std::vector<PoseRow>> starts(request.tool_frames.size());
    int count = 1;
    for (std::size_t i = 0; i < request.tool_frames.size(); ++i) {
      starts[i].push_back(pose_row(here.poses, i));
      const PoseRow & from = starts[i].front();
      const PoseRow & to = goals[i];
      const double dx = to[0] - from[0];
      const double dy = to[1] - from[1];
      const double dz = to[2] - from[2];
      const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
      count = std::max(
        count, std::min(
          kMaxSegmentWaypoints,
          std::max(1, static_cast<int>(std::ceil(distance / step)))));
    }
    std::vector<std::vector<PoseRow>> per_tool;
    per_tool.reserve(starts.size());
    for (std::size_t i = 0; i < starts.size(); ++i) {
      per_tool.push_back(segment_waypoints(starts[i].front(), goals[i], step, count));
    }
    std::vector<PoseRow> rows;
    rows.reserve(static_cast<std::size_t>(count) * per_tool.size());
    for (int k = 0; k < count; ++k) {
      for (const auto & path : per_tool) {
        rows.push_back(path[static_cast<std::size_t>(k)]);
      }
    }
    fill_waypoint_tensor(cartesian.tool_waypoints, rows);
    cartesian.waypoint_count = count;
  } else {
    PoseRow current{};
    try {
      const curobo_runtime::TensorF32 fk = bridge_->fk(handle_, q_start);
      if (fk.data.size() < 7) {
        return failure(
          "Cartesian Motion Generation: FK returned no tool pose for the "
          "request's start state; a straight-line path needs it");
      }
      current = pose_row(fk, 0);
    } catch (const std::exception & e) {
      return failure(
        std::string("Cartesian Motion Generation: cannot read the current tool "
        "pose from FK (") + e.what() + "); a straight-line path needs the "
        "start pose");
    }

    std::vector<PoseRow> rows;
    PoseRow from = current;
    for (const PoseRow & to : goals) {
      const std::vector<PoseRow> segment = segment_waypoints(from, to, step);
      rows.insert(rows.end(), segment.begin(), segment.end());
      from = to;
    }
    fill_waypoint_tensor(cartesian.waypoints, rows);
    cartesian.waypoint_count = static_cast<std::int64_t>(rows.size());
  }

  RCLCPP_INFO(
    rclcpp::get_logger("cartesian_planner"),
    "Cartesian Motion Generation: interpolated a straight %s path at %.4f m "
    "(%ld waypoint(s))", multi_tool ? "multi-tool" : "single-tool", step,
    static_cast<long>(cartesian.waypoint_count));

  // No recursion: MultipointPlanner::plan validates the ordered path and calls
  // ClassicPlanner::plan, which reaches the same bridge_->plan_pose entry
  // point (the runtime dispatches to plan_pose_waypoints).
  MultipointPlanner forwarder(bridge_, handle_, joint_names_);
  PlannerResult result = forwarder.plan(cartesian);
  result.planner_type = "cartesian";
  if (!result.success) {
    return result;
  }
  // PORT: cartesian_planner does not set _considered_rows (unlike
  // ClassicPlanner/JointSpacePlanner), so the node reports none for a cartesian
  // plan - clear the rows inherited from ClassicPlanner::plan.
  result.trajectory.considered.clear();
  return result;
}

}  // namespace curobo_core
