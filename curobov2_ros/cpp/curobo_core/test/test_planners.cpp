// SPDX-License-Identifier: Apache-2.0
// Unit tests for the planner catalog/manager, the zero-delta guard and the
// planner names/modes. No GPU (FakeBridge), no ROS graph.
#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "curobo_core/planners/cartesian_planner.hpp"
#include "curobo_core/planners/classic_planner.hpp"
#include "curobo_core/planners/joint_space_planner.hpp"
#include "curobo_core/planners/planner_factory.hpp"
#include "curobo_core/planners/zero_motion.hpp"
#include "curobo_core/robot/continuous_joints.hpp"
#include "curobo_runtime/fake_bridge.hpp"

using curobo_core::align_trajectory_to_measured;
using curobo_core::check_trajectory_continuity;
using curobo_core::choose_window_shift;
using curobo_core::ContinuousJointTracker;
using curobo_core::intersect_continuous_band;
using curobo_core::kContinuousWindowMargin;
using curobo_core::kPiContinuous;
using curobo_core::ExecutionMode;
using curobo_core::is_zero_delta;
using curobo_core::kTwoPiContinuous;
using curobo_core::lift_bounded_joint_into_limits;
using curobo_core::periodic_lift;
using curobo_core::PlannerFactory;
using curobo_core::PlannerManager;
using curobo_core::wrap_pi;

TEST(ZeroMotion, DetectsEqualAndDifferentJointVectors)
{
  EXPECT_TRUE(is_zero_delta({0.0f, 1.0f, 2.0f}, {0.0f, 1.0f, 2.0f}));
  EXPECT_FALSE(is_zero_delta({0.0f, 1.0f, 2.0f}, {0.0f, 1.0f, 2.1f}));
  // Length disagreement is NOT a zero delta (a genuine partial goal).
  EXPECT_FALSE(is_zero_delta({0.0f, 1.0f}, {0.0f, 1.0f, 2.0f}));
  EXPECT_FALSE(is_zero_delta({}, {}));
}

TEST(ZeroMotion, ToleratesFloat32QuantizationAtTheJointLimits)
{
  // A continuous joint whose target was snapped to `hi - 1e-3` lands a few
  // float32 ulps (~1e-6 at 2*pi) from the measured start. That is still "no
  // motion": passing it on would feed cuRobo a degenerate ~1e-6 rad solve,
  // whose CUDA-graph replay faults with an illegal memory access.
  EXPECT_TRUE(is_zero_delta({6.2790012f}, {6.2789998f}));
  EXPECT_TRUE(is_zero_delta({0.0f}, {5e-5f}));
  // ...but a real (if small) motion still plans.
  EXPECT_FALSE(is_zero_delta({0.0f}, {1e-3f}));
}

TEST(ContinuousJoints, WrapPiChoosesShortestRepresentative)
{
  EXPECT_NEAR(wrap_pi(0.0), 0.0, 1e-12);
  EXPECT_NEAR(wrap_pi(kTwoPiContinuous), 0.0, 1e-12);
  EXPECT_NEAR(wrap_pi(-kTwoPiContinuous), 0.0, 1e-12);
  // The +/-pi tie resolves to +pi deterministically.
  EXPECT_NEAR(wrap_pi(3.141592653589793), 3.141592653589793, 1e-12);
  EXPECT_NEAR(wrap_pi(-3.141592653589793), 3.141592653589793, 1e-12);
  EXPECT_NEAR(wrap_pi(6.3641), 0.0809, 1e-3);
  EXPECT_NEAR(wrap_pi(20.0), 20.0 - 3.0 * kTwoPiContinuous, 1e-12);
}

TEST(ContinuousJoints, WindowShiftAlwaysFitsAShortestPathSegment)
{
  // The parser window [-6.28, 6.28] is a little narrower than two turns.
  const double lo = -6.28;
  const double hi = 6.28;
  for (double start = -10.0; start <= 10.0; start += 0.37) {
    for (double target_request = -10.0; target_request <= 10.0;
      target_request += 0.53)
    {
      const double target = start + wrap_pi(target_request - start);
      double shift = 0.0;
      ASSERT_TRUE(choose_window_shift(start, target, lo, hi, shift))
        << "start=" << start << " target=" << target;
      const double s = start + shift;
      const double t = target + shift;
      EXPECT_GE(s, lo);
      EXPECT_LE(s, hi);
      EXPECT_GE(t, lo);
      EXPECT_LE(t, hi);
      EXPECT_NEAR(s, start + std::round(shift / kTwoPiContinuous) * kTwoPiContinuous, 1e-9);
    }
  }
}

TEST(ContinuousJoints, PoseBandKeepsANarrowedBaseYawWindow)
{
  // A base_yaw_joint is continuous, but the follow-base adapter narrows
  // it (Cartesian leg: +/-1 mrad around the start). The pose-leg band must
  // INTERSECT, not replace, that window; a +/-pi overwrite let the solver
  // rotate the whole base and the plan was then rejected.
  const double start = 1.577452;
  const double adapter_low = start - 1.0e-3;
  const double adapter_high = start + 1.0e-3;
  const auto band = intersect_continuous_band(
    start, adapter_low, adapter_high);
  EXPECT_NEAR(band.lower, adapter_low, 1e-12);
  EXPECT_NEAR(band.upper, adapter_high, 1e-12);
  EXPECT_NEAR(band.upper - band.lower, 2.0e-3, 1e-12);
}

TEST(ContinuousJoints, PoseBandNarrowsAnArmContinuousJointToOneTurn)
{
  // An arm continuous joint such as arm/joint_3 on the parser's two-turn
  // [-2*pi, 2*pi] chart. The band is one turn around the start, so IK cannot
  // return the far 2*pi representation.
  const double start = 0.4;
  const auto band = intersect_continuous_band(
    start, -kTwoPiContinuous, kTwoPiContinuous);
  EXPECT_NEAR(band.lower, start - (kPiContinuous - kContinuousWindowMargin), 1e-12);
  EXPECT_NEAR(band.upper, start + (kPiContinuous - kContinuousWindowMargin), 1e-12);
  EXPECT_LT(band.upper - band.lower, kTwoPiContinuous);
  EXPECT_LE(band.lower, start);
  EXPECT_GE(band.upper, start);
}

TEST(ContinuousJoints, PoseBandNeverWidensAnAdapterWindowOrEmptiesIt)
{
  // A narrow adapter window is returned unchanged (never widened).
  const auto narrow = intersect_continuous_band(0.0, -0.05, 0.05);
  EXPECT_NEAR(narrow.lower, -0.05, 1e-12);
  EXPECT_NEAR(narrow.upper, 0.05, 1e-12);
  // A two-turn model window is clamped to the one-turn band.
  const auto clamped = intersect_continuous_band(0.0, -10.0, 10.0);
  EXPECT_NEAR(clamped.lower, -(kPiContinuous - kContinuousWindowMargin), 1e-12);
  EXPECT_NEAR(clamped.upper, kPiContinuous - kContinuousWindowMargin, 1e-12);
  // A window that does not overlap the band is left as-is, never widened to
  // the band and never collapsed to an empty interval.
  const auto disjoint = intersect_continuous_band(5.0, -0.05, 0.05);
  EXPECT_NEAR(disjoint.lower, -0.05, 1e-12);
  EXPECT_NEAR(disjoint.upper, 0.05, 1e-12);
}

TEST(ContinuousJoints, TrackerUnwrapsAcrossTheSeam)
{
  ContinuousJointTracker tracker;
  tracker.configure({"j1", "j2"}, {"j2"});
  // +3.14 -> -3.14 is a continuous +0.0032 rad step through the seam.
  auto first = tracker.unwrap({0.0, 3.14});
  EXPECT_NEAR(first[1], 3.14, 1e-12);
  auto second = tracker.unwrap({0.0, -3.14});
  EXPECT_GT(second[1], 3.14);          // continued forward, not jumped back
  EXPECT_NEAR(second[1], 3.14 + 0.003185, 1e-5);
  // Bounded joints are never touched.
  EXPECT_DOUBLE_EQ(second[0], 0.0);
}

TEST(ContinuousJoints, ReplayIsShiftedAsAWholeTrajectory)
{
  // Planned -3.0 -> -2.7, robot measured +3.28 on the other branch.
  std::vector<std::string> names = {"j1", "j2"};
  std::vector<std::vector<double>> positions = {{-3.0, 1.0}, {-2.7, 1.1}};
  const auto result = align_trajectory_to_measured(
    names, positions, names, {3.2831853, 1.0}, {"j1"});
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_NEAR(positions.front()[0], 3.2831853, 1e-6);
  // The step is preserved exactly (whole-trajectory constant shift).
  EXPECT_NEAR(positions[1][0] - positions[0][0], 0.3, 1e-9);
  // Bounded joint unchanged.
  EXPECT_DOUBLE_EQ(positions[1][1], 1.1);
}

TEST(ContinuousJoints, ReplayWithWrongFirstPointIsRejected)
{
  std::vector<std::string> names = {"j1"};
  std::vector<std::vector<double>> positions = {{0.0}, {0.2}};
  const auto result = align_trajectory_to_measured(
    names, positions, names, {1.0}, {"j1"});
  EXPECT_FALSE(result.ok);
}

TEST(ContinuousJoints, GenuineLongStepIsRejectedNotRewritten)
{
  std::vector<std::string> names = {"j1"};
  std::vector<std::vector<double>> positions = {{0.0}, {4.0}};
  const auto result = align_trajectory_to_measured(
    names, positions, names, {0.0}, {"j1"});
  EXPECT_FALSE(result.ok);
}

TEST(ContinuousJoints, EveryAdjacentWaypointStepStaysWithinPi)
{
  // A plan that is continuous on the measured branch has no +/-2*pi jump. The
  // replay guard refuses anything else rather than silently unwrapping a single
  // point (which would change the validated path and the velocity feed-forward).
  std::vector<std::string> names = {"j1", "j2"};
  std::vector<std::vector<double>> positions = {
    {3.0, 0.0}, {3.6, 0.1}, {4.2, 0.2}, {4.8, 0.3}};
  const auto result = align_trajectory_to_measured(
    names, positions, names, {3.0, 0.0}, {"j1"});
  ASSERT_TRUE(result.ok) << result.error;
  for (std::size_t i = 1; i < positions.size(); ++i) {
    EXPECT_LT(std::fabs(positions[i][0] - positions[i - 1][0]), 3.141592653589793);
  }
  // Whole-trajectory shift: the increments are untouched.
  EXPECT_NEAR(positions[1][0] - positions[0][0], 0.6, 1e-9);
  EXPECT_NEAR(positions[3][0] - positions[2][0], 0.6, 1e-9);
}

TEST(ContinuousJoints, AdjacentWholeTurnStepIsRejectedWithTheJointAndIndex)
{
  // A multi-candidate pose solve must never splice two IK branches into one
  // trajectory: 0.1 -> 6.38 is a whole-turn jump on one continuous joint.
  std::vector<std::string> names = {"base_yaw_joint", "arm_1"};
  std::vector<std::vector<double>> positions = {
    {0.100, 0.0}, {0.200, 0.0}, {6.383, 0.0}};
  const auto check = check_trajectory_continuity(
    names, positions, {"base_yaw_joint"});
  EXPECT_FALSE(check.ok);
  EXPECT_NE(check.error.find("base_yaw_joint"), std::string::npos);
  EXPECT_NE(check.error.find("step 1->2"), std::string::npos);
  EXPECT_NE(check.error.find("6.183"), std::string::npos);
}

TEST(ContinuousJoints, AdjacentStepsBelowPiAreAccepted)
{
  // A genuine fast wrist move is legal as long as no SINGLE sample jumps a
  // full turn; rejecting this would weaken the planner for no safety gain.
  std::vector<std::string> names = {"base_yaw_joint"};
  std::vector<std::vector<double>> positions = {
    {3.00}, {3.60}, {4.20}, {4.80}};
  const auto check = check_trajectory_continuity(
    names, positions, {"base_yaw_joint"});
  EXPECT_TRUE(check.ok) << check.error;
}

TEST(ContinuousJoints, BoundedJointRegressionFromMinusTwoThirtyThreeToBranchThreeNinetyFive)
{
  // Regression for the observed log:
  //   "Bounded joint ... requested start -2.330000 ... lifted ... to 3.953..."
  // The encoder reported the [0.873, 5.411] joint on the -2*pi branch. The
  // lift must be a whole turn (same physical pose), and a target must follow
  // by shortest path -- not turn a small move into a whole-turn swing.
  const double lo = 0.873;
  const double hi = 5.411;
  const auto lifted = lift_bounded_joint_into_limits(-2.33, true, -2.0, lo, hi);
  EXPECT_TRUE(lifted.lifted);
  EXPECT_NEAR(lifted.shift, kTwoPiContinuous, 1e-12);
  EXPECT_NEAR(lifted.start, 3.953185307179586, 1e-12);
  EXPECT_GE(lifted.start, lo);
  EXPECT_LE(lifted.start, hi);
  // The requested target -2.0 is physically 4.283 (= -2.0 + 2*pi); from the
  // lifted start 3.953 that is the +0.33 rad step the caller asked for, NOT a
  // 6.28 rad swing from the wrapped reading.
  EXPECT_NEAR(lifted.target, 4.283185307179586, 1e-12);
  EXPECT_NEAR(lifted.target - lifted.start, 0.33, 1e-12);

  // A joint already inside its limits is left byte-for-byte untouched.
  const auto inside = lift_bounded_joint_into_limits(3.95, true, 4.10, lo, hi);
  EXPECT_FALSE(inside.lifted);
  EXPECT_DOUBLE_EQ(inside.start, 3.95);
  EXPECT_DOUBLE_EQ(inside.target, 4.10);
}

TEST(ContinuousJoints, EndpointDeviationAcceptsASettledGoal)
{
  const std::vector<std::string> names = {"base_x_joint", "arm_1"};
  const std::vector<double> last = {0.500, 1.000};
  const std::vector<std::string> measured_names = {"base_x_joint", "arm_1"};
  const std::vector<double> measured = {0.505, 1.004};
  const auto check = curobo_core::endpoint_deviation(
    names, last, measured_names, measured, {}, 0.05);
  EXPECT_TRUE(check.ok);
}

TEST(ContinuousJoints, EndpointDeviationRejectsAMismatchedBase)
{
  // The reported failure: the base controller gives up ~0.1 m short while the
  // arm reports success. Continuing would put the arm at a pose the plan never
  // validated, so execution must fail closed.
  const std::vector<std::string> names = {"base_x_joint", "base_y_joint", "arm_1"};
  const std::vector<double> last = {1.000, 0.000, 0.500};
  const std::vector<std::string> measured_names = {"base_x_joint", "base_y_joint", "arm_1"};
  const std::vector<double> measured = {0.900, 0.020, 0.502};
  const auto check = curobo_core::endpoint_deviation(
    names, last, measured_names, measured, {}, 0.05);
  EXPECT_FALSE(check.ok);
  EXPECT_EQ(check.joint, "base_x_joint");
  EXPECT_NEAR(check.error, 0.1, 1e-9);
}

TEST(ContinuousJoints, EndpointDeviationWrapsContinuousJoints)
{
  // A continuous joint reported on the other side of the seam is the same pose.
  const std::vector<std::string> names = {"arm/joint_7"};
  const std::vector<double> last = {3.14};
  const std::vector<std::string> measured_names = {"arm/joint_7"};
  const std::vector<double> measured = {-3.14};
  const auto check = curobo_core::endpoint_deviation(
    names, last, measured_names, measured, {"arm/joint_7"}, 0.05);
  EXPECT_TRUE(check.ok);
}

TEST(ContinuousJoints, EndpointDeviationSkipsUnmeasuredJoints)
{
  const std::vector<std::string> names = {"base_x_joint", "not_tracked"};
  const std::vector<double> last = {1.0, 0.0};
  const std::vector<std::string> measured_names = {"base_x_joint"};
  const std::vector<double> measured = {1.0};
  const auto check = curobo_core::endpoint_deviation(
    names, last, measured_names, measured, {}, 0.05);
  EXPECT_TRUE(check.ok);
}

TEST(PlannerFactory, CatalogAndCreation)
{
  // PORT: PlannerFactory._PLANNER_CATALOG
  ASSERT_EQ(PlannerFactory::catalog().size(), 6u);
  EXPECT_EQ(std::string(PlannerFactory::catalog()[0].key), "classic");
  EXPECT_EQ(PlannerFactory::catalog()[0].id, 0);
  EXPECT_EQ(std::string(PlannerFactory::catalog()[3].key), "multipoint");
  EXPECT_EQ(PlannerFactory::catalog()[3].id, 4);
  EXPECT_EQ(std::string(PlannerFactory::catalog()[4].key), "joint_space");
  EXPECT_EQ(PlannerFactory::catalog()[4].id, 5);

  curobo_runtime::FakeBridge bridge;
  auto classic = PlannerFactory::create("classic", &bridge, 1, {"j1", "j2"});
  ASSERT_NE(classic, nullptr);
  EXPECT_EQ(classic->get_planner_name(), "Classic Motion Generation");
  EXPECT_TRUE(classic->is_open_loop());
  EXPECT_EQ(classic->execution_mode(), ExecutionMode::kOpenLoop);

  auto joint_space = PlannerFactory::create("joint_space", &bridge, 1, {"j1", "j2"});
  ASSERT_NE(joint_space, nullptr);
  EXPECT_EQ(joint_space->get_planner_name(), "Joint Space Motion Generation");

  // Alias (PORT: _PLANNER_REGISTRY).
  auto alias = PlannerFactory::create("motion_gen", &bridge, 1, {});
  ASSERT_NE(alias, nullptr);
  EXPECT_EQ(alias->get_planner_name(), "Classic Motion Generation");

  // PORT: closed-loop planners are ported at M5 (MPC now; retarget next).
  auto mpc = PlannerFactory::create("mpc", &bridge, 1, {});
  ASSERT_NE(mpc, nullptr);
  EXPECT_EQ(mpc->get_planner_name(), "Model Predictive Control (MPC)");
  EXPECT_TRUE(mpc->is_closed_loop());
  EXPECT_EQ(mpc->execution_mode(), ExecutionMode::kClosedLoop);
  auto retarget = PlannerFactory::create("retarget", &bridge, 1, {});
  ASSERT_NE(retarget, nullptr);
  EXPECT_EQ(retarget->get_planner_name(), "Motion Retargeting (Teleop)");
  EXPECT_TRUE(retarget->is_closed_loop());
}

TEST(PlannerManager, SwitchesAndCaches)
{
  curobo_runtime::FakeBridge bridge;
  PlannerManager manager(&bridge, 1, {"j1", "j2"});
  ASSERT_NE(manager.current(), nullptr);
  EXPECT_EQ(manager.current()->get_planner_name(), "Classic Motion Generation");
  EXPECT_EQ(manager.current_type(), "classic");

  manager.set_current_planner("joint_space");
  EXPECT_EQ(manager.current()->get_planner_name(), "Joint Space Motion Generation");
  EXPECT_EQ(manager.current_type(), "joint_space");

  // Switching back returns the cached instance (same pointer).
  auto * first_classic = manager.get_planner("classic");
  manager.set_current_planner("classic");
  EXPECT_EQ(manager.current(), first_classic);
}

// (segment_distance / _achieved_fraction coverage removed with the reference's
// inert min_fraction gate - round 32.)

TEST(CartesianPlanner, NameRequestGateAndDefaults)
{
  curobo_runtime::FakeBridge bridge;
  auto planner = PlannerFactory::create("cartesian", &bridge, 1, {"j1", "j2", "j3"});
  ASSERT_NE(planner, nullptr);
  EXPECT_EQ(planner->get_planner_name(), "Cartesian Motion Generation");

  // PORT: _is_cartesian_request - ONE goalset holding >= 1 pose, no joint
  // target. The gate is on the GOALSET count (a segmented path with N goalsets
  // is refused); an MTC CartesianPath leg sends ONE goalset with several
  // candidate goal poses.
  curobo_runtime::PlanRequest ok;
  ok.goalset.shape = {1, 7};
  ok.goalset.data.assign(7, 0.0f);
  ok.start = {0.0f, 0.0f, 0.0f};
  EXPECT_TRUE(curobo_core::CartesianPlanner::is_cartesian_request(ok));

  // One goalset with SEVERAL candidate poses is STILL a Cartesian request
  // (regression guard: the count compared must be goalsets, not poses).
  curobo_runtime::PlanRequest poses = ok;
  poses.goalset.shape = {3, 7};
  poses.goalset.data.assign(21, 0.0f);
  EXPECT_TRUE(curobo_core::CartesianPlanner::is_cartesian_request(poses));

  curobo_runtime::PlanRequest joint = ok;
  joint.joint_target = {0.0f, 0.0f, 0.0f};
  EXPECT_FALSE(curobo_core::CartesianPlanner::is_cartesian_request(joint));

  // TWO goalsets (a segmented path) is not a Cartesian request.
  curobo_runtime::PlanRequest two = ok;
  two.goalset_count = 2;
  EXPECT_FALSE(curobo_core::CartesianPlanner::is_cartesian_request(two));

  // A non-Cartesian request is refused with the classic "no solution" wording.
  auto result = planner->plan(joint);
  EXPECT_FALSE(result.success);
  EXPECT_EQ(result.message, "Planning failed: no solution found (plan_pose returned None)");
}
