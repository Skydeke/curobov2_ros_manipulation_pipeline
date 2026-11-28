// SPDX-License-Identifier: Apache-2.0
// Tests for the planning extension points. No GPU, no bridge: the chains are
// exercised with in-process dummy plugins so a missing/broken plugin can be
// proven not to abort planning.
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pluginlib/class_loader.hpp>
#include <rclcpp/rclcpp.hpp>

#include "curobo_core/planning/optimization_problem_chain.hpp"
#include "curobo_core/planning/rollout_cost_chain.hpp"
#include "curobo_core/planning/rollout_costs.hpp"
#include "curobo_core/planning/trajectory_post_processor_chain.hpp"
#include "curobo_runtime/bridge.hpp"

namespace
{

using curobo_core::planning::OptimizationProblemChain;
using curobo_core::planning::OptimizationProblemContext;
using curobo_core::planning::RolloutCostChain;
using curobo_core::planning::RolloutCostContext;
using curobo_core::planning::RolloutCostPlugin;
using curobo_core::planning::RolloutCosts;
using curobo_core::planning::TrajectoryContext;
using curobo_core::planning::TrajectoryPostProcessor;
using curobo_core::planning::TrajectoryPostProcessorChain;

void ensure_ros()
{
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
}

curobo_runtime::PlanOutcome make_outcome()
{
  curobo_runtime::PlanOutcome outcome;
  outcome.success = true;
  outcome.feasible = true;
  outcome.joint_names = {"j1", "j2"};
  outcome.positions.shape = {2, 2};
  outcome.positions.data = {0.0F, 0.0F, 0.1F, 0.1F};
  outcome.velocity.shape = {2, 2};
  outcome.velocity.data = {1.0F, 1.0F, 1.0F, 1.0F};
  outcome.goalset_index = 0;
  outcome.seed_index = 3;

  curobo_runtime::ConsideredRow winner;
  winner.seed = 3;
  winner.goalset_candidate = 0;
  winner.success = true;
  winner.cost = 1.5;
  winner.waypoint_cost = 0.25;
  winner.path_length = 2.0;
  winner.clearance = 0.03;
  winner.max_waypoint_error = 0.001;
  winner.solve_time = 0.02;
  outcome.considered.push_back(winner);

  curobo_runtime::ConsideredRow other;
  other.seed = 2;
  other.goalset_candidate = 0;
  other.success = true;
  other.cost = 9.0;
  outcome.considered.push_back(other);
  return outcome;
}

class CountingRolloutCost : public RolloutCostPlugin
{
public:
  int calls = 0;
  bool reject = false;
  bool throw_now = false;

  void initialize(rclcpp::Node *, const std::string &) override {}
  std::string getDescription() const override {return "counting rollout cost";}

  bool evaluate(RolloutCostContext & context) override
  {
    ++calls;
    if (throw_now) {
      throw std::runtime_error("boom");
    }
    if (reject) {
      return context.reject("rollout blocked by test");
    }
    context.costs.add_term("test", 2.5, "test", false, 0.5);
    context.costs.add_term("clearance_guard", -0.1, "test", true);
    return true;
  }
};

class BrokenInitRolloutCost : public RolloutCostPlugin
{
public:
  int calls = 0;

  void initialize(rclcpp::Node *, const std::string &) override
  {
    throw std::runtime_error("initialize failed");
  }
  std::string getDescription() const override {return "broken on init";}
  bool evaluate(RolloutCostContext &) override
  {
    ++calls;
    return true;
  }
};

class MutatingProblem : public curobo_core::planning::OptimizationProblemPlugin
{
public:
  int builds = 0;
  int evaluations = 0;
  bool reject_build = false;
  bool throw_build = false;

  void initialize(rclcpp::Node *, const std::string &) override {}
  std::string getDescription() const override {return "mutating problem";}

  bool build(OptimizationProblemContext & context) override
  {
    ++builds;
    if (throw_build) {
      throw std::runtime_error("build boom");
    }
    if (reject_build) {
      return context.reject("problem blocked by test");
    }
    context.request.max_attempts = 7;
    context.request.outer_iterations = 3;
    return true;
  }

  bool evaluate(RolloutCostContext & context) override
  {
    ++evaluations;
    context.costs.add_term("problem_finalize", 1.0, "problem");
    return true;
  }
};

class OffsetPostProcessor : public TrajectoryPostProcessor
{
public:
  int calls = 0;
  double offset = 0.1;
  double dt = 0.0;
  bool throw_now = false;
  bool empty = false;

  void initialize(rclcpp::Node *, const std::string &) override {}
  std::string getDescription() const override {return "offset post processor";}

  bool process(TrajectoryContext & context) override
  {
    ++calls;
    if (throw_now) {
      throw std::runtime_error("process boom");
    }
    if (empty) {
      context.positions.clear();
      return true;
    }
    for (auto & row : context.positions) {
      if (!row.empty()) {
        row.front() += offset;
      }
    }
    if (dt > 0.0) {
      context.dt = dt;
    }
    return true;
  }
};

std::shared_ptr<rclcpp::Node> make_node(
  const std::string & name, const std::vector<rclcpp::Parameter> & overrides)
{
  ensure_ros();
  rclcpp::NodeOptions options;
  options.parameter_overrides(overrides);
  return std::make_shared<rclcpp::Node>(name, options);
}

}  // namespace

TEST(PlanningPlugins, RolloutCostsUseTheWinningConsideredRow)
{
  const auto outcome = make_outcome();
  const auto costs = RolloutCosts::from_outcome(outcome);
  EXPECT_TRUE(costs.has_solver_costs);
  EXPECT_DOUBLE_EQ(costs.solver_cost, 1.5);
  EXPECT_DOUBLE_EQ(costs.waypoint_cost, 0.25);
  EXPECT_EQ(costs.seed, 3);
  EXPECT_EQ(costs.candidates.size(), 2u);
}

TEST(PlanningPlugins, RolloutCostChainCallsPluginsAndSkipsBrokenOnes)
{
  auto good = std::make_shared<CountingRolloutCost>();
  auto throwing = std::make_shared<CountingRolloutCost>();
  throwing->throw_now = true;
  auto broken_init = std::make_shared<BrokenInitRolloutCost>();

  auto node = make_node(
    "test_rollout_cost_chain",
    {rclcpp::Parameter(
        "rollout_cost_plugins",
        std::vector<std::string>{
          "test/Good", "test/Missing", "test/Throws", "test/BrokenInit"})});

  RolloutCostChain chain(
    node.get(),
    [&](const std::string & name) -> std::shared_ptr<RolloutCostPlugin> {
      if (name == "test/Good") {
        return good;
      }
      if (name == "test/Throws") {
        return throwing;
      }
      if (name == "test/BrokenInit") {
        return broken_init;
      }
      return nullptr;
    });

  ASSERT_TRUE(chain.enabled());
  auto request = curobo_runtime::PlanRequest{};
  auto outcome = make_outcome();
  const std::string planner = "Classic Motion Generation";

  {
    RolloutCostContext context{
      request, outcome, planner, RolloutCosts::from_outcome(outcome), ""};
    EXPECT_TRUE(chain.evaluate(context));
    EXPECT_EQ(good->calls, 1);
    EXPECT_EQ(throwing->calls, 1);
    EXPECT_EQ(broken_init->calls, 0);
    EXPECT_EQ(context.costs.terms.size(), 2u);
    EXPECT_DOUBLE_EQ(context.costs.plugin_cost(), 1.25);
    EXPECT_TRUE(context.costs.constraints_satisfied());
  }

  // The throwing plugin is disabled after the first failure: the plan still
  // succeeds and the healthy plugin keeps running.
  {
    RolloutCostContext context{
      request, outcome, planner, RolloutCosts::from_outcome(outcome), ""};
    EXPECT_TRUE(chain.evaluate(context));
    EXPECT_EQ(good->calls, 2);
    EXPECT_EQ(throwing->calls, 1);
    EXPECT_EQ(context.costs.terms.size(), 2u);
  }
}

TEST(PlanningPlugins, RolloutCostPluginCanRejectThePlan)
{
  auto rejecting = std::make_shared<CountingRolloutCost>();
  rejecting->reject = true;
  auto node = make_node(
    "test_rollout_cost_reject",
    {rclcpp::Parameter(
        "rollout_cost_plugins", std::vector<std::string>{"test/Reject"})});
  RolloutCostChain chain(
    node.get(),
    [&](const std::string &) -> std::shared_ptr<RolloutCostPlugin> {
      return rejecting;
    });

  auto request = curobo_runtime::PlanRequest{};
  auto outcome = make_outcome();
  const std::string planner = "Classic Motion Generation";
  RolloutCostContext context{
    request, outcome, planner, RolloutCosts::from_outcome(outcome), ""};
  EXPECT_FALSE(chain.evaluate(context));
  EXPECT_EQ(context.error, "rollout blocked by test");
}

TEST(PlanningPlugins, OptimizationProblemBuildRunsAndIsolatesFailures)
{
  auto mutating = std::make_shared<MutatingProblem>();
  auto throwing = std::make_shared<MutatingProblem>();
  throwing->throw_build = true;

  auto node = make_node(
    "test_optimization_problem_chain",
    {rclcpp::Parameter(
        "optimization_problem_plugins",
        std::vector<std::string>{"test/Mutating", "test/Throws", "test/Missing"})});
  OptimizationProblemChain chain(
    node.get(),
    [&](const std::string & name) -> std::shared_ptr<curobo_core::planning::OptimizationProblemPlugin> {
      if (name == "test/Mutating") {
        return mutating;
      }
      if (name == "test/Throws") {
        return throwing;
      }
      return nullptr;
    });

  ASSERT_TRUE(chain.enabled());
  auto request = curobo_runtime::PlanRequest{};
  const std::vector<std::string> joint_names = {"j1", "j2"};
  const std::string planner = "Classic Motion Generation";
  {
    OptimizationProblemContext context{request, joint_names, planner, ""};
    EXPECT_TRUE(chain.build(context));
    EXPECT_EQ(mutating->builds, 1);
    EXPECT_EQ(throwing->builds, 1);
    EXPECT_EQ(request.max_attempts, 7);
    EXPECT_EQ(request.outer_iterations, 3);
  }
  auto outcome = make_outcome();
  {
    RolloutCostContext context{
      request, outcome, planner, RolloutCosts::from_outcome(outcome), ""};
    EXPECT_TRUE(chain.evaluate(context));
    EXPECT_EQ(mutating->evaluations, 1);
    EXPECT_FALSE(context.costs.terms.empty());
  }
}

TEST(PlanningPlugins, OptimizationProblemCanRejectBeforeTheSolve)
{
  auto rejecting = std::make_shared<MutatingProblem>();
  rejecting->reject_build = true;
  auto node = make_node(
    "test_optimization_problem_reject",
    {rclcpp::Parameter(
        "optimization_problem_plugins", std::vector<std::string>{"test/Reject"})});
  OptimizationProblemChain chain(
    node.get(),
    [&](const std::string &) -> std::shared_ptr<curobo_core::planning::OptimizationProblemPlugin> {
      return rejecting;
    });

  auto request = curobo_runtime::PlanRequest{};
  const std::vector<std::string> joint_names = {"j1", "j2"};
  OptimizationProblemContext context{request, joint_names, "Classic", ""};
  EXPECT_FALSE(chain.build(context));
  EXPECT_EQ(context.error, "problem blocked by test");
}

TEST(PlanningPlugins, PostProcessorsRunAndInvalidOutputIsFailClosed)
{
  auto offset = std::make_shared<OffsetPostProcessor>();
  offset->dt = 0.05;
  auto throwing = std::make_shared<OffsetPostProcessor>();
  throwing->throw_now = true;

  auto node = make_node(
    "test_post_processor_chain",
    {rclcpp::Parameter(
        "trajectory_post_processor_plugins",
        std::vector<std::string>{"test/Offset", "test/Throws", "test/Missing"})});
  TrajectoryPostProcessorChain chain(
    node.get(),
    [&](const std::string & name) -> std::shared_ptr<TrajectoryPostProcessor> {
      if (name == "test/Offset") {
        return offset;
      }
      if (name == "test/Throws") {
        return throwing;
      }
      return nullptr;
    });

  ASSERT_TRUE(chain.enabled());
  TrajectoryContext context{
    {"j1", "j2"},
    {{0.0, 0.0}, {1.0, 1.0}},
    {{0.0, 0.0}, {1.0, 1.0}},
    0.0, ""};
  EXPECT_TRUE(chain.process(context));
  EXPECT_EQ(offset->calls, 1);
  EXPECT_EQ(context.positions[0][0], 0.1);
  EXPECT_DOUBLE_EQ(context.dt, 0.05);

  auto empty = std::make_shared<OffsetPostProcessor>();
  empty->empty = true;
  auto node2 = make_node(
    "test_post_processor_empty",
    {rclcpp::Parameter(
        "trajectory_post_processor_plugins",
        std::vector<std::string>{"test/Empty"})});
  TrajectoryPostProcessorChain chain2(
    node2.get(),
    [&](const std::string &) -> std::shared_ptr<TrajectoryPostProcessor> {
      return empty;
    });
  TrajectoryContext empty_context{
    {"j1"}, {{0.0}}, {{0.0}}, 0.0, ""};
  EXPECT_FALSE(chain2.process(empty_context));
  EXPECT_FALSE(empty_context.error.empty());
}

TEST(PlanningPlugins, DefaultNoOpClassesAreDeclaredForPluginlib)
{
  try {
    pluginlib::ClassLoader<RolloutCostPlugin> loader(
      "curobov2_ros", "curobo_core::planning::RolloutCostPlugin");
    const auto classes = loader.getDeclaredClasses();
    EXPECT_NE(
      std::find(
        classes.begin(), classes.end(),
        "curobo_core/NoOpRolloutCost"), classes.end());
    auto plugin = loader.createUniqueInstance("curobo_core/NoOpRolloutCost");
    ASSERT_NE(plugin, nullptr);
    EXPECT_FALSE(plugin->getDescription().empty());
  } catch (const pluginlib::PluginlibException & e) {
    // The package share directory is not installed in a bare build tree.
    GTEST_SKIP() << "pluginlib description not available: " << e.what();
  }
}
