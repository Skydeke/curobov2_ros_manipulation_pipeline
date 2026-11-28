// SPDX-License-Identifier: Apache-2.0
// Default no-op implementations of the planning extension points.
//
// They are declared in planning_plugins.xml so a deployment can enable a
// plugin-list parameter and verify the pluginlib wiring without changing plan
// behaviour.
#ifndef CUROBO_CORE__PLANNING__DEFAULT_PLUGINS_HPP_
#define CUROBO_CORE__PLANNING__DEFAULT_PLUGINS_HPP_

#include <string>

#include "curobo_core/planning/optimization_problem_plugin.hpp"
#include "curobo_core/planning/rollout_costs.hpp"
#include "curobo_core/planning/trajectory_post_processor.hpp"

namespace curobo_core
{
namespace planning
{

class NoOpRolloutCost final : public RolloutCostPlugin
{
public:
  void initialize(rclcpp::Node * node, const std::string & ns) override;
  std::string getDescription() const override;
  bool evaluate(RolloutCostContext & context) override;
};

class NoOpOptimizationProblem final : public OptimizationProblemPlugin
{
public:
  void initialize(rclcpp::Node * node, const std::string & ns) override;
  std::string getDescription() const override;
  bool build(OptimizationProblemContext & context) override;
};

class NoOpTrajectoryPostProcessor final : public TrajectoryPostProcessor
{
public:
  void initialize(rclcpp::Node * node, const std::string & ns) override;
  std::string getDescription() const override;
  bool process(TrajectoryContext & context) override;
};

}  // namespace planning
}  // namespace curobo_core

#endif  // CUROBO_CORE__PLANNING__DEFAULT_PLUGINS_HPP_
