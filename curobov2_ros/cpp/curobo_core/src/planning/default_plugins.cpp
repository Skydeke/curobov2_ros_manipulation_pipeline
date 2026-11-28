// SPDX-License-Identifier: Apache-2.0
#include "curobo_core/planning/default_plugins.hpp"

#include <pluginlib/class_list_macros.hpp>

namespace curobo_core
{
namespace planning
{

void NoOpRolloutCost::initialize(rclcpp::Node *, const std::string &) {}
std::string NoOpRolloutCost::getDescription() const {return "No-op rollout cost";}
bool NoOpRolloutCost::evaluate(RolloutCostContext &) {return true;}

void NoOpOptimizationProblem::initialize(rclcpp::Node *, const std::string &) {}
std::string NoOpOptimizationProblem::getDescription() const
{
  return "No-op optimization problem";
}
bool NoOpOptimizationProblem::build(OptimizationProblemContext &) {return true;}

void NoOpTrajectoryPostProcessor::initialize(rclcpp::Node *, const std::string &) {}
std::string NoOpTrajectoryPostProcessor::getDescription() const
{
  return "No-op trajectory post processor";
}
bool NoOpTrajectoryPostProcessor::process(TrajectoryContext &) {return true;}

}  // namespace planning
}  // namespace curobo_core

PLUGINLIB_EXPORT_CLASS(
  curobo_core::planning::NoOpRolloutCost,
  curobo_core::planning::RolloutCostPlugin)
PLUGINLIB_EXPORT_CLASS(
  curobo_core::planning::NoOpOptimizationProblem,
  curobo_core::planning::OptimizationProblemPlugin)
PLUGINLIB_EXPORT_CLASS(
  curobo_core::planning::NoOpTrajectoryPostProcessor,
  curobo_core::planning::TrajectoryPostProcessor)
