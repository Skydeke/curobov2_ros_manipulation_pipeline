// SPDX-License-Identifier: Apache-2.0
#include "curobo_core/planning/optimization_problem_chain.hpp"

#include <exception>
#include <string>

namespace curobo_core
{
namespace planning
{

OptimizationProblemChain::OptimizationProblemChain(rclcpp::Node * node)
: node_(node),
  loader_(
    std::make_unique<PluginLoader<OptimizationProblemPlugin>>(
      node, "curobov2_ros", "curobo_core::planning::OptimizationProblemPlugin",
      "optimization_problem_plugins"))
{
}

OptimizationProblemChain::OptimizationProblemChain(rclcpp::Node * node, Factory factory)
: node_(node),
  loader_(
    std::make_unique<PluginLoader<OptimizationProblemPlugin>>(
      node, "curobov2_ros", "curobo_core::planning::OptimizationProblemPlugin",
      "optimization_problem_plugins", std::move(factory)))
{
}

OptimizationProblemChain::~OptimizationProblemChain() = default;

bool OptimizationProblemChain::enabled() const
{
  return loader_ && loader_->enabled();
}

bool OptimizationProblemChain::build(OptimizationProblemContext & context)
{
  if (!enabled()) {
    return true;
  }
  for (auto & loaded : loader_->plugins()) {
    if (loaded.disabled) {
      continue;
    }
    try {
      if (!loaded.plugin->build(context)) {
        if (context.error.empty()) {
          context.error =
            "optimization problem plugin '" + loaded.name + "' rejected the problem";
        }
        return false;
      }
    } catch (const std::exception & e) {
      loaded.disabled = true;
      RCLCPP_ERROR(
        node_->get_logger(),
        "Optimization problem plugin '%s' failed while building the problem: %s; "
        "disabling it for the rest of the session",
        loaded.name.c_str(), e.what());
    } catch (...) {
      loaded.disabled = true;
      RCLCPP_ERROR(
        node_->get_logger(),
        "Optimization problem plugin '%s' failed while building the problem "
        "(unknown error); disabling it for the rest of the session",
        loaded.name.c_str());
    }
  }
  return true;
}

bool OptimizationProblemChain::evaluate(RolloutCostContext & context)
{
  if (!enabled()) {
    return true;
  }
  for (auto & loaded : loader_->plugins()) {
    if (loaded.disabled) {
      continue;
    }
    try {
      if (!loaded.plugin->evaluate(context)) {
        if (context.error.empty()) {
          context.error =
            "optimization problem plugin '" + loaded.name + "' rejected the rollout";
        }
        return false;
      }
    } catch (const std::exception & e) {
      loaded.disabled = true;
      RCLCPP_ERROR(
        node_->get_logger(),
        "Optimization problem plugin '%s' failed while evaluating the rollout: %s; "
        "disabling it for the rest of the session",
        loaded.name.c_str(), e.what());
    } catch (...) {
      loaded.disabled = true;
      RCLCPP_ERROR(
        node_->get_logger(),
        "Optimization problem plugin '%s' failed while evaluating the rollout "
        "(unknown error); disabling it for the rest of the session",
        loaded.name.c_str());
    }
  }
  return true;
}

}  // namespace planning
}  // namespace curobo_core
