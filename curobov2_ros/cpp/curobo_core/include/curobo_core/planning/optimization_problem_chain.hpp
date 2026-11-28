// SPDX-License-Identifier: Apache-2.0
// Pluginlib chain for OptimizationProblemPlugin instances.
#ifndef CUROBO_CORE__PLANNING__OPTIMIZATION_PROBLEM_CHAIN_HPP_
#define CUROBO_CORE__PLANNING__OPTIMIZATION_PROBLEM_CHAIN_HPP_

#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "curobo_core/planning/optimization_problem_plugin.hpp"
#include "curobo_core/planning/plugin_loader.hpp"

namespace curobo_core
{
namespace planning
{

/// Loads plugins from the `optimization_problem_plugins` string-array parameter.
/// `build` runs before the solver; `evaluate` runs after a successful solve.
class OptimizationProblemChain
{
public:
  using Factory = PluginLoader<OptimizationProblemPlugin>::Factory;

  explicit OptimizationProblemChain(rclcpp::Node * node);
  OptimizationProblemChain(rclcpp::Node * node, Factory factory);
  ~OptimizationProblemChain();

  bool enabled() const;

  bool build(OptimizationProblemContext & context);
  bool evaluate(RolloutCostContext & context);

private:
  rclcpp::Node * node_;
  std::unique_ptr<PluginLoader<OptimizationProblemPlugin>> loader_;
};

}  // namespace planning
}  // namespace curobo_core

#endif  // CUROBO_CORE__PLANNING__OPTIMIZATION_PROBLEM_CHAIN_HPP_
