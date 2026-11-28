// SPDX-License-Identifier: Apache-2.0
// Pluginlib chain for RolloutCostPlugin instances.
#ifndef CUROBO_CORE__PLANNING__ROLLOUT_COST_CHAIN_HPP_
#define CUROBO_CORE__PLANNING__ROLLOUT_COST_CHAIN_HPP_

#include <memory>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "curobo_core/planning/plugin_loader.hpp"
#include "curobo_core/planning/rollout_costs.hpp"

namespace curobo_core
{
namespace planning
{

/// Loads plugins from the `rollout_cost_plugins` string-array parameter and
/// evaluates them in order after a successful plan.
class RolloutCostChain
{
public:
  using Factory = PluginLoader<RolloutCostPlugin>::Factory;

  explicit RolloutCostChain(rclcpp::Node * node);
  RolloutCostChain(rclcpp::Node * node, Factory factory);
  ~RolloutCostChain();

  bool enabled() const;

  /// Returns false when a plugin rejects the rollout; `context.error` then
  /// carries the reason. A plugin that throws is disabled and skipped.
  bool evaluate(RolloutCostContext & context);

private:
  rclcpp::Node * node_;
  std::unique_ptr<PluginLoader<RolloutCostPlugin>> loader_;
};

}  // namespace planning
}  // namespace curobo_core

#endif  // CUROBO_CORE__PLANNING__ROLLOUT_COST_CHAIN_HPP_
