// SPDX-License-Identifier: Apache-2.0
#include "curobo_core/planning/rollout_cost_chain.hpp"

#include <exception>
#include <string>

namespace curobo_core
{
namespace planning
{

RolloutCostChain::RolloutCostChain(rclcpp::Node * node)
: node_(node),
  loader_(
    std::make_unique<PluginLoader<RolloutCostPlugin>>(
      node, "curobov2_ros", "curobo_core::planning::RolloutCostPlugin",
      "rollout_cost_plugins"))
{
}

RolloutCostChain::RolloutCostChain(rclcpp::Node * node, Factory factory)
: node_(node),
  loader_(
    std::make_unique<PluginLoader<RolloutCostPlugin>>(
      node, "curobov2_ros", "curobo_core::planning::RolloutCostPlugin",
      "rollout_cost_plugins", std::move(factory)))
{
}

RolloutCostChain::~RolloutCostChain() = default;

bool RolloutCostChain::enabled() const
{
  return loader_ && loader_->enabled();
}

bool RolloutCostChain::evaluate(RolloutCostContext & context)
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
            "rollout cost plugin '" + loaded.name + "' rejected the rollout";
        }
        return false;
      }
    } catch (const std::exception & e) {
      loaded.disabled = true;
      RCLCPP_ERROR(
        node_->get_logger(),
        "Rollout cost plugin '%s' failed: %s; disabling it for the rest of the "
        "session", loaded.name.c_str(), e.what());
    } catch (...) {
      loaded.disabled = true;
      RCLCPP_ERROR(
        node_->get_logger(),
        "Rollout cost plugin '%s' failed with an unknown error; disabling it "
        "for the rest of the session", loaded.name.c_str());
    }
  }
  return true;
}

}  // namespace planning
}  // namespace curobo_core
