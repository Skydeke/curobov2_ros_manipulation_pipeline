// SPDX-License-Identifier: Apache-2.0
#include "curobo_core/planning/trajectory_post_processor_chain.hpp"

#include <exception>
#include <string>

namespace curobo_core
{
namespace planning
{

bool TrajectoryContext::structurally_valid() const
{
  if (positions.empty()) {
    return false;
  }
  for (const auto & row : positions) {
    if (row.size() != joint_names.size()) {
      return false;
    }
  }
  if (!velocity.empty() && velocity.size() != positions.size()) {
    return false;
  }
  for (const auto & row : velocity) {
    if (row.size() != joint_names.size()) {
      return false;
    }
  }
  return true;
}

TrajectoryPostProcessorChain::TrajectoryPostProcessorChain(rclcpp::Node * node)
: node_(node),
  loader_(
    std::make_unique<PluginLoader<TrajectoryPostProcessor>>(
      node, "curobov2_ros", "curobo_core::planning::TrajectoryPostProcessor",
      "trajectory_post_processor_plugins"))
{
}

TrajectoryPostProcessorChain::TrajectoryPostProcessorChain(
  rclcpp::Node * node, Factory factory)
: node_(node),
  loader_(
    std::make_unique<PluginLoader<TrajectoryPostProcessor>>(
      node, "curobov2_ros", "curobo_core::planning::TrajectoryPostProcessor",
      "trajectory_post_processor_plugins", std::move(factory)))
{
}

TrajectoryPostProcessorChain::~TrajectoryPostProcessorChain() = default;

bool TrajectoryPostProcessorChain::enabled() const
{
  return loader_ && loader_->enabled();
}

bool TrajectoryPostProcessorChain::process(TrajectoryContext & context)
{
  if (!enabled()) {
    return true;
  }
  for (auto & loaded : loader_->plugins()) {
    if (loaded.disabled) {
      continue;
    }
    try {
      if (!loaded.plugin->process(context)) {
        if (context.error.empty()) {
          context.error =
            "trajectory post processor '" + loaded.name + "' rejected the trajectory";
        }
        return false;
      }
      if (!context.structurally_valid()) {
        context.error =
          "trajectory post processor '" + loaded.name +
          "' produced an invalid trajectory (positions/velocity shape mismatch)";
        return false;
      }
    } catch (const std::exception & e) {
      loaded.disabled = true;
      RCLCPP_ERROR(
        node_->get_logger(),
        "Trajectory post processor '%s' failed: %s; disabling it for the rest of "
        "the session", loaded.name.c_str(), e.what());
    } catch (...) {
      loaded.disabled = true;
      RCLCPP_ERROR(
        node_->get_logger(),
        "Trajectory post processor '%s' failed with an unknown error; disabling "
        "it for the rest of the session", loaded.name.c_str());
    }
  }
  return true;
}

}  // namespace planning
}  // namespace curobo_core
