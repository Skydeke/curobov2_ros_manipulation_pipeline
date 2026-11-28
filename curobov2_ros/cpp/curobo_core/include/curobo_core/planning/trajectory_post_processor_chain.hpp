// SPDX-License-Identifier: Apache-2.0
// Pluginlib chain for TrajectoryPostProcessor instances.
#ifndef CUROBO_CORE__PLANNING__TRAJECTORY_POST_PROCESSOR_CHAIN_HPP_
#define CUROBO_CORE__PLANNING__TRAJECTORY_POST_PROCESSOR_CHAIN_HPP_

#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "curobo_core/planning/plugin_loader.hpp"
#include "curobo_core/planning/trajectory_post_processor.hpp"

namespace curobo_core
{
namespace planning
{

/// Loads plugins from the `trajectory_post_processor_plugins` string-array
/// parameter and runs them in order on the final planned trajectory.
class TrajectoryPostProcessorChain
{
public:
  using Factory = PluginLoader<TrajectoryPostProcessor>::Factory;

  explicit TrajectoryPostProcessorChain(rclcpp::Node * node);
  TrajectoryPostProcessorChain(rclcpp::Node * node, Factory factory);
  ~TrajectoryPostProcessorChain();

  bool enabled() const;

  bool process(TrajectoryContext & context);

private:
  rclcpp::Node * node_;
  std::unique_ptr<PluginLoader<TrajectoryPostProcessor>> loader_;
};

}  // namespace planning
}  // namespace curobo_core

#endif  // CUROBO_CORE__PLANNING__TRAJECTORY_POST_PROCESSOR_CHAIN_HPP_
