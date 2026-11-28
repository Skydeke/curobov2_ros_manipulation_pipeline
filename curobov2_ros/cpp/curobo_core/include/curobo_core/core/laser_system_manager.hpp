// SPDX-License-Identifier: Apache-2.0
// PORT: curobov2_ros/core/laser_system_manager.py
#ifndef CUROBO_CORE__CORE__LASER_SYSTEM_MANAGER_HPP_
#define CUROBO_CORE__CORE__LASER_SYSTEM_MANAGER_HPP_

#include <memory>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "curobo_core/lasers/laser_cfg.hpp"
#include "curobo_core/lasers/laser_context.hpp"
#include "curobo_core/lasers/laser_strategy.hpp"
#include "curobo_runtime/bridge.hpp"
#include "curobo_runtime/gpu_lanes.hpp"

namespace curobo_core
{

class LaserSystemManager
{
public:
  LaserSystemManager(
    rclcpp::Node * node, curobo_runtime::IBridge * bridge,
    curobo_runtime::RobotHandle handle,
    curobo_runtime::GpuLane * lane = nullptr);

  LaserContext * get_laser_context() {return laser_context_.get();}
  const std::vector<PerceptionLaserCfg> & laser_cfgs() const {return laser_cfgs_;}
  int num_lasers() const {return num_lasers_;}

private:
  void configure();

  rclcpp::Node * node_;
  curobo_runtime::IBridge * bridge_;
  curobo_runtime::RobotHandle handle_;
  curobo_runtime::GpuLane * lane_ = nullptr;
  std::unique_ptr<LaserContext> laser_context_;
  // Strategies own the subscriptions and worker threads; the manager must keep
  // them alive for the life of the node.
  std::vector<std::shared_ptr<LaserStrategy>> strategies_;
  std::vector<PerceptionLaserCfg> laser_cfgs_;
  int num_lasers_ = 0;
  int lidar_image_height_ = 0;
  int lidar_image_width_ = 0;
};

}  // namespace curobo_core

#endif  // CUROBO_CORE__CORE__LASER_SYSTEM_MANAGER_HPP_
