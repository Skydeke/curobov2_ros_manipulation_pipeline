// SPDX-License-Identifier: Apache-2.0
// Post-processing hook for the final planned joint trajectory.
//
// A plugin sees the solved trajectory in cspace order AFTER the continuous
// joint window shift has been removed, so it operates on the values the client
// receives. It may resample, smooth, repair or reject the trajectory. Post
// processors run before the fail-closed request-bounds check and before the
// trajectory is published or staged for preview.
#ifndef CUROBO_CORE__PLANNING__TRAJECTORY_POST_PROCESSOR_HPP_
#define CUROBO_CORE__PLANNING__TRAJECTORY_POST_PROCESSOR_HPP_

#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

namespace curobo_core
{
namespace planning
{

/// Mutable trajectory view handed to a post processor.
struct TrajectoryContext
{
  std::vector<std::string> joint_names;
  /// [T][dof] positions in the reported branch.
  std::vector<std::vector<double>> positions;
  /// [T][dof] velocities, or empty when the runtime did not report them.
  std::vector<std::vector<double>> velocity;
  /// Sample interval in seconds. A plugin may change it; 0 keeps the
  /// runtime-derived interval.
  double dt = 0.0;
  std::string error;

  bool reject(const std::string & reason)
  {
    error = reason;
    return false;
  }

  /// True when positions are non-empty and every row matches joint_names.
  bool structurally_valid() const;
};

/// Plugin interface for trajectory post-processing.
///
/// Lifecycle: `initialize` once at node startup, `process` after every
/// successful plan. A thrown exception disables the plugin for the rest of the
/// session and the unmodified trajectory continues.
class TrajectoryPostProcessor
{
public:
  virtual ~TrajectoryPostProcessor() = default;

  virtual void initialize(rclcpp::Node * node, const std::string & ns) = 0;

  virtual std::string getDescription() const = 0;

  /// Mutate `context` in place and/or reject. Return false to fail the plan.
  virtual bool process(TrajectoryContext & context) = 0;
};

}  // namespace planning
}  // namespace curobo_core

#endif  // CUROBO_CORE__PLANNING__TRAJECTORY_POST_PROCESSOR_HPP_
