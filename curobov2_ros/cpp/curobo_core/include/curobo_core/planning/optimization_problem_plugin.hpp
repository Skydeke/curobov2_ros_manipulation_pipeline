// SPDX-License-Identifier: Apache-2.0
// Custom optimization-problem hook.
//
// A plugin receives the already-parsed `PlanRequest` before the solver runs and
// may adjust request-level problem data (tolerances, attempts, bounds, the
// goalset/start state, warm-start hints) or reject the problem. After a
// successful solve it may also inspect the rollout costs and reject the result.
//
// It cannot add a cost kernel to cuRobo: the native artifact owns its objective
// and the Python cost manager must be configured before CUDA-graph capture. See
// PLANNING_PLUGINS.md for the supported/unsupported matrix.
#ifndef CUROBO_CORE__PLANNING__OPTIMIZATION_PROBLEM_PLUGIN_HPP_
#define CUROBO_CORE__PLANNING__OPTIMIZATION_PROBLEM_PLUGIN_HPP_

#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "curobo_core/planning/rollout_costs.hpp"
#include "curobo_runtime/bridge.hpp"

namespace curobo_core
{
namespace planning
{

/// Mutable request view for the pre-solve hook.
struct OptimizationProblemContext
{
  /// Request as assembled by the server. A plugin may rewrite fields before the
  /// solve; the server then runs its usual validation and solve.
  curobo_runtime::PlanRequest & request;
  const std::vector<std::string> & joint_names;
  const std::string & planner_name;
  std::string error;

  bool reject(const std::string & reason)
  {
    error = reason;
    return false;
  }
};

/// Plugin interface for a custom optimization problem.
///
/// Lifecycle: `initialize` once at node startup, `build` before every plan and
/// `evaluate` after every successful plan. A plugin that throws is logged,
/// disabled for the rest of the session and never aborts planning.
class OptimizationProblemPlugin
{
public:
  virtual ~OptimizationProblemPlugin() = default;

  virtual void initialize(rclcpp::Node * node, const std::string & ns) = 0;

  virtual std::string getDescription() const = 0;

  /// Adjust or reject the problem before the solver runs.
  virtual bool build(OptimizationProblemContext & context) = 0;

  /// Inspect the solved rollout. The default accepts everything.
  virtual bool evaluate(RolloutCostContext & context)
  {
    (void)context;
    return true;
  }
};

}  // namespace planning
}  // namespace curobo_core

#endif  // CUROBO_CORE__PLANNING__OPTIMIZATION_PROBLEM_PLUGIN_HPP_
