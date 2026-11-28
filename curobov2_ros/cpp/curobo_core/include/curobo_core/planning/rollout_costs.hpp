// SPDX-License-Identifier: Apache-2.0
// Rollout costs exposed to planning plugins.
//
// `RolloutCosts` is an adapter over the solver's `PlanOutcome`: it carries the
// winning rollout's solver-reported metrics, the metadata of every considered
// candidate and named terms contributed by plugins. It is NOT the optimizer's
// objective. The native cuRobo artifact bakes its cost kernels at export time,
// so a plugin can score, constrain and reject a returned rollout but cannot add
// a differentiable term to the solver. See PLANNING_PLUGINS.md.
#ifndef CUROBO_CORE__PLANNING__ROLLOUT_COSTS_HPP_
#define CUROBO_CORE__PLANNING__ROLLOUT_COSTS_HPP_

#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "curobo_runtime/bridge.hpp"

namespace curobo_core
{
namespace planning
{

/// One named cost or constraint value attached to a rollout.
struct RolloutCostTerm
{
  std::string name;
  double value = 0.0;
  double weight = 1.0;
  /// Plugin or adapter that produced the term ("" for solver terms).
  std::string source;
  /// True for a constraint: a positive value means the rollout violates it.
  bool is_constraint = false;
};

/// Costs of one solved rollout plus every candidate the solver considered.
struct RolloutCosts
{
  /// Winning seed/goalset as reported by the solver, -1 when unknown.
  int seed = -1;
  int goalset_index = -1;
  bool has_solver_costs = false;
  double solver_cost = 0.0;
  double waypoint_cost = 0.0;
  double path_length = 0.0;
  double clearance = 0.0;
  double max_waypoint_error = 0.0;
  double solve_time = 0.0;

  /// One entry per considered (candidate, seed), as reported by the runtime.
  /// The full candidate trajectory is not part of this type: the bridge does
  /// not return it, so a plugin can inspect candidate metadata only.
  std::vector<curobo_runtime::ConsideredRow> candidates;

  /// Plugin-contributed terms, in evaluation order.
  std::vector<RolloutCostTerm> terms;

  void add_term(
    const std::string & name, double value, const std::string & source = "",
    bool is_constraint = false, double weight = 1.0)
  {
    RolloutCostTerm term;
    term.name = name;
    term.value = value;
    term.source = source;
    term.is_constraint = is_constraint;
    term.weight = weight;
    terms.push_back(std::move(term));
  }

  /// Weighted sum of the non-constraint plugin terms.
  double plugin_cost() const;

  /// True when every constraint term is <= 0 (satisfied).
  bool constraints_satisfied() const;

  /// One-line human-readable summary, used for the plan log.
  std::string summary() const;

  /// Adapter over a solver result. The winning row is located by
  /// `PlanOutcome::seed_index`/`goalset_index`; when the runtime does not
  /// report considered rows, the cost fields stay at zero.
  static RolloutCosts from_outcome(const curobo_runtime::PlanOutcome & outcome);
};

/// Context passed to a RolloutCostPlugin after a successful solve.
struct RolloutCostContext
{
  /// The request that produced the rollout. The request is already resolved
  /// (frames, continuous-joint chart, adapter bounds).
  const curobo_runtime::PlanRequest & request;
  /// The solver result. `positions`/`velocity` are the selected rollout.
  const curobo_runtime::PlanOutcome & outcome;
  /// Active planner name, for diagnostics.
  const std::string & planner_name;

  /// Mutable cost view. Plugins append terms here.
  RolloutCosts costs;

  std::string error;

  bool reject(const std::string & reason)
  {
    error = reason;
    return false;
  }
};

/// Plugin interface for rollout costs/constraints.
///
/// Lifecycle: `initialize` once at node startup, then `evaluate` after every
/// successful plan. `evaluate` returns false to reject the plan; the server
/// fails the request with `context.error`. A thrown exception disables the
/// plugin for the rest of the session and the plan continues.
class RolloutCostPlugin
{
public:
  virtual ~RolloutCostPlugin() = default;

  /// `ns` is the plugin instance namespace; read `<ns>.*` parameters here.
  virtual void initialize(rclcpp::Node * node, const std::string & ns) = 0;

  virtual std::string getDescription() const = 0;

  /// Append cost/constraint terms to `context.costs` and/or reject.
  virtual bool evaluate(RolloutCostContext & context) = 0;
};

}  // namespace planning
}  // namespace curobo_core

#endif  // CUROBO_CORE__PLANNING__ROLLOUT_COSTS_HPP_
