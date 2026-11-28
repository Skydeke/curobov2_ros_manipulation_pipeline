// SPDX-License-Identifier: Apache-2.0
#include "curobo_core/planning/rollout_costs.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>

namespace curobo_core
{
namespace planning
{
namespace
{
const curobo_runtime::ConsideredRow * winner_row(
  const curobo_runtime::PlanOutcome & outcome)
{
  const curobo_runtime::ConsideredRow * fallback = nullptr;
  for (const auto & row : outcome.considered) {
    if (!row.success) {
      continue;
    }
    if (fallback == nullptr) {
      fallback = &row;
    }
    if (row.seed == static_cast<std::uint32_t>(outcome.seed_index) &&
      (row.goalset_candidate == static_cast<std::uint32_t>(outcome.goalset_index) ||
      outcome.goalset_index <= 0))
    {
      return &row;
    }
  }
  return fallback;
}
}  // namespace

double RolloutCosts::plugin_cost() const
{
  double sum = 0.0;
  for (const auto & term : terms) {
    if (!term.is_constraint) {
      sum += term.weight * term.value;
    }
  }
  return sum;
}

bool RolloutCosts::constraints_satisfied() const
{
  for (const auto & term : terms) {
    if (term.is_constraint && term.value > 0.0) {
      return false;
    }
  }
  return true;
}

std::string RolloutCosts::summary() const
{
  std::ostringstream out;
  out << std::fixed << std::setprecision(6);
  out << "solver=" << (has_solver_costs ? solver_cost : 0.0)
      << " plugin=" << plugin_cost();
  if (!candidates.empty()) {
    out << " candidates=" << candidates.size();
  }
  if (!terms.empty()) {
    out << " terms=[";
    for (std::size_t i = 0; i < terms.size(); ++i) {
      const auto & term = terms[i];
      if (i != 0) {
        out << ", ";
      }
      out << (term.source.empty() ? "solver" : term.source) << ":" << term.name
          << (term.is_constraint ? "(constraint)" : "") << "=" << term.value;
    }
    out << "]";
  }
  return out.str();
}

RolloutCosts RolloutCosts::from_outcome(const curobo_runtime::PlanOutcome & outcome)
{
  RolloutCosts costs;
  costs.seed = outcome.seed_index;
  costs.goalset_index = outcome.goalset_index;
  costs.candidates = outcome.considered;
  if (const curobo_runtime::ConsideredRow * row = winner_row(outcome)) {
    costs.has_solver_costs = true;
    costs.solver_cost = row->cost;
    costs.waypoint_cost = row->waypoint_cost;
    costs.path_length = row->path_length;
    costs.clearance = row->clearance;
    costs.max_waypoint_error = row->max_waypoint_error;
    costs.solve_time = row->solve_time;
  }
  return costs;
}

}  // namespace planning
}  // namespace curobo_core
