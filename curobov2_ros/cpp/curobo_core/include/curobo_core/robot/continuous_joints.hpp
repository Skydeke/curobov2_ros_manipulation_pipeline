// SPDX-License-Identifier: Apache-2.0
// Continuous joints are circles, not bounded revolute joints.
//
// cuRobo plans in R^n and its URDF parser turns every `continuous` joint into a
// revolute joint with a fake [-2*pi, 2*pi] limit. That window is wide enough to
// hold one full turn, so it is a usable coordinate chart -- but only if every
// consumer treats it as a chart:
//
//   * a target is a pose, so pick its 2*pi-lift by SHORTEST PATH from the start;
//   * shift the whole segment by ONE common multiple of 2*pi so it fits the
//     chart (never clamp a point into the chart);
//   * shift the whole planned trajectory back by that same constant, and never
//     rewrite individual points after collision checking.
//
// This header is the single implementation of that arithmetic. It has no ROS or
// cuRobo dependency so the planner, execution, robot state and reactive paths
// all use exactly the same rules.
#ifndef CUROBO_CORE__ROBOT__CONTINUOUS_JOINTS_HPP_
#define CUROBO_CORE__ROBOT__CONTINUOUS_JOINTS_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace curobo_core
{

inline constexpr double kPiContinuous = 3.14159265358979323846;
inline constexpr double kTwoPiContinuous = 2.0 * kPiContinuous;

// Stay this far inside the model window. cuRobo rejects a goal pinned exactly
// to a limit, and the parser's 4*pi window is ~0.0032 rad narrower than two
// full turns, so a shortest-path lift can land just outside it. The margin is
// far below the smallest physical motion worth planning (1e-3 rad = 0.057 deg).
inline constexpr double kContinuousWindowMargin = 1e-3;

// Shortest signed representative in (-pi, pi]. The tie at exactly pi resolves
// to +pi deterministically, so two equivalent plans never oscillate between
// directions.
inline double wrap_pi(double x)
{
  if (!std::isfinite(x)) {
    return x;
  }
  double r = std::fmod(x, kTwoPiContinuous);
  if (r > kPiContinuous) {
    r -= kTwoPiContinuous;
  } else if (r <= -kPiContinuous) {
    r += kTwoPiContinuous;
  }
  return r;
}

// A joint whose reported position range spans a full turn is continuous. This
// is only the fallback for models that do not carry an explicit joint type; a
// descriptor's `continuous_joints` override is authoritative.
inline bool is_continuous_range(double lo, double hi)
{
  return std::isfinite(lo) && std::isfinite(hi) && (hi - lo) >= (kTwoPiContinuous - 1e-6);
}

inline bool is_continuous_joint(
  const std::vector<std::string> & continuous_names, const std::string & name)
{
  return std::find(continuous_names.begin(), continuous_names.end(), name) !=
         continuous_names.end();
}

// Result of lifting a BOUNDED joint whose encoder/driver reports a 2*pi-shifted
// branch (e.g. a [0.873, 5.411] joint reading -2.363 = 3.920 - 2*pi).
struct BoundedJointLift
{
  bool lifted = false;
  double start = 0.0;      // lifted start (== requested when not lifted)
  double target = 0.0;     // shortest-path target from the lifted start
  double shift = 0.0;      // whole-turn constant added to the start
};

// Repair a bounded joint that reports on a wrapped branch. At most one 2*pi
// multiple can land inside a window narrower than one turn, so this either
// finds that branch or leaves the request untouched (a genuinely out-of-range
// value is not ours to invent). The target is then moved by SHORTEST PATH from
// the lifted start, exactly like a continuous joint: lifting the start alone
// would turn a small joint-space move into a whole-turn swing.
inline BoundedJointLift lift_bounded_joint_into_limits(
  double requested_start, bool has_target, double requested_target,
  double lo, double hi)
{
  BoundedJointLift out;
  out.start = requested_start;
  out.target = has_target ? requested_target : requested_start;
  if (!std::isfinite(requested_start) || !std::isfinite(lo) || !std::isfinite(hi)) {
    return out;
  }
  if (requested_start >= lo && requested_start <= hi) {
    return out;
  }
  const double k = std::round(
    (0.5 * (lo + hi) - requested_start) / kTwoPiContinuous);
  const double lifted = requested_start + k * kTwoPiContinuous;
  if (lifted < lo || lifted > hi) {
    return out;
  }
  out.lifted = true;
  out.shift = k * kTwoPiContinuous;
  out.start = lifted;
  if (has_target) {
    out.target = lifted + wrap_pi(requested_target - lifted);
  }
  return out;
}

// Fail-closed check that a planned trajectory never asks a continuous joint to
// make a whole-turn step between two adjacent samples. Such a step is not
// physical motion the controller can follow (and usually means two IK branches
// were spliced); the correct fix is an intermediate waypoint, not a silent
// unwrap after collision checking. The message names the joint, the step index
// and both branch values so the offending leg can be found from the log alone.
struct TrajectoryContinuityCheck
{
  bool ok = true;
  std::string error;
};

inline TrajectoryContinuityCheck check_trajectory_continuity(
  const std::vector<std::string> & names,
  const std::vector<std::vector<double>> & positions,
  const std::vector<std::string> & continuous_names)
{
  TrajectoryContinuityCheck result;
  if (positions.empty() || names.empty()) {
    return result;
  }
  const std::size_t columns = std::min(names.size(), positions.front().size());
  for (std::size_t j = 0; j < columns; ++j) {
    if (!is_continuous_joint(continuous_names, names[j])) {
      continue;
    }
    double travelled = 0.0;
    for (std::size_t i = 1; i < positions.size(); ++i) {
      if (j >= positions[i].size() || j >= positions[i - 1].size()) {
        continue;
      }
      const double delta = positions[i][j] - positions[i - 1][j];
      if (std::fabs(delta) > kPiContinuous) {
        result.ok = false;
        result.error = "step " + std::to_string(i - 1) + "->" + std::to_string(i) +
          " on continuous joint '" + names[j] + "' jumps " +
          std::to_string(delta) + " rad (> pi, branch values " +
          std::to_string(positions[i - 1][j]) + " -> " +
          std::to_string(positions[i][j]) +
          "); supply an intermediate waypoint instead of crossing the branch cut";
        return result;
      }
      travelled += std::fabs(delta);
    }
    // Per-step checks cannot detect a smooth wind. One leg may travel at most
    // half a turn on a continuous joint; target selection confines requests
    // to that.
    if (travelled > kPiContinuous + 1e-3) {
      result.ok = false;
      result.error = "continuous joint '" + names[j] + "' travels " +
        std::to_string(travelled) + " rad in one leg (> pi, from " +
        std::to_string(positions.front()[j]) + " to " +
        std::to_string(positions.back()[j]) +
        "); the server must never plan a multi-turn excursion";
      return result;
    }
  }
  return result;
}

// The 2*pi-equivalent of `value` nearest `reference`.
inline double periodic_lift(double value, double reference)
{
  if (!std::isfinite(value) || !std::isfinite(reference)) {
    return value;
  }
  return value + kTwoPiContinuous * std::round((reference - value) / kTwoPiContinuous);
}

// A one-turn band around a continuous joint's start, intersected with the
// bounds already in force for that joint.
//
// POSE LEGS get their joint values from IK, so without a band the solver can
// return the far 2*pi representation of the same physical pose (a 0.07 rad
// move becomes a 6.2 rad whole-turn turn). The band exists to prevent that, but
// it must never REPLACE a narrower bound an adapter already narrowed: a mobile
// base yaw is a continuous joint too, and the follow-base adapter locks it to
// the episode window (and, on Cartesian legs, to +/-1 mrad around the start).
// Overwriting that lock with +/-pi lets the solver rotate the whole base during
// a pose leg; the plan then leaves the adapter window and is rejected.
//
// `lower`/`upper` must be on the same whole-turn chart as `centre` (the caller
// applies the per-joint window_shift). The result is the intersection, so it
// can only narrow an existing window. A non-overlapping input is left as the
// existing window (fail closed, never widen): the band is centred on the start,
// which lies inside that window, so this only happens for an empty/non-finite
// input.
struct ContinuousBand
{
  double lower = 0.0;
  double upper = 0.0;
};

inline ContinuousBand intersect_continuous_band(
  double centre, double lower, double upper,
  double half_turn = kPiContinuous - kContinuousWindowMargin)
{
  ContinuousBand band;
  band.lower = std::max(lower, centre - half_turn);
  band.upper = std::min(upper, centre + half_turn);
  if (!(band.lower < band.upper)) {
    band.lower = lower;
    band.upper = upper;
  }
  return band;
}

// Choose the common whole-turn shift that puts BOTH the start lift and the
// target lift inside the model window. Returns false only when the window is
// narrower than one turn, which is a model/configuration error (fail closed).
inline bool choose_window_shift(
  double start_lift, double target_lift, double lo, double hi, double & shift)
{
  const double window_lo = lo + kContinuousWindowMargin;
  const double window_hi = hi - kContinuousWindowMargin;
  if (!std::isfinite(window_lo) || !std::isfinite(window_hi) ||
    (window_hi - window_lo) < (kTwoPiContinuous - 1e-9))
  {
    return false;
  }
  const double mid = 0.5 * (start_lift + target_lift);
  const double center = 0.5 * (window_lo + window_hi);
  const long long k_center = static_cast<long long>(std::llround((center - mid) / kTwoPiContinuous));
  // CENTRE the segment first: a start/target pair sitting in the middle of the
  // window leaves the solver room to turn in BOTH directions instead of hugging
  // one edge. Centring moves the chart a whole turn away from the values the
  // robot reports, but that is harmless now that the result is canonicalised on
  // output (fill_result) -- the client never sees the shifted branch. The
  // already-fitting and off-centre options remain as fallbacks for a segment
  // that is too long to centre.
  const long long candidates[] = {
    0, k_center, k_center - 1, k_center + 1, k_center - 2, k_center + 2};
  for (const long long k : candidates) {
    const double s = start_lift + static_cast<double>(k) * kTwoPiContinuous;
    const double t = target_lift + static_cast<double>(k) * kTwoPiContinuous;
    if (s >= window_lo && s <= window_hi && t >= window_lo && t <= window_hi) {
      shift = static_cast<double>(k) * kTwoPiContinuous;
      return true;
    }
  }
  return false;
}

// Phase-unwrapping recursion for a measured continuous joint. The physical
// motion between two joint-state samples is assumed to be < pi; with normal
// joint-state rates that holds, and a larger jump is treated as a sample
// discontinuity, not silently extrapolated.
class ContinuousJointTracker
{
public:
  void configure(
    const std::vector<std::string> & joint_names,
    const std::vector<std::string> & continuous_names)
  {
    mask_.assign(joint_names.size(), false);
    for (std::size_t j = 0; j < joint_names.size(); ++j) {
      mask_[j] = is_continuous_joint(continuous_names, joint_names[j]);
    }
    last_raw_.assign(joint_names.size(), 0.0);
    unwrapped_.assign(joint_names.size(), 0.0);
    initialized_ = false;
  }

  bool configured() const {return !mask_.empty();}

  const std::vector<double> & unwrap(const std::vector<double> & raw)
  {
    if (mask_.empty() || raw.size() != mask_.size()) {
      unwrapped_ = raw;
      return unwrapped_;
    }
    if (!initialized_) {
      last_raw_ = raw;
      unwrapped_ = raw;
      initialized_ = true;
      return unwrapped_;
    }
    for (std::size_t j = 0; j < raw.size(); ++j) {
      if (mask_[j]) {
        const double delta = wrap_pi(raw[j] - last_raw_[j]);
        unwrapped_[j] += delta;
      } else {
        unwrapped_[j] = raw[j];
      }
      last_raw_[j] = raw[j];
    }
    return unwrapped_;
  }

  const std::vector<double> & current() const {return unwrapped_;}

private:
  std::vector<bool> mask_;
  std::vector<double> last_raw_;
  std::vector<double> unwrapped_;
  bool initialized_ = false;
};

// Result of anchoring a supplied trajectory to the measured 2*pi branch.
struct BranchAlignmentResult
{
  bool ok = true;
  std::string error;
};

// Shift `positions` as a WHOLE per continuous joint so its first point is on
// the measured branch. This preserves the path exactly (a constant 2*pi shift)
// and never rewrites a point to a different branch. A first point that is not
// the measured physical pose is rejected, as is a trajectory that contains a
// genuine > pi step on a continuous joint (that needs intermediate waypoints,
// not a silent unwrap).
inline BranchAlignmentResult align_trajectory_to_measured(
  const std::vector<std::string> & names,
  std::vector<std::vector<double>> & positions,
  const std::vector<std::string> & measured_names,
  const std::vector<double> & measured,
  const std::vector<std::string> & continuous_names,
  double start_tolerance = 0.1)
{
  BranchAlignmentResult result;
  if (positions.empty() || names.empty()) {
    return result;
  }
  const std::size_t columns = std::min(names.size(), positions.front().size());
  for (std::size_t j = 0; j < columns; ++j) {
    if (!is_continuous_joint(continuous_names, names[j])) {
      continue;
    }
    // Measured value for this joint by NAME; fall back to the same column only
    // when the measured vector has exactly this shape and no names.
    double q_measured = 0.0;
    bool have_measured = false;
    if (!measured_names.empty()) {
      const auto it = std::find(measured_names.begin(), measured_names.end(), names[j]);
      if (it != measured_names.end()) {
        const std::size_t idx =
          static_cast<std::size_t>(std::distance(measured_names.begin(), it));
        if (idx < measured.size()) {
          q_measured = measured[idx];
          have_measured = true;
        }
      }
    } else if (measured.size() == positions.front().size()) {
      q_measured = measured[j];
      have_measured = true;
    }
    if (!have_measured || !std::isfinite(q_measured)) {
      result.ok = false;
      result.error = "no measured state for continuous joint '" + names[j] + "'";
      return result;
    }

    const double p0 = positions.front()[j];
    const double k = std::round((q_measured - p0) / kTwoPiContinuous);
    const double p0_lift = p0 + k * kTwoPiContinuous;
    if (std::fabs(wrap_pi(p0_lift - q_measured)) > start_tolerance) {
      result.ok = false;
      result.error = "trajectory first point for continuous joint '" + names[j] +
        "' is not the measured pose (needs " + std::to_string(wrap_pi(p0_lift - q_measured)) +
        " rad correction)";
      return result;
    }
    const double shift = k * kTwoPiContinuous;
    for (auto & row : positions) {
      if (j < row.size()) {
        row[j] += shift;
      }
    }
    for (std::size_t i = 1; i < positions.size(); ++i) {
      if (j >= positions[i].size() || j >= positions[i - 1].size()) {
        continue;
      }
      if (std::fabs(positions[i][j] - positions[i - 1][j]) > kPiContinuous) {
        result.ok = false;
        result.error = "trajectory contains a > pi step on continuous joint '" +
          names[j] + "'; supply intermediate waypoints";
        return result;
      }
    }
  }
  return result;
}

// How far the robot actually ended from the trajectory's last commanded point.
struct EndpointCheck
{
  bool ok = true;
  std::string joint;
  double error = 0.0;
};

// Fail-closed plan/execute invariant: a controller reporting SUCCESS means its
// own tolerances were met, not that the robot is where the plan put it. For a
// whole-body plan that difference matters: the arm's joint trajectory is valid
// only at the planned base pose, so a base left short of its goal makes the
// next segment start from a pose the plan never collision-checked.
//
// Returns the worst per-joint deviation between the trajectory's LAST point and
// the measured state, joined by name. Continuous joints are compared modulo one
// turn. Joints missing from either side are skipped.
inline EndpointCheck endpoint_deviation(
  const std::vector<std::string> & names,
  const std::vector<double> & last_positions,
  const std::vector<std::string> & measured_names,
  const std::vector<double> & measured,
  const std::vector<std::string> & continuous_names,
  double tolerance)
{
  EndpointCheck result;
  if (names.empty() || measured.empty()) {
    return result;
  }
  const std::size_t columns = std::min(names.size(), last_positions.size());
  for (std::size_t j = 0; j < columns; ++j) {
    if (names[j].empty()) {
      continue;
    }
    const auto it = std::find(measured_names.begin(), measured_names.end(), names[j]);
    if (it == measured_names.end()) {
      continue;
    }
    const std::size_t m = static_cast<std::size_t>(std::distance(measured_names.begin(), it));
    if (m >= measured.size() || !std::isfinite(measured[m]) ||
      !std::isfinite(last_positions[j]))
    {
      continue;
    }
    double error = last_positions[j] - measured[m];
    if (is_continuous_joint(continuous_names, names[j])) {
      error = wrap_pi(error);
    }
    if (std::fabs(error) > std::fabs(result.error)) {
      result.error = error;
      result.joint = names[j];
    }
  }
  result.ok = std::fabs(result.error) <= tolerance;
  return result;
}

}  // namespace curobo_core

#endif  // CUROBO_CORE__ROBOT__CONTINUOUS_JOINTS_HPP_
