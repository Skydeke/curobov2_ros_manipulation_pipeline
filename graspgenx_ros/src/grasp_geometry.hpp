// SPDX-License-Identifier: Apache-2.0
#ifndef GRASPGENX_ROS__GRASP_GEOMETRY_HPP_
#define GRASPGENX_ROS__GRASP_GEOMETRY_HPP_

// Pure grasp geometry shared by the component and its unit tests.
//
// Conventions (GraspGenX canonical / "grasp" frame, which is also the frame of
// the 4x4 matrices returned by `run_planner_on_object`):
//   +Z  approach direction (from the gripper base towards the fingers)
//   +X  closing direction (the two fingers separate along +/-X)
//   +Y  = +Z x +X
// The origin is the gripper BASE, not the fingertip: the asset's fingertip is
// `config.json:fingertip[2]` along +Z (whatever the selected gripper asset
// declares; nothing here assumes a particular gripper).
//
// The arm tool frame is defined by `grasp_to_tool`: a tool-frame pose expressed
// in the grasp frame. It is applied on the right of a grasp pose:
//   T_world_tool = T_world_grasp @ grasp_to_tool
// This pipeline's tool frames use +X as the approach (GPD's "hand" frame), so
// `grasp_to_tool` maps canonical +Z (approach) to tool +X. Other robots may
// map it differently; the helpers below always derive the actual approach
// direction instead of assuming +X.

#include <geometry_msgs/msg/pose.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace graspgenx_ros
{
namespace geometry
{

using Mat4 = std::array<double, 16>;

inline Mat4 identity()
{
  return {
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
  };
}

inline Mat4 multiply(const Mat4 & lhs, const Mat4 & rhs)
{
  Mat4 result{};
  for (std::size_t row = 0; row < 4; ++row) {
    for (std::size_t col = 0; col < 4; ++col) {
      double value = 0.0;
      for (std::size_t k = 0; k < 4; ++k) {
        value += lhs[row * 4 + k] * rhs[k * 4 + col];
      }
      result[row * 4 + col] = value;
    }
  }
  return result;
}

inline Mat4 translation(double x, double y, double z)
{
  Mat4 result = identity();
  result[3] = x;
  result[7] = y;
  result[11] = z;
  return result;
}

inline geometry_msgs::msg::Pose pose_from_matrix(const Mat4 & matrix)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = matrix[3];
  pose.position.y = matrix[7];
  pose.position.z = matrix[11];

  const double m00 = matrix[0];
  const double m01 = matrix[1];
  const double m02 = matrix[2];
  const double m10 = matrix[4];
  const double m11 = matrix[5];
  const double m12 = matrix[6];
  const double m20 = matrix[8];
  const double m21 = matrix[9];
  const double m22 = matrix[10];

  double qw = 1.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  const double trace = m00 + m11 + m22;
  if (trace > 0.0) {
    const double scale = std::sqrt(trace + 1.0) * 2.0;
    qw = 0.25 * scale;
    qx = (m21 - m12) / scale;
    qy = (m02 - m20) / scale;
    qz = (m10 - m01) / scale;
  } else if (m00 > m11 && m00 > m22) {
    const double scale = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
    qw = (m21 - m12) / scale;
    qx = 0.25 * scale;
    qy = (m01 + m10) / scale;
    qz = (m02 + m20) / scale;
  } else if (m11 > m22) {
    const double scale = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
    qw = (m02 - m20) / scale;
    qx = (m01 + m10) / scale;
    qy = 0.25 * scale;
    qz = (m12 + m21) / scale;
  } else {
    const double scale = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
    qw = (m10 - m01) / scale;
    qx = (m02 + m20) / scale;
    qy = (m12 + m21) / scale;
    qz = 0.25 * scale;
  }

  const double norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  if (norm > 0.0) {
    qw /= norm;
    qx /= norm;
    qy /= norm;
    qz /= norm;
  }
  pose.orientation.w = qw;
  pose.orientation.x = qx;
  pose.orientation.y = qy;
  pose.orientation.z = qz;
  return pose;
}

inline Mat4 matrix_from_pose(const geometry_msgs::msg::Pose & pose)
{
  const double x = pose.orientation.x;
  const double y = pose.orientation.y;
  const double z = pose.orientation.z;
  const double w = pose.orientation.w;
  Mat4 m = identity();
  m[0] = 1.0 - 2.0 * (y * y + z * z);
  m[1] = 2.0 * (x * y - w * z);
  m[2] = 2.0 * (x * z + w * y);
  m[4] = 2.0 * (x * y + w * z);
  m[5] = 1.0 - 2.0 * (x * x + z * z);
  m[6] = 2.0 * (y * z - w * x);
  m[8] = 2.0 * (x * z - w * y);
  m[9] = 2.0 * (y * z + w * x);
  m[10] = 1.0 - 2.0 * (x * x + y * y);
  m[3] = pose.position.x;
  m[7] = pose.position.y;
  m[11] = pose.position.z;
  return m;
}

// Unit retreat axis in the tool frame. A zero vector falls back to the tool
// approach retrace (-X), NOT the palm normal: pre-grasp and retreat both move
// opposite the approach, and a +Z fallback silently lifts a side grasp off the
// object.
inline std::array<double, 3> normalized_retreat_axis(
  const std::array<double, 3> & axis)
{
  const double length = std::sqrt(
    axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
  if (!std::isfinite(length) || length < 1e-9) {
    return {-1.0, 0.0, 0.0};
  }
  return {axis[0] / length, axis[1] / length, axis[2] / length};
}

// The three poses one candidate contributes to the service response. They are
// derived from the FINAL (plane-corrected) canonical base pose, so a backed-off
// grasp also moves its pre-grasp and retreat by the same correction. Building
// them from the pre-correction pose leaves the approach line pointing at where
// the grasp used to be.
struct GraspFrames
{
  Mat4 grasp{identity()};
  Mat4 pre_grasp{identity()};
  Mat4 retreat{identity()};
};

inline GraspFrames build_grasp_frames(
  const Mat4 & grasp_base, const Mat4 & grasp_to_tool, double pre_distance,
  const std::array<double, 3> & retreat_axis, double retreat_distance)
{
  GraspFrames frames;
  frames.grasp = multiply(grasp_base, grasp_to_tool);
  frames.pre_grasp = multiply(
    frames.grasp, translation(-pre_distance, 0.0, 0.0));
  const auto axis = normalized_retreat_axis(retreat_axis);
  frames.retreat = multiply(
    frames.grasp,
    translation(
      axis[0] * retreat_distance, axis[1] * retreat_distance,
      axis[2] * retreat_distance));
  return frames;
}

// Column `col` of the 3x3 rotation part, as a vector.
inline std::array<double, 3> column(const Mat4 & m, std::size_t col)
{
  return {m[col], m[4 + col], m[8 + col]};
}

inline std::array<double, 3> row(const Mat4 & m, std::size_t index)
{
  return {m[index * 4 + 0], m[index * 4 + 1], m[index * 4 + 2]};
}

inline double dot(const std::array<double, 3> & lhs, const std::array<double, 3> & rhs)
{
  return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
}

inline std::array<double, 3> cross(
  const std::array<double, 3> & lhs, const std::array<double, 3> & rhs)
{
  return {
    lhs[1] * rhs[2] - lhs[2] * rhs[1],
    lhs[2] * rhs[0] - lhs[0] * rhs[2],
    lhs[0] * rhs[1] - lhs[1] * rhs[0],
  };
}

inline double norm(const std::array<double, 3> & v)
{
  return std::sqrt(dot(v, v));
}

inline bool finite(const Mat4 & m)
{
  for (double value : m) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

// Live jaw measurement from the two pad-link origins, expressed in the tool
// (TCP/marker) frame. The marker's pad cubes have half their thickness on each
// side of a pad face, so the drawn face separation is the measured
// centre-to-centre separation minus one pad thickness. The approach offset is
// the mean pad-centre coordinate along tool +X, which is the approach axis of
// this pipeline's hand frame. Invalid transforms/axes return valid=false.
struct LivePadGeometry
{
  bool valid{false};
  double width{0.0};
  double pad_x{0.0};
};

inline LivePadGeometry measure_live_pads(
  const std::array<double, 3> & first_center,
  const std::array<double, 3> & second_center,
  const std::array<double, 3> & closing_axis, double pad_thickness)
{
  LivePadGeometry result;
  const double axis_length = norm(closing_axis);
  if (!std::isfinite(axis_length) || axis_length < 1e-9 ||
    !std::isfinite(pad_thickness) || pad_thickness < 0.0)
  {
    return result;
  }
  for (double value : first_center) {
    if (!std::isfinite(value)) {
      return result;
    }
  }
  for (double value : second_center) {
    if (!std::isfinite(value)) {
      return result;
    }
  }
  const std::array<double, 3> delta{
    second_center[0] - first_center[0],
    second_center[1] - first_center[1],
    second_center[2] - first_center[2],
  };
  const double separation =
    std::abs(dot(delta, closing_axis)) / axis_length;
  result.width = std::max(0.0, separation - pad_thickness);
  result.pad_x = 0.5 * (first_center[0] + second_center[0]);
  result.valid = true;
  return result;
}

// A 4x4 transform is usable only if it is a rigid transform: orthonormal
// rotation, det = +1, bottom row [0 0 0 1]. A config typo otherwise silently
// scales or skews every grasp.
inline bool is_rigid_transform(const Mat4 & m, double tolerance = 1e-5)
{
  if (!finite(m)) {
    return false;
  }
  if (
    std::abs(m[12]) > tolerance || std::abs(m[13]) > tolerance ||
    std::abs(m[14]) > tolerance || std::abs(m[15] - 1.0) > tolerance)
  {
    return false;
  }
  const auto cx = column(m, 0);
  const auto cy = column(m, 1);
  const auto cz = column(m, 2);
  if (
    std::abs(norm(cx) - 1.0) > tolerance ||
    std::abs(norm(cy) - 1.0) > tolerance ||
    std::abs(norm(cz) - 1.0) > tolerance)
  {
    return false;
  }
  if (
    std::abs(dot(cx, cy)) > tolerance ||
    std::abs(dot(cx, cz)) > tolerance ||
    std::abs(dot(cy, cz)) > tolerance)
  {
    return false;
  }
  // Right-handed: cz = cx x cy.
  const auto expected_z = cross(cx, cy);
  return norm(
    {expected_z[0] - cz[0], expected_z[1] - cz[1],
      expected_z[2] - cz[2]}) <= tolerance;
}

// World-Z component of the arm tool's approach axis (+X of the tool frame).
// `graspT` is T_world_grasp; `grasp_to_tool` maps tool coordinates to grasp
// coordinates, so tool +X in the grasp frame is its first column.
inline double tool_approach_world_z(const Mat4 & graspT, const Mat4 & grasp_to_tool)
{
  const auto approach_local = column(grasp_to_tool, 0);
  return graspT[8] * approach_local[0] +
         graspT[9] * approach_local[1] +
         graspT[10] * approach_local[2];
}

// Planning order shared with the orchestrator: the steepest descending tool
// approach (tool +X world-Z ascending) first, then the higher score. The
// orchestrator re-ranks an already sorted response, so this has to be the same
// comparison, otherwise `~/hand` and `grasps[0]` name different candidates.
// Returns true when `lhs` must be tried before `rhs`.
inline bool planner_precedes(
  const Mat4 & lhs_pose, double lhs_score, const Mat4 & rhs_pose,
  double rhs_score, const Mat4 & grasp_to_tool, double z_tolerance = 1e-6)
{
  const double lhs_z = tool_approach_world_z(lhs_pose, grasp_to_tool);
  const double rhs_z = tool_approach_world_z(rhs_pose, grasp_to_tool);
  if (std::abs(lhs_z - rhs_z) > z_tolerance) {
    return lhs_z < rhs_z;
  }
  return lhs_score > rhs_score;
}

struct GraspVolume
{
  // Full extents of the open finger volume in the canonical grasp frame.
  std::array<double, 3> extents{0.08, 0.02, 0.06};
  // Centre of that volume in the canonical grasp frame.
  std::array<double, 3> offset{0.0, 0.0, 0.05};
  // Volume of the pads when the jaws are driven closed. A four-bar finger
  // advances its pad along the approach while it closes, so the OPEN volume
  // under-reports how deep the pads reach and where their centre ends up. This
  // is generic gripper geometry (the asset/config supplies it); all-zero
  // extents mean "the pads do not advance" and every helper falls back to the
  // open volume, exactly as before.
  std::array<double, 3> closed_extents{0.0, 0.0, 0.0};
  std::array<double, 3> closed_offset{0.0, 0.0, 0.0};

  double half_width() const {return 0.5 * extents[0];}
  double half_thick() const {return 0.5 * extents[1];}
  double depth_min() const {return std::max(0.0, offset[2] - 0.5 * extents[2]);}
  double depth_max() const {return offset[2] + 0.5 * extents[2];}

  bool has_closed() const
  {
    return std::isfinite(closed_extents[0]) &&
           std::isfinite(closed_extents[1]) &&
           std::isfinite(closed_extents[2]) &&
           std::isfinite(closed_offset[2]) &&
           closed_extents[0] > 0.0 && closed_extents[1] > 0.0 &&
           closed_extents[2] > 0.0;
  }
  // Centre of the pads at full closure (falls back to the open centre).
  double closed_depth_center() const
  {
    return has_closed() ? closed_offset[2] : offset[2];
  }
  double closed_depth_min() const
  {
    return has_closed() ?
           std::max(0.0, closed_offset[2] - 0.5 * closed_extents[2]) :
           depth_min();
  }
  double closed_depth_max() const
  {
    return has_closed() ?
           closed_offset[2] + 0.5 * closed_extents[2] : depth_max();
  }

  // Depth range the pads sweep through over the whole closure. An object may
  // start outside the open window (a thin object under a top grasp) and still
  // end between the pads, so "is there object between the jaws" must test
  // this swept range, not only the open one.
  double sweep_depth_min() const {return std::min(depth_min(), closed_depth_min());}
  double sweep_depth_max() const {return std::max(depth_max(), closed_depth_max());}

  bool valid() const
  {
    return std::isfinite(extents[0]) && std::isfinite(extents[1]) &&
           std::isfinite(extents[2]) && std::isfinite(offset[0]) &&
           std::isfinite(offset[1]) && std::isfinite(offset[2]) &&
           extents[0] > 0.0 && extents[1] > 0.0 && extents[2] > 0.0;
  }
};

enum class PlaneDecision
{
  kKeep,        // already above the plane
  kTranslated,  // moved away along the approach (top-down grasp only)
  kRejected,    // side/upward approach would have to be lifted sideways
};

struct PlaneAdjustment
{
  PlaneDecision decision{PlaneDecision::kKeep};
  double shift{0.0};  // signed translation along the tool approach (m)
  double min_z{0.0};
};

// Keep the open finger volume above `plane_floor` without destroying the
// grasp. A vertical approach may be backed off along its own axis (the fingers
// stay on the same line, just shallower). A side approach must NOT be lifted
// vertically: that moves the fingers off the object and is exactly how side
// grasps "miss". Such candidates are rejected instead.
//
// `min_vertical` is the minimum |world-Z| component of the canonical approach
// (+Z) for the translation branch. 0.5 = at most 60 degrees away from straight
// down. `grasp_to_tool` is deliberately not used here: the volume and the
// backing-off direction are properties of the canonical grasp frame, and using
// the tool frame's +X would silently break a robot whose tool axes differ.
inline PlaneAdjustment adjust_for_plane(
  Mat4 & graspT, double plane_floor, const GraspVolume & volume,
  const Mat4 & /*grasp_to_tool*/, double min_vertical = 0.5)
{
  PlaneAdjustment result;
  if (!std::isfinite(plane_floor) || !volume.valid()) {
    return result;
  }

  // Lowest point of the open finger volume (8 corners) and of the gripper base.
  // The base check rejects grasps that approach from below the table even
  // though their finger volume is above the plane.
  double min_z = graspT[11];
  for (int sx = -1; sx <= 1; sx += 2) {
    for (int sy = -1; sy <= 1; sy += 2) {
      for (int sz = -1; sz <= 1; sz += 2) {
        const double x = volume.offset[0] + sx * 0.5 * volume.extents[0];
        const double y = volume.offset[1] + sy * 0.5 * volume.extents[1];
        const double z = volume.offset[2] + sz * 0.5 * volume.extents[2];
        const double wz =
          graspT[8] * x + graspT[9] * y + graspT[10] * z + graspT[11];
        min_z = std::min(min_z, wz);
      }
    }
  }
  if (volume.has_closed()) {
    for (int sx = -1; sx <= 1; sx += 2) {
      for (int sy = -1; sy <= 1; sy += 2) {
        for (int sz = -1; sz <= 1; sz += 2) {
          const double x =
            volume.closed_offset[0] + sx * 0.5 * volume.closed_extents[0];
          const double y =
            volume.closed_offset[1] + sy * 0.5 * volume.closed_extents[1];
          const double z =
            volume.closed_offset[2] + sz * 0.5 * volume.closed_extents[2];
          const double wz =
            graspT[8] * x + graspT[9] * y + graspT[10] * z + graspT[11];
          min_z = std::min(min_z, wz);
        }
      }
    }
  }
  result.min_z = min_z;
  if (min_z >= plane_floor) {
    return result;
  }

  // Canonical +Z (approach) in the world frame: the third column of R_wg.
  const std::array<double, 3> approach_world{
    graspT[2], graspT[6], graspT[10]};
  const double approach_z = approach_world[2];
  if (approach_z > -min_vertical) {
    result.decision = PlaneDecision::kRejected;
    return result;
  }

  // Move along the tool approach (away from the plane) far enough that the
  // lowest volume corner reaches the floor. `shift` is negative for a
  // downward approach, i.e. it retraces the approach.
  result.shift = (plane_floor - min_z) / approach_z;
  graspT[3] += result.shift * approach_world[0];
  graspT[7] += result.shift * approach_world[1];
  graspT[11] += result.shift * approach_world[2];
  result.decision = PlaneDecision::kTranslated;
  return result;
}

// World point in the canonical grasp frame (translation is the gripper base).
inline std::array<double, 3> to_grasp_local(
  const Mat4 & graspT, double px, double py, double pz)
{
  const double dx = px - graspT[3];
  const double dy = py - graspT[7];
  const double dz = pz - graspT[11];
  return {
    graspT[0] * dx + graspT[4] * dy + graspT[8] * dz,
    graspT[1] * dx + graspT[5] * dy + graspT[9] * dz,
    graspT[2] * dx + graspT[6] * dy + graspT[10] * dz,
  };
}

// Local point inside the open jaw volume. `width` is the actual object width
// found between the fingers; it narrows the opening used for the test. The
// depth window is the asset sweep volume's (offset_z +/- extent_z/2), never
// [0, ...]: the space behind the fingers holds no object. When the gripper
// declares a closed volume, the window is the union of the open and closed
// windows -- the space the pads sweep while closing -- because a thin object
// under a top grasp starts beyond the open pad tips and is caught by the
// closing pads.
inline bool local_point_in_jaw(
  const GraspVolume & volume, const std::array<double, 3> & local, double width)
{
  const double half_width = width > 0.0 ? 0.5 * width : volume.half_width();
  return std::abs(local[0]) <= half_width &&
         std::abs(local[1]) <= volume.half_thick() &&
         local[2] >= volume.sweep_depth_min() &&
         local[2] <= volume.sweep_depth_max();
}

// Is a point (world frame) inside the open jaw volume of a canonical pose?
inline bool point_in_jaw(
  const Mat4 & graspT, const GraspVolume & volume, double width,
  double px, double py, double pz)
{
  return local_point_in_jaw(
    volume, to_grasp_local(graspT, px, py, pz), width);
}

// Target depth between the open and mid sweep volumes for a measured object width.
inline double interpolated_depth(
  double open_width, double open_depth,
  double mid_width, double mid_depth, double object_width,
  double closed_depth = std::numeric_limits<double>::quiet_NaN())
{
  if (!std::isfinite(open_width) || !std::isfinite(open_depth) ||
    !std::isfinite(mid_width) || !std::isfinite(mid_depth) ||
    !std::isfinite(object_width) || open_width <= 0.0 ||
    mid_width >= open_width)
  {
    return open_depth;
  }
  // Below `mid_width` the width must be free to reach 0 so the closed sample
  // can be interpolated in; clamping it up to `mid_width` would return the
  // mid depth for every narrow object and never reach `closed_depth`. The
  // wide branch still interpolates between the OPEN and MID samples, so its
  // denominator is open_width - mid_width, not the clamp floor.
  const double width = std::min(open_width, std::max(0.0, object_width));
  if (width <= mid_width) {
    if (std::isfinite(closed_depth) && mid_width > 0.0) {
      const double t = (mid_width - width) / mid_width;
      return mid_depth + t * (closed_depth - mid_depth);
    }
    return mid_depth;
  }
  const double t = (open_width - width) / (open_width - mid_width);
  return open_depth + t * (mid_depth - open_depth);
}

// Shift `graspT` along its own approach so the object's depth extent
// `[depth_min, depth_max]` (already expressed in the canonical grasp frame)
// sits centred between the finger pads. GraspGenX predicts the gripper BASE;
// without this the pads can stop at the object's tip, which makes the result
// size-dependent. Returns the applied shift (0 when the extent is unusable or
// the correction is implausibly large for a single object).
inline double center_depth(
  Mat4 & graspT, double depth_min, double depth_max,
  const GraspVolume & volume, double target_depth = std::numeric_limits<double>::quiet_NaN(),
  double max_shift = 0.06)
{
  if (!std::isfinite(depth_min) || !std::isfinite(depth_max) ||
    depth_max <= depth_min || !volume.valid())
  {
    return 0.0;
  }
  const double centre =
    std::isfinite(target_depth) ? target_depth : volume.closed_depth_center();
  const double shift = 0.5 * (depth_min + depth_max) - centre;
  if (!std::isfinite(shift) || std::abs(shift) > max_shift) {
    return 0.0;
  }
  // +Z of the canonical frame is the approach; translate along it.
  graspT[3] += shift * graspT[2];
  graspT[7] += shift * graspT[6];
  graspT[11] += shift * graspT[10];
  return shift;
}

}  // namespace geometry
}  // namespace graspgenx_ros

#endif  // GRASPGENX_ROS__GRASP_GEOMETRY_HPP_
