// SPDX-License-Identifier: Apache-2.0
// The bridge seam: everything that touches cuRobo/torch/Python goes through
// IBridge (design sections 5, 6, 14.2). Two implementations:
//   * PyBridge   (real)  - the embedded CPython interpreter + curobo_python_runtime.
//   * FakeBridge (tests) - deterministic, no interpreter, no GPU.
//
// M1 declares only the runtime/lane surface. Later milestones extend it with
// the scene/plan/fk/ik/perception calls enumerated in docs/bridge_api.md; the
// signatures there are the frozen contract.
#ifndef CUROBO_RUNTIME__BRIDGE_HPP_
#define CUROBO_RUNTIME__BRIDGE_HPP_

#include <array>
#include <cmath>
#include <map>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace curobo_runtime
{

// Portable namespace for the opaque handles (design section 4).
using RobotHandle = std::int64_t;
using SceneVersion = std::int64_t;
using JobId = std::int64_t;

// C-contiguous float32 array with an explicit shape (design section 6: arrays
// are float32 unless noted; no torch tensors or CUDA pointers cross).
struct TensorF32
{
  std::vector<std::int64_t> shape;
  std::vector<float> data;

  std::size_t size() const
  {
    std::size_t n = 1;
    for (auto d : shape) {
      n *= static_cast<std::size_t>(d);
    }
    return n;
  }
};

// Result of one IK batch (PORT: ik_services._solve).
struct IkOutcome
{
  bool success = false;
  TensorF32 positions;                        // [N, 1, dof]
  std::vector<std::uint8_t> valid;            // [N]
  std::vector<std::string> joint_names;
};

// Poses of named links for a batch of joint states (visualisation FK).
struct LinkPosesOutcome
{
  TensorF32 poses;                            // [N, L, 7] x,y,z,qw,qx,qy,qz
  std::vector<std::string> link_names;        // L names actually returned
};

// Joint introspection (PORT: ros_service_manager._callback_get_joint_info).
struct JointLimitsOutcome
{
  TensorF32 positions;                        // [2, dof]
  std::vector<std::string> joint_names;       // cspace order
  //: 1 when the joint is continuous (periodic), parallel to joint_names. The
  //: reported lower/upper is then a coordinate window, not a physical stop.
  std::vector<std::uint8_t> continuous;
  std::vector<std::string> locked_joint_names;
  std::vector<double> locked_positions;
  //: Lock joints written `lock_joints: {joint: null}` in the robot YAML: out of
  //: the planning cspace but not pinned, their value follows the joint state
  //: (robot_model_update_lock_joints). Ordered as in the YAML.
  std::vector<std::string> unpinned_lock_joint_names;
};

// PORT: obstacle_manager.get_voxel_grid - the dense occupancy grid (nav2
// VoxelGrid data + geometry). data is row-major uint8 (0/1).
struct VoxelGrid
{
  std::vector<std::int64_t> shape;            // [X, Y, Z]
  std::vector<std::uint8_t> data;
  double resolution = 0.05;
  std::array<double, 3> origin{0.0, 0.0, 0.0};
};

// PORT: robot_model_manager.set_link_collision - applied/unknown link names.
struct LinkCollisionOutcome
{
  std::vector<std::string> applied;
  std::vector<std::string> unknown;
};

// PORT: single_planner (goalset assembly -> MotionPlanner.plan_pose/plan_cspace).
struct PlanRequest
{
  std::vector<float> start;                   // [dof]
  //: Per-joint whole-turn shift (2*pi*k, or 0) added to `start`/`joint_target`
  //: before planning so a continuous joint's segment fits cuRobo's finite
  //: [-2*pi, 2*pi] window. Subtract it from every returned position: it is a
  //: constant, so FK and the collision-checked path are unchanged.
  std::vector<double> window_shift;
  TensorF32 goalset;                          // [G, 7] poses (plan_pose)
  // Simultaneous per-tool Cartesian targets (bimanual). Parallel arrays;
  // `tool_poses` is [T, 7] (x, y, z, qw, qx, qy, qz). Empty for the
  // single-tool `goalset` path.
  std::vector<std::string> tool_frames;
  TensorF32 tool_poses;
  // PORT: the request's goalset count. `goalset` above is only the FIRST
  // segment's poses (build_request mirrors the Python's goalsets[0] use), so the
  // count is needed to tell "one goalset with N poses" (CartesianPath) from "N
  // goalsets" (a segmented path the cartesian planner must refuse).
  std::int64_t goalset_count = 1;
  std::vector<float> joint_target;            // [dof] (plan_cspace)
  // PORT: Goalset.trajectory_constraints (int8[6], order [theta_x, theta_y,
  // theta_z, x, y, z]; 1 = hold that axis along the whole path). Empty when the
  // request carries no holds. Applied as cuRobo ToolPoseCriteria on the shared
  // MotionPlanner around the solve (single_planner._apply_pose_constraints).
  std::vector<int> trajectory_constraints;
  // PORT: Goalset.tool_trajectory_constraints (flat 6 * N, parallel to
  // `tool_frames`; groups in wire order [theta_x, theta_y, theta_z, x, y, z]).
  // Empty = legacy: `trajectory_constraints` applies to the first named tool.
  std::vector<int> tool_trajectory_constraints;
  // PORT: Goalset.waypoints / Goalset.tool_waypoints - an ordered Cartesian
  // waypoint path. `waypoints` is [K, 7] (x, y, z, qw, qx, qy, qz) for a
  // single tool; `tool_waypoints` is [K * N, 7] in waypoint-major order
  // (wp0 tool0, wp0 tool1, ...), parallel to `tool_frames`. Empty means the
  // legacy candidate `goalset` / multi-tool `tool_poses` path. Never both, and
  // never together with `joint_target`.
  TensorF32 waypoints;
  TensorF32 tool_waypoints;
  // PORT: Goalset.waypoint_count - K. 0 means "infer from the arrays".
  std::int64_t waypoint_count = 0;
  // PORT: Goalset.path_/final_* tolerances (metres / radians), the
  // track-orientation switch and the outer solve/check pass cap.
  double path_position_tolerance = 0.05;
  double path_orientation_tolerance = 0.261799388;
  double final_position_tolerance = 0.005;
  double final_orientation_tolerance = 0.05;
  bool track_orientation = true;
  int outer_iterations = 4;
  int max_attempts = 1;
  int enable_graph_attempt = 1;
  // PORT: TrajectoryGoal.cartesian_* (MTC CartesianPath properties).
  double cartesian_step_size = 0.0;
  double cartesian_precision = 0.0;
  //: Adapter-narrowed cspace position bounds, in cspace order.
  //: `bound_narrowed[j] != 0` means joint j must stay inside
  //: [bound_lower[j], bound_upper[j]]. Empty = model bounds only. Both
  //: runtimes write them into the solver's own position limits (the optimizer
  //: must know the window, not just the server after the fact) and reject a
  //: returned path that leaves them.
  std::vector<double> bound_lower;
  std::vector<double> bound_upper;
  std::vector<std::uint8_t> bound_narrowed;
};

// PORT: robot_description.load_robot_description (the descriptor that selects
// the control strategy, base link, cuRobo config and home pose).
struct RobotDescriptionOutcome
{
  bool found = false;
  std::string path;
  std::string name;
  std::string base_link;
  std::string curobo_config;
  std::string strategy;                              // control_strategy default
  std::map<std::string, std::string> strategy_params;
  std::vector<std::string> home_names;
  std::vector<double> home_positions;
  //: The descriptor's `continuous_joints` override. It is authoritative for
  //: vendors (e.g. UR) that model continuous joints as revolute +/-2*pi in the
  //: URDF, where the range alone cannot tell a circle from a bounded joint.
  std::vector<std::string> continuous_joint_names;
  // The descriptor's full `named_joint_configs` map, flattened for the pybind
  // boundary (one name per pose, then a concatenated joint/value list with
  // per-pose sizes). GetJointInfo exposes these so the RViz panel does not have
  // to parse MoveIt's SRDF.
  std::vector<std::string> named_config_names;
  std::vector<std::string> named_config_joint_names;
  std::vector<double> named_config_positions;
  std::vector<std::int64_t> named_config_sizes;
  // The descriptor's `gripper_controllers` map, flattened the same way. A
  // gripper is not a planning DOF, so its open/close is executed on the
  // controller rather than planned.
  std::vector<std::string> gripper_names;
  std::vector<std::string> gripper_types;
  std::vector<std::string> gripper_controllers;
  std::vector<std::string> gripper_action_ns;
  std::vector<std::string> gripper_joint_lists;  // space-separated joints
  std::vector<std::string> gripper_command_joints;
  std::vector<double> gripper_open_positions;
  std::vector<double> gripper_close_positions;
  std::vector<double> gripper_max_efforts;
  std::vector<double> gripper_time_from_start;
};

// One penetrating self-collision sphere pair from the exported pair list.
struct SelfPairContact
{
  std::int32_t sphere_a = -1;
  std::int32_t sphere_b = -1;
  float depth = 0.0F;   // positive penetration (m), padding included
};

// PORT: robot_model_manager.get_collision_spheres_with_attached - world
// collision spheres sourced from the MotionPlanner's kinematics (which carries
// the fitted attached-object spheres), with a per-sphere attached flag.
struct SphereSetOutcome
{
  TensorF32 spheres;                          // [S, 4] (cx, cy, cz, radius)
  std::vector<std::uint8_t> attached;         // [S]
  // The spheres above are in the robot base frame. Attached-object spheres are
  // ALSO provided in the frame of the URDF link the payload is fixed to, so a
  // consumer that replays a trajectory can ride the link with FK instead of
  // leaving the object behind at the live pose. Rows are aligned 1:1 with
  // `spheres` (non-attached rows are zero); `attach_frame` is empty when
  // nothing is attached or the parent link is unknown.
  TensorF32 attached_local;                   // [S, 4] (cx, cy, cz, radius)
  std::string attach_frame;                   // URDF link (e.g. *end_effector)

  // Diagnostics from the SAME kinematics instance that produced `spheres`, so
  // the RViz view reflects the exact collision model the solver uses instead of
  // a re-derived approximation. All arrays are row-aligned with `spheres`.
  //
  // `self_padding` is cuRobo's per-sphere self-collision radius buffer. The
  // solver adds it to the sphere radius before its pair kernel runs, so a
  // clearance computed from `spheres` alone is not the clearance the planner
  // enforces.
  TensorF32 self_padding;                     // [S, 1] metres
  // Signed self-collision penetration per sphere: > 0 = collision, <= 0 =
  // separation. This is the worst pair in
  // `self_collision_config.collision_pairs` (the exact kernel pair list),
  // including `self_padding`. -inf means the sphere participates in no pair.
  TensorF32 self_distance;                    // [S, 1] metres
  // Signed world clearance per sphere against the live scene: > 0 =
  // penetration. Empty when the bridge cannot query the scene.
  TensorF32 world_distance;                   // [S, 1] metres
  // URDF link that owns each sphere (empty if the bridge does not report it).
  std::vector<std::string> link_names;        // [S]
  // Every configured pair whose padded spheres actually penetrate at this q.
  // Used by the RViz debug overlay to draw the contact and name both links.
  std::vector<SelfPairContact> self_contacts;
};

// PORT: collision_distance._attributed_collisions - one world contact: a robot
// link vs the named scene obstacle(s), with the reported overlap depth (m).
struct WorldContact
{
  std::string link;
  std::string obstacle;                       // names, or a mesh/voxel clobber note
  double depth = 0.0;
};

// PORT: collision_distance._attributed_self_collisions - one link-vs-link pair.
struct SelfContact
{
  std::string link_a;
  std::string link_b;
  double depth = 0.0;
};

// PORT: collision_distance._attributed_joint_limit_violations.
struct CspaceViolation
{
  std::string joint;
  double value = 0.0;
  double lower = 0.0;
  double upper = 0.0;
};

// PORT: unified_planner_node._build_collision_diagnostics - the per-state
// collision attribution that fills StateCollisions and the failure log.
struct CollisionAttribution
{
  std::vector<WorldContact> world_contacts;
  std::vector<SelfContact> self_contacts;
  std::vector<CspaceViolation> cspace_violations;
};

// PORT: mpc_planner.MPCController._cost_breakdown - per-term COST/CONSTRAINT
// values (horizon-summed) for the last solve; feeds the MpcCosts diagnostic
// publisher (mpc_debug only).
struct MpcCostBreakdown
{
  bool has_value = false;
  double cost_tool_pose_pos = 0.0;
  double cost_tool_pose_orient = 0.0;
  double cost_cspace = 0.0;
  double con_self_collision = 0.0;
  double con_scene_collision = 0.0;
  double con_cspace_bound = 0.0;
};

// PORT: plan_plot.render_plan_plot - the motion-plan debug image (HxWx3 RGB).
struct PlanImageOutcome
{
  bool has_value = false;
  int height = 0;
  int width = 0;
  int channels = 3;
  std::vector<std::uint8_t> data;
};

// PORT: obstacle_manager._solver_bucket_counts - the scene's (cuboid, mesh)
// slot usage under the default 'cuboid' collision mode; backs the
// set_collision_cache refuse-shrink guard.
struct CacheBucketCounts
{
  int cuboid = 0;
  int mesh = 0;
};

// PORT: PlanningStats.considered / single_planner._segment_considered_rows.
struct ConsideredRow
{
  std::uint32_t problem = 0;
  std::uint32_t segment = 0;
  std::uint32_t goalset_candidate = 0;
  std::uint32_t seed = 0;
  bool success = false;
  double cost = 0.0;
  double waypoint_cost = 0.0;
  double path_length = 0.0;
  double clearance = 0.0;
  double max_waypoint_error = 0.0;
  double solve_time = 0.0;
};

// PORT: reactive_controller._read_state / _state_from_action - the JointState
// subset exchanged with the reactive solvers (position + the solver's own
// predicted velocity/acceleration).
struct ReactiveState
{
  std::vector<float> position;                // [dof]
  std::vector<float> velocity;                // [dof] (empty = not set)
  std::vector<float> acceleration;            // [dof] (empty = not set)
};

// PORT: reactive_controller._send_command - one solve's output. position is
// [dof] (single command) or [n, dof] (a paced command window); velocity and
// acceleration match. has_action=false is the Python `action is None` hold case.
struct ReactiveAction
{
  TensorF32 position;
  TensorF32 velocity;
  TensorF32 acceleration;
  bool has_action = false;
};

// PORT: mpc_planner._apply_goal / setup - whether the solver accepted the goal
// (Cartesian, or joint-tracking via the IK anchor) and the start EE position.
struct MpcGoalOutcome
{
  bool applied = false;
  bool has_ee = false;
  std::array<double, 3> ee_position{0.0, 0.0, 0.0};
};

// PORT: mpc_planner.step - the command plus the FK EE position of the state the
// step was solved from (reactive_controller._fk_position_error input).
struct MpcStepOutcome
{
  ReactiveAction action;
  bool has_ee = false;
  std::array<double, 3> ee_position{0.0, 0.0, 0.0};
  // Sample interval of `action` when it carries a multi-point window (native
  // MPC returns the optimized trajectory segment). Zero means "use the
  // executor's command interval", which is the single-command/Python case.
  double action_dt = 0.0;
  // PORT: mpc_planner._publish_predicted_path - the full optimized horizon
  // (result.robot_state_sequence.joint_state.position, projected to active
  // joints), [T, dof]. Empty when unavailable.
  TensorF32 horizon_position;
  // PORT: mpc_planner._publish_costs - the solver-reported pose errors
  // (result.position_error / rotation_error) for the deprecated MpcCosts fields.
  bool has_pose_err = false;
  double pose_pos_err_m = 0.0;
  double pose_rot_err_rad = 0.0;
};

// PORT: single_planner result shaping (success/status + interpolated plan).
struct PlanOutcome
{
  bool success = false;
  std::string status;
  TensorF32 positions;                        // [T, dof]
  TensorF32 velocity;                         // [T, dof]
  TensorF32 acceleration;                     // [T, dof]
  std::vector<std::string> joint_names;
  int goalset_index = 0;
  int seed_index = 0;
  double total_time = 0.0;
  bool feasible = false;
  // PORT: unified_planner_node._build_planning_stats (PlanningStats fields).
  std::uint32_t problems = 1;
  std::uint32_t candidates_generated = 0;
  std::uint32_t candidates_solved = 0;
  std::uint32_t candidates_pruned = 0;
  std::uint32_t waypoints_planned = 0;
  double solver_time_s = std::nan("");
  double motion_time_s = std::nan("");
  double position_error_mm = std::nan("");
  std::vector<std::int16_t> waypoint_status;
  // PORT: single_planner._segment_considered_rows (metadata["considered"]).
  std::vector<ConsideredRow> considered;
};

class BridgeError : public std::runtime_error
{
public:
  BridgeError(std::string kind, const std::string & message, std::string traceback = "")
  : std::runtime_error(message), kind_(std::move(kind)), traceback_(std::move(traceback)) {}
  const std::string & kind() const {return kind_;}
  const std::string & traceback() const {return traceback_;}

private:
  std::string kind_;
  std::string traceback_;
};

// PORT: curobo_python_runtime:init / shutdown / bind_lane (design bridge_api.md section 1)
class IBridge
{
public:
  virtual ~IBridge() = default;

  // PORT: robot_description.load_robot_description - resolve the robot
  // descriptor named by `robot_arg` (`path` | package:// | robots/<name>.yaml).
  virtual RobotDescriptionOutcome robot_description(
    const std::string & robot_arg, const std::string & robot_config_file) = 0;

  // Lifecycle. `cfg` is the serialized bridge config (M1: opaque).
  virtual RobotHandle init(const std::string & cfg) = 0;
  virtual void shutdown(RobotHandle handle) = 0;
  virtual bool initialized() const = 0;
  // Number of times Py_IsInitialized()-equivalent setup ran; used by the
  // singleton test. FakeBridge returns 1.
  virtual int interpreter_init_count() const = 0;

  // Lanes.
  virtual void bind_lane(const std::string & name) = 0;
  // Device-wide synchronize (CaptureBarrier sync hook, PORT: _cuda_device_sync).
  virtual void device_sync() = 0;
  // Synchronize the calling lane's stream (PORT: GpuLane._run_job stream sync).
  virtual void sync_lane() = 0;

  // Global flags (PORT: config_wrapper_motion import side effects).
  virtual void set_global_flags(bool cuda_graph_reset, bool debug_cuda_graphs) = 0;

  // Introspection for tests / diagnostics.
  virtual std::vector<std::string> bound_lanes() const = 0;

  // ---- M2: robot model, scene, FK/IK/collision --------------------------
  // PORT: robot_model_manager.RobotModelManager.__init__ (KinematicsCfg +
  // RobotCfg + Kinematics). `cfg_json` carries {"robot_config_file": <path>}.
  virtual void robot_model_build(RobotHandle handle, const std::string & cfg_json) = 0;
  // PORT: fk_services._compute_poses. q: [N, dof] -> tool poses [N, 1, 7]
  // ([x,y,z,qw,qx,qy,qz] per row).
  virtual TensorF32 fk(RobotHandle handle, const TensorF32 & q) = 0;
  // Poses of `link_names` for q: [N, dof] -> [N, L, 7]. Unknown names are
  // dropped and reported in `link_names`.
  virtual LinkPosesOutcome link_poses(
    RobotHandle handle, const TensorF32 & q,
    const std::vector<std::string> & link_names) = 0;
  // PORT: ik_services._solve. poses: [N, 7] -> per-N solution + validity.
  virtual IkOutcome ik(
    RobotHandle handle, const TensorF32 & poses,
    const std::string & tool_frame = "") = 0;
  // Multi-tool IK: poses[i] targets tool_frames[i] in ONE solve. The default
  // implementation falls back to single-tool IK (fake bridge / old backends).
  virtual IkOutcome ik_multi(
    RobotHandle handle, const TensorF32 & poses,
    const std::vector<std::string> & tool_frames)
  {
    return ik(handle, poses, tool_frames.empty() ? "" : tool_frames.front());
  }
  // Seeded IK. `seed` is [N, dof] in cspace order and is the measured state the
  // caller wants the solve to stay near. A robot whose cspace includes a
  // floating/planar base needs this: without a seed the IK optimizer starts
  // from the model default and is free to teleport the base to reach the
  // target, which is never what an interactive goal preview means. Backends
  // that cannot seed simply ignore it (the default forwards to the unseeded
  // solve).
  virtual IkOutcome ik_seeded(
    RobotHandle handle, const TensorF32 & poses,
    const std::string & tool_frame, const TensorF32 & seed)
  {
    (void)seed;
    return ik(handle, poses, tool_frame);
  }
  virtual IkOutcome ik_multi_seeded(
    RobotHandle handle, const TensorF32 & poses,
    const std::vector<std::string> & tool_frames, const TensorF32 & seed)
  {
    (void)seed;
    return ik_multi(handle, poses, tool_frames);
  }
  // PORT: config_wrapper_ik.ConfigWrapperIK.build (solver lifecycle).
  // `self_collision_check` drives BOTH self-collision and scene collision (the
  // old Python's single `ik_collision_check` flag; false = pure-kinematics IK
  // with no scene/cache). `num_seeds` / these flags bake into the solver
  // buffers, so VRAM scales as batch x num_seeds.
  virtual void ik_config(
    RobotHandle handle, int batch_size, int num_seeds, bool self_collision_check,
    bool use_lm_seed, bool use_cuda_graph) = 0;
  // PORT: fk_services._validate. q: [N, dof] -> bool[N].
  virtual std::vector<std::uint8_t> validate(RobotHandle handle, const TensorF32 & q) = 0;
  // PORT: collision_distance._compute_sphere_distance. q: [N, dof] ->
  // flattened per-sphere signed distances (scene).
  virtual std::vector<float> collision_distance(RobotHandle handle, const TensorF32 & q) = 0;
  // PORT: collision_distance._attributed_collisions / _attributed_self_collisions
  // / _attributed_joint_limit_violations at `q` -> the StateCollisions payload
  // and the "collision feedback:" failure log.
  virtual CollisionAttribution collision_attribution(
    RobotHandle handle, const TensorF32 & q) = 0;
  // PORT: obstacle_manager._solver_bucket_counts (set_collision_cache's
  // refuse-shrink guard).
  virtual CacheBucketCounts collision_cache_bucket_counts(RobotHandle handle) = 0;
  // PORT: mpc_planner.MPCController._cost_breakdown (MpcCosts diagnostics).
  virtual MpcCostBreakdown mpc_cost_breakdown(RobotHandle handle) = 0;
  // PORT: unified_planner_node.torch_sync_enabled - an explicit CPU<-GPU sync
  // (off unless the `torch_sync` param is set).
  virtual void torch_synchronize() = 0;
  // PORT: single_planner._publish_plan_image -> plan_plot.render_plan_plot.
  virtual PlanImageOutcome render_plan_image(
    const TensorF32 & position, const TensorF32 & velocity,
    const TensorF32 & acceleration, const std::vector<std::string> & names,
    double dt) = 0;
  // PORT: obstacle_manager scene ops. Objects are the SceneObject.msg field
  // set as JSON (C++ builds it from the ROS message; the bridge never sees a
  // ROS type). Returns the new scene version.
  virtual SceneVersion scene_set(
    RobotHandle handle, const std::string & objects_json, bool clear_first) = 0;
  virtual std::string scene_get(RobotHandle handle) = 0;
  // PORT: ros_service_manager._callback_get_joint_info (kin.get_joint_limits()
  // + the config's lock_joints).
  virtual JointLimitsOutcome joint_limits(RobotHandle handle) = 0;

  // PORT: attachment_services._fit_and_attach + the disable bookkeeping.
  // Batched: one bridge call per attach (fit spheres onto the attach link, write
  // them into the kinematics config at `q`, disable the world obstacle by name).
  virtual void attach_object(
    RobotHandle handle, const std::string & name, const std::vector<float> & q) = 0;
  // PORT: attachment_services.detach. Returns the name that was released ("" if
  // nothing was attached).
  virtual std::string detach_object(RobotHandle handle) = 0;
  // PORT: robot_model_manager.get_collision_spheres_with_attached - q: [dof] ->
  // the collision spheres in the base frame ([S,4] cx,cy,cz,radius) plus the
  // per-sphere attached-object flag.
  virtual SphereSetOutcome collision_spheres_with_attached(
    RobotHandle handle, const std::vector<float> & q) = 0;
  // PORT: the kinematics model's tool frames (kin.tool_frames); the first is
  // the frame /ik solves for.
  virtual std::vector<std::string> tool_frames(RobotHandle handle) = 0;
  // PORT: robot_model_manager.set_link_collision (kc.enable/disable_link_spheres).
  virtual LinkCollisionOutcome set_link_collision(
    RobotHandle handle, const std::vector<std::string> & link_names, bool enabled) = 0;
  // Per-object analogue of set_link_collision: disable/enable collisions
  // between one named scene obstacle and the listed robot links only. The
  // links keep colliding with the table and every other obstacle.
  virtual LinkCollisionOutcome set_object_link_collision(
    RobotHandle handle, const std::string & object_name,
    const std::vector<std::string> & link_names, bool enabled) = 0;

  // ---- M3: planning -----------------------------------------------------
  // PORT: config_wrapper_motion.set_motion_gen_config (build the shared
  // MotionPlanner from the frozen recipe; cfg_json carries seeds, cache, etc.).
  virtual void motion_planner_build(RobotHandle handle, const std::string & cfg_json) = 0;
  // Update one link's inertial mass in the live planner model (payloads).
  // Native bridge overrides; Python/other bridges may keep the default no-op.
  virtual void update_link_inertial(
    RobotHandle /*handle*/, const std::string & /*link_name*/, double /*mass*/) {}
  // PORT: single_planner._plan_trajectory -> MotionPlanner.plan_pose.
  virtual PlanOutcome plan_pose(RobotHandle handle, const PlanRequest & request) = 0;
  // PORT: joint_space_planner._plan_trajectory -> MotionPlanner.plan_cspace.
  virtual PlanOutcome plan_cspace(RobotHandle handle, const PlanRequest & request) = 0;
  // PORT: MotionPlanner.reset_seed (reset_seed_per_plan).
  virtual void reset_seed(RobotHandle handle) = 0;
  // PORT: robot_model_manager.set_lock_joints / update_lock_joints (rebuild the
  // model with a lock_joints override; the solvers must be rebuilt after).
  virtual void robot_model_rebuild_locks(
    RobotHandle handle, const std::string & lock_json) = 0;
  // PORT: robot_model_manager.update_lock_joints - rewrite the values of the
  // YAML's unpinned lock joints (`lock_joints: {joint: null}`) in place. No model
  // rebuild and no solver rebuild, unlike robot_model_rebuild_locks. lock_json is
  // a flat {joint_name: value} map.
  virtual void robot_model_update_lock_joints(
    RobotHandle handle, const std::string & lock_json) = 0;

  // ---- M4: perception ---------------------------------------------------
  // PORT: obstacle_manager._build_mapper config (extent, voxel size, image size,
  // decay, ...). cfg_json carries the node's mapper_* parameters.
  virtual void configure_mapper(RobotHandle handle, const std::string & cfg_json) = 0;
  // Force the Mapper's Warp kernels (incl. the TSDF block recycle/decay kernels)
  // to JIT-compile and LOAD now. Warp loads a module lazily per specialization;
  // a load that races the plan lane's CUDA-graph capture/replay fails with
  // "misaligned address" (wp_cuda_load_module) and poisons the CUDA context.
  // Call under the exclusive GPU barrier, before any planning.
  virtual void warmup_mapper(RobotHandle handle) = 0;
  // PORT: obstacle_manager.refresh_esdf - mapper.compute_esdf() + scene.voxel.
  virtual bool esdf_refresh(RobotHandle handle) = 0;
  // PORT: unified_planner_node.update_all_solvers_world - push the shared scene
  // (INCLUDING the perception ESDF voxel layer) into every initialized solver's
  // CUDA collision model. Without it the planner would not collide against the
  // camera-observed voxels (the published grid would show unchecked voxels).
  virtual bool world_push(RobotHandle handle) = 0;
  // Put the perception ESDF grid in the planner base frame.
  //
  // The mapper integrates around a frame that MOVES with the robot: for a
  // mobile manipulator whose planning root is odom, the grid is kept in
  // `base_link` so `mapper_grid_center` is a constant, chassis-relative box
  // that rides the robot. The scene is expressed in the planner base (odom),
  // so the node passes the mapper frame's pose there and the backend places the
  // grid as a posed obstacle. `position` is the frame origin, `quaternion_wxyz`
  // its orientation, both in the planner base frame. Default: no-op.
  virtual void set_esdf_pose(
    RobotHandle /*handle*/, const std::array<double, 3> & /*position*/,
    const std::array<double, 4> & /*quaternion_wxyz*/) {}
  // Move the native mapper's integration box centre (in the mapper frame)
  // without clearing the TSDF: stored voxels are shifted by whole blocks so
  // they keep their world position. The ESDF grid pose follows the new centre.
  // Default: no-op for backends that cannot preserve the map.
  virtual void set_mapper_center(
    RobotHandle /*handle*/, const std::array<double, 3> & /*center*/) {}
  // Ensure the trajopt solver's CUDA graphs were captured for `mode`
  // ("pose"/"cspace"). cuRobo reuses one captured graph set across BOTH solve
  // modes; a pose<->cspace switch changes the goal-buffer structure under it and
  // the stale replay dies with a CUDA illegal-memory-access. Resets + re-captures
  // on a mode change. MUST be called while holding Runtime::barrier().exclusive()
  // (graph capture is process-global).
  virtual void prepare_solve_mode(RobotHandle handle, const std::string & mode) = 0;
  // PORT: obstacle_manager.get_voxel_grid - dense occupied perception voxels
  // (mapper only; analytic scene primitives stay out of the grid), row-major
  // uint8.
  virtual VoxelGrid voxel_grid(RobotHandle handle) = 0;
  // PORT: obstacle_manager.clear_dynamic_voxels - clear the DYNAMIC TSDF over
  // the full mapper extent; returns the changed block count. Matches Python
  // Mapper.clear_region(): dynamic TSDF/RGB/features are cleared in place, the
  // block allocation and the static channel survive. Use a full mapper reset
  // (not exposed here) to forget the map entirely. NOTE: production LiDAR and
  // camera frames are both dynamic, so this still removes them.
  virtual int clear_voxel_map(RobotHandle handle) = 0;
  // PORT: obstacle_manager.clear_voxel_region - clear within a world AABB.
  virtual int clear_voxel_region(
    RobotHandle handle, const std::array<double, 3> & bounds_min,
    const std::array<double, 3> & bounds_max) = 0;
  // PORT: cameras/camera_depth_map_strategy._integrate_once - depth -> Mapper.
  // `camera_index` selects the mapper's camera slot (0..num_cameras-1).
  virtual void depth_integrate(
    RobotHandle handle, int camera_index, const TensorF32 & depth,
    const TensorF32 & intrinsics, const std::array<double, 7> & camera_pose) = 0;
  // PORT: lasers/laser_context._build_and_integrate - one batched LidarObservation.
  // range_image: [N,H,W]; poses: [N,7]; valid_range: [N,2]; elevation_range: [N,2].
  virtual void lidar_integrate(
    RobotHandle handle, const TensorF32 & range_image, const TensorF32 & poses,
    const TensorF32 & valid_range, const TensorF32 & elevation_range) = 0;
  // PORT: cameras/camera_robot_segmentation_strategy._mask_depth_image - mask the
  // robot (FK spheres) + the user masks out of the depth image. depth: [H,W]
  // metres; intrinsics_meta: [fx,fy,cx,cy]; cam_pose: [x,y,z,qw,qx,qy,qz];
  // q: active joints; masks_json: the segmentation masks (list of dicts).
  // Returns the masked depth [H,W].
  virtual TensorF32 robot_segment(
    RobotHandle handle, const TensorF32 & depth, const TensorF32 & intrinsics_meta,
    const std::array<double, 7> & cam_pose, const std::vector<float> & q,
    const std::string & masks_json) = 0;

  // ---- M5: reactive control (MPC) ---------------------------------------
  // PORT: mpc_planner.MPCController.build_solver. `cfg_json` carries the node's
  // mpc_* parameters; the bridge assembles the ModelPredictiveControlCfg (the
  // MPPI/L-BFGS dicts live in curobo_python_runtime, next to the cuRobo paths) and builds
  // ModelPredictiveControl against an EMPTY scene (the real world is pushed by
  // mpc_load_scene).
  virtual void mpc_build(RobotHandle handle, const std::string & cfg_json) = 0;
  // PORT: mpc_planner.MPCController.setup - solver.setup(start_state); returns
  // the start EE position for the debug log. The goal is applied separately.
  virtual MpcGoalOutcome mpc_setup(
    RobotHandle handle, const std::vector<float> & start_q) = 0;
  // PORT: mpc_planner.step / step_paced (optimize_next_action /
  // optimize_action_sequence) + the FK-based position error input.
  virtual MpcStepOutcome mpc_step(
    RobotHandle handle, const ReactiveState & state, bool paced) = 0;
  // PORT: mpc_planner._apply_goal -> solver.update_goal_tool_poses(goal, run_ik).
  // Legacy single-tool entry point (the target is the solver's first tool).
  virtual bool mpc_update_goal_pose(
    RobotHandle handle, const std::array<double, 7> & goal_raw, bool run_ik) = 0;
  // Multi-tool Cartesian goal: `tool_frames` and the rows of `poses` ([N,7])
  // are parallel. An empty frame name selects the solver's first tool. Tools
  // not named here hold the FK pose of `hold_q` (empty -> the `mpc_setup`
  // start state), so a single-arm goal never drags the other arm to a foreign
  // pose. This is the bimanual path (a dual-arm robot has two grasp frames).
  virtual bool mpc_update_goal_poses(
    RobotHandle handle, const std::vector<std::string> & tool_frames,
    const TensorF32 & poses, bool run_ik,
    const std::vector<float> & hold_q) = 0;
  // PORT: mpc_planner._apply_goal joint branch (update_goal_state + enable
  // joint position tracking).
  virtual void mpc_update_goal_state(RobotHandle handle, const std::vector<float> & q) = 0;
  // PORT: mpc_planner._reseed_toward_goal -> update_seed_trajectory_from_goal_state.
  virtual void mpc_reseed(RobotHandle handle, const std::vector<float> & q) = 0;
  // PORT: mpc_planner._solve_goal_state -> multi-seed IK for the goal pose.
  virtual IkOutcome mpc_solve_goal_state(
    RobotHandle handle, const std::array<double, 7> & goal_raw,
    const std::vector<float> & seed_q) = 0;
  // Multi-tool variant of the IK anchor used by the reseed/fallback path.
  // Poses are [N,7] parallel to `tool_frames`; unnamed tools are anchored at
  // the FK pose of `hold_q` (empty -> the mpc_setup start state).
  virtual IkOutcome mpc_solve_goal_poses(
    RobotHandle handle, const std::vector<std::string> & tool_frames,
    const TensorF32 & poses, const std::vector<float> & hold_q,
    const std::vector<float> & seed_q) = 0;
  // PORT: mpc_planner.update_world -> scene_collision_checker.load_collision_model.
  virtual void mpc_load_scene(RobotHandle handle, const std::string & scene_json) = 0;
  // PORT: mpc_planner._cost_breakdown -> get_current_metrics() as a JSON dict.
  virtual std::string mpc_metrics(RobotHandle handle) = 0;

  // ---- M5: reactive control (retarget / teleop) -------------------------
  // PORT: retarget_controller.RetargetController.build_solver.
  virtual void retarget_build(RobotHandle handle, const std::string & cfg_json) = 0;
  // PORT: retarget_controller.setup -> solver.reset().
  virtual void retarget_reset(RobotHandle handle) = 0;
  // PORT: retarget_controller.step -> solve_frame(goal) (IK, warm-started).
  virtual MpcStepOutcome retarget_step(
    RobotHandle handle, const std::array<double, 7> & goal_raw) = 0;
  // PORT: retarget_controller.update_world (IK solvers' update_world).
  virtual void retarget_load_scene(RobotHandle handle, const std::string & scene_json) = 0;
};

}  // namespace curobo_runtime

#endif  // CUROBO_RUNTIME__BRIDGE_HPP_
