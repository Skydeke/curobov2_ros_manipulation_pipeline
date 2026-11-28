// SPDX-License-Identifier: Apache-2.0
// PORT: unified_planner_node.py set_planner/get_planners/generate_trajectory
// callbacks, delegating to planners/planner_factory.PlannerManager.
#ifndef CUROBO_CORE__CORE__PLANNER_SERVICES_HPP_
#define CUROBO_CORE__CORE__PLANNER_SERVICES_HPP_

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "curobo_runtime/gpu_lanes.hpp"
#include "curobov2_ros_interfaces/srv/get_planners.hpp"
#include "curobov2_ros_interfaces/srv/set_planner.hpp"
#include "curobov2_ros_interfaces/srv/trajectory_generation.hpp"
#include "curobov2_ros_interfaces/srv/trajectory_generation_batch.hpp"
#include "curobo_core/adapters/adapter_chain.hpp"
#include "curobo_core/planners/planner_factory.hpp"
#include "curobo_core/planning/optimization_problem_chain.hpp"
#include "curobo_core/planning/rollout_cost_chain.hpp"
#include "curobo_core/planning/trajectory_post_processor_chain.hpp"
#include "curobo_runtime/bridge.hpp"

namespace curobo_core
{

class ObstacleManager;
class RobotContext;

class PlannerServices
{
public:
  PlannerServices(
    rclcpp::Node * node, curobo_runtime::IBridge * bridge,
    curobo_runtime::RobotHandle handle, std::vector<std::string> joint_names,
    ObstacleManager * obstacle_manager = nullptr);

  PlannerManager & manager() {return manager_;}

  // PORT: unified_planner_node.lane_plan - the plan body runs on this
  // lane (PRIO_PLAN) so it is serialised and ordered, like the Python
  // `lane_plan.call(_plan_trajectory_goal_impl, ...)`.
  void set_plan_lane(curobo_runtime::GpuLane * lane) {lane_plan_ = lane;}

  // PORT: node.lane_reactive - the reactive planners run their setup and
  // step loop on it.
  void set_reactive_lane(curobo_runtime::GpuLane * lane)
  {manager_.set_reactive_lane(lane);}

  // PORT: joint_order.resolve_start_pose's `current` argument - the robot's
  // current joint pose, padded into a partial/empty start request.
  void set_current_pose_provider(std::function<std::vector<float>()> provider)
  {current_pose_provider_ = std::move(provider);}

  // PORT: frame_utils.resolve_poses_to_base - the node owns the TF buffer, so
  // the resolver is injected (server owns every transform: a goalset arrives
  // tagged with its frame and non-base goalsets are resolved into base).
  void set_pose_resolver(
    std::function<std::vector<geometry_msgs::msg::Pose>(
      const std::vector<geometry_msgs::msg::Pose> &, const std::string &)> resolver)
  {pose_resolver_ = std::move(resolver);}

  // Update the collision model's unpinned lock joints (e.g. gripper fingers)
  // from a request's start pose before that request is solved. This is what
  // makes a leg planned after "open gripper" collide with the open jaws
  // instead of the last live (possibly still closed) reading.
  void set_start_lock_callback(
    std::function<void(const sensor_msgs::msg::JointState &)> callback)
  {start_lock_callback_ = std::move(callback);}

  // PORT: single_planner._publish_plan_image (latched, once per new plan).
  // `window_shift` makes the plotted positions the executed ones (the whole
  // trajectory unshifted by the constant continuous-joint chart shift).
  void publish_plan_image(
    const curobo_runtime::PlanOutcome & outcome,
    const std::vector<double> & window_shift = {});

  // PORT: single_planner._stage_trajectory - feed a successful plan to the
  // RobotContext so GhostStrategy publishes it on <node>/trajectory for
  // preview. This is what makes the Joints tab's compute-only "Plan" visible
  // in RViz; it never executes the trajectory.
  void stage_preview(
    const std::vector<sensor_msgs::msg::JointState> & trajectory,
    double plan_dt = 0.0);

  void set_robot_context(RobotContext * robot_context) {robot_context_ = robot_context;}

  //: Continuous joints for the ACTIVE cspace. The descriptor's explicit list
  //: plus the model's own joint-type mask; set once by the node before use.
  void set_continuous_joint_names(std::vector<std::string> names)
  {
    continuous_joint_names_ = std::move(names);
    manager_.set_continuous_joint_names(continuous_joint_names_);
  }

private:
  void handle_set_planner(
    const std::shared_ptr<curobov2_ros_interfaces::srv::SetPlanner::Request> request,
    std::shared_ptr<curobov2_ros_interfaces::srv::SetPlanner::Response> response);
  void handle_get_planners(
    const std::shared_ptr<curobov2_ros_interfaces::srv::GetPlanners::Request> request,
    std::shared_ptr<curobov2_ros_interfaces::srv::GetPlanners::Response> response);
  void handle_generate_trajectory(
    const std::shared_ptr<curobov2_ros_interfaces::srv::TrajectoryGeneration::Request> request,
    std::shared_ptr<curobov2_ros_interfaces::srv::TrajectoryGeneration::Response> response);
  void handle_generate_trajectory_batch(
    const std::shared_ptr<curobov2_ros_interfaces::srv::TrajectoryGenerationBatch::Request> request,
    std::shared_ptr<curobov2_ros_interfaces::srv::TrajectoryGenerationBatch::Response> response);

  // Shared single-problem solve + result assembly (used by the single and batch
  // surfaces; PORT: unified_planner._plan_trajectory_goal / _rollup_stats).
  // `bounds` carries any request bounds an adapter narrowed; a trajectory that
  // leaves them is rejected (see AdapterChain::RequestBounds).
  void fill_result(
    TrajectoryPlanner * planner, const curobov2_ros_interfaces::msg::TrajectoryGoal & goal,
    curobov2_ros_interfaces::msg::TrajectoryResult & out,
    const adapters::AdapterChain::RequestBounds & bounds = {});
  curobo_runtime::PlanRequest build_request(
    const curobov2_ros_interfaces::msg::TrajectoryGoal & goal) const;

  // Run the configured request-adapter chain on a mutable goal. Returns false
  // with `error` set when an adapter rejects the request. `bounds` receives the
  // (possibly narrowed) request bounds the plan must respect.
  bool adapt_goal(
    curobov2_ros_interfaces::msg::TrajectoryGoal & goal, std::string & error,
    adapters::AdapterChain::RequestBounds * bounds = nullptr);

  // Fail-closed validation of a planned trajectory against the narrowed request
  // bounds. Returns an empty string when the plan is inside every bound.
  std::string check_request_bounds(
    const std::vector<std::string> & names,
    const std::vector<std::vector<double>> & rows,
    const adapters::AdapterChain::RequestBounds & bounds) const;

  // PORT: gpu_lanes.py:GpuLane._run_job's fatal path. `fill_result` catches the
  // planner exception and returns it as a service result string, so a CUDA fatal
  // error (illegal memory access / device-side assert) never reaches
  // GpuLane::run_job's poison logic and the node keeps serving a context that can
  // only return garbage. This detects the marker and, when `exit_on_gpu_fault` is
  // set, stops the process instead of limping. Returns true when a fault was seen.
  bool handle_gpu_fault(const std::string & context, const std::string & message);

  // Continuous-joint chart preparation. cuRobo plans in R^n and never wraps,
  // so a continuous joint is a circle seen through a finite window. For every
  // continuous joint:
  //   * lift the (measured) start to the requested branch,
  //   * choose a joint-space target by SHORTEST PATH: start + wrap_pi(target-start),
  //   * shift both by ONE common 2*pi multiple so the whole segment fits the
  //     window,
  //   * record that shift in `request.window_shift` so fill_result can subtract
  //     it from every planned point (a constant shift preserves the path).
  // Bounded joints are left untouched UNLESS the encoder reports them on a
  // 2*pi-shifted branch outside their limits; then the one whole-turn lift that
  // lands inside the limits is applied (same physical pose) and the target is
  // moved by shortest path. Fails closed if a continuous window is too narrow.
  bool prepare_continuous_joints(curobo_runtime::PlanRequest & request) const;

  // PORT: joint_order.resolve_start_pose (name reorder, positional fallback).
  std::vector<float> resolve_start(
    const std::vector<std::string> & names, const std::vector<double> & positions) const;

  rclcpp::Node * node_;
  // PORT: unified_planner_node.lane_plan - EVERY plan is serialized on the 'plan'
  // lane, the sole owner of the shared MotionPlanner and its CUDA graphs. Without
  // it, overlapping requests (an MTC fan-out, a batch, an orchestrator retry)
  // race the solver's pose criteria / seed RNG / reset_shape and fail
  // intermittently. Recursive: the batch surface calls the single-problem path.
  std::recursive_mutex plan_lane_mutex_;
  curobo_runtime::GpuLane * lane_plan_ = nullptr;
  std::function<std::vector<geometry_msgs::msg::Pose>(
    const std::vector<geometry_msgs::msg::Pose> &, const std::string &)> pose_resolver_;
  curobo_runtime::IBridge * bridge_;
  curobo_runtime::RobotHandle handle_;
  std::vector<std::string> joint_names_;
  std::vector<std::string> continuous_joint_names_;
  ObstacleManager * obstacle_manager_;
  // PORT: single_planner._debug_img_pub (transient_local depth-1).
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr plan_image_pub_;
  std::function<std::vector<float>()> current_pose_provider_;
  std::function<void(const sensor_msgs::msg::JointState &)> start_lock_callback_;
  RobotContext * robot_context_ = nullptr;
  PlannerManager manager_;
  std::unique_ptr<adapters::AdapterChain> request_adapters_;
  // Optional pluginlib extension points. They are initialized before the first
  // plan; a plugin that cannot load is skipped and never prevents planning.
  std::unique_ptr<planning::OptimizationProblemChain> optimization_problems_;
  std::unique_ptr<planning::RolloutCostChain> rollout_costs_;
  std::unique_ptr<planning::TrajectoryPostProcessorChain> trajectory_post_processors_;

  rclcpp::Service<curobov2_ros_interfaces::srv::SetPlanner>::SharedPtr set_planner_srv_;
  rclcpp::Service<curobov2_ros_interfaces::srv::GetPlanners>::SharedPtr get_planners_srv_;
  // Planning is the only multi-second callback on this node. It must NOT share
  // the default (mutually exclusive) callback group with the cheap services and
  // timers: one 7 s solve otherwise blocks /fk, /ik, /attach_object and the
  // sphere timer until the whole plan burst drains (that is a 30 s /fk timeout
  // in the task constructor while the orchestrator keeps replanning).
  rclcpp::CallbackGroup::SharedPtr plan_callback_group_;
  rclcpp::Service<curobov2_ros_interfaces::srv::TrajectoryGeneration>::SharedPtr
    generate_trajectory_srv_;
  rclcpp::Service<curobov2_ros_interfaces::srv::TrajectoryGenerationBatch>::SharedPtr
    generate_trajectory_batch_srv_;
};

}  // namespace curobo_core

#endif  // CUROBO_CORE__CORE__PLANNER_SERVICES_HPP_
