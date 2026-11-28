# Planning extension points (pluginlib)

`curobov2_ros` exposes four pluginlib interfaces through `curobo_core`. They
run on the parsed planning request and on the solver's returned rollout; they do
not change the wire messages and they do not name any robot.

| Parameter | Base class | When it runs |
| --- | --- | --- |
| `request_adapters` | `curobo_core::adapters::PlanningRequestAdapter` | before the solve, on the parsed request |
| `rollout_cost_plugins` | `curobo_core::planning::RolloutCostPlugin` | after a successful solve |
| `optimization_problem_plugins` | `curobo_core::planning::OptimizationProblemPlugin` | before the solve (`build`) and after it (`evaluate`) |
| `trajectory_post_processor_plugins` | `curobo_core::planning::TrajectoryPostProcessor` | after the rollout is accepted, before bounds validation and publication |

Each parameter is a `string[]` of pluginlib class names. Plugins run in list
order. A plugin reads its own parameters from the namespace derived from its
class name (`my_package/MyCost` -> `my_package_MyCost.*`).

The no-op defaults are declared in `cpp/curobo_core/planning_plugins.xml` and are
exported under the `curobov2_ros` package:

```yaml
rollout_cost_plugins: ["curobo_core/NoOpRolloutCost"]
optimization_problem_plugins: ["curobo_core/NoOpOptimizationProblem"]
trajectory_post_processor_plugins: ["curobo_core/NoOpTrajectoryPostProcessor"]
```

## Request adapters

`request_adapters` shapes the parsed request before it reaches the runtime. The
chain reads the cspace names and limits from the robot model and holds no
robot-specific joint names, so the cpp and python runtimes plan the same adapted
request.

```cpp
#include "curobo_core/adapters/planning_request_adapter.hpp"

class MyAdapter : public curobo_core::adapters::PlanningRequestAdapter
{
public:
  void initialize(rclcpp::Node * node, const std::string & ns) override;
  std::string getDescription() const override {return "my adapter";}
  bool adapt(curobo_core::adapters::RequestContext & context) override;
};
```

`RequestContext` carries:

* `goal` - the mutable `curobov2_ros_interfaces::msg::TrajectoryGoal`;
* `joint_names` - cspace order;
* `lower`, `upper`, `narrowed` - mutable request bounds in cspace order; set
  `narrowed[j] = 1` for every joint the adapter tightened;
* `continuous` - the model's continuous-joint flags;
* `start` - the request start resolved into cspace order, empty when neither the
  request nor the server supplies one;
* `pose_resolver` - the server's TF resolver; use it instead of a separate
  lookup;
* `error` and `reject(reason)`.

Adapters run in list order on one context, so each sees the previous adapter's
changes. Returning `false` rejects the request; the service reports
`Request adapter rejected: <context.error>`. Unlike the plugins below, this chain
is fail-fast: a class that cannot be created or initialised aborts server
startup, and an exception thrown from `adapt` is not caught.

Narrowed bounds are passed to the runtime and checked on the returned
trajectory: a value more than 2 mm outside a position bound, or more than
5 mrad outside a continuous-joint bound, fails the plan. The python runtime
writes the bounds into the optimiser's position limits; the native runtime fixes
its limits when the artifact loads and has no per-request limit API, so there
they are only enforced on the result. The model limits are never changed.

There is no no-op default: an absent or empty `request_adapters` list disables
the chain. An out-of-tree package exports adapters against `curobov2_ros` the
same way as the plugins, with `base_class_type` set to
`curobo_core::adapters::PlanningRequestAdapter`.

## Failure isolation

The contract is deliberately softer than the request-adapter chain:

* a class that cannot be created, or whose `initialize` throws, is logged and
  skipped at startup;
* a plugin that throws while running is logged, disabled for the rest of the
  session, and skipped (the unmodified rollout/trajectory continues);
* a plugin that returns `false` from a hook **intentionally** rejects the plan.
  The server fails the request with `context.error`, never with an exception.

A plugin must therefore return `false` only for a real constraint violation, not
for an internal error. Throw for internal errors.

## `RolloutCostPlugin`

```cpp
#include "curobo_core/planning/rollout_costs.hpp"

class MyCost : public curobo_core::planning::RolloutCostPlugin
{
public:
  void initialize(rclcpp::Node * node, const std::string & ns) override;
  std::string getDescription() const override {return "my cost";}
  bool evaluate(curobo_core::planning::RolloutCostContext & context) override;
};
```

`RolloutCostContext` carries:

* `request` - the resolved `curobo_runtime::PlanRequest` that produced the plan;
* `outcome` - the selected rollout (`positions`, `velocity`, status, winner
  indices) as returned by the runtime;
* `planner_name` - the active planner, for diagnostics;
* `costs` - a mutable `RolloutCosts`.

`RolloutCosts` is the adapter over the solver result:

* `solver_cost`, `waypoint_cost`, `path_length`, `clearance`,
  `max_waypoint_error`, `solve_time` for the winning considered row;
* `candidates` - one metadata row per considered `(candidate, seed)`;
* `terms` - named `RolloutCostTerm` values added by plugins.

Add terms with `costs.add_term(name, value, source, is_constraint, weight)`.
`plugin_cost()` is the weighted sum of non-constraint terms;
`constraints_satisfied()` is false when any constraint term is positive.

**Limitation:** this is an evaluation/constraint layer over the returned
rollout. It is not the optimizer's objective and cannot change the selected
trajectory inside the solver. The native `curobo_robot_runtime` artifact bakes
its cost kernels at export time. Full candidate trajectories are not returned by
the bridge (`PlanOutcome` carries only considered-row metadata), so a plugin can
score candidates but the server cannot switch to another candidate.

## `OptimizationProblemPlugin`

```cpp
#include "curobo_core/planning/optimization_problem_plugin.hpp"

class MyProblem : public curobo_core::planning::OptimizationProblemPlugin
{
public:
  void initialize(rclcpp::Node * node, const std::string & ns) override;
  std::string getDescription() const override {return "my problem";}
  bool build(curobo_core::planning::OptimizationProblemContext & context) override;
  bool evaluate(curobo_core::planning::RolloutCostContext & context) override;
};
```

`build` receives the mutable `curobo_runtime::PlanRequest` after frame
resolution, continuous-joint chart preparation, adapter bounds and planner
routing. It may adjust request-level data such as tolerances, attempt budgets,
bounds, goalsets, start/target state or warm-start hints. It must not change the
solve kind (pose vs. joint space) or the active planner; routing has already
happened.

`evaluate` is optional (default: accept) and shares `RolloutCostContext` with
the rollout-cost chain, so a problem plugin can add problem-level terms or reject
the solved rollout.

**Limitation:** `build` cannot add a differentiable cost kernel. The native
solver's objective is fixed by its exported artifact. On the Python runtime the
cuRobo `RobotCostManager` can register `BaseCost` components, but the active cost
set is baked into CUDA graphs at warmup, so costs must be registered before
capture. That path is configured inside `curobo_python_runtime`, not through the
ROS pluginlib boundary; no bridge call exists to register a runtime cost
component. Use a rollout-cost plugin for post-solve scoring/constraints, or
change the cuRobo robot/task YAML and re-export the artifact for a genuine
optimizer term.

## `TrajectoryPostProcessor`

```cpp
#include "curobo_core/planning/trajectory_post_processor.hpp"

class MyProcessor : public curobo_core::planning::TrajectoryPostProcessor
{
public:
  void initialize(rclcpp::Node * node, const std::string & ns) override;
  std::string getDescription() const override {return "my post processor";}
  bool process(curobo_core::planning::TrajectoryContext & context) override;
};
```

The context holds `joint_names`, `positions[T][dof]`, `velocity[T][dof]` and
`dt`. Positions are already on the measured continuous-joint branch (the
internal window shift has been removed), so a plugin sees what the client will
receive. A plugin may resample, smooth, repair, set `dt`, or reject. The chain
validates the shape after every plugin; an empty or mismatched trajectory fails
the plan. The existing fail-closed request-bounds and continuous-joint
continuity checks run after post-processing.

## Other candidate extension points

| Extension point | Status | Reason |
| --- | --- | --- |
| Rollout cost / constraint evaluation | implemented | `RolloutCostPlugin` over `PlanOutcome` and considered rows. |
| Custom optimization problem (request-level) | implemented | `OptimizationProblemPlugin::build`. |
| Trajectory post-processing | implemented | `TrajectoryPostProcessor`. |
| Candidate rollout selection | not implemented | The bridge returns only the selected trajectory plus considered-row metadata. Switching candidates requires returning full candidate actions and re-ranking inside or around the solver. |
| Differentiable collision/cost kernels | not implemented | Native cost kernels are exported with the artifact; the Python cost manager must be configured before CUDA-graph capture. |
| MPC/reactive step costs | not implemented | The MPC path uses a separate solver and bridge surface; it has no rollout list to evaluate. A future hook would live next to `mpc_step`. |
| Planner selection | not needed | `PlannerFactory` already provides an in-process catalog; a planner instance is stateful and owns GPU resources, so a plugin would duplicate the factory. |

## Writing a plugin package

An out-of-tree package declares the classes in its own XML and exports that XML
against `curobov2_ros`:

```xml
<library path="my_planning_plugins">
  <class name="my_package/MyCost"
         type="my_package::MyCost"
         base_class_type="curobo_core::planning::RolloutCostPlugin">
    <description>Domain-specific rollout constraint.</description>
  </class>
</library>
```

```cmake
find_package(curobov2_ros REQUIRED)
pluginlib_export_plugin_description_file(curobov2_ros plugins.xml)
```

The plugin library must link `curobov2_ros` (for the base classes) and
`pluginlib`; it does not need to link cuRobo or CUDA. Every class also needs the
pluginlib registration macro in exactly one translation unit:

```cpp
#include <pluginlib/class_list_macros.hpp>
PLUGINLIB_EXPORT_CLASS(
  my_package::MyCost, curobo_core::planning::RolloutCostPlugin)
```
