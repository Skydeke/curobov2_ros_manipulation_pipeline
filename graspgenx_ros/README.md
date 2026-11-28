# graspgenx_ros

Drop-in `grasp_pose_detection_interfaces/srv/GenerateGrasps` backed by
GraspGenX. The node is an `rclcpp` component and uses the CPython interpreter
owned by the cuRobo `PyBridge`; it never creates an interpreter or a CUDA
context.

## Topics

The component owns all grasp visualisation; the orchestrator publishes none.

| Topic | Content |
|---|---|
| `~/hand` | Gripper model at the grasp frame origin (`hand_frame`), GPD parity |
| `~/grasps` | `GraspArray` of predicted poses (same message as GPD) |
| `~/markers` | `MarkerArray` preview: at most `candidate_marker_limit` candidate hands |
| `~/grasp`, `~/pre_grasp`, `~/retreat_grasp` | First predicted pose, PoseStamped (GPD parity) |
| `~/generate_grasps` (service) | `grasp_pose_detection_interfaces/srv/GenerateGrasps` |

`~/hand` is the gripper model in the live `hand_frame`; `~/grasps` is the pose
array. When `hand_pad_frames` is set, the live hand is redrawn from the two
measured pad-link origins on every tick, so the drawn jaw follows the real
opening and four-bar advance. `~/markers` caps the candidate preview to
`candidate_marker_limit` hands in planner order; `~/grasps` and the service
response always keep the full ranked pool. A new or empty request publishes an
empty `GraspArray`, so consumers
never keep the previous object's grasps. Marker stamps are zero by default,
which
means "latest transform" to tf2/RViz. A component loaded into a
`component_container_mt` does not inherit the container's `use_sim_time`
parameter; zero stamps keep the markers visible in both sim and hardware.
Set `marker_use_latest_stamp: false` to use the node clock instead.

## GPU budget

All AI/ROS nodes share one 8 GB GPU. Consequences:

- Load this component only when the GraspGenX backend is selected.
- GPD may stay resident as the object-segmentation publisher, but call only one
  `generate_grasps` service (GPD's or this one), never both in one task.
- Point `objects_topic` at the publisher (e.g.
  `/perception/grasp_pose_detection/objects`).
- Keep `num_grasps`, `obb_grasps` and `max_candidates` configurable; measure
  against the shared budget before raising them.
- Prefer `warmup:=true` in the launch so the model and kernels are loaded once
  at startup, not inside the first task.
- Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the container.
- A Python/CUDA error is returned as `success=false`; it must not kill the
  container.

## Data flow

`ObjectArray` (`~/objects`, reliable; optionally transient-local) ->
`object_index` selection -> GraspGenX -> `Grasp[]`. The per-object cloud must
already be in `frame_id` (e.g. `base_link`); the component rejects a mismatched
frame instead of relabelling it. An empty frame id is treated as `frame_id`.

If the selected object has no cloud (or only NaNs), the component crops the
configured `cloud_topic` with the object's OBB. An empty OBB, a cloud in another
frame, or a missing scene cloud is reported in `response.message`; the reason is
never silently converted into a wrong-frame grasp.

The component subscribes to `objects` with **reliable/volatile** durability by
default. That is compatible with both a volatile and a transient-local GPD
publisher; requesting transient-local (the old behaviour) is incompatible with
a volatile publisher and silently receives nothing. Set
`objects_transient_local: true` when loading the component into a pipeline that
already published its objects.

## Grasp frame and gripper geometry

GraspGenX poses are canonical gripper-base poses (`+Z` approach, `+X` close,
origin at the gripper base). `grasp_to_tool` maps them to the arm tool frame:

```text
grasp     = T_grasp @ grasp_to_tool
pre_grasp = grasp @ Trans(-pre_grasp_dist, 0, 0)
retreat   = grasp @ Trans(retreat_axis * retreat_dist)
```

`pre_grasp_dist`, `retreat_axis` and `retreat_dist` are in the arm tool frame
(`+X` = approach, `-X` = retrace the approach). The transform is validated at
startup: a non-rigid matrix or a non-unit bottom row is rejected instead of
silently scaling every grasp.

The component asks the loaded Python backend for the gripper asset's
`sweep_volume` and uses those extents/offset for the jaw inlier test and the
plane check. The 12 YAML `sweep_*` values are the fallback for the
sweep-volume path (`gripper_name: ""`) and for a backend that cannot answer.
This removes the second, silently divergent copy of the fingers that made grasps
close past the object.

## Candidate filtering

For every candidate:

1. **Support plane.** The open jaw volume and the gripper base must be above
   `object_bottom + min_distance_to_plane`. A top-down grasp is backed off
   along its own approach (fingers stay on the object; the grasp becomes
   shallower). A side grasp is **rejected**, never translated upwards: lifting a
   side grasp by world Z moves the fingers off the object, which is the
   "side grasps always miss" failure. `plane_clamp_min_approach_z` (default
   `0.5`) is the minimum world-Z component of the approach for the translation
   branch; shallower approaches are rejected if they intersect the plane.
2. **Jaw inliers.** At least `max(15, points/50)` object points must lie in the
   actual open sweep volume (`depth_min = offset_z - extent_z/2`, **not** zero),
   on both sides of the close axis, within `jaw_center_tolerance`. The measured
   width becomes `grasp_width`. If nothing passes, the service returns zero
   grasps with the counts in `message`; set `require_jaw_inliers: false` only to
   keep plane-valid candidates for a known-bad calibration.

The request cap (`num_grasps_selected`, then `max_candidates`) is applied
**after** ranking. Candidates are returned in planner order: steepest
descending approach first (tool `+X` world-Z ascending), then score.
`~/grasps` preserves that order exactly, like GPD's `GraspArray`.

## Main parameters

| Parameter | Meaning |
|---|---|
| `checkpoint_dir` | Root containing `gen/` and `dis/` (or `gen/` with sibling `dis/`) |
| `gripper_name`, `gripper_assets_dir` | Named gripper description; empty name switches to sweep-volume params. `gripper_assets_dir` is the root that contains `x_grippers/` and `proc_grippers/`, not `x_grippers` itself |
| `sweep_extents_open/offset_open/extents_mid/offset_mid` | Fallback 3+3+3+3 values in the canonical grasp frame |
| `gripper_type`, `fingertip_depth` | `0/1/2` = parallel/revolute 2f/3f; base-to-tip for the sweep-volume path |
| `grasp_to_tool` | 16 row-major values, tool pose in the grasp frame |
| `retreat_axis` | 3 values in the tool frame, default `[-1,0,0]` (retrace the approach) |
| `planner`, `score_threshold`, `num_grasps`, `obb_grasps` | GraspGenX sampling |
| `max_candidates` | 0 = keep the request's `num_grasps_selected`; >0 = hard cap |
| `candidate_marker_limit` | Preview cap for `~/markers` in planner order; 0/negative = all. Never truncates `~/grasps` |
| `hand_pad_frames` | Optional `[first, second]` pad-link frames for live jaw measurement; empty = configured open width |
| `hand_closing_axis` | Tool-frame axis along which the measured pads separate, default `[0,1,0]` |
| `objects_topic` | Default `objects`; relative names resolve under the node |
| `objects_transient_local` | Default `false`; set for a late-loaded component |
| `frame_id` | Cloud and output frame, default `base_link` |
| `plane_clamp_min_approach_z` | Default `0.5`; see the plane rule above |
| `require_jaw_inliers`, `jaw_center_tolerance` | Jaw inlier policy |
| `marker_use_latest_stamp` | Default `true` (zero marker stamps, latest TF) |
| `filter_collisions`, `collision_threshold`, `gripper_colmesh` | Scene collision filter; the mesh is loaded once, not per inference |
| `collision_batch_size` | 0 = auto-size the cdist chunk (bounded GPU memory); >0 pins it |
| `warmup` | Load the model and run one synthetic inference at startup |

The service request's `pre_grasp_dist`, `retreat_dist` and
`num_grasps_selected` are honored when positive. `min_distance_to_plane` is
honored as an offset of the support plane (0 and negative values included; only
NaN/inf is ignored). `sample_cloud_from_obb`, `disable_top_grasp`,
`approach_direction` and `thresh_deg` have no GraspGenX equivalent and are
ignored.

## Tests

```bash
colcon test --packages-select graspgenx_ros
```

`test/test_grasp_geometry.cpp` covers the rigid-transform check, the
GraspGenX/GPD axis mapping, the jaw depth window, the three plane decisions
(top-down translation, vertical-close side grasp rejection, bottom-grasp
rejection), a side grasp within 60 deg of horizontal at object mid-height
(kept, never lifted), a side grasp whose open jaw would enter the plane
(rejected at its predicted pose, never translated), tilted top-down backing
off along its own approach, and pre-grasp/retreat rebuilt from the corrected
pose.

`test/test_grasp_markers.cpp` covers the GPD-parity hand model: four cubes in
`hand_frame`, correct tool-pose offsets, the opening capped at the real
gripper stroke, and the candidate preview cap with unique marker ids.
`test_grasp_geometry.cpp` also covers the live pad measurement from two
pad-centre transforms (jaw gap, approach offset, axis normalisation).
