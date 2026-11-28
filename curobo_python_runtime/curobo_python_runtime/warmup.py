#!/usr/bin/env python3
"""Build-time kernel warmup for the Python cuRobo runtime.

The native artifact export only compiles the mapper AOT kernels. The Python
runtime (``curobo_runtime:=python``, used where a per-request base window must
be applied) JIT-compiles the planner's Warp modules on first
use - ``_lm_step_template`` alone took 35 s in a live container - and the Python
mapper's kernels likewise. That is build work, not runtime work: build the robot
model, the planner, the mapper (depth + lidar), the robot-segmentation mask and
a voxel world here once, so the shipped Warp/Triton/torch caches turn every
runtime "compiled" into a "cached" load.

Run it at image build time with the cache environment the runtime image sets::

    python3 -m curobo_python_runtime.warmup \\
        --robot-config <robot.curobo.yaml> \\
        --descriptor <robots/robot.yaml> \\
        --urdf <robot.urdf>

It is intentionally fatal: an image that cannot warm every kernel here would
compile inside the live node, so the build must fail instead.
"""
import argparse
import json


def _continuous_joints(descriptor_path: str) -> list:
    import yaml

    with open(descriptor_path) as handle:
        data = yaml.safe_load(handle) or {}
    return [str(name) for name in (data.get("continuous_joints") or [])]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-config", required=True)
    parser.add_argument("--descriptor", required=True)
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--image-width", type=int, default=800)
    parser.add_argument("--image-height", type=int, default=600)
    args = parser.parse_args(argv)

    from . import (
        configure_mapper,
        depth_integrate,
        esdf_refresh,
        init,
        joint_limits,
        motion_planner_build,
        prepare_solve_mode,
        robot_model_build,
        robot_segment,
        warmup_mapper,
        world_push,
    )

    handle = init({})

    # 1. Robot model (the same JSON moveit_curobo.launch.py passes).
    robot_model_build(
        handle,
        json.dumps(
            {
                "robot_config_file": args.robot_config,
                "urdf_path": args.urdf,
                "asset_root_path": "",
                "load_dynamics": False,
                "seg_distance_threshold": 0.05,
                "seg_mask_margin": 0.0,
                "continuous_joints": _continuous_joints(args.descriptor),
            }
        ),
    )
    print("warmup: robot model built", flush=True)

    # 2. Planner FIRST (the scene/solvers must exist before the mapper can push
    #    an ESDF into them), then the mapper, then the voxel-collision warmup.
    #    Same attempt budget as the launch (2 / graph from 1).
    voxel_size = 0.02
    margin = 2.0 * voxel_size
    planner_cfg = {
        # MUST match the runtime's launch values. torch.compile's inductor FX
        # graph cache is keyed by the graph, which bakes in static tensor
        # shapes: warming with a different seed batch (e.g. 8/2) misses the
        # cache at runtime and the node recompiles cat_sum for ~45 s.
        "num_ik_seeds": 30,
        "num_trajopt_seeds": 4,
        "use_cuda_graph": True,
        "collision_activation_distance": 0.005,
        "interpolation_dt": 0.025,
        "max_batch_size": 1,
        "max_goalset": 1,
        "max_attempts": 2,
        "enable_graph_attempt": 1,
        "rrt_max_iterations": 256,
        "rrt_max_nodes_per_tree": 20000,
        "obstacle_collision_mode": "cuboid",
        "collision_cache": {
            "cuboid": 20,
            "mesh": 0,
            "voxel": {
                "layers": 1,
                "dims": [3.5 + margin, 3.5 + margin, 1.5 + margin],
                "voxel_size": voxel_size,
            },
        },
    }

    try:
        motion_planner_build(handle, json.dumps(planner_cfg))
    except Exception as exc:  # noqa: BLE001 - fatal: the image must ship kernels
        # cuRobo's MotionPlanner.warmup() also warms the RRT graph planner with
        # a large batch. On a build host whose GPU is shared with a running
        # robot stack that raises CUDA OOM. Do NOT fall back to a partial
        # warmup: the graph kernels would then compile inside the live planner.
        raise RuntimeError(
            "planner kernel warmup failed "
            f"({exc!r}). The GPU must be free for the build: stop the robot stack "
            "(or any other CUDA workload) and rebuild - the image is not allowed "
            "to compile kernels at runtime.") from exc
    print("warmup: planner built (pose + cspace warmed)", flush=True)

    # 3. Mapper exactly as the node configures it (800x600 camera, three planar
    #    lasers batched into ONE 1x720 range image, runtime decay). The lidar
    #    count is what lets the integrator accept the laser batch at all.
    configure_mapper(
        handle,
        json.dumps(
            {
                "extent_xyz": [3.5, 3.5, 1.5],
                "grid_center": [0.0, 0.0, 0.5],
                "voxel_size": 0.02,
                "esdf_voxel_size": 0.02,
                "image_width": args.image_width,
                "image_height": args.image_height,
                "depth_min": 0.1,
                "depth_max": 5.0,
                "truncation_distance": 0.04,
                "minimum_tsdf_weight": 0.1,
                "block_size": 8,
                "seeding_method": "gather",
                "max_support_pixels_per_block_camera": 8,
                "decay_factor": 1.0,
                "decay_half_life_s": 0.7,
                "lidar_num_sensors": 3,
                "lidar_image_height": 1,
                "lidar_image_width": 720,
            }
        ),
    )
    warmup_mapper(handle)
    print("warmup: mapper kernels loaded (depth + lidar + decay)", flush=True)

    # 4. Robot-segmentation mask kernel (`wp_robot_mask`), which the runtime
    #    loads on the first masked depth frame.
    try:
        import numpy as np

        limits = joint_limits(handle)
        positions = limits["positions"]
        q = [
            0.5 * (float(low) + float(high))
            for low, high in zip(positions[0], positions[1])
        ]
        depth = np.full(
            (args.image_height, args.image_width), 1.0, dtype="float32")
        robot_segment(
            handle, depth, [721.62, 721.62, 400.0, 300.0],
            [0.5, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], q, "[]")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"robot-segmentation warmup failed ({exc!r}); refusing to build an "
            "image that would compile the mask kernel on the fly") from exc
    print("warmup: robot segmentation kernel loaded", flush=True)

    # 5. Push a real voxel grid into the scene and re-warm the solves, so the
    #    voxel collision kernel variants compile too (the runtime plans against
    #    the mapper ESDF; an empty scene only warms the cuboid variants).
    try:
        import numpy as np

        depth = np.full(
            (args.image_height, args.image_width), 0.8, dtype="float32")
        intrinsics = [
            [float(args.image_width), 0.0, args.image_width / 2.0],
            [0.0, float(args.image_height), args.image_height / 2.0],
            [0.0, 0.0, 1.0],
        ]
        camera = [0.5, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]
        depth_integrate(handle, depth, intrinsics, camera)
        esdf_refresh(handle)
        world_push(handle)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"voxel-world warmup failed ({exc!r}); refusing to build an image "
            "that would compile the voxel collision kernels on the fly") from exc
    for mode in ("pose", "cspace"):
        prepare_solve_mode(handle, mode)
        print(f"warmup: solve mode {mode} prepared (voxel world)", flush=True)

    print("CUROBO_PLANNER_WARMUP_OK", flush=True)


if __name__ == "__main__":
    main()
