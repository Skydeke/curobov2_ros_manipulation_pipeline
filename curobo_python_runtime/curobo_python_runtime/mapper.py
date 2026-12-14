# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""curobo_python_runtime - the ONLY place cuRobo/torch are called (design section 6). ROS-free module with plain functions. C++ holds opaque integer handles into the
registry below; no torch tensor, no CUDA pointer and no cuRobo object crosses the
boundary."""

from __future__ import annotations

from typing import Dict, Optional

MAPPER_DEFAULTS = {
    "extent_xyz": (2.56, 2.56, 2.56),
    "voxel_size": 0.02,
    "esdf_voxel_size": 0.05,
    "grid_center": (0.0, 0.0, 0.0),
    "image_height": 720,
    "image_width": 1280,
    "depth_min": 0.1,
    "depth_max": 5.0,
    "truncation_distance": 0.04,
    "minimum_tsdf_weight": 0.1,
    "block_size": 8,
    "seeding_method": "gather",
    "max_support_pixels_per_block_camera": 8,
    "decay_factor": 1.0,
}
def configure_mapper(handle: int, cfg_json: str) -> None:
    """Build the Mapper (PORT: obstacle_manager._build_mapper)."""
    import json

    entry = _REGISTRY[handle]
    cfg = dict(MAPPER_DEFAULTS)
    cfg.update(json.loads(cfg_json) if cfg_json else {})
    entry["mapper_cfg"] = cfg
    entry["mapper"] = None   # built lazily on first use
def _mapper(entry):
    mapper = entry.get("mapper")
    if mapper is None:
        import torch
        from curobo.perception import Mapper, MapperCfg

        cfg = entry.get("mapper_cfg") or dict(MAPPER_DEFAULTS)
        entry["mapper_cfg"] = cfg
        # Decay is applied by the integrator once PER INTEGRATE. Converting a
        # wall-clock half-life with a nominal "total frame rate" only works if
        # the mapper really integrates at that rate: cameras are throttled, the
        # laser batch waits for every scanner, and a busy perception lane drops
        # frames. So when a half-life is configured, leave the mapper's built-in
        # factor inert (1.0) and let _apply_time_decay set the per-integrate
        # factor from ELAPSED TIME instead.
        half_life_s = float(cfg.get("decay_half_life_s", 0.0) or 0.0)
        entry["decay_half_life_s"] = half_life_s
        decay_factor = 1.0 if half_life_s > 0.0 else cfg["decay_factor"]
        # The mapper must be told how many lidar sensors arrive per observation
        # (the laser context batches every configured scan into ONE range
        # image). Without this the integrator's `lidar_num_sensors` stays 0 and
        # `integrate(LidarObservation)` rejects the batch with
        # "Expected lidar_num_sensors=0, got range_image batch dim N" - i.e.
        # laser returns never reach the ESDF at all.
        lidar_sensors = int(cfg.get("lidar_num_sensors", 0) or 0)
        lidar_kwargs = {}
        if lidar_sensors > 0:
            lidar_kwargs = {
                "lidar_num_sensors": lidar_sensors,
                "lidar_image_height": int(cfg.get("lidar_image_height") or 1),
                "lidar_image_width": int(cfg.get("lidar_image_width") or 720),
            }
        mapper = Mapper(MapperCfg(
            extent_meters_xyz=tuple(cfg["extent_xyz"]),
            extent_esdf_meters_xyz=tuple(cfg["extent_xyz"]),
            voxel_size=cfg["voxel_size"],
            esdf_voxel_size=cfg["esdf_voxel_size"],
            grid_center=torch.tensor(cfg["grid_center"], dtype=torch.float32),
            image_height=cfg["image_height"],
            image_width=cfg["image_width"],
            depth_minimum_distance=cfg["depth_min"],
            depth_maximum_distance=cfg["depth_max"],
            truncation_distance=cfg["truncation_distance"],
            minimum_tsdf_weight=cfg["minimum_tsdf_weight"],
            block_size=cfg["block_size"],
            seeding_method=cfg["seeding_method"],
            max_support_pixels_per_block_camera=cfg["max_support_pixels_per_block_camera"],
            decay_factor=decay_factor,
            num_cameras=1,
            **lidar_kwargs,
        ))
        entry["mapper"] = mapper
    return mapper


def _apply_time_decay(entry) -> None:
    """Set the mapper's per-integrate weight decay from elapsed wall time.

    The integrator multiplies every voxel's weight by `config.time_decay` once
    per integrate. Deriving that factor from a NOMINAL total frame rate (cameras
    10 Hz + lasers 40 Hz) is wrong in practice: cameras are throttled, the laser
    batch waits for all scanners and drops when the perception lane is busy. The
    configured `decay_half_life_s` is therefore converted with the actual time
    since the previous integrate, which gives the intended wall-clock half-life
    at any frame rate.
    """
    import time

    half_life = float(entry.get("decay_half_life_s", 0.0) or 0.0)
    if half_life <= 0.0:
        return
    integrator = getattr(_mapper(entry), "integrator", None)
    config = getattr(integrator, "config", None)
    if config is None:
        return
    now = time.monotonic()
    last = entry.get("_decay_last_wall")
    entry["_decay_last_wall"] = now
    if last is None:
        # First frame: nothing to decay yet.
        config.time_decay = 1.0
        return
    # Cap a long stall (paused sim, planner blocked) so one integrate cannot
    # wipe the map; two half-lives is already ~25 % weight.
    dt = min(max(0.0, now - last), 2.0 * half_life)
    config.time_decay = 0.5 ** (dt / half_life)
def _inspect_esdf(entry, vg) -> bool:
    """PORT: obstacle_manager._inspect_esdf - reject a DEFINITELY corrupt ESDF
    (non-finite values, or a voxel count beyond the configured grid) before it
    reaches the collision kernels; such a grid makes the kernel read out of
    bounds (GPU illegal access). A merely saturated grid is allowed through.
    """
    import numpy as np
    import torch

    try:
        ft = getattr(vg, "feature_tensor", None)
        if ft is None or ft.numel() == 0:
            return True
        n = int(ft.numel())
        if int((~torch.isfinite(ft)).sum().item()) > 0:
            print(
                f"[curobo_python_runtime] perception ESDF has non-finite values "
                f"({n} voxels) - rejecting to avoid a collision-kernel crash",
                flush=True)
            return False
        cfg = entry.get("mapper_cfg") or dict(MAPPER_DEFAULTS)
        vsize = float(getattr(vg, "voxel_size", 0.0)) or cfg["esdf_voxel_size"]
        expected = int(np.prod(np.ceil(
            np.asarray(cfg["extent_xyz"], dtype=np.float64) / vsize)))
        if expected and n > int(expected * 1.01) + 1:
            print(
                f"[curobo_python_runtime] perception ESDF voxel count {n} exceeds "
                f"expected {expected} (voxel_size={vsize}) - rejecting",
                flush=True)
            return False
        return True
    except Exception:
        return True
def esdf_refresh(handle: int) -> bool:
    """PORT: obstacle_manager.refresh_esdf - compute the ESDF and push it into
    the scene's voxel layer. False when the mapper produced nothing."""
    entry = _REGISTRY[handle]
    mapper = _mapper(entry)
    try:
        voxel_grid_result = mapper.compute_esdf()
    except Exception:
        return False
    if voxel_grid_result is None:
        return False
    if not _inspect_esdf(entry, voxel_grid_result):
        return False
    scene = entry.get("scene")
    if scene is None:
        # Defensive: never drop a successfully computed ESDF for lack of a scene
        # (see motion_planner_build - the entry owns a live scene from build on).
        from curobo.scene import Scene

        scene = Scene()
        entry["scene"] = scene
    scene.voxel = [voxel_grid_result]
    entry["scene_collision"] = None
    return True
def clear_voxel_map(handle: int) -> int:
    """PORT: obstacle_manager.clear_dynamic_voxels - clear the full mapper extent."""
    import numpy as np
    import torch

    entry = _REGISTRY[handle]
    cfg = entry.get("mapper_cfg") or dict(MAPPER_DEFAULTS)
    center = np.asarray(cfg["grid_center"], dtype=np.float32)
    half = np.asarray(cfg["extent_xyz"], dtype=np.float32) / 2.0
    mapper = _mapper(entry)
    cleared = mapper.clear_region(
        torch.from_numpy(center - half), torch.from_numpy(center + half))
    return int(cleared) if cleared is not None else 0
def clear_voxel_region(handle: int, bounds_min, bounds_max) -> int:
    """PORT: obstacle_manager.clear_voxel_region."""
    import numpy as np
    import torch

    entry = _REGISTRY[handle]
    mapper = _mapper(entry)
    cleared = mapper.clear_region(
        torch.as_tensor(np.asarray(bounds_min, dtype=np.float32)),
        torch.as_tensor(np.asarray(bounds_max, dtype=np.float32)))
    return int(cleared) if cleared is not None else 0
def voxel_grid(handle: int) -> dict:
    """PORT: obstacle_manager._compute_dense_voxel_grid - dense occupied grid.

    Perception (mapper) voxels only. Analytic scene primitives are collision-
    checked analytically and visualized as primitive markers, not rasterized
    here; a voxel approximation of a rotated cuboid would be thin/misplaced.
    """
    import numpy as np

    entry = _REGISTRY[handle]
    cfg = entry.get("mapper_cfg") or dict(MAPPER_DEFAULTS)
    mapper = _mapper(entry)
    extent = np.asarray(cfg["extent_xyz"], dtype=np.float64)
    vsize = float(cfg["esdf_voxel_size"])
    center = np.asarray(cfg["grid_center"], dtype=np.float64)
    shape = tuple(int(np.ceil(e / vsize)) for e in extent)
    origin = center - extent / 2.0
    grid = None
    try:
        import torch

        occupied = mapper.integrator.extract_occupied_voxels(surface_only=False)
        if occupied is not None and occupied.centers.numel() > 0:
            # Bin on the GPU and copy back only the dense uint8 grid (~140 kB)
            # instead of N x 3 float centres plus a numpy floor/mask pass.
            c = occupied.centers.detach()
            o = torch.tensor(origin, dtype=c.dtype, device=c.device)
            idx = torch.floor((c - o) / vsize).long()
            lim = torch.tensor(shape, dtype=torch.long, device=c.device)
            ok = ((idx >= 0) & (idx < lim)).all(dim=1)
            idx = idx[ok]
            g = torch.zeros(shape, dtype=torch.uint8, device=c.device)
            g[idx[:, 0], idx[:, 1], idx[:, 2]] = 1
            grid = g.cpu().numpy()
    except Exception:
        grid = None
    if grid is None:
        grid = np.zeros(shape, dtype=np.uint8)
    # Analytic primitives (AddObject obstacles) are intentionally NOT rasterized
    # into this dense grid. The solvers collide with them analytically; a voxel
    # approximation of a (possibly rotated) cuboid is axis-aligned/thin and
    # misrepresents the real obstacle. They are visualized as primitive markers
    # instead (see the scene_obstacles / collision_spheres marker topics).
    return {
        "shape": list(shape),
        "data": grid.reshape(-1),
        "resolution": vsize,
        "origin": origin.tolist(),
    }
def warmup_mapper(handle: int, iterations: int = 2) -> None:
    """Force the Mapper's Warp kernels to compile AND LOAD now. Warp JIT-compiles one module per kernel specialization and loads it lazily
    with ``cuModuleLoadData``. A load that happens while the plan lane is
    capturing/replaying a CUDA graph fails with
    ``Warp CUDA error 716: misaligned address (wp_cuda_load_module)`` and poisons
    the CUDA context - the ``recycle_empty_blocks_kernel_bsN_<hash>`` failure
    seen during depth integration."""
    import numpy as np

    entry = _REGISTRY[handle]
    cfg = entry.get("mapper_cfg") or dict(MAPPER_DEFAULTS)
    h = int(cfg.get("image_height", 600))
    w = int(cfg.get("image_width", 800))
    depth = np.full((h, w), 0.8, dtype="float32")
    intr = [[float(w), 0.0, w / 2.0], [0.0, float(h), h / 2.0], [0.0, 0.0, 1.0]]
    cam = [0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    for _ in range(int(iterations)):
        try:
            depth_integrate(handle, depth, intr, cam)
        except Exception as exc:
            raise RuntimeError(
                f"mapper depth warmup failed ({exc!r}); refusing to build an image "
                "that would compile the mapper kernels on the fly") from exc
    # The lidar path has its own Warp modules (range-image projection +
    # integrate). Warming only depth left them to load lazily on the FIRST laser
    # batch, which runs on the perception lane and can coincide with a plan's
    # CUDA-graph capture - the same "misaligned address" context poison the
    # depth wakeup exists to avoid. A synthetic planar scan loads them now.
    # The batch must be EXACTLY `lidar_num_sensors`: the integrator rejects any
    # other leading dimension ("Expected lidar_num_sensors=N, got batch dim M").
    # With the default 0 (no laser topics) there is no lidar kernel to warm and
    # a synthetic one-lane scan would be rejected.
    n = int(cfg.get("lidar_num_sensors", 0) or 0)
    if n > 0:
        lidar_h = int(cfg.get("lidar_image_height") or 1)
        lidar_w = int(cfg.get("lidar_image_width") or 720)
        range_image = np.full((n, lidar_h, lidar_w), 2.0, dtype="float32")
        poses = np.tile(
            np.array([[0.3, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]], dtype="float32"), (n, 1))
        valid = np.tile(np.array([[0.1, 10.0]], dtype="float32"), (n, 1))
        elevation = np.tile(np.array([[0.0, 0.0]], dtype="float32"), (n, 1))
        try:
            lidar_integrate(handle, range_image, poses, valid, elevation)
        except Exception as exc:
            raise RuntimeError(
                f"mapper lidar warmup failed ({exc!r}); refusing to build an image "
                "that would compile the laser kernels on the fly") from exc
    try:
        clear_voxel_map(handle)
        esdf_refresh(handle)
    except Exception:
        pass

from .runtime import _REGISTRY
from .voxel import depth_integrate, lidar_integrate
