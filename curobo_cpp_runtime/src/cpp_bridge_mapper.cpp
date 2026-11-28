// SPDX-License-Identifier: Apache-2.0
#include "cpp_bridge_impl.hpp"
#include "curobo_runtime/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace curobo_cpp_runtime
{

void CppBridge::configure_mapper(
  curobo_runtime::RobotHandle, const std::string & cfg_json)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("configure_mapper");
  // Headless benchmarks have no depth camera and explicitly do not want a
  // perception voxel layer in the collision world.
  if (std::getenv("CUROBO_DISABLE_NATIVE_MAPPER") != nullptr) {
    return;
  }
  // Reallocating the mapper must not race an in-flight depth/LiDAR capture.
  auto gpu_guard = curobo_runtime::Runtime::instance().barrier().exclusive();
  impl_->ensure_scene();

  impl_->mapper_cfg_json = cfg_json;
  const std::string mapper_dir = impl_->artifact_dir + "/mapper";
  if (!std::filesystem::is_regular_file(mapper_dir + "/mapper_aot_manifest.json")) {
    // Hybrid fallback: no native mapper artifact, keep the Python mapper and
    // force planning onto Python so the ESDF and planner share one scene.
    impl_->require_python("configure_mapper");
    impl_->python->configure_mapper(impl_->python_handle, cfg_json);
    impl_->mark_python_scene("configure_mapper");
    return;
  }

  auto state = std::make_unique<Impl::MapperState>();
  if (curobo_mapper_create(
      mapper_dir.c_str(), impl_->device_ordinal, &state->runtime) != 0)
  {
    fail("configure_mapper", curobo_mapper_last_error());
  }
  if (curobo_mapper_get_device_view(state->runtime, &state->view) != 0) {
    fail("configure_mapper", curobo_mapper_last_error());
  }

  int image_height = 0;
  int image_width = 0;
  if (curobo_mapper_config_int(state->runtime, "image_height", &image_height) != 0 ||
    curobo_mapper_config_int(state->runtime, "image_width", &image_width) != 0 ||
    image_height <= 0 || image_width <= 0)
  {
    fail("configure_mapper", "native mapper artifact has no image dimensions");
  }
  // depth_integrate() carries one camera per call, but the artifact fuses
  // `num_cameras` slots at once. The bridge stages each frame into its slot
  // and clears the others so a call integrates exactly one new image.
  if (curobo_mapper_config_int(state->runtime, "num_cameras", &state->image_cameras) != 0 ||
    state->image_cameras <= 0)
  {
    fail("configure_mapper", "native mapper artifact has no camera count");
  }
  state->image_height = image_height;
  state->image_width = image_width;
  int requested_height = 0;
  int requested_width = 0;
  try {
    const json::Value document = json::parse(cfg_json);
    requested_height = json_int(document, "image_height", 0);
    requested_width = json_int(document, "image_width", 0);
  } catch (const std::exception &) {
    // No parseable camera hint: the artifact dimensions remain authoritative.
  }
  if (requested_height > 0 && requested_width > 0 &&
    (requested_height != image_height || requested_width != image_width))
  {
    fail(
      "configure_mapper",
      "camera image is " + std::to_string(requested_width) + "x" +
      std::to_string(requested_height) + " but the native mapper artifact is " +
      std::to_string(image_width) + "x" + std::to_string(image_height) +
      "; re-export the mapper with the camera resolution");
  }
  const std::size_t pixels =
    static_cast<std::size_t>(image_height) * static_cast<std::size_t>(image_width);
  const std::size_t cameras = static_cast<std::size_t>(state->image_cameras);
  state->depth.allocate(cameras * pixels * sizeof(float));
  state->intrinsics.allocate(cameras * 9 * sizeof(float));
  state->camera_positions.allocate(cameras * 3 * sizeof(float));
  state->camera_quaternions.allocate(cameras * 4 * sizeof(float));
  // Safe defaults for slots that have not received a frame yet: zero depth
  // (below depth_min), zero intrinsics/position, identity quaternion.
  state->intrinsics.upload(std::vector<float>(cameras * 9, 0.0F));
  state->camera_positions.upload(std::vector<float>(cameras * 3, 0.0F));
  std::vector<float> identity_quaternions(cameras * 4, 0.0F);
  for (std::size_t i = 0; i < cameras; ++i) {
    identity_quaternions[i * 4] = 1.0F;
  }
  state->camera_quaternions.upload(identity_quaternions);
  // `rgb` is allocated on the first depth frame: this deployment has no RGB
  // source, so the black fallback is only needed once integration starts.
  double decay_factor = 1.0;
  double minimum_tsdf_weight = 0.1;
  double decay_half_life_s = 0.0;
  // Re-anchoring the box is an episode boundary, not a navigation step: the
  // default rebuilds the local map. The block-shift path is opt-in
  // ("anchor_mode": "follow" or "shift_on_reanchor": 1) and is only
  // appropriate while the robot is navigating, never while a grasp is planned.
  std::string anchor_mode = "fixed";
  bool shift_on_reanchor = false;
  try {
    const json::Value document = json::parse(cfg_json);
    decay_factor = json_double(document, "decay_factor", decay_factor);
    minimum_tsdf_weight = json_double(
      document, "minimum_tsdf_weight", minimum_tsdf_weight);
    decay_half_life_s = json_double(
      document, "decay_half_life_s", decay_half_life_s);
    anchor_mode = json_string(document, "anchor_mode", anchor_mode);
    shift_on_reanchor =
      json_int(document, "shift_on_reanchor", shift_on_reanchor ? 1 : 0) != 0;
  } catch (const std::exception &) {
  }
  shift_on_reanchor = shift_on_reanchor || anchor_mode == "follow";
  state->follow_mode = shift_on_reanchor;
  state->decay_half_life_s = decay_half_life_s;
  state->minimum_tsdf_weight = static_cast<float>(minimum_tsdf_weight);
  const float initial_decay = decay_half_life_s > 0.0 ?
    1.0F : static_cast<float>(decay_factor);
  if (curobo_mapper_set_tsdf_runtime_parameters(
      state->runtime, initial_decay, state->minimum_tsdf_weight) != 0)
  {
    fail("configure_mapper", curobo_mapper_last_error());
  }
  // Artifacts without LiDAR kernels simply leave these buffers unallocated.
  int lidar_sensors = 0;
  int lidar_height = 0;
  int lidar_width = 0;
  if (curobo_mapper_config_int(state->runtime, "lidar_num_sensors", &lidar_sensors) == 0 &&
    lidar_sensors > 0 &&
    curobo_mapper_config_int(state->runtime, "lidar_image_height", &lidar_height) == 0 &&
    curobo_mapper_config_int(state->runtime, "lidar_image_width", &lidar_width) == 0 &&
    lidar_height > 0 && lidar_width > 0)
  {
    state->lidar_sensors = lidar_sensors;
    state->lidar_image_height = lidar_height;
    state->lidar_image_width = lidar_width;
    const std::size_t count = static_cast<std::size_t>(lidar_sensors) *
      static_cast<std::size_t>(lidar_height) * static_cast<std::size_t>(lidar_width);
    state->lidar_range_images.allocate(count * sizeof(float));
    state->lidar_positions.allocate(
      static_cast<std::size_t>(lidar_sensors) * 3 * sizeof(float));
    state->lidar_quaternions.allocate(
      static_cast<std::size_t>(lidar_sensors) * 4 * sizeof(float));
    state->lidar_valid_range.allocate(
      static_cast<std::size_t>(lidar_sensors) * 2 * sizeof(float));
    state->lidar_elevation_range.allocate(
      static_cast<std::size_t>(lidar_sensors) * 2 * sizeof(float));
  }
  int requested_lidar_sensors = 0;
  try {
    const json::Value document = json::parse(cfg_json);
    requested_lidar_sensors = json_int(document, "lidar_num_sensors", 0);
  } catch (const std::exception &) {
    // The runtime hint is optional; the artifact remains authoritative.
  }
  if (requested_lidar_sensors > 0 && requested_lidar_sensors != lidar_sensors) {
    fail(
      "configure_mapper",
      "the node batches " + std::to_string(requested_lidar_sensors) +
      " lasers but the native mapper artifact was exported for " +
      std::to_string(lidar_sensors) +
      "; re-export the mapper with the matching lidar_num_sensors");
  }
  state->grid_center = {
    state->view.origin[0], state->view.origin[1], state->view.origin[2]};
  try {
    const json::Value document = json::parse(cfg_json);
    const json::Value * center = document.find("grid_center");
    if (center != nullptr && center->is_array() && center->as_array().size() >= 3) {
      for (std::size_t i = 0; i < 3; ++i) {
        state->grid_center[i] = center->as_array()[i].as_double(state->grid_center[i]);
      }
    }
  } catch (const std::exception &) {
    // No parseable centre: the artifact origin remains the box centre.
  }
  // Re-anchoring an existing mapper. This is the episode boundary: by default
  // the local map is rebuilt at the new centre (no stale voxels are carried
  // into the new extent). Only the explicit follow/navigation mode translates
  // the stored blocks by whole blocks, preserving their world positions.
  if (impl_->mapper != nullptr && impl_->mapper->runtime != nullptr &&
    impl_->mapper->image_height == state->image_height &&
    impl_->mapper->image_width == state->image_width &&
    impl_->mapper->image_cameras == state->image_cameras &&
    impl_->mapper->lidar_sensors == state->lidar_sensors)
  {
    auto & live = *impl_->mapper;
    const bool center_moved =
      state->grid_center[0] != live.grid_center[0] ||
      state->grid_center[1] != live.grid_center[1] ||
      state->grid_center[2] != live.grid_center[2];
    if (!shift_on_reanchor) {
      if (center_moved) {
        // Full re-anchor: the sensor poses are re-expressed relative to the
        // new centre, so keeping any stored block would leave stale voxels
        // outside the new extent. reset() also restores the static seed.
        if (curobo_mapper_reset(live.runtime, 0) != 0) {
          fail("configure_mapper", curobo_mapper_last_error());
        }
        cuda_check("configure_mapper", cudaDeviceSynchronize());
        live.grid_center = state->grid_center;
        // A rebuilt map starts a fresh decay clock: the first post-anchor frame
        // must not be pre-decayed by the time spent sweeping/re-anchoring.
        live.has_integrate_time = false;
        live.last_integrate_time = {};
        // Drop the previous collision field immediately: the Scene voxel layer
        // still contains the cleared voxels until the next esdf_refresh.
        impl_->update_native_voxel_grid();
      }
    } else if (center_moved) {
      const double block_m =
        static_cast<double>(live.view.block_size) * live.view.voxel_size;
      if (block_m > 0.0) {
        const int dx = static_cast<int>(std::llround(
          (state->grid_center[0] - live.grid_center[0]) / block_m));
        const int dy = static_cast<int>(std::llround(
          (state->grid_center[1] - live.grid_center[1]) / block_m));
        const int dz = static_cast<int>(std::llround(
          (state->grid_center[2] - live.grid_center[2]) / block_m));
        if (dx != 0 || dy != 0 || dz != 0) {
          if (curobo_mapper_shift_grid(live.runtime, dx, dy, dz, 0) != 0) {
            fail("configure_mapper", curobo_mapper_last_error());
          }
          cuda_check("configure_mapper", cudaDeviceSynchronize());
          live.grid_center[0] += static_cast<double>(dx) * block_m;
          live.grid_center[1] += static_cast<double>(dy) * block_m;
          live.grid_center[2] += static_cast<double>(dz) * block_m;
        }
      }
    }
    if (curobo_mapper_set_tsdf_runtime_parameters(
        live.runtime, initial_decay, state->minimum_tsdf_weight) != 0)
    {
      fail("configure_mapper", curobo_mapper_last_error());
    }
    live.decay_half_life_s = decay_half_life_s;
    live.minimum_tsdf_weight = state->minimum_tsdf_weight;
    live.follow_mode = shift_on_reanchor;
    if (impl_->scene != nullptr && live.voxel_added) {
      impl_->scene->scene().update_obstacle_pose(
        live.voxel_handle, impl_->mapper_grid_pose());
    }
    return;
  }
  // set_workspace / mapper-box anchoring rebuilds the mapper while the Scene
  // already owns the fixed-shape voxel layer. Reuse that handle and update it
  // in place; a second grid would exceed the artifact's max_voxel_grids.
  if (impl_->mapper != nullptr && impl_->mapper->voxel_added) {
    const auto & old_shape = impl_->mapper->view.esdf_shape;
    const auto & new_shape = state->view.esdf_shape;
    if (old_shape[0] != new_shape[0] || old_shape[1] != new_shape[1] ||
      old_shape[2] != new_shape[2] ||
      impl_->mapper->view.esdf_voxel_size != state->view.esdf_voxel_size)
    {
      fail(
        "configure_mapper",
        "the native mapper's ESDF layout changed; the Scene owns one voxel grid");
    }
    state->voxel_handle = impl_->mapper->voxel_handle;
    state->voxel_added = true;
    state->esdf_count = impl_->mapper->esdf_count;
    state->frame_position = impl_->mapper->frame_position;
    state->frame_quaternion = impl_->mapper->frame_quaternion;
  }
  impl_->mapper = std::move(state);
  if (impl_->scene != nullptr && impl_->mapper->voxel_added) {
    impl_->scene->scene().update_obstacle_pose(
      impl_->mapper->voxel_handle, impl_->mapper_grid_pose());
  }
}

void CppBridge::warmup_mapper(curobo_runtime::RobotHandle)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("warmup_mapper");
  if (std::getenv("CUROBO_DISABLE_NATIVE_MAPPER") != nullptr) {
    return;
  }
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    impl_->ensure_python_mapper("warmup_mapper");
    impl_->mark_python_scene("warmup_mapper");
    return;
  }
  cuda_check("warmup_mapper", cudaDeviceSynchronize());
  impl_->update_native_voxel_grid();
}

bool CppBridge::esdf_refresh(curobo_runtime::RobotHandle)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("esdf_refresh");
  if (std::getenv("CUROBO_DISABLE_NATIVE_MAPPER") != nullptr) {
    return true;
  }
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    impl_->ensure_python_mapper("esdf_refresh");
    const bool updated = impl_->python->esdf_refresh(impl_->python_handle);
    impl_->mark_python_scene("esdf_refresh");
    return updated;
  }
  cuda_check("esdf_refresh", cudaDeviceSynchronize());
  impl_->update_native_voxel_grid();
  return true;
}

bool CppBridge::world_push(curobo_runtime::RobotHandle)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("world_push");
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    impl_->ensure_python_mapper("world_push");
    return impl_->python->world_push(impl_->python_handle);
  }
  // The native Scene is the live collision world; there is no Python-style
  // copy step to push. esdf_refresh already updated the voxel layer in place.
  return true;
}

void CppBridge::set_esdf_pose(
  curobo_runtime::RobotHandle, const std::array<double, 3> & position,
  const std::array<double, 4> & quaternion_wxyz)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("set_esdf_pose");
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    return;
  }
  impl_->mapper->frame_position = position;
  impl_->mapper->frame_quaternion = quaternion_wxyz;
  if (impl_->mapper->voxel_added && impl_->scene != nullptr) {
    impl_->scene->scene().update_obstacle_pose(
      impl_->mapper->voxel_handle, impl_->mapper_grid_pose());
  }
}

void CppBridge::set_mapper_center(
  curobo_runtime::RobotHandle, const std::array<double, 3> & center)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("set_mapper_center");
  if (std::getenv("CUROBO_DISABLE_NATIVE_MAPPER") != nullptr) {
    return;
  }
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    return;
  }
  auto & mapper = *impl_->mapper;
  if (!mapper.follow_mode) {
    // Fixed episode anchor: translating the stored blocks here would move the
    // world under an in-flight grasp. Re-anchoring is an explicit
    // configure_mapper() call with a new grid_center, which rebuilds the map.
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(
        stderr,
        "[curobo_cpp_runtime] set_mapper_center ignored: mapper is in fixed "
        "episode-anchor mode (set mapper_anchor_mode=\"follow\" for navigation).\n");
    }
    return;
  }
  const double block_m =
    static_cast<double>(mapper.view.block_size) * mapper.view.voxel_size;
  if (!(block_m > 0.0)) {
    return;
  }
  const int dx = static_cast<int>(std::llround(
    (center[0] - mapper.grid_center[0]) / block_m));
  const int dy = static_cast<int>(std::llround(
    (center[1] - mapper.grid_center[1]) / block_m));
  const int dz = static_cast<int>(std::llround(
    (center[2] - mapper.grid_center[2]) / block_m));
  if (dx == 0 && dy == 0 && dz == 0) {
    return;
  }
  if (curobo_mapper_shift_grid(mapper.runtime, dx, dy, dz, 0) != 0) {
    fail("set_mapper_center", curobo_mapper_last_error());
  }
  cuda_check("set_mapper_center", cudaDeviceSynchronize());
  mapper.grid_center[0] += static_cast<double>(dx) * block_m;
  mapper.grid_center[1] += static_cast<double>(dy) * block_m;
  mapper.grid_center[2] += static_cast<double>(dz) * block_m;
  if (mapper.voxel_added && impl_->scene != nullptr) {
    impl_->scene->scene().update_obstacle_pose(
      mapper.voxel_handle, impl_->mapper_grid_pose());
  }
}

curobo_runtime::VoxelGrid CppBridge::voxel_grid(curobo_runtime::RobotHandle)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("voxel_grid");
  if (std::getenv("CUROBO_DISABLE_NATIVE_MAPPER") != nullptr) {
    return curobo_runtime::VoxelGrid{};
  }
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    impl_->ensure_python_mapper("voxel_grid");
    return impl_->python->voxel_grid(impl_->python_handle);
  }
  const int nx = impl_->mapper->view.esdf_shape[0];
  const int ny = impl_->mapper->view.esdf_shape[1];
  const int nz = impl_->mapper->view.esdf_shape[2];
  const std::size_t count =
    static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
    static_cast<std::size_t>(nz);
  curobo_runtime::VoxelGrid grid;
  grid.shape = {nx, ny, nz};
  grid.resolution = impl_->mapper->view.esdf_voxel_size;
  // The AOT mapper calls the grid centre `origin`; the ROS VoxelGrid message
  // publishes the minimum corner so the dense reconstruction covers the whole
  // box (the same convention the node uses for mapper_grid_center).
  const double half_x = 0.5 * nx * grid.resolution;
  const double half_y = 0.5 * ny * grid.resolution;
  const double half_z = 0.5 * nz * grid.resolution;
  // The layer pose includes the anchored grid-centre offset from the artifact
  // origin; grid_center alone drops it after a re-anchor.
  const auto layer_pose = impl_->mapper_grid_pose();
  grid.origin = {
    static_cast<double>(layer_pose.position[0]) - half_x,
    static_cast<double>(layer_pose.position[1]) - half_y,
    static_cast<double>(layer_pose.position[2]) - half_z};
  // Extracted voxel centres are in the mapper's local frame, whose centre is
  // the artifact origin (not the anchored grid centre).
  const double local_x = impl_->mapper->view.origin[0] - half_x;
  const double local_y = impl_->mapper->view.origin[1] - half_y;
  const double local_z = impl_->mapper->view.origin[2] - half_z;
  grid.data.resize(count, 0);
  // Report the planner's collision field, not a second mapper extraction: the
  // extraction can be newer than the uploaded layer (or shifted after a
  // re-anchor), which makes the display disagree with the planner.
  const std::size_t field_bytes = count * sizeof(__half);
  if (impl_->mapper->voxel_added &&
    impl_->mapper->esdf_field.bytes() == field_bytes)
  {
    std::vector<__half> field(count);
    cuda_check(
      "voxel_grid",
      cudaMemcpy(
        field.data(), impl_->mapper->esdf_field.get(), field_bytes,
        cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < count; ++i) {
      grid.data[i] = (__half2float(field[i]) <= 0.5F) ? 1 : 0;
    }
    return grid;
  }
  const int capacity = 1000000;
  DeviceBuffer centers;
  DeviceBuffer pools;
  DeviceBuffer counter;
  centers.allocate(static_cast<std::size_t>(capacity) * 3 * sizeof(float));
  pools.allocate(static_cast<std::size_t>(capacity) * sizeof(int32_t));
  counter.allocate(sizeof(int32_t));
  for (int attempt = 0; attempt < 2; ++attempt) {
    // Attempt 0: solid occupied volume (Python parity). Attempt 1: observed
    // surface band, used only if the AOT artifact's TSDF sign is inverted.
    const int surface_only = attempt == 0 ? 0 : 1;
    const float threshold = attempt == 0 ? 0.0F :
      static_cast<float>(0.5 * grid.resolution);
    int required = 0;
    int written = 0;
    const int rc = curobo_mapper_extract_occupied(
      impl_->mapper->runtime,
      reinterpret_cast<std::uint64_t>(centers.get()),
      reinterpret_cast<std::uint64_t>(pools.get()),
      reinterpret_cast<std::uint64_t>(counter.get()),
      capacity, surface_only, threshold, 0, &required, &written);
    if (rc != 0) {
      break;
    }
    int count_host = 0;
    cuda_check(
      "voxel_grid",
      cudaMemcpy(&count_host, counter.get(), sizeof(int32_t),
        cudaMemcpyDeviceToHost));
    if (count_host <= 0) {
      continue;
    }
    const int take = std::min(count_host, capacity);
    std::vector<float> center_host(static_cast<std::size_t>(take) * 3);
    cuda_check(
      "voxel_grid",
      cudaMemcpy(center_host.data(), centers.get(),
        center_host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < take; ++i) {
      const float x = center_host[static_cast<std::size_t>(i) * 3 + 0];
      const float y = center_host[static_cast<std::size_t>(i) * 3 + 1];
      const float z = center_host[static_cast<std::size_t>(i) * 3 + 2];
      const int ix = static_cast<int>(std::floor((x - local_x) / grid.resolution));
      const int iy = static_cast<int>(std::floor((y - local_y) / grid.resolution));
      const int iz = static_cast<int>(std::floor((z - local_z) / grid.resolution));
      if (ix >= 0 && ix < nx && iy >= 0 && iy < ny && iz >= 0 && iz < nz) {
        grid.data[(static_cast<std::size_t>(ix) * ny + iy) * nz + iz] = 1;
      }
    }
    break;
  }
  return grid;
}

int CppBridge::clear_voxel_map(curobo_runtime::RobotHandle)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("clear_voxel_map");
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    impl_->ensure_python_mapper("clear_voxel_map");
    const int cleared = impl_->python->clear_voxel_map(impl_->python_handle);
    impl_->mark_python_scene("clear_voxel_map");
    return cleared;
  }
  // Python parity: Mapper.clear_region() over the full extent clears the
  // DYNAMIC channel only. A reset() would also deallocate the blocks and drop
  // any static/LiDAR world content, which is not what
  // ObstacleManager::clear_dynamic_voxels() promises.
  int cleared = 0;
  if (curobo_mapper_clear_dynamic(impl_->mapper->runtime, 0, &cleared) != 0) {
    fail("clear_voxel_map", curobo_mapper_last_error());
  }
  cuda_check("clear_voxel_map", cudaDeviceSynchronize());
  impl_->update_native_voxel_grid();
  if (impl_->python && impl_->python_mapper_configured) {
    try {
      impl_->python->clear_voxel_map(impl_->python_handle);
    } catch (const std::exception &) {
    }
  }
  return cleared;
}

int CppBridge::clear_voxel_region(
  curobo_runtime::RobotHandle, const std::array<double, 3> & bounds_min,
  const std::array<double, 3> & bounds_max)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    impl_->ensure_python_mapper("clear_voxel_region");
    const int cleared = impl_->python->clear_voxel_region(
      impl_->python_handle, bounds_min, bounds_max);
    impl_->mark_python_scene("clear_voxel_region");
    return cleared;
  }
  unsupported("clear_voxel_region");
}

void CppBridge::depth_integrate(
  curobo_runtime::RobotHandle, int camera_index, const curobo_runtime::TensorF32 & depth,
  const curobo_runtime::TensorF32 & intrinsics,
  const std::array<double, 7> & camera_pose)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("depth_integrate");
  if (std::getenv("CUROBO_DISABLE_NATIVE_MAPPER") != nullptr) {
    return;
  }
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    impl_->ensure_python_mapper("depth_integrate");
    impl_->python->depth_integrate(
      impl_->python_handle, camera_index, depth, intrinsics, camera_pose);
    impl_->mark_python_scene("depth_integrate");
    return;
  }
  auto & mapper = *impl_->mapper;
  if (depth.shape.size() < 2) {
    fail("depth_integrate", "depth must have shape [H,W] or [1,H,W]");
  }
  const int height = static_cast<int>(depth.shape[depth.shape.size() - 2]);
  const int width = static_cast<int>(depth.shape[depth.shape.size() - 1]);
  if (height != mapper.image_height || width != mapper.image_width) {
    fail("depth_integrate", "depth image shape does not match the mapper artifact");
  }
  const std::size_t pixels =
    static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  if (depth.data.size() != pixels) {
    fail("depth_integrate", "depth image payload does not match its shape");
  }
  if (camera_index < 0 || camera_index >= mapper.image_cameras) {
    fail(
      "depth_integrate",
      "camera index " + std::to_string(camera_index) + " is outside the artifact's " +
      std::to_string(mapper.image_cameras) + " camera slots");
  }
  const std::size_t cameras = static_cast<std::size_t>(mapper.image_cameras);
  const std::size_t camera = static_cast<std::size_t>(camera_index);
  if (mapper.rgb.bytes() == 0) {
    mapper.rgb.allocate(cameras * pixels * 3 * sizeof(std::uint8_t));
    mapper.rgb.upload(std::vector<std::uint8_t>(cameras * pixels * 3, 0));
  }

  // The artifact fuses `cameras` images per call; stage this frame in its slot
  // and clear the others so they contribute no depth.
  cuda_check("depth_integrate", cudaMemset(mapper.depth.get(), 0, mapper.depth.bytes()));
  mapper.depth.upload_at(
    camera * pixels * sizeof(float), depth.data.data(), pixels * sizeof(float));

  std::array<float, 9> intrinsics_values{};
  for (std::size_t i = 0; i < intrinsics_values.size() && i < intrinsics.data.size(); ++i) {
    intrinsics_values[i] = intrinsics.data[i];
  }
  mapper.intrinsics.upload_at(
    camera * intrinsics_values.size() * sizeof(float), intrinsics_values.data(),
    intrinsics_values.size() * sizeof(float));

  std::array<float, 3> position{
    static_cast<float>(camera_pose[0] + mapper.view.origin[0] - mapper.grid_center[0]),
    static_cast<float>(camera_pose[1] + mapper.view.origin[1] - mapper.grid_center[1]),
    static_cast<float>(camera_pose[2] + mapper.view.origin[2] - mapper.grid_center[2])};
  std::array<float, 4> quaternion{
    static_cast<float>(camera_pose[3]),
    static_cast<float>(camera_pose[4]),
    static_cast<float>(camera_pose[5]),
    static_cast<float>(camera_pose[6])};
  mapper.camera_positions.upload_at(
    camera * position.size() * sizeof(float), position.data(),
    position.size() * sizeof(float));
  mapper.camera_quaternions.upload_at(
    camera * quaternion.size() * sizeof(float), quaternion.data(),
    quaternion.size() * sizeof(float));
  CuroboMapperFrame frame{};
  frame.depth_images = reinterpret_cast<std::uint64_t>(mapper.depth.get());
  frame.rgb_images = reinterpret_cast<std::uint64_t>(mapper.rgb.get());
  frame.intrinsics = reinterpret_cast<std::uint64_t>(mapper.intrinsics.get());
  frame.cam_positions =
    reinterpret_cast<std::uint64_t>(mapper.camera_positions.get());
  frame.cam_quaternions =
    reinterpret_cast<std::uint64_t>(mapper.camera_quaternions.get());
  frame.stream = 0;
  impl_->apply_native_time_decay(mapper);
  if (curobo_mapper_integrate(mapper.runtime, &frame) != 0) {
    fail("depth_integrate", curobo_mapper_last_error());
  }
}

void CppBridge::lidar_integrate(
  curobo_runtime::RobotHandle, const curobo_runtime::TensorF32 & range_image,
  const curobo_runtime::TensorF32 & poses, const curobo_runtime::TensorF32 & valid_range,
  const curobo_runtime::TensorF32 & elevation_range)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_initialized("lidar_integrate");
  if (std::getenv("CUROBO_DISABLE_NATIVE_MAPPER") != nullptr) {
    return;
  }
  if (impl_->mapper == nullptr || !impl_->native_scene_valid) {
    impl_->ensure_python_mapper("lidar_integrate");
    impl_->python->lidar_integrate(
      impl_->python_handle, range_image, poses, valid_range, elevation_range);
    impl_->mark_python_scene("lidar_integrate");
    return;
  }
  auto & mapper = *impl_->mapper;
  if (mapper.lidar_sensors <= 0) {
    // Dropping is better than switching the planner to Python mid-task.
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(
        stderr,
        "[curobo_cpp_runtime] mapper artifact has no LiDAR kernels; laser "
        "batches are ignored. Re-export it with lidar_num_sensors.\n");
    }
    return;
  }
  const int sensors = mapper.lidar_sensors;
  const int height = mapper.lidar_image_height;
  const int width = mapper.lidar_image_width;
  const std::size_t pixels =
    static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  if (pixels == 0 ||
    range_image.data.size() % pixels != 0 ||
    range_image.data.size() / pixels != static_cast<std::size_t>(sensors))
  {
    fail(
      "lidar_integrate",
      "range_image must hold exactly " + std::to_string(sensors) + " range images of " +
      std::to_string(width) + "x" + std::to_string(height) +
      " (the artifact's exported laser layout)");
  }
  if (poses.data.size() != static_cast<std::size_t>(sensors) * 7) {
    fail("lidar_integrate", "poses must have shape [num_lasers,7]");
  }
  if (valid_range.data.size() != static_cast<std::size_t>(sensors) * 2 ||
    elevation_range.data.size() != static_cast<std::size_t>(sensors) * 2)
  {
    fail("lidar_integrate", "valid_range and elevation_range must have shape [num_lasers,2]");
  }

  std::vector<float> positions(static_cast<std::size_t>(sensors) * 3);
  std::vector<float> quaternions(static_cast<std::size_t>(sensors) * 4);
  for (int i = 0; i < sensors; ++i) {
    const float * row = poses.data.data() + static_cast<std::size_t>(i) * 7;
    for (int j = 0; j < 3; ++j) {
      positions[static_cast<std::size_t>(i) * 3 + j] =
        row[j] + static_cast<float>(mapper.view.origin[j] - mapper.grid_center[j]);
    }
    for (int j = 0; j < 4; ++j) {
      quaternions[static_cast<std::size_t>(i) * 4 + j] = row[3 + j];
    }
  }
  mapper.lidar_range_images.upload(range_image.data);
  mapper.lidar_positions.upload(positions);
  mapper.lidar_quaternions.upload(quaternions);
  mapper.lidar_valid_range.upload(valid_range.data);
  mapper.lidar_elevation_range.upload(elevation_range.data);

  CuroboMapperLidarFrame frame{};
  frame.range_images =
    reinterpret_cast<std::uint64_t>(mapper.lidar_range_images.get());
  frame.positions = reinterpret_cast<std::uint64_t>(mapper.lidar_positions.get());
  frame.quaternions =
    reinterpret_cast<std::uint64_t>(mapper.lidar_quaternions.get());
  frame.valid_range = reinterpret_cast<std::uint64_t>(mapper.lidar_valid_range.get());
  frame.elevation_range =
    reinterpret_cast<std::uint64_t>(mapper.lidar_elevation_range.get());
  frame.num_sensors = sensors;
  frame.stream = 0;
  impl_->apply_native_time_decay(mapper);
  if (curobo_mapper_integrate_lidar(mapper.runtime, &frame) != 0) {
    fail("lidar_integrate", curobo_mapper_last_error());
  }
}

curobo_runtime::TensorF32 CppBridge::robot_segment(
  curobo_runtime::RobotHandle, const curobo_runtime::TensorF32 & depth,
  const curobo_runtime::TensorF32 & intrinsics_meta,
  const std::array<double, 7> & cam_pose, const std::vector<float> & q,
  const std::string & masks_json)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_python("robot_segment");
  return impl_->python->robot_segment(
    impl_->python_handle, depth, intrinsics_meta, cam_pose, q, masks_json);
}
}  // namespace curobo_cpp_runtime
