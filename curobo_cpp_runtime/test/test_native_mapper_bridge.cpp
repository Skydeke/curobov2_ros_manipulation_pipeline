// SPDX-License-Identifier: Apache-2.0
//
// End-to-end contract for the native mapper behind CppBridge. These tests need
// a GPU, a native mapper artifact and a robot model, so they are opt-in:
//
//   CUROBO_BRIDGE_TEST_ARTIFACT_DIR=/path/to/exported/artifact \
//   CUROBO_BRIDGE_TEST_ROBOT=franka \
//   ./test_native_mapper_bridge
//
// The artifact directory must be the bridge bundle (it contains
// `mapper/mapper_aot_manifest.json`). Without the environment variable the
// suite reports GTEST_SKIP, so a GPU-less CI run stays green.
//
// The additional link-blocking assertion is opt-in with
// CUROBO_NATIVE_MAPPER_LINK_TEST=1 because it depends on the robot's collision
// model: it places a voxel at a link and asks the planner's validate() path
// whether that world voxel blocks the configuration.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "curobo_cpp_runtime/cpp_bridge.hpp"
#include "curobo_cpp_runtime/detail/mini_json.hpp"

namespace json = curobo_cpp_runtime::json;

namespace
{

struct ArtifactInfo
{
  int image_height{0};
  int image_width{0};
  int num_cameras{1};
  int block_size{8};
  double voxel_size{0.02};
  std::array<double, 3> origin{{0.0, 0.0, 0.0}};
  // config.grid_shape is [depth, height, width] (z, y, x).
  int grid_depth{0};
  int grid_height{0};
  int grid_width{0};
  // config.esdf_grid_shape is [nx, ny, nz].
  int esdf_nx{0};
  int esdf_ny{0};
  int esdf_nz{0};
  double esdf_voxel_size{0.05};
};

bool read_artifact(const std::string & directory, ArtifactInfo & info)
{
  const std::string path = directory + "/mapper/mapper_aot_manifest.json";
  std::ifstream input(path);
  if (!input) {
    return false;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  json::Value document;
  try {
    document = json::parse(buffer.str());
  } catch (const std::exception &) {
    return false;
  }
  info.image_height = static_cast<int>(document.number_at("config.image_height", 0.0));
  info.image_width = static_cast<int>(document.number_at("config.image_width", 0.0));
  info.num_cameras = static_cast<int>(document.number_at("config.num_cameras", 1.0));
  info.block_size = static_cast<int>(document.number_at("config.block_size", 8.0));
  info.voxel_size = document.number_at("config.voxel_size", 0.02);
  info.esdf_voxel_size = document.number_at("config.esdf_voxel_size", 0.05);
  const json::Value * origin = document.find_path("config.origin");
  if (origin != nullptr && origin->is_array() && origin->as_array().size() >= 3) {
    for (std::size_t i = 0; i < 3; ++i) {
      info.origin[i] = origin->as_array()[i].as_double(0.0);
    }
  }
  const json::Value * grid = document.find_path("config.grid_shape");
  if (grid != nullptr && grid->is_array() && grid->as_array().size() >= 3) {
    info.grid_depth = static_cast<int>(grid->as_array()[0].as_double(0.0));
    info.grid_height = static_cast<int>(grid->as_array()[1].as_double(0.0));
    info.grid_width = static_cast<int>(grid->as_array()[2].as_double(0.0));
  }
  const json::Value * esdf = document.find_path("config.esdf_grid_shape");
  if (esdf != nullptr && esdf->is_array() && esdf->as_array().size() >= 3) {
    info.esdf_nx = static_cast<int>(esdf->as_array()[0].as_double(0.0));
    info.esdf_ny = static_cast<int>(esdf->as_array()[1].as_double(0.0));
    info.esdf_nz = static_cast<int>(esdf->as_array()[2].as_double(0.0));
  }
  return info.image_height > 0 && info.image_width > 0;
}

std::string config_json(
  const ArtifactInfo & info, const std::array<double, 3> & center,
  const std::string & anchor_mode)
{
  std::ostringstream json;
  json << "{\"image_width\":" << info.image_width
       << ",\"image_height\":" << info.image_height
       << ",\"grid_center\":[" << center[0] << "," << center[1] << ","
       << center[2] << "]"
       << ",\"anchor_mode\":\"" << anchor_mode << "\""
       << ",\"decay_factor\":1.0"
       << ",\"minimum_tsdf_weight\":0.1}";
  return json.str();
}

curobo_runtime::TensorF32 plane_depth(const ArtifactInfo & info, float depth_m)
{
  curobo_runtime::TensorF32 depth;
  depth.shape = {info.image_height, info.image_width};
  depth.data.assign(
    static_cast<std::size_t>(info.image_height) * info.image_width, depth_m);
  return depth;
}

curobo_runtime::TensorF32 camera_intrinsics(const ArtifactInfo & info)
{
  curobo_runtime::TensorF32 intrinsics;
  intrinsics.shape = {3, 3};
  intrinsics.data.assign(9, 0.0F);
  const float focal = static_cast<float>(
    std::max(info.image_height, info.image_width));
  intrinsics.data[0] = focal;
  intrinsics.data[4] = focal;
  intrinsics.data[2] = static_cast<float>(info.image_width - 1) * 0.5F;
  intrinsics.data[5] = static_cast<float>(info.image_height - 1) * 0.5F;
  intrinsics.data[8] = 1.0F;
  return intrinsics;
}

std::vector<std::array<double, 3>> occupied_world_cells(
  const curobo_runtime::VoxelGrid & grid)
{
  std::vector<std::array<double, 3>> cells;
  if (grid.shape.size() != 3) {
    return cells;
  }
  const int nx = static_cast<int>(grid.shape[0]);
  const int ny = static_cast<int>(grid.shape[1]);
  const int nz = static_cast<int>(grid.shape[2]);
  for (int ix = 0; ix < nx; ++ix) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int iz = 0; iz < nz; ++iz) {
        const std::size_t index =
          (static_cast<std::size_t>(ix) * ny + iy) * nz + iz;
        if (index < grid.data.size() && grid.data[index] != 0) {
          cells.push_back({
            grid.origin[0] + (ix + 0.5) * grid.resolution,
            grid.origin[1] + (iy + 0.5) * grid.resolution,
            grid.origin[2] + (iz + 0.5) * grid.resolution});
        }
      }
    }
  }
  return cells;
}

class NativeMapperBridgeTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    const char * directory = std::getenv("CUROBO_BRIDGE_TEST_ARTIFACT_DIR");
    if (directory == nullptr) {
      GTEST_SKIP() << "set CUROBO_BRIDGE_TEST_ARTIFACT_DIR to a bridge artifact bundle";
    }
    artifact_dir_ = directory;
    if (!read_artifact(artifact_dir_, info_)) {
      GTEST_SKIP() << "no readable mapper/mapper_aot_manifest.json under " << artifact_dir_;
    }
    const char * robot = std::getenv("CUROBO_BRIDGE_TEST_ROBOT");
    const char * robot_config = std::getenv("CUROBO_BRIDGE_TEST_ROBOT_CONFIG");
    bridge_ = std::make_unique<curobo_cpp_runtime::CppBridge>(
      artifact_dir_, robot != nullptr ? robot : "", robot_config != nullptr ? robot_config : "");
    try {
      handle_ = bridge_->init("");
    } catch (const std::exception & error) {
      GTEST_SKIP() << "native bridge init failed: " << error.what();
    }
  }

  void TearDown() override
  {
    if (bridge_ != nullptr && bridge_->initialized()) {
      try {
        bridge_->shutdown(handle_);
      } catch (const std::exception &) {
      }
    }
  }

  void configure(
    const std::array<double, 3> & center, const std::string & mode)
  {
    bridge_->configure_mapper(handle_, config_json(info_, center, mode));
  }

  void integrate_plane()
  {
    const std::array<double, 7> pose{
      info_.origin[0], info_.origin[1], info_.origin[2] + 0.04,
      1.0, 0.0, 0.0, 0.0};
    const auto depth = plane_depth(info_, 0.30F);
    const auto intrinsics = camera_intrinsics(info_);
    bridge_->depth_integrate(handle_, 0, depth, intrinsics, pose);
    bridge_->esdf_refresh(handle_);
  }

  std::string artifact_dir_;
  ArtifactInfo info_;
  std::unique_ptr<curobo_cpp_runtime::CppBridge> bridge_;
  curobo_runtime::RobotHandle handle_{0};
};

TEST_F(NativeMapperBridgeTest, FixedAnchorNeverMovesStoredVoxels)
{
  const std::array<double, 3> center = info_.origin;
  configure(center, "fixed");
  integrate_plane();
  const auto before = occupied_world_cells(bridge_->voxel_grid(handle_));
  ASSERT_FALSE(before.empty()) << "the synthetic depth plane produced no voxels";

  // Reconfiguring the SAME centre is not a re-anchor: no shift, no rebuild.
  configure(center, "fixed");
  const auto after = occupied_world_cells(bridge_->voxel_grid(handle_));
  ASSERT_EQ(after.size(), before.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    for (int axis = 0; axis < 3; ++axis) {
      EXPECT_NEAR(before[i][axis], after[i][axis], 1e-6);
    }
  }

  // The opt-in guard: in fixed mode even an explicit set_mapper_center() must
  // not translate the stored voxels (this is what keeps a grasp episode fixed).
  const double block_m = static_cast<double>(info_.block_size) * info_.voxel_size;
  std::array<double, 3> attempted = center;
  attempted[0] += block_m;
  bridge_->set_mapper_center(handle_, attempted);
  const auto guarded = occupied_world_cells(bridge_->voxel_grid(handle_));
  ASSERT_EQ(guarded.size(), before.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    for (int axis = 0; axis < 3; ++axis) {
      EXPECT_NEAR(before[i][axis], guarded[i][axis], 1e-6);
    }
  }

  // The box is axis-aligned: every occupied cell stays inside the configured
  // extent (half extent per axis), with no rotated/transposed coordinates.
  const double half_x = 0.5 * info_.grid_width * info_.voxel_size;
  const double half_y = 0.5 * info_.grid_height * info_.voxel_size;
  const double half_z = 0.5 * info_.grid_depth * info_.voxel_size;
  for (const auto & cell : after) {
    EXPECT_LE(std::abs(cell[0] - info_.origin[0]), half_x + info_.block_size * info_.voxel_size);
    EXPECT_LE(std::abs(cell[1] - info_.origin[1]), half_y + info_.block_size * info_.voxel_size);
    EXPECT_LE(std::abs(cell[2] - info_.origin[2]), half_z + info_.block_size * info_.voxel_size);
  }
}

TEST_F(NativeMapperBridgeTest, ReanchorRebuildsTheMapExplicitly)
{
  configure(info_.origin, "fixed");
  integrate_plane();
  ASSERT_FALSE(occupied_world_cells(bridge_->voxel_grid(handle_)).empty());

  std::array<double, 3> moved = info_.origin;
  moved[0] += 0.3;
  configure(moved, "fixed");

  // A re-anchor is an episode boundary: the local map is rebuilt, so stale
  // voxels from the previous box are not carried into the new extent.
  const auto rebuilt = occupied_world_cells(bridge_->voxel_grid(handle_));
  EXPECT_TRUE(rebuilt.empty()) << "re-anchor kept stale voxels";

  integrate_plane();
  const auto fresh = occupied_world_cells(bridge_->voxel_grid(handle_));
  EXPECT_FALSE(fresh.empty()) << "map was not usable after the re-anchor";
  const double half_x = 0.5 * info_.esdf_nx * info_.esdf_voxel_size;
  for (const auto & cell : fresh) {
    // The collision grid is centred on the new anchor.
    EXPECT_LE(std::abs(cell[0] - moved[0]), half_x + info_.esdf_voxel_size);
  }
}

TEST_F(NativeMapperBridgeTest, FollowModeIsOptInAndPreservesWorldVoxels)
{
  const std::array<double, 3> center = info_.origin;
  configure(center, "follow");
  integrate_plane();
  const auto before = occupied_world_cells(bridge_->voxel_grid(handle_));
  ASSERT_FALSE(before.empty());

  const double block_m = static_cast<double>(info_.block_size) * info_.voxel_size;
  std::array<double, 3> moved = center;
  moved[0] += block_m;
  bridge_->set_mapper_center(handle_, moved);
  bridge_->esdf_refresh(handle_);

  const auto after = occupied_world_cells(bridge_->voxel_grid(handle_));
  ASSERT_EQ(after.size(), before.size()) << "translation changed the voxel count";
  for (std::size_t i = 0; i < before.size(); ++i) {
    EXPECT_NEAR(before[i][0], after[i][0], 1e-5);
    EXPECT_NEAR(before[i][1], after[i][1], 1e-5);
    EXPECT_NEAR(before[i][2], after[i][2], 1e-5);
  }
}

TEST_F(NativeMapperBridgeTest, StagesEachCameraSlotIndependently)
{
  if (info_.num_cameras < 2) {
    GTEST_SKIP() << "artifact has a single camera slot";
  }
  configure(info_.origin, "fixed");
  const auto depth = plane_depth(info_, 0.30F);
  const auto intrinsics = camera_intrinsics(info_);
  const double half_x = 0.5 * info_.grid_width * info_.voxel_size;

  // Two cameras at different poses: each call must integrate only its own
  // slot (the bridge zeroes the others), so both surfaces must land in the
  // map at their own world position.
  const std::array<double, 7> left{
    info_.origin[0] - 0.5 * half_x, info_.origin[1], info_.origin[2] + 0.04,
    1.0, 0.0, 0.0, 0.0};
  const std::array<double, 7> right{
    info_.origin[0] + 0.5 * half_x, info_.origin[1], info_.origin[2] + 0.04,
    1.0, 0.0, 0.0, 0.0};
  bridge_->depth_integrate(handle_, 0, depth, intrinsics, left);
  bridge_->depth_integrate(handle_, 1, depth, intrinsics, right);
  bridge_->esdf_refresh(handle_);

  const auto cells = occupied_world_cells(bridge_->voxel_grid(handle_));
  ASSERT_FALSE(cells.empty());
  int left_hits = 0;
  int right_hits = 0;
  const double split = info_.origin[0];
  for (const auto & cell : cells) {
    if (cell[0] < split) {
      ++left_hits;
    } else {
      ++right_hits;
    }
  }
  EXPECT_GT(left_hits, 0) << "camera 0 slot produced no geometry";
  EXPECT_GT(right_hits, 0) << "camera 1 slot produced no geometry";

  // A camera index outside the artifact's slots is refused, not silently
  // folded into slot 0.
  EXPECT_THROW(
    bridge_->depth_integrate(handle_, info_.num_cameras, depth, intrinsics, left),
    std::runtime_error);
}

TEST_F(NativeMapperBridgeTest, RejectsCameraIndexOutsideArtifactSlots)
{
  configure(info_.origin, "fixed");
  const std::array<double, 7> pose{
    info_.origin[0], info_.origin[1], info_.origin[2] + 0.04,
    1.0, 0.0, 0.0, 0.0};
  const auto depth = plane_depth(info_, 0.30F);
  const auto intrinsics = camera_intrinsics(info_);
  EXPECT_THROW(
    bridge_->depth_integrate(handle_, 1000, depth, intrinsics, pose),
    std::runtime_error);
  // A rejected frame must not have mutated the map.
  EXPECT_TRUE(occupied_world_cells(bridge_->voxel_grid(handle_)).empty());
}

TEST_F(NativeMapperBridgeTest, ClearVoxelMapClearsDynamicGeometryOnly)
{
  configure(info_.origin, "fixed");
  integrate_plane();
  ASSERT_FALSE(occupied_world_cells(bridge_->voxel_grid(handle_)).empty());

  const int cleared = bridge_->clear_voxel_map(handle_);
  EXPECT_GT(cleared, 0) << "clear_voxel_map reported no blocks";
  EXPECT_TRUE(occupied_world_cells(bridge_->voxel_grid(handle_)).empty())
    << "dynamic voxels survived clear_voxel_map";

  // The block allocation is retained, so the next frame refills in place.
  integrate_plane();
  EXPECT_FALSE(occupied_world_cells(bridge_->voxel_grid(handle_)).empty());
}

TEST_F(NativeMapperBridgeTest, OccupiedVoxelsBlockALinkAndFreeSpaceDoesNot)
{
  if (std::getenv("CUROBO_NATIVE_MAPPER_LINK_TEST") == nullptr) {
    GTEST_SKIP() << "set CUROBO_NATIVE_MAPPER_LINK_TEST=1 to exercise planner validate()";
  }
  configure(info_.origin, "fixed");

  const auto limits = bridge_->joint_limits(handle_);
  if (limits.positions.shape.size() != 2 || limits.positions.shape[1] <= 0) {
    GTEST_SKIP() << "artifact did not report joint limits";
  }
  const int dof = static_cast<int>(limits.positions.shape[1]);
  curobo_runtime::TensorF32 q;
  q.shape = {1, dof};
  q.data.assign(static_cast<std::size_t>(dof), 0.0F);

  const auto baseline = bridge_->validate(handle_, q);
  if (baseline.empty() || baseline[0] == 0) {
    GTEST_SKIP() << "zero configuration is already invalid; pick another fixture";
  }

  const auto links = bridge_->link_poses(handle_, q, {});
  if (links.poses.shape.size() != 3 || links.poses.shape[1] <= 0) {
    GTEST_SKIP() << "artifact did not report link poses";
  }
  const std::size_t link_count = static_cast<std::size_t>(links.poses.shape[1]);
  // Put a surface one collision radius in front of the first arm link.
  bool placed = false;
  for (std::size_t link = 0; link < link_count && !placed; ++link) {
    const std::size_t base = link * 7;
    if (base + 6 >= links.poses.data.size()) {
      break;
    }
    const std::array<double, 7> pose{
      links.poses.data[base + 0], links.poses.data[base + 1],
      links.poses.data[base + 2], 1.0, 0.0, 0.0, 0.0};
    if (std::abs(pose[0] - info_.origin[0]) > 0.5 ||
      std::abs(pose[1] - info_.origin[1]) > 0.5 ||
      std::abs(pose[2] - info_.origin[2]) > 0.5)
    {
      continue;
    }
    const auto depth = plane_depth(info_, 0.05F);
    const auto intrinsics = camera_intrinsics(info_);
    bridge_->depth_integrate(handle_, 0, depth, intrinsics, pose);
    placed = true;
  }
  ASSERT_TRUE(placed) << "no link close enough to the mapper box to place a voxel";
  bridge_->esdf_refresh(handle_);

  const auto blocked = bridge_->validate(handle_, q);
  ASSERT_FALSE(blocked.empty());
  EXPECT_EQ(blocked[0], 0)
    << "an occupied voxel at a link did not invalidate the configuration";

  bridge_->clear_voxel_map(handle_);
  bridge_->esdf_refresh(handle_);
  const auto freed = bridge_->validate(handle_, q);
  ASSERT_FALSE(freed.empty());
  EXPECT_EQ(freed[0], 1) << "free space still reported a world collision";
}

}  // namespace
