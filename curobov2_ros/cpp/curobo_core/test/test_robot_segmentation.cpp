// SPDX-License-Identifier: Apache-2.0
// RobotSegmentation mask services (FakeBridge). No GPU.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "curobo_core/cameras/camera_robot_segmentation_strategy.hpp"
#include "curobo_core/core/robot_segmentation.hpp"
#include "curobo_runtime/fake_bridge.hpp"
#include "curobov2_ros_interfaces/srv/remove_object.hpp"
#include "curobov2_ros_interfaces/srv/set_mask.hpp"

using namespace std::chrono_literals;
using curobo_core::MaskFrameResolver;
using curobo_core::PerceptionCameraCfg;
using curobo_core::RobotSegmentation;
using curobo_core::RobotSegmentationCameraStrategy;

TEST(RobotSegmentation, SetAndRemoveMask)
{
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  auto node = std::make_shared<rclcpp::Node>("unified_planner");
  curobo_runtime::FakeBridge bridge;
  RobotSegmentation segmentation(node.get(), &bridge, 1, {}, nullptr);

  auto request = std::make_shared<curobov2_ros_interfaces::srv::SetMask::Request>();
  request->name = "cage";
  request->type = 0;   // CUBOID
  request->dimensions.x = 0.5;
  request->dimensions.y = 0.5;
  request->dimensions.z = 0.5;
  auto response = std::make_shared<curobov2_ros_interfaces::srv::SetMask::Response>();
  segmentation.handle_set_mask(request, response);
  EXPECT_TRUE(response->success);
  EXPECT_EQ(response->message, "Mask 'cage' set (type=0, frame='base_link')");
  EXPECT_EQ(segmentation.mask_count(), 1u);
  EXPECT_NE(segmentation.masks_json().find("cage"), std::string::npos);

  // Non-positive dimensions are rejected.
  auto bad = std::make_shared<curobov2_ros_interfaces::srv::SetMask::Request>();
  bad->name = "bad";
  bad->dimensions.x = 0.0;
  auto bad_response = std::make_shared<curobov2_ros_interfaces::srv::SetMask::Response>();
  segmentation.handle_set_mask(bad, bad_response);
  EXPECT_FALSE(bad_response->success);
  EXPECT_EQ(bad_response->message, "Mask dimensions must be positive");

  auto remove = std::make_shared<curobov2_ros_interfaces::srv::RemoveObject::Request>();
  remove->name = "cage";
  auto remove_response = std::make_shared<curobov2_ros_interfaces::srv::RemoveObject::Response>();
  segmentation.handle_remove_mask(remove, remove_response);
  EXPECT_TRUE(remove_response->success);
  EXPECT_EQ(remove_response->message, "Mask 'cage' removed");
  EXPECT_EQ(segmentation.mask_count(), 0u);

  // Removing a missing mask is idempotent.
  auto remove2 = std::make_shared<curobov2_ros_interfaces::srv::RemoveObject::Request>();
  remove2->name = "cage";
  auto remove2_response = std::make_shared<curobov2_ros_interfaces::srv::RemoveObject::Response>();
  segmentation.handle_remove_mask(remove2, remove2_response);
  EXPECT_TRUE(remove2_response->success);
  EXPECT_EQ(remove2_response->message, "Mask 'cage' not present (nothing to remove)");
}

// A mask is given in its own frame_id; the bridge tests points in the base
// frame, so the pose must be converted (and unknown frames skipped, not guessed).
TEST(RobotSegmentation, MaskPoseIsConvertedToBaseFrame)
{
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  auto node = std::make_shared<rclcpp::Node>("unified_planner");
  curobo_runtime::FakeBridge bridge;
  RobotSegmentation segmentation(node.get(), &bridge, 1, {}, nullptr);

  auto request = std::make_shared<curobov2_ros_interfaces::srv::SetMask::Request>();
  request->name = "obj";
  request->type = 0;
  request->frame_id = "map";
  request->pose.position.x = 1.0;
  request->pose.orientation.w = 1.0;
  request->dimensions.x = request->dimensions.y = request->dimensions.z = 0.2;
  auto response = std::make_shared<curobov2_ros_interfaces::srv::SetMask::Response>();
  segmentation.handle_set_mask(request, response);
  ASSERT_TRUE(response->success);

  // base <- map is a pure +2 m translation in y: the mask must move with it.
  const auto json = segmentation.masks_json(
    [](const std::string & frame) -> std::optional<std::array<double, 7>> {
      if (frame == "map") {
        return std::array<double, 7>{0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0};
      }
      return std::nullopt;
    });
  EXPECT_NE(json.find("\"pos\":[1,2,0]"), std::string::npos) << json;

  // Unresolvable frame -> mask skipped rather than placed at a guessed pose.
  const auto skipped = segmentation.masks_json(
    [](const std::string &) -> std::optional<std::array<double, 7>> {return std::nullopt;});
  EXPECT_EQ(skipped.find("obj"), std::string::npos) << skipped;
}

// The masked cloud is the depth image's own pixels reprojected with its
// intrinsics: the coordinates are in the image's optical frame, not in the
// configured camera_frame (which may be a shifted/rotated projection frame).
TEST(RobotSegmentation, MaskedCloudIsInTheDepthImageFrame)
{
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  auto node = std::make_shared<rclcpp::Node>("unified_planner");
  curobo_runtime::FakeBridge bridge;

  sensor_msgs::msg::PointCloud2::SharedPtr received;
  auto subscription = node->create_subscription<sensor_msgs::msg::PointCloud2>(
    "/astra2/depth/masked_points", 1,
    [&received](sensor_msgs::msg::PointCloud2::SharedPtr msg) {received = std::move(msg);});

  RobotSegmentationCameraStrategy camera(
    node.get(), "astra2", "/astra2/depth/image_raw", "", "astra2_curobo_frame",
    std::vector<double>{100.0, 0.0, 1.0, 0.0, 200.0, 1.5, 0.0, 0.0, 1.0},
    std::vector<double>{0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0},
    &bridge, 1,
    [](std::int64_t) {return std::vector<double>{};},
    [](const MaskFrameResolver &) {return std::string("[]");});

  sensor_msgs::msg::Image image;
  image.header.frame_id = "astra2_depth_optical_frame";
  image.height = 3;
  image.width = 4;
  image.encoding = "32FC1";
  image.step = image.width * 4;
  image.data.resize(image.height * image.width * sizeof(float));
  std::fill(
    reinterpret_cast<float *>(image.data.data()),
    reinterpret_cast<float *>(image.data.data()) + image.height * image.width, 2.0f);

  auto publisher = node->create_publisher<sensor_msgs::msg::Image>(
    "/astra2/depth/image_raw", 1);
  const auto deadline = std::chrono::steady_clock::now() + 3s;
  while (!received && std::chrono::steady_clock::now() < deadline) {
    publisher->publish(image);
    rclcpp::spin_some(node);
    std::this_thread::sleep_for(10ms);
  }
  ASSERT_NE(received, nullptr);
  EXPECT_EQ(received->header.frame_id, "astra2_depth_optical_frame");

  // Pixel (u=3, v=2), z=2: x=(u-cx)*z/fx, y=(v-cy)*z/fy, z.
  ASSERT_EQ(received->width, image.height * image.width);
  const auto * xyz = reinterpret_cast<const float *>(received->data.data());
  const std::size_t idx = 2 * image.width + 3;
  EXPECT_NEAR(xyz[3 * idx + 0], (3.0 - 1.0) * 2.0 / 100.0, 1e-5);
  EXPECT_NEAR(xyz[3 * idx + 1], (2.0 - 1.5) * 2.0 / 200.0, 1e-5);
  EXPECT_NEAR(xyz[3 * idx + 2], 2.0, 1e-5);
}
