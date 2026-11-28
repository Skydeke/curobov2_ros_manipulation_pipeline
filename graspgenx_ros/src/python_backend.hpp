// SPDX-License-Identifier: Apache-2.0
#ifndef GRASPGENX_ROS__PYTHON_BACKEND_HPP_
#define GRASPGENX_ROS__PYTHON_BACKEND_HPP_

// GraspGenX is Python.  This header owns all pybind11 use for the component.
// It never constructs an interpreter: the cuRobo PyBridge owns the single
// process-wide CPython and must be loaded before this component.

#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace graspgenx_ros
{
namespace py = pybind11;

struct BackendSettings
{
  std::string checkpoint_dir;
  std::string gripper_name;
  std::string gripper_assets_dir;

  std::array<double, 3> sweep_extents_open{0.08, 0.02, 0.06};
  std::array<double, 3> sweep_offset_open{0.0, 0.0, 0.05};
  std::array<double, 3> sweep_extents_mid{0.04, 0.02, 0.06};
  std::array<double, 3> sweep_offset_mid{0.0, 0.0, 0.05};
  int gripper_type = 0;
  double fingertip_depth = 0.0;

  bool use_fast_inference = false;
  int diffusion_grasps = 100;
  int obb_grasps = 50;

  std::string planner = "diffusion";
  double score_threshold = -1.0;
  int num_grasps = 100;

  bool filter_collisions = false;
  double collision_threshold = 0.02;
  std::string gripper_colmesh;
  // 0 = auto-size the collision-filter chunk from the scene point count.
  int collision_batch_size = 0;
  int collision_samples = 1000;
  int min_free_mb = 0;
};

struct RawGrasps
{
  std::vector<std::array<double, 16>> poses;
  std::vector<double> scores;
};

// Geometry of the gripper the model actually conditioned on. Querying the
// loaded asset avoids a second, silently divergent copy of the sweep volume in
// the robot YAML (the "hand closes outside the object" class of bug).
struct GripperGeometry
{
  std::array<double, 3> extents_open{0.08, 0.02, 0.06};
  std::array<double, 3> offset_open{0.0, 0.0, 0.05};
  std::array<double, 3> extents_mid{0.04, 0.02, 0.06};
  std::array<double, 3> offset_mid{0.0, 0.0, 0.05};
  double fingertip_depth{0.0};
};

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#endif
class GraspGenXBackend
{
public:
  GraspGenXBackend() = default;

  GraspGenXBackend(const GraspGenXBackend &) = delete;
  GraspGenXBackend & operator=(const GraspGenXBackend &) = delete;

  ~GraspGenXBackend()
  {
    reset();
  }

  bool ensure_initialized(const BackendSettings & settings, std::string & error)
  {
    if (Py_IsInitialized() == 0) {
      error =
        "embedded Python is not initialized; load the cuRobo component before "
        "graspgenx_ros::GraspGenXComponent";
      return false;
    }

    py::gil_scoped_acquire gil;
    if (initialized_) {
      return true;
    }

    try {
      std::filesystem::path checkpoint_root(settings.checkpoint_dir);
      std::filesystem::path gen_dir;
      std::filesystem::path dis_dir;

      if (!settings.checkpoint_dir.empty()) {
        if (
          std::filesystem::is_directory(checkpoint_root / "gen") &&
          std::filesystem::is_directory(checkpoint_root / "dis"))
        {
          gen_dir = checkpoint_root / "gen";
          dis_dir = checkpoint_root / "dis";
        } else if (
          checkpoint_root.filename() == "gen" &&
          std::filesystem::is_directory(checkpoint_root.parent_path() / "dis"))
        {
          gen_dir = checkpoint_root;
          dis_dir = checkpoint_root.parent_path() / "dis";
        }
      }

      if (gen_dir.empty() || dis_dir.empty()) {
        error =
          "checkpoint_dir must be a checkpoint root containing gen/ and dis/ "
          "(or point directly at gen/ with a sibling dis/)";
        return false;
      }

      py::dict env = py::module_::import("os").attr("environ");
      env[py::str("GRASPGENX_CHECKPOINT_DIR")] = py::str(settings.checkpoint_dir);
      // Do NOT override GRASPGENX_GRIPPER_CFG_DIR with `gripper_assets_dir`:
      // that variable is the checkout ROOT (containing
      // gripper_descriptions/assets/x_grippers), while `gripper_assets_dir` is
      // the assets dir passed to GraspGenXSampler. Setting it to the assets
      // path made resolve_gripper_info look in
      // <assets>/gripper_descriptions/assets/x_grippers and reject every named
      // gripper. The container/robot environment may set the variable itself.

      py::object load_model_cfg =
        py::module_::import("graspgenx.utils.checkpoint_io").attr("load_model_cfg");
      py::object grasp_server = py::module_::import("graspgenx.grasp_server");
      py::object sampler_class = grasp_server.attr("GraspGenXSampler");
      py::object load_model = grasp_server.attr("load_grasp_gen_model");
      py::object run_planner =
        py::module_::import("graspgenx.samplers").attr("run_planner_on_object");
      py::object sweep_params_class =
        py::module_::import("graspgenx.serving.types").attr("SweepVolumeParams");

      cfg_ = load_model_cfg(gen_dir.string(), dis_dir.string());
      model_ = load_model(cfg_);

      if (!settings.gripper_name.empty()) {
        sampler_ = sampler_class(
          cfg_, settings.gripper_name,
          py::arg("assets_dir") = settings.gripper_assets_dir,
          py::arg("use_fast_inference") = settings.use_fast_inference,
          py::arg("diffusion_grasps") = settings.diffusion_grasps,
          py::arg("obb_grasps") = settings.obb_grasps,
          py::arg("model") = model_);
      } else {
        py::object depth = settings.fingertip_depth > 0.0 ?
          py::cast(settings.fingertip_depth) : py::none();
        py::object params = sweep_params_class(
          py::arg("extents_open") = to_numpy(settings.sweep_extents_open),
          py::arg("offset_open") = to_numpy(settings.sweep_offset_open),
          py::arg("extents_mid") = to_numpy(settings.sweep_extents_mid),
          py::arg("offset_mid") = to_numpy(settings.sweep_offset_mid),
          py::arg("gripper_type") = settings.gripper_type,
          py::arg("fingertip_depth") = depth);
        sampler_ = sampler_class.attr("from_sweep_volume")(
          cfg_, params,
          py::arg("model") = model_,
          py::arg("use_fast_inference") = settings.use_fast_inference,
          py::arg("diffusion_grasps") = settings.diffusion_grasps,
          py::arg("obb_grasps") = settings.obb_grasps);
      }

      run_planner_ = run_planner;
      if (settings.filter_collisions) {
        try {
          filter_colliding_ =
            py::module_::import("graspgenx.utils.collision_filter").attr(
            "filter_colliding_grasps");
        } catch (const py::error_already_set &) {
          filter_colliding_ = py::object();
        }
      }
      initialized_ = true;
      return true;
    } catch (const py::error_already_set & exc) {
      error = exc.what();
    } catch (const std::exception & exc) {
      error = exc.what();
    }

    clear_python_objects();
    return false;
  }

  bool run(
    const BackendSettings & settings,
    const std::vector<std::array<float, 3>> & object_points,
    const std::vector<std::array<float, 3>> & scene_points,
    RawGrasps & out,
    std::string & warning,
    std::string & error)
  {    if (Py_IsInitialized() == 0) {
      error =
        "embedded Python is not initialized; load the cuRobo component before "
        "graspgenx_ros::GraspGenXComponent";
      return false;
    }
    if (!initialized_) {
      error = "GraspGenX backend has not been initialized";
      return false;
    }

    py::gil_scoped_acquire gil;
    try {
      py::array_t<float> object_array = to_numpy(object_points);
      py::tuple result = py::cast<py::tuple>(
        run_planner_(
          object_array, sampler_,
          py::arg("planner") = settings.planner,
          py::arg("grasp_threshold") = settings.score_threshold,
          py::arg("num_grasps") = settings.num_grasps,
          py::arg("topk_num_grasps") = settings.num_grasps));

      auto grasps = py::array_t<
        float, py::array::c_style | py::array::forcecast>::ensure(result[0]);
      auto scores = py::array_t<
        float, py::array::c_style | py::array::forcecast>::ensure(result[1]);
      if (!grasps || !scores) {
        error = "GraspGenX returned arrays with unsupported dtypes";
        return false;
      }

      py::buffer_info grasp_info = grasps.request();
      py::buffer_info score_info = scores.request();
      if (
        grasp_info.ndim != 3 || grasp_info.shape[1] != 4 ||
        grasp_info.shape[2] != 4 || score_info.ndim != 1 ||
        score_info.shape[0] != grasp_info.shape[0])
      {
        error = "GraspGenX returned grasps with an unexpected shape";
        return false;
      }

      const auto count = static_cast<std::size_t>(grasp_info.shape[0]);
      const float * grasp_data = static_cast<const float *>(grasp_info.ptr);
      const float * score_data = static_cast<const float *>(score_info.ptr);

      std::vector<bool> keep(count, true);
      if (settings.filter_collisions && count > 0) {
        if (!filter_colliding_) {
          if (!warned_collision_unavailable_) {
            warning += "collision filter is unavailable; keeping all grasps\n";
            warned_collision_unavailable_ = true;
          }
        } else if (scene_points.empty()) {
          if (!warned_empty_scene_) {
            warning +=
              "collision filter has no scene points (no other object cloud, or "
              "gripper_colmesh missing); keeping all grasps\n";
            warned_empty_scene_ = true;
          }
        } else {
          ensure_collision_geometry(settings, warning);
          py::array_t<float> scene_array = to_numpy(scene_points);
          if (!collision_mesh_ && !collision_surface_points_) {
            if (!warned_collision_geometry_) {
              warning +=
                "gripper collision geometry could not be loaded; keeping all "
                "grasps\n";
              warned_collision_geometry_ = true;
            }
          } else {
            py::object mesh = collision_mesh_ ? collision_mesh_ : py::none();
            py::object surface =
              collision_surface_points_ ? collision_surface_points_ : py::none();
            // filter_colliding_grasps allocates (batch * samples * N) floats.
            // The default batch 16 with 2000 samples and a 30k-point scene is
            // ~3.8 GB and OOMs the shared 8 GB GPU. Keep the product under
            // ~320 MB unless the caller pins a batch explicitly.
            int batch = settings.collision_batch_size;
            if (batch <= 0) {
              const double budget = 8.0e7;  // floats -> 320 MB
              double samples = static_cast<double>(
                std::max(1, settings.collision_samples));
              if (collision_surface_points_) {
                samples = static_cast<double>(py::len(collision_surface_points_));
              }
              const double per_grasp =
                static_cast<double>(scene_points.size()) * std::max(1.0, samples);
              batch = static_cast<int>(
                std::max(1.0, std::min(16.0, budget / per_grasp)));
            }
            try {
              auto mask = py::array_t<
                uint8_t, py::array::c_style | py::array::forcecast>::ensure(
                filter_colliding_(
                  scene_array, grasps,
                  py::arg("gripper_collision_mesh") = mesh,
                  py::arg("gripper_surface_points") = surface,
                  py::arg("collision_threshold") = settings.collision_threshold,
                  py::arg("num_collision_samples") =
                  std::max(1, settings.collision_samples),
                  py::arg("batch_size") = batch));
              if (!mask || mask.size() != static_cast<py::ssize_t>(count)) {
                warning += "collision filter returned an unexpected mask; "
                  "keeping all grasps\n";
              } else {
                const uint8_t * mask_data = mask.data();
                for (std::size_t i = 0; i < count; ++i) {
                  keep[i] = mask_data[i] != 0;
                }
              }
            } catch (const py::error_already_set & exc) {
              warning += std::string("collision filter failed, keeping all grasps: ") +
                exc.what() + "\n";
            }
          }
        }
      }

      out.poses.clear();
      out.scores.clear();
      out.poses.reserve(count);
      out.scores.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        if (!keep[i]) {
          continue;
        }
        std::array<double, 16> pose{};
        const float * src = grasp_data + i * 16;
        for (std::size_t k = 0; k < 16; ++k) {
          pose[k] = static_cast<double>(src[k]);
        }
        out.poses.push_back(pose);
        out.scores.push_back(static_cast<double>(score_data[i]));
      }
      return true;
    } catch (const py::error_already_set & exc) {
      error = exc.what();
    } catch (const std::exception & exc) {
      error = exc.what();
    }
    return false;
  }

  // Copy the sweep volume of the loaded gripper into `out`. Returns false with
  // `error` set when the backend is not initialized or the asset does not
  // expose the expected attributes; callers then fall back to their YAML.
  bool gripper_geometry(GripperGeometry & out, std::string & error) const
  {
    if (Py_IsInitialized() == 0) {
      error = "embedded Python is not initialized";
      return false;
    }
    py::gil_scoped_acquire gil;
    if (!initialized_) {
      error = "GraspGenX backend has not been initialized";
      return false;
    }
    try {
      py::object info = sampler_.attr("get_gripper_info")();
      const auto sweep = copy_vector(info.attr("sweep_volume"), 6);
      const auto sweep_mid = copy_vector(info.attr("sweep_volume_mid"), 6);
      for (std::size_t i = 0; i < 3; ++i) {
        out.extents_open[i] = sweep[i];
        out.offset_open[i] = sweep[i + 3];
        out.extents_mid[i] = sweep_mid[i];
        out.offset_mid[i] = sweep_mid[i + 3];
      }
      out.fingertip_depth = py::cast<double>(info.attr("depth"));
      return true;
    } catch (const py::error_already_set & exc) {
      error = exc.what();
    } catch (const std::exception & exc) {
      error = exc.what();
    }
    return false;
  }

  std::string memory_info() const
  {
    if (Py_IsInitialized() == 0) {
      return "python not initialized";
    }
    py::gil_scoped_acquire gil;
    try {
      py::tuple info = py::module_::import("torch").attr("cuda").attr("mem_get_info")();
      const double free_mb = py::cast<double>(info[0]) / (1024.0 * 1024.0);
      const double total_mb = py::cast<double>(info[1]) / (1024.0 * 1024.0);
      std::ostringstream out;
      out << static_cast<int>(free_mb) << " MiB free / "
          << static_cast<int>(total_mb) << " MiB total";
      return out.str();
    } catch (const py::error_already_set &) {
      return "unavailable";
    } catch (const std::exception &) {
      return "unavailable";
    }
  }

private:
  static std::vector<double> copy_vector(const py::object & value, std::size_t expected)
  {
    auto array = py::array_t<
      double, py::array::c_style | py::array::forcecast>::ensure(value);
    if (!array || array.size() != static_cast<py::ssize_t>(expected)) {
      throw std::runtime_error(
        "expected a " + std::to_string(expected) + "-element gripper geometry");
    }
    const double * data = array.data();
    return std::vector<double>(data, data + expected);
  }

  // Load the collision mesh/point set once. It used to be re-read from disk on
  // every inference call, which dominated the service latency for a mesh that
  // never changes.
  void ensure_collision_geometry(const BackendSettings & settings, std::string & warning)
  {
    if (collision_geometry_ready_) {
      return;
    }
    collision_geometry_ready_ = true;
    if (settings.gripper_colmesh.empty()) {
      return;
    }
    try {
      py::object path = py::module_::import("pathlib").attr("Path")(
        settings.gripper_colmesh);
      const std::string suffix =
        std::filesystem::path(settings.gripper_colmesh).extension().string();
      if (suffix == ".npy") {
        collision_surface_points_ = py::module_::import("numpy").attr("load")(path);
      } else {
        collision_mesh_ = py::module_::import("trimesh").attr("load")(
          path, py::arg("force") = "mesh");
      }
    } catch (const py::error_already_set & exc) {
      warning += std::string("failed to load gripper_colmesh: ") + exc.what() + "\n";
      collision_mesh_ = py::object();
      collision_surface_points_ = py::object();
    } catch (const std::exception & exc) {
      warning += std::string("failed to load gripper_colmesh: ") + exc.what() + "\n";
      collision_mesh_ = py::object();
      collision_surface_points_ = py::object();
    }
  }

  static py::array_t<float> to_numpy(const std::array<double, 3> & values)
  {
    py::array_t<float> array(3);
    float * data = array.mutable_data();
    for (std::size_t i = 0; i < 3; ++i) {
      data[i] = static_cast<float>(values[i]);
    }
    return array;
  }

  static py::array_t<float> to_numpy(
    const std::vector<std::array<float, 3>> & points)
  {
    py::array_t<float> array(
      std::vector<py::ssize_t>{
        static_cast<py::ssize_t>(points.size()), 3});
    float * data = array.mutable_data();
    for (std::size_t i = 0; i < points.size(); ++i) {
      data[i * 3 + 0] = points[i][0];
      data[i * 3 + 1] = points[i][1];
      data[i * 3 + 2] = points[i][2];
    }
    return array;
  }

  void clear_python_objects()
  {
    filter_colliding_ = py::object();
    run_planner_ = py::object();
    sampler_ = py::object();
    model_ = py::object();
    cfg_ = py::object();
    collision_mesh_ = py::object();
    collision_surface_points_ = py::object();
    collision_geometry_ready_ = false;
    warned_collision_unavailable_ = false;
    warned_empty_scene_ = false;
    warned_collision_geometry_ = false;
    initialized_ = false;
  }

  void reset()
  {
    if (Py_IsInitialized() == 0) {
      return;
    }
    py::gil_scoped_acquire gil;
    clear_python_objects();
  }

  py::object cfg_;
  py::object model_;
  py::object sampler_;
  py::object run_planner_;
  py::object filter_colliding_;
  py::object collision_mesh_;
  py::object collision_surface_points_;
  bool collision_geometry_ready_ = false;
  bool warned_collision_unavailable_ = false;
  bool warned_empty_scene_ = false;
  bool warned_collision_geometry_ = false;
  bool initialized_ = false;
};
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

}  // namespace graspgenx_ros

#endif  // GRASPGENX_ROS__PYTHON_BACKEND_HPP_
