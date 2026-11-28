// SPDX-License-Identifier: Apache-2.0
// Shared pluginlib loading helpers for the planning extension points.
//
// A plugin that cannot be created or initialized is logged and skipped: a bad
// plugin must never take the planner down. A plugin that throws while running is
// disabled for the rest of the session after the first failure.
#ifndef CUROBO_CORE__PLANNING__PLUGIN_LOADER_HPP_
#define CUROBO_CORE__PLANNING__PLUGIN_LOADER_HPP_

#include <cctype>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pluginlib/class_loader.hpp>
#include <rclcpp/rclcpp.hpp>

namespace curobo_core
{
namespace planning
{

/// Parameter namespace for one plugin instance. A plugin name such as
/// "my_package/MyCost" reads parameters from "my_package_MyCost.*".
inline std::string plugin_parameter_namespace(const std::string & plugin_name)
{
  std::string out = plugin_name;
  for (char & c : out) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.')) {
      c = '_';
    }
  }
  return out;
}

/// Loads a list of pluginlib classes of one base type from a string-array
/// parameter. The loader owns the ClassLoader, which must outlive every plugin
/// instance it created.
template<typename Base>
class PluginLoader
{
public:
  using Factory = std::function<std::shared_ptr<Base>(const std::string &)>;

  struct LoadedPlugin
  {
    std::string name;
    std::string parameter_namespace;
    std::shared_ptr<Base> plugin;
    /// Set when the plugin threw while running. It is skipped from then on.
    bool disabled = false;
  };

  PluginLoader(
    rclcpp::Node * node, const std::string & package,
    const std::string & base_class, const std::string & parameter,
    Factory factory = {})
  : node_(node), package_(package), base_class_(base_class),
    factory_(std::move(factory))
  {
    if (node_ == nullptr) {
      throw std::invalid_argument("PluginLoader requires a node");
    }
    std::vector<std::string> names;
    if (node_->has_parameter(parameter)) {
      names = node_->get_parameter(parameter).as_string_array();
    } else {
      names = node_->declare_parameter<std::vector<std::string>>(
        parameter, std::vector<std::string>{});
    }
    load(names);
  }

  bool enabled() const {return !plugins_.empty();}

  const std::vector<LoadedPlugin> & plugins() const {return plugins_;}
  std::vector<LoadedPlugin> & plugins() {return plugins_;}

  /// Replace the plugin set. Used by tests and by a future reconfigure hook.
  void load(const std::vector<std::string> & names)
  {
    plugins_.clear();
    loader_.reset();
    if (names.empty()) {
      return;
    }

    if (!factory_) {
      try {
        loader_ = std::make_unique<pluginlib::ClassLoader<Base>>(package_, base_class_);
      } catch (const std::exception & e) {
        RCLCPP_ERROR(
          node_->get_logger(),
          "Cannot create the plugin loader for '%s' (%s); planning continues "
          "without these plugins", base_class_.c_str(), e.what());
        return;
      } catch (...) {
        RCLCPP_ERROR(
          node_->get_logger(),
          "Cannot create the plugin loader for '%s'; planning continues without "
          "these plugins", base_class_.c_str());
        return;
      }
    }

    for (const auto & name : names) {
      if (name.empty()) {
        continue;
      }
      try {
        std::shared_ptr<Base> plugin;
        if (factory_) {
          plugin = factory_(name);
        } else {
          plugin = loader_->createSharedInstance(name);
        }
        if (!plugin) {
          RCLCPP_WARN(
            node_->get_logger(),
            "Planning plugin '%s' is not available; skipping it", name.c_str());
          continue;
        }
        const std::string ns = plugin_parameter_namespace(name);
        plugin->initialize(node_, ns);
        LoadedPlugin loaded;
        loaded.name = name;
        loaded.parameter_namespace = ns;
        loaded.plugin = std::move(plugin);
        RCLCPP_INFO(
          node_->get_logger(), "Loaded planning plugin '%s' (%s)",
          name.c_str(), loaded.plugin->getDescription().c_str());
        plugins_.push_back(std::move(loaded));
      } catch (const std::exception & e) {
        RCLCPP_ERROR(
          node_->get_logger(),
          "Failed to load planning plugin '%s': %s; skipping it",
          name.c_str(), e.what());
      } catch (...) {
        RCLCPP_ERROR(
          node_->get_logger(),
          "Failed to load planning plugin '%s' (unknown error); skipping it",
          name.c_str());
      }
    }
  }

private:
  rclcpp::Node * node_;
  std::string package_;
  std::string base_class_;
  Factory factory_;
  std::unique_ptr<pluginlib::ClassLoader<Base>> loader_;
  std::vector<LoadedPlugin> plugins_;
};

}  // namespace planning
}  // namespace curobo_core

#endif  // CUROBO_CORE__PLANNING__PLUGIN_LOADER_HPP_
