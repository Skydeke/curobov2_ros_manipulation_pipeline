# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The node's RRT budget must reach cuRobo's graph planner.

``plan_cspace``'s second attempt seeds trajopt from a Bidirectional RRT. cuRobo's
default is 12 iterations x 24 samples, which cannot connect a 10-DOF whole-body
configuration (three prismatic base joints spanning 20 m). The ROS node exposes
``rrt_max_iterations`` and the native bridge applies it; the Python runtime used
to drop it, so "RRT enabled" silently ran the default budget.
"""

from curobo_python_runtime.motion_planner import rrt_planner_options


def test_node_rrt_budget_is_forwarded():
    options = rrt_planner_options({"rrt_max_iterations": 256})
    assert options == {"max_iterations": 256}


def test_absent_budget_keeps_curobo_default():
    """0/absent means "do not override": the solver's own default applies."""
    assert rrt_planner_options({}) == {}
    assert rrt_planner_options({"rrt_max_iterations": 0}) == {}
    assert rrt_planner_options({"rrt_max_iterations": None}) == {}
    assert rrt_planner_options({"rrt_max_iterations": "not-a-number"}) == {}


def test_explicit_planner_config_wins():
    options = rrt_planner_options({
        "rrt_max_iterations": 256,
        "rrt_planner_config": {"max_iterations": 64, "samples_per_iteration": 8},
    })
    assert options == {"max_iterations": 64, "samples_per_iteration": 8}
