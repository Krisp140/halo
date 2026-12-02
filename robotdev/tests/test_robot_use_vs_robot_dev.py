# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Tests for Robot-Use (VLM latency) vs. Robot-Dev (System-1) wrapper and Pillar 3 comparison."""

from __future__ import annotations

from robotdev.sim.policy_runner import audit_policy_source
from robotdev.sim.robot_use_vs_robot_dev import (
    ControlRegime,
    build_policy_for_regime,
    run_pillar3_comparison,
    wrap_policy_with_vlm_latency,
)
from robotdev.sim.tasks.registry import get_task


def test_vlm_latency_wrapper_passes_ast_audit() -> None:
    for task_name in ("moving_puck_intercept", "bimanual_tilting_tray_stabilize"):
        task = get_task(task_name)
        assert task.reference_policy is not None
        for mode in ("vlm_perception", "vlm_action_zoh"):
            wrapped = wrap_policy_with_vlm_latency(
                task.reference_policy,
                control_hz=task.control_hz,
                vlm_hz=2.0,
                latency_ms=500.0,
                mode=mode,
            )
            audit = audit_policy_source(wrapped)
            assert audit.ok, f"AST audit failed for {task_name} ({mode}): {audit.errors}"


def test_robot_dev_beats_2hz_vlm_on_moving_puck_intercept() -> None:
    regimes = (
        ControlRegime(
            name="robot_use_2hz_vlm_500ms",
            short_label="2 Hz VLM (500 ms)",
            vlm_hz=2.0,
            latency_ms=500.0,
            mode="vlm_perception",
        ),
        ControlRegime(
            name="robot_dev_native",
            short_label="100 Hz Robot-Dev",
            vlm_hz=None,
            latency_ms=0.0,
            mode="native",
        ),
    )
    summary = run_pillar3_comparison(
        task_names=["moving_puck_intercept"],
        seeds_per_task=4,
        seed_offset=310_000,
        regimes=regimes,
    )
    row = summary["tasks"][0]["regimes"]
    vlm_rate = row["robot_use_2hz_vlm_500ms"]["success_rate"]
    dev_rate = row["robot_dev_native"]["success_rate"]
    assert dev_rate >= 0.75, f"Expected Robot-Dev >= 75% on moving_puck_intercept, got {dev_rate}"
    assert dev_rate > vlm_rate, f"Expected Robot-Dev ({dev_rate}) > 2 Hz VLM ({vlm_rate})"
    assert build_policy_for_regime(get_task("moving_puck_intercept").reference_policy or "", control_hz=100.0, regime=regimes[1]) != ""
