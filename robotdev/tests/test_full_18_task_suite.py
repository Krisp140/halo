# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Full 18-task suite structural & GPU verification tests (12 Train / 6 Held-Out Eval, Franka + YAM)."""

from __future__ import annotations

import pytest

from robotdev.sim.tasks.registry import TASK_REGISTRY, get_task, list_tasks


def test_18_task_suite_structure_and_splits() -> None:
    """Verify exact 3-pillar x 2-robot 12-train / 6-eval competition task suite structure."""
    assert len(TASK_REGISTRY) == 18
    assert len(list_tasks(split="train")) == 12
    assert len(list_tasks(split="eval")) == 6

    for pillar in (1, 2, 3):
        p_tasks = list_tasks(pillar=pillar)
        p_eval = list_tasks(pillar=pillar, split="eval")
        assert len(p_tasks) == 6, f"Pillar {pillar} expected 6 tasks, got {len(p_tasks)}"
        assert len(p_eval) == 2, f"Pillar {pillar} expected 2 eval tasks, got {len(p_eval)}"
        assert {t.robot for t in p_eval} == {"franka", "yam"}, f"Pillar {pillar} eval must cover both robots"
        assert {t.robot for t in p_tasks} == {"franka", "yam"}

    for task in TASK_REGISTRY.values():
        assert task.reference_policy is not None and len(task.reference_policy) > 100
        assert task.latency_cap_ms == 5.0
        assert task.control_hz in (50.0, 100.0)


EXPANSION_TASKS = [
    ("obstacle_multi_block_stack", 1400),
    ("dual_arm_simultaneous_sorting", 1410),
    ("narrow_shelf_extract_place", 1420),
    ("cluttered_dual_handover_stack", 1430),
    ("slotted_block_alignment", 1440),
    ("drawer_lever_pull_latch", 1450),
    ("bimanual_hold_and_insert", 1460),
    ("angled_square_peg_chamfer", 1470),
    ("bimanual_two_part_mate", 1480),
    ("mid_reach_nudge_recovery", 1490),
    ("sliding_object_dynamic_catch", 1500),
    ("bimanual_tilting_tray_stabilize", 1510),
    ("reactive_puck_redirect_moving_goal", 1520),
    ("bimanual_perturbed_handover_recovery", 1530),
]


@pytest.mark.parametrize(("task_name", "seed_base"), EXPANSION_TASKS)
def test_expansion_task_gpu_rollout(task_name: str, seed_base: int) -> None:
    """Every expansion task passes >=75% across 4 randomized GPU worlds within <5 ms/step latency."""
    task = get_task(task_name)
    assert task.reference_policy is not None
    report = task.run(task.reference_policy, list(range(seed_base, seed_base + 4)))
    print(
        f"\n  P{task.pillar} [{task.split:5s}] {task.robot:6s} {task.name:36s} | "
        f"sr={report.success_rate:5.1%} | lat_max={report.latency['max_ms']:4.2f}ms | "
        f"cf={report.force_summary['max_contact_force_n']:5.1f}N"
    )
    assert report.latency["passed"] is True, f"{task_name} latency failed: {report.latency}"
    assert report.latency["max_ms"] < 5.0
    assert report.success_rate >= 0.75, f"{task_name} success {report.success_rate:.1%}: {report.failure_traces}"
