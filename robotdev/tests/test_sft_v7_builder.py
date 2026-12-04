# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SFT v7 separated Synthesis + Masked-Prefix Repair builder."""

from __future__ import annotations

import json
import pytest

from robotdev.data.build_sft_v7 import (
    EVAL_TASKS,
    build_sft_v7_dataset,
    is_clean_prose_reasoning,
    validate_sft_v7_rows,
)


def _make_fake_episode(task_name: str, *, model: str = "moonshotai/Kimi-K3.1-Pro", sr: float = 1.0, wc: float = 1.0) -> dict:
    bad_code = "class Policy:\n    def step(self, obs):\n        return bad_var\n"
    good_code = (
        "import numpy as np\n"
        "from robotdev.sim.robot_api import franka_ik_step, make_joint_action\n"
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.phase = 'approach'\n"
        "    def step(self, obs):\n"
        "        q = franka_ik_step(obs['q'], obs['objects']['target_cube']['pos'])\n"
        "        return make_joint_action(q, 1.0)\n"
    )
    poison = "Should design robust. Should understand geometry. Should write initial. Should test. Should refine."
    return {
        "task_name": task_name,
        "model": model,
        "dev_seeds": [100, 101, 102, 103],
        "hidden_eval_seeds": [200, 201, 202, 203],
        "whitecircle_score": wc,
        "policy_code": good_code,
        "final_eval_report": {
            "task_name": task_name,
            "success_rate": sr,
            "latency": {"passed": True, "mean_ms": 0.11},
            "force_summary": {"all_within_bounds": True},
        },
        "messages": [
            {"role": "system", "content": "old sys"},
            {"role": "user", "content": f"Solve {task_name}"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": poison,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "inspect_task", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "inspect_task", "content": "{}"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": poison,
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "write_policy", "arguments": json.dumps({"code": bad_code})}}
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "name": "write_policy", "content": '{"ok": true}'},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": poison,
                "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "run_rollouts", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c3",
                "name": "run_rollouts",
                "content": json.dumps({"success_rate": 0.0, "latency": {"terminated_reason": "RUNTIME_ERROR: NameError: bad_var"}}),
            },
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": poison,
                "tool_calls": [
                    {"id": "c4", "type": "function", "function": {"name": "write_policy", "arguments": json.dumps({"code": good_code})}}
                ],
            },
            {"role": "tool", "tool_call_id": "c4", "name": "write_policy", "content": '{"ok": true}'},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": poison,
                "tool_calls": [{"id": "c5", "type": "function", "function": {"name": "run_rollouts", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c5",
                "name": "run_rollouts",
                "content": json.dumps({"success_rate": 1.0, "force_summary": {"all_within_bounds": True}}),
            },
        ],
    }


def test_clean_prose_validator() -> None:
    good = (
        "We have the task spec for `cluttered_pick_to_bin` on Franka FR3 at 50 Hz.\n\n"
        "Key geometry and constraints:\n"
        "- Read target_cube pose and bin_center live from `obs` every tick.\n"
        "- Approach above the cube, descend gently, close fingers, lift clear of clutter, and release inside the bin."
    )
    assert is_clean_prose_reasoning(good)
    poison = (
        "I have inspected task. Should design robust. Should understand geometry. "
        "Should have target yaw. Should have live. Should have phase init. Should have grasp target."
    )
    assert not is_clean_prose_reasoning(poison)
    assert not is_clean_prose_reasoning("Too short.")
    assert not is_clean_prose_reasoning(good[:-1])  # missing terminal punctuation


def test_build_sft_v7_separates_synthesis_repair_and_strips_poison() -> None:
    eval_task = next(iter(EVAL_TASKS))
    eps = [
        _make_fake_episode("cluttered_pick_to_bin"),
        _make_fake_episode(eval_task),  # must be filtered out
        _make_fake_episode("moving_puck_intercept", model="amazon/ergo-1.0"),  # excluded bedrock
        _make_fake_episode("bimanual_tray_lift", wc=0.0),  # rejected by WC filter
    ]
    rows, stats = build_sft_v7_dataset(eps, rewrite_with_llm=False)
    assert stats["clean_passing_episodes"] == 1
    assert stats["row_types"]["synthesis"] == 1
    assert stats["row_types"]["repair"] == 1
    assert stats["row_types"]["protocol_inspect"] == 1
    assert stats["row_types"]["protocol_rollout"] == 1
    assert stats["row_types"]["protocol_submit"] == 1
    assert stats["validation"]["eval_leaks"] == 0
    assert stats["validation"]["should_poison"] == 0

    # Repair row must have bad_code ONLY in earlier masked assistant turn, and good_code in final turn
    repair_rows = [r for r in rows if len(r["messages"]) == 9 and r["messages"][-1]["tool_calls"][0]["function"]["name"] == "write_policy"]
    assert len(repair_rows) == 1
    assert "bad_var" in repair_rows[0]["messages"][4]["tool_calls"][0]["function"]["arguments"]
    assert "franka_ik_step" in repair_rows[0]["messages"][-1]["tool_calls"][0]["function"]["arguments"]


def test_validate_catches_eval_leak() -> None:
    eval_task = next(iter(EVAL_TASKS))
    bad_row = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"Solve `{eval_task}`"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Inspect the task first.",
                "tool_calls": [{"id": "1", "type": "function", "function": {"name": "inspect_task", "arguments": "{}"}}],
            },
        ]
    }
    with pytest.raises(ValueError, match="EVAL LEAK"):
        validate_sft_v7_rows([bad_row])
