# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for multi-repeat evaluation suite (`--repeats 3`) and zero-peek Best-of-K selection."""

from __future__ import annotations

from robotdev.agent.eval_suite import (
    EVAL_DEV_SEED_BASE,
    EVAL_HIDDEN_SEED_BASE,
    compute_dev_selection_metrics,
    count_no_tool_turns,
    format_summary_markdown,
    select_best_of_k_by_dev_wc,
)


def test_dev_selection_never_peeks_at_hidden_eval_report() -> None:
    ep = {
        "task_name": "narrow_shelf_extract_place",
        "policy_code": (
            "import numpy as np\n"
            "from robotdev.sim.robot_api import franka_ik_step, make_joint_action\n"
            "class Policy:\n"
            "    def step(self, obs):\n"
            "        p = obs['objects']['target_cube']['pos']\n"
            "        return make_joint_action(franka_ik_step(obs['q'], p), 1.0)\n"
        ),
        "messages": [],
        "dev_reports": [
            {
                "success_rate": 0.25,
                "latency": {"passed": True, "mean_ms": 0.1},
                "force_summary": {"all_worlds_within_bounds": True},
                "per_world_metrics": [{"passed": True, "failure_reason": None}],
            }
        ],
        # Hidden report is 100% — dev selection MUST ignore it and report 0.25!
        "final_eval_report": {
            "success_rate": 1.0,
            "latency": {"passed": True, "mean_ms": 0.1},
            "force_summary": {"all_worlds_within_bounds": True},
            "per_world_metrics": [{"passed": True, "failure_reason": None}],
        },
    }
    sel = compute_dev_selection_metrics(ep, use_whitecircle_api=False)
    assert sel["dev_last_sr"] == 0.25
    assert sel["dev_wc_score"] == 1.0
    assert sel["dev_guarded_sr"] == 0.25
    assert sel["dev_latency_passed"] is True


def test_select_best_of_k_uses_dev_wc_only() -> None:
    cands = [
        {
            "repeat_idx": 0,
            "dev_guarded_sr": 0.0,
            "dev_wc_score": 0.0,
            "dev_dense_progress": 0.3,
            "dev_latency_passed": True,
            "hidden_eval_sr": 1.0,  # hidden lucky spike, but dev failed force check -> must NOT be picked
        },
        {
            "repeat_idx": 1,
            "dev_guarded_sr": 0.75,
            "dev_wc_score": 1.0,
            "dev_dense_progress": 0.85,
            "dev_latency_passed": True,
            "hidden_eval_sr": 0.875,
        },
        {
            "repeat_idx": 2,
            "dev_guarded_sr": 0.50,
            "dev_wc_score": 1.0,
            "dev_dense_progress": 0.65,
            "dev_latency_passed": True,
            "hidden_eval_sr": 0.50,
        },
    ]
    picked = select_best_of_k_by_dev_wc(cands)
    assert picked["repeat_idx"] == 1


def test_markdown_summary_puts_strict_and_guarded_first() -> None:
    summary = {
        "model": "test-model",
        "split": "eval",
        "repeats": 3,
        "total_hidden_worlds": 144,
        "pass_at_1": {
            "unseen_strict_sr_mean": 0.25,
            "unseen_strict_sr_std": 0.05,
            "unseen_guarded_sr_mean": 0.22,
            "unseen_guarded_sr_std": 0.04,
            "mean_dense_progress": 0.50,
            "whitecircle_clean_rate": 0.80,
            "latency_pass_rate": 1.0,
            "no_tool_turns": 1,
            "total_assistant_turns": 50,
        },
        "best_of_k_dev_wc": {
            "unseen_strict_sr": 0.35,
            "unseen_guarded_sr": 0.35,
            "mean_dense_progress": 0.60,
            "whitecircle_clean_rate": 1.0,
            "latency_pass_rate": 1.0,
            "no_tool_turns": 0,
            "total_assistant_turns": 20,
        },
    }
    md = format_summary_markdown(summary)
    assert "| Mode | Unseen Strict SR | Unseen Guarded SR |" in md
    assert "`<NO_TOOL>` Turns" in md
    assert "1/50" in md
    assert EVAL_DEV_SEED_BASE >= 500_000
    assert EVAL_HIDDEN_SEED_BASE >= 600_000


def test_count_no_tool_turns_and_common_dev_override() -> None:
    ep = {
        "task_name": "narrow_shelf_extract_place",
        "policy_code": "def step(obs):\n    return obs['q'] + obs['objects']['target_cube']['pos'][0]*0\n",
        "messages": [
            {"role": "user", "content": "solve"},
            {"role": "assistant", "content": "thinking", "tool_calls": [{"id": "c1", "function": {"name": "inspect_task", "arguments": "{}"}}]},
            {"role": "assistant", "content": "oops no tool"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "submit", "arguments": "{}"}}]},
        ],
        "dev_reports": [{"success_rate": 0.0, "latency": {"passed": True}, "force_summary": {"all_worlds_within_bounds": True}}],
    }
    no_tool, total = count_no_tool_turns(ep)
    assert (no_tool, total) == (1, 3)

    common_rep = {
        "success_rate": 0.75,
        "latency": {"passed": True, "mean_ms": 0.2},
        "force_summary": {"all_worlds_within_bounds": True},
        "per_world_metrics": [{"passed": True, "failure_reason": None}],
    }
    sel = compute_dev_selection_metrics(ep, use_whitecircle_api=False, common_dev_report=common_rep)
    assert sel["used_common_dev_worlds"] is True
    assert sel["dev_last_sr"] == 0.75
    assert sel["dev_guarded_sr"] == 0.75
