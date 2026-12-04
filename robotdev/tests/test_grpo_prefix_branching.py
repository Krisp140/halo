# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Tests for Offline GRPO deterministic tool-call IDs, prefix branching, tools schema, and Modal launcher CLI."""

from __future__ import annotations

import ast
import json
import pathlib
from typing import Any

from robotdev.agent.rollout_driver import EndpointConfig, _normalize_tool_calls
from robotdev.agent.tools import TOOL_SCHEMAS
from robotdev.data.build_offline_grpo import (
    build_turn_expanded_offline_grpo_rows,
    summarize_grpo_turn_depths,
)
from robotdev.data.collect_grpo_rollouts import collect_branched_grpo_rollouts
from robotdev.sim.tasks.registry import get_task


def test_normalize_tool_calls_overwrites_random_provider_ids() -> None:
    """Provider-generated random call IDs must be deterministically canonicalized."""
    a = _normalize_tool_calls(
        [{"id": "chatcmpl-tool-8a7b9c", "type": "function", "function": {"name": "run_rollouts", "arguments": '{"b": 2, "a": 1}'}}],
        turn_idx=2,
    )
    b = _normalize_tool_calls(
        [{"id": "call_random_xyz999", "type": "function", "function": {"name": "run_rollouts", "arguments": '{"a":1,"b":2}'}}],
        turn_idx=2,
    )
    assert a[0]["id"] == "call_t2_0"
    assert a == b


def test_offline_grpo_config_and_modal_launcher_signatures() -> None:
    """Verify Offline GRPO YAML sets tools_field: tools and Modal launcher exposes dataset_path."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    grpo_yaml = (repo_root / "robotdev/configs/nemotron_3.5_lightning_offline_grpo.yaml").read_text(encoding="utf-8")
    assert "tools_field: tools" in grpo_yaml

    modal_src = (repo_root / "robotdev/modal_jobs/train_halo.py").read_text(encoding="utf-8")
    tree = ast.parse(modal_src)
    fn_args: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("run_sft", "run_offline_grpo"):
            fn_args[node.name] = [a.arg for a in node.args.args]
    assert "dataset_path" in fn_args["run_sft"]
    assert "dataset_path" in fn_args["run_offline_grpo"]
    assert '"dataset": dataset_path' in modal_src


def test_offline_grpo_attaches_tools_and_canonicalizes_legacy_ids() -> None:
    """Offline GRPO rows include TOOL_SCHEMAS and group turns even when raw episodes have random IDs."""
    def _ep(uid: str, code: str, sr: float) -> dict[str, Any]:
        return {
            "task_name": "moving_puck_intercept",
            "split": "train",
            "whitecircle_score": 1.0,
            "final_eval_report": {"success_rate": sr, "latency": {"passed": True}},
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "solve"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": f"rand_{uid}_0", "type": "function", "function": {"name": "inspect_task", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": f"rand_{uid}_0", "name": "inspect_task", "content": '{"ok": true}'},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": f"rand_{uid}_1", "type": "function", "function": {"name": "write_policy", "arguments": json.dumps({"code": code})}}
                    ],
                },
            ],
        }

    rows = build_turn_expanded_offline_grpo_rows(
        [_ep("aaa", "code_bad", 0.0), _ep("bbb", "code_good", 1.0)],
        use_whitecircle_guard=False,
        min_group_size=2,
    )
    assert len(rows) == 1
    assert summarize_grpo_turn_depths(rows) == {2: 1}
    assert json.loads(rows[0]["tools"]) == TOOL_SCHEMAS
    expected_keys = {"role", "content", "reasoning_content", "tool_call_id", "name", "tool_calls"}
    assert all(set(m.keys()) == expected_keys for m in rows[0]["prompt"])
    assert all(set(c[0].keys()) == expected_keys for c in rows[0]["completions"])
    assert rows[0]["prompt"][2]["tool_calls"][0]["id"] == "call_t0_0"
    assert rows[0]["prompt"][3]["tool_call_id"] == "call_t0_0"


def test_prefix_branching_grpo_collector_generates_coding_and_debug_groups_on_gpu(tmp_path: pathlib.Path) -> None:
    """End-to-end GPU test: prefix-branching produces BOTH Turn-2 coding AND Turn-3+ debugging GRPO groups."""
    task = get_task("moving_puck_intercept")
    assert task.reference_policy is not None
    weak_policy = (
        "import numpy as np\n"
        "from robotdev.sim.robot_api import FRANKA_HOME_Q\n"
        "class Policy:\n"
        "    def step(self, obs):\n"
        "        _ = obs['objects']\n"
        "        return FRANKA_HOME_Q.copy()\n"
    )
    ep_cfg = EndpointConfig.from_provider("vllm", "mock/nemotron-sft")

    # Deterministic branching mock:
    # - On Turn 2 (after inspect_task, 1 prior assistant turn): alternate between weak_policy (which runs rollouts & fails)
    #   and strong reference_policy (which submits directly & passes).
    # - On Turn 3+ debugging branch (after failed run_rollouts): alternate between fixing with reference_policy vs keeping weak_policy.
    counters = {"t2": 0, "dbg": 0}

    def _mock_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        last = messages[-1]
        if last.get("role") == "tool" and last.get("name") == "inspect_task":
            idx = counters["t2"]
            counters["t2"] += 1
            code = task.reference_policy if idx % 2 == 1 else weak_policy
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": f"Turn 2 candidate {idx}",
                            "tool_calls": [
                                {
                                    "id": f"random_t2_{idx}",
                                    "type": "function",
                                    "function": {"name": "write_policy", "arguments": json.dumps({"code": code})},
                                }
                            ],
                        }
                    }
                ]
            }
        if last.get("role") == "tool" and last.get("name") == "write_policy":
            # Run rollouts on first write; submit on second write.
            writes = sum(1 for m in messages if m.get("role") == "tool" and m.get("name") == "write_policy")
            if writes == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "random_rr",
                                        "type": "function",
                                        "function": {"name": "run_rollouts", "arguments": json.dumps({"num_worlds": 2})},
                                    }
                                ],
                            }
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "random_sub", "type": "function", "function": {"name": "submit", "arguments": "{}"}}],
                        }
                    }
                ]
            }
        # After run_rollouts: if it passed, submit; if it failed, alternate debug fix vs weak retry!
        rep = json.loads(last.get("content") or "{}")
        if float(rep.get("success_rate", 0.0)) >= 0.75:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "random_sub2", "type": "function", "function": {"name": "submit", "arguments": "{}"}}],
                        }
                    }
                ]
            }
        d = counters["dbg"]
        counters["dbg"] += 1
        code = task.reference_policy if d % 2 == 1 else weak_policy
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": f"Debug attempt {d} after failure trace",
                        "tool_calls": [
                            {
                                "id": f"random_dbg_{d}",
                                "type": "function",
                                "function": {"name": "write_policy", "arguments": json.dumps({"code": code})},
                            }
                        ],
                    }
                }
            ]
        }

    summary = collect_branched_grpo_rollouts(
        ep_cfg,
        out_dir=tmp_path,
        task_names=["moving_puck_intercept"],
        group_size=2,
        seed_batches_per_task=1,
        debug_branches_per_batch=1,
        dev_worlds=2,
        verify_worlds=2,
        max_turns=6,
        completion_fn=_mock_llm,
    )
    depths = summary["grpo_unguarded_turn_depths"]
    assert 2 in depths and depths[2] >= 1, f"Missing Turn-2 coding GRPO group: {depths}"
    assert any(k >= 3 for k in depths), f"Missing Turn-3+ debugging GRPO group: {depths}"

    grpo_lines = [json.loads(line) for line in (tmp_path / "robotdev_offline_grpo_unguarded.jsonl").read_text().splitlines() if line.strip()]
    assert len(grpo_lines) >= 2
    for row in grpo_lines:
        assert json.loads(row["tools"]) == TOOL_SCHEMAS
        assert len(row["completions"]) >= 2
        assert max(row["rewards"]) > min(row["rewards"])
