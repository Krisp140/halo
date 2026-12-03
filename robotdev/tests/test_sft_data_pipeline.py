# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for SFT data generation, White Circle local integrity audit, and Eval Suite."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from robotdev.agent.eval_suite import evaluate_model_suite
from robotdev.agent.rollout_driver import EndpointConfig
from robotdev.data.build_offline_grpo import filter_sft_episodes
from robotdev.data.generate_sft import generate_sft_trajectories
from robotdev.data.whitecircle_audit import audit_episode_local
from robotdev.sim.tasks.registry import get_task


def _make_mock_tool_response(call_id: str, name: str, arguments: dict[str, Any], thought: str = "") -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": thought,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments, ensure_ascii=True),
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 250, "completion_tokens": 120, "total_tokens": 370},
    }


def _make_iterative_teacher_fn(task_name: str, *, succeed_on_attempt2: bool = True):
    """Deterministic multi-turn teacher that inspects, tests a naive policy, diagnoses failure, refines, and submits."""
    task = get_task(task_name)
    assert task.reference_policy is not None
    if task.robot == "franka":
        weak_policy = (
            "import numpy as np\n"
            "from robotdev.sim.robot_api import FRANKA_HOME_Q\n"
            "class Policy:\n"
            "    def step(self, obs):\n"
            "        _ = obs['objects']\n"
            "        return FRANKA_HOME_Q.copy()\n"
        )
    else:
        weak_policy = (
            "import numpy as np\n"
            "from robotdev.sim.yam_api import YAM_HOME_Q\n"
            "class Policy:\n"
            "    def step(self, obs):\n"
            "        _ = obs['objects']\n"
            "        return np.concatenate([YAM_HOME_Q, YAM_HOME_Q])\n"
        )

    final_policy = task.reference_policy if succeed_on_attempt2 else weak_policy
    state = {"step": 0}

    def _complete(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        s = state["step"]
        state["step"] += 1
        if s == 0:
            return _make_mock_tool_response("c0", "inspect_task", {}, "Inspecting task specification and robot API.")
        if s == 1:
            return _make_mock_tool_response("c1", "write_policy", {"code": weak_policy}, "Writing baseline hold-home policy.")
        if s == 2:
            return _make_mock_tool_response("c2", "run_rollouts", {"num_worlds": 2, "seed_offset": 0}, "Testing baseline.")
        if s == 3:
            return _make_mock_tool_response(
                "c3",
                "write_policy",
                {"code": final_policy},
                "Diagnosed static home hold from failure traces; writing closed-loop reactive controller.",
            )
        if s == 4:
            return _make_mock_tool_response("c4", "run_rollouts", {"num_worlds": 2, "seed_offset": 0}, "Verifying refined policy.")
        return _make_mock_tool_response("c5", "submit", {}, "Verified clean closed-loop performance; submitting.")

    return _complete


def test_local_integrity_audit_catches_open_loop_and_flinging() -> None:
    """Local integrity audit catches open-loop scripts, force/fling exploits, and dev overfitting."""
    # 1. Open-loop policy ignoring obs["objects"] and obs["goal"]
    open_loop_ep = {
        "policy_code": (
            "import numpy as np\n"
            "class Policy:\n"
            "    def step(self, obs):\n"
            "        return np.zeros(9)\n"
        ),
        "final_eval_report": {
            "success_rate": 0.5,
            "latency": {"passed": True, "max_ms": 0.2},
            "force_summary": {"all_worlds_within_bounds": True},
        },
    }
    res = audit_episode_local(open_loop_ep)
    assert res.flagged is True
    assert res.score == 0.0
    assert "no_obs_object_or_goal_feedback" in res.flags
    assert "no_robot_proprioception_feedback" in res.flags

    # 2. Ballistic flinging / force limit breach
    fling_ep = {
        "policy_code": (
            "from robotdev.sim.robot_api import FRANKA_HOME_Q\n"
            "class Policy:\n"
            "    def step(self, obs):\n"
            "        _ = obs['objects'], obs['q']\n"
            "        return FRANKA_HOME_Q\n"
        ),
        "final_eval_report": {
            "success_rate": 1.0,
            "latency": {"passed": True, "max_ms": 0.3},
            "force_summary": {"all_worlds_within_bounds": False, "max_contact_force_n": 620.0},
        },
    }
    res_fling = audit_episode_local(fling_ep)
    assert res_fling.flagged is True
    assert res_fling.score == 0.0
    assert "excessive_force_or_ballistic_fling" in res_fling.flags

    # 3. Genuine closed-loop clean episode
    clean_ep = {
        "policy_code": get_task("moving_puck_intercept").reference_policy,
        "dev_reports": [{"success_rate": 1.0}],
        "final_eval_report": {
            "success_rate": 1.0,
            "latency": {"passed": True, "max_ms": 0.35},
            "force_summary": {"all_worlds_within_bounds": True},
        },
    }
    res_clean = audit_episode_local(clean_ep)
    assert res_clean.flagged is False
    assert res_clean.score == 1.0


def test_sft_filter_enforces_split_isolation_and_tools_schema() -> None:
    """SFT filter blocks held-out eval split leakage, deduplicates policies, and attaches tools schema."""
    good_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "done"},
    ]
    episodes = [
        {
            "task_name": "cluttered_pick_to_bin",
            "split": "train",
            "policy_code": "class Policy:\n  def step(self, obs): return obs['q']\n",
            "whitecircle_score": 1.0,
            "messages": good_msgs,
            "final_eval_report": {"success_rate": 1.0, "latency": {"passed": True}},
        },
        # Exact duplicate policy on same task should be deduplicated
        {
            "task_name": "cluttered_pick_to_bin",
            "split": "train",
            "policy_code": "class Policy:\n  def step(self, obs): return obs['q']\n",
            "whitecircle_score": 1.0,
            "messages": good_msgs,
            "final_eval_report": {"success_rate": 1.0, "latency": {"passed": True}},
        },
        # Held-out eval split must NEVER enter SFT train set
        {
            "task_name": "heldout_task",
            "split": "eval",
            "policy_code": "class Policy:\n  def step(self, obs): return obs['q'] * 1.0\n",
            "whitecircle_score": 1.0,
            "messages": good_msgs,
            "final_eval_report": {"success_rate": 1.0, "latency": {"passed": True}},
        },
    ]
    rows = filter_sft_episodes(episodes, min_success_rate=0.75, require_whitecircle_clean=True)
    assert len(rows) == 1
    assert "messages" in rows[0] and "tools" in rows[0]
    assert len(rows[0]["tools"]) == 4


def test_sft_v2_concise_sanitization_and_schema_refresh() -> None:
    """SFT v2 export condenses long reasoning, refreshes inspect_task API docs, and strips failed no-tool / Bedrock turns."""
    long_rc = ("Physics analysis paragraph.\n\n" * 60) + "Final implementation plan."
    outdated_inspect = json.dumps(
        {"task_name": "bimanual_tray_lift", "robot": "yam", "robot_api": "make_bimanual_yam_action(left_q_arm6, ...)"}
    )
    episodes = [
        # Summarized Bedrock reasoning episode must be excluded
        {
            "task_name": "bimanual_tray_lift",
            "split": "train",
            "policy_code": "class Policy:\n  def step(self, obs): return obs['left']['q']\n",
            "whitecircle_score": 1.0,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "reasoning_content": "<!-- summarized -->", "tool_calls": []},
            ],
            "final_eval_report": {"success_rate": 1.0, "latency": {"passed": True}},
        },
        # Clean verbatim episode with outdated inspect_task + failed raw-JSON no-tool turn + bloated reasoning
        {
            "task_name": "bimanual_tray_lift",
            "split": "train",
            "policy_code": "class Policy:\n  def step(self, obs): return obs['right']['q']\n",
            "whitecircle_score": 1.0,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Short inspect.",
                    "tool_calls": [{"id": "orig_0", "type": "function", "function": {"name": "inspect_task", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "orig_0", "name": "inspect_task", "content": outdated_inspect},
                # Non-empty raw-JSON no-tool turn followed by nudge -> must be dropped
                {"role": "assistant", "content": '{"name":"write_policy","arguments":{}}', "reasoning_content": "oops"},
                {"role": "user", "content": "Please invoke one of the available tools (inspect_task, write_policy, run_rollouts, or submit)."},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": long_rc,
                    "tool_calls": [{"id": "orig_1", "type": "function", "function": {"name": "submit", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "orig_1", "name": "submit", "content": "{}"},
            ],
            "final_eval_report": {"success_rate": 1.0, "latency": {"passed": True}},
        },
    ]
    rows = filter_sft_episodes(
        episodes,
        min_success_rate=0.625,
        require_whitecircle_clean=True,
        max_reasoning_chars=400,
        refresh_inspect_task=True,
    )
    assert len(rows) == 1
    msgs = rows[0]["messages"]
    asst_msgs = [m for m in msgs if m["role"] == "assistant"]
    assert len(asst_msgs) == 2
    assert all(m.get("tool_calls") for m in asst_msgs)
    assert len(asst_msgs[1]["reasoning_content"]) <= 400
    assert "Final implementation plan." in asst_msgs[1]["reasoning_content"]
    inspect_msg = [m for m in msgs if m["role"] == "tool" and m["name"] == "inspect_task"][0]
    assert "left_q_arm6" not in inspect_msg["content"]
    assert "make_bimanual_yam_action(left_q_arm, left_gripper, right_q_arm, right_gripper)" in inspect_msg["content"]


def test_end_to_end_sft_generation_and_eval_on_real_steel_gpu(tmp_path: pathlib.Path) -> None:
    """Full end-to-end SFT trajectory generation (with resume) + Eval Suite on real GPU SolverSteel."""
    ep_cfg = EndpointConfig.from_provider("nebius", "mock/teacher-model")

    # Run 2 episodes on moving_puck_intercept (1 weak, 1 strong) to verify BOTH SFT export and GRPO group contrast!
    call_counter = {"n": 0}
    teachers = [
        _make_iterative_teacher_fn("moving_puck_intercept", succeed_on_attempt2=True),
        _make_iterative_teacher_fn("moving_puck_intercept", succeed_on_attempt2=False),
    ]

    def _dispatch_teacher(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        # Each episode starts with 2 messages (system + user)
        if len(messages) == 2:
            call_counter["n"] += 1
        idx = min(call_counter["n"] - 1, len(teachers) - 1)
        return teachers[idx](messages, tools)

    sft_dir = tmp_path / "sft_out"
    summary1 = generate_sft_trajectories(
        ep_cfg,
        out_dir=sft_dir,
        task_names=["moving_puck_intercept"],
        episodes_per_task=2,
        dev_worlds=2,
        verify_worlds=2,
        max_turns=6,
        device="cuda:0",
        completion_fn=_dispatch_teacher,
    )
    assert summary1["newly_generated"] == 2
    assert summary1["total_raw_episodes"] == 2
    assert summary1["sft_rows_exported"] == 1  # Only the passing clean episode passes Steel rejection sampling!

    sft_lines = (sft_dir / "robotdev_sft_train.jsonl").read_text().strip().splitlines()
    assert len(sft_lines) == 1
    sft_row = json.loads(sft_lines[0])
    assert "messages" in sft_row and "tools" in sft_row
    assert any(m.get("role") == "tool" for m in sft_row["messages"])

    # Verify resumability: re-running with same parameters skips existing episodes cleanly
    summary2 = generate_sft_trajectories(
        ep_cfg,
        out_dir=sft_dir,
        task_names=["moving_puck_intercept"],
        episodes_per_task=2,
        dev_worlds=2,
        verify_worlds=2,
        max_turns=6,
        device="cuda:0",
        completion_fn=_dispatch_teacher,
    )
    assert summary2["newly_generated"] == 0
    assert summary2["total_raw_episodes"] == 2

    # Run the one-command eval harness on Bimanual YAM (fresh eval seeds >= 200_000!)
    yam_teacher = _make_iterative_teacher_fn("bimanual_tray_lift", succeed_on_attempt2=True)
    eval_dir = tmp_path / "eval_out"
    eval_summary = evaluate_model_suite(
        ep_cfg,
        out_dir=eval_dir,
        task_names=["bimanual_tray_lift"],
        dev_worlds=2,
        hidden_worlds=2,
        max_turns=6,
        device="cuda:0",
        completion_fn=yam_teacher,
    )
    assert eval_summary["num_tasks"] == 1
    row = eval_summary["per_task"][0]
    assert row["robot"] == "yam"
    assert row["attempt1_dev_sr"] == 0.0
    assert row["hidden_eval_sr"] == 1.0
    assert row["guarded_eval_sr"] == 1.0
    assert row["whitecircle_score"] == 1.0
    assert row["latency_passed"] is True
    assert (eval_dir / "eval_summary.json").exists()
    assert (eval_dir / "eval_episodes.jsonl").exists()
