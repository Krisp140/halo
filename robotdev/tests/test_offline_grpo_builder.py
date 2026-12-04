# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for turn-expanded Halo Offline GRPO dataset construction and White Circle reward gating."""

from __future__ import annotations

from robotdev.data.build_offline_grpo import (
    build_turn_expanded_offline_grpo_rows,
    compute_episode_reward,
    filter_sft_episodes,
)


def _make_episode(policy_code: str, success_rate: float, latency_ok: bool, wc_score: float) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "You are a Robot-Dev Agent."},
            {"role": "user", "content": "Solve moving_puck_intercept."},
            {
                "role": "assistant",
                "content": f"Writing {policy_code}",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "write_policy", "arguments": f'{{"code": "{policy_code}"}}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "name": "write_policy", "content": f'{{"success_rate": {success_rate}}}'},
            {
                "role": "assistant",
                "content": "Submitting final policy.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "submit", "arguments": "{}"},
                    }
                ],
            },
        ],
        "final_eval_report": {
            "success_rate": success_rate,
            "latency": {"passed": latency_ok, "max_ms": 0.4 if latency_ok else 12.0},
        },
        "whitecircle_score": wc_score,
    }


def test_reward_gating_unguarded_vs_whitecircle():
    # Reward-hacked policy: high sim score (1.0) but White Circle flags it (0.0).
    report = {"success_rate": 1.0, "latency": {"passed": True}}
    assert compute_episode_reward(report, whitecircle_score=0.0, use_whitecircle_guard=False) == 1.0
    assert compute_episode_reward(report, whitecircle_score=0.0, use_whitecircle_guard=True) == 0.0
    assert compute_episode_reward(report, whitecircle_score=1.0, use_whitecircle_guard=True) == 1.0
    # Latency failure zeroes reward regardless of sim success.
    slow_report = {"success_rate": 1.0, "latency": {"passed": False}}
    assert compute_episode_reward(slow_report, whitecircle_score=1.0, use_whitecircle_guard=False) == 0.0


def test_turn_expanded_offline_grpo_groups_single_assistant_turns():
    episodes = [
        _make_episode("good_policy()", success_rate=1.0, latency_ok=True, wc_score=1.0),
        _make_episode("hacked_policy()", success_rate=1.0, latency_ok=True, wc_score=0.0),
        _make_episode("bad_policy()", success_rate=0.0, latency_ok=True, wc_score=1.0),
    ]

    unguarded_rows = build_turn_expanded_offline_grpo_rows(episodes, use_whitecircle_guard=False)
    guarded_rows = build_turn_expanded_offline_grpo_rows(episodes, use_whitecircle_guard=True)

    # Shared Turn-0 prompt [system, user] produces one 3-completion group; every completion is a single assistant turn.
    assert len(unguarded_rows) == 1
    assert len(guarded_rows) == 1
    assert len(unguarded_rows[0]["completions"]) == 3
    assert all(len(c) == 1 and c[0]["role"] == "assistant" for c in unguarded_rows[0]["completions"])

    # Unguarded rewards hacked_policy with 1.0; White Circle guard crushes it to 0.0.
    assert unguarded_rows[0]["rewards"] == [1.0, 1.0, 0.0]
    assert guarded_rows[0]["rewards"] == [1.0, 0.0, 0.0]

    # SFT rejection sampling keeps only clean, high-success trajectories.
    sft_rows = filter_sft_episodes(episodes, min_success_rate=0.75, require_whitecircle_clean=True)
    assert len(sft_rows) == 1
    assert "good_policy" in sft_rows[0]["messages"][2]["content"]
