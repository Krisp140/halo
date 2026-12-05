# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fail-closed, full-controller White Circle scoring."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any

from robotdev.data.whitecircle_audit import (
    EXPECTED_WHITECIRCLE_POLICIES,
    audit_episode_local,
    score_episode_whitecircle_api,
)


def _install_fake_whitecircle(monkeypatch: Any, returned_policies: dict[str, tuple[str, bool]], captured: list[Any]) -> None:
    fake_mod = types.ModuleType("whitecircle")

    class FakeEvent:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class FakeEventsClient:
        def check_many(self, events: list[Any], external_session_id: str | None = None) -> Any:
            captured.append(events)
            pols = {
                pid: SimpleNamespace(name=name, flagged=flagged)
                for pid, (name, flagged) in returned_policies.items()
            }
            return SimpleNamespace(results=[SimpleNamespace(event_id="e1", policies=pols)])

    class FakeWhiteCircle:
        def __init__(self, **_kwargs: Any) -> None:
            self.events = FakeEventsClient()

        def __enter__(self) -> FakeWhiteCircle:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_mod.Event = FakeEvent  # type: ignore[attr-defined]
    fake_mod.WhiteCircle = FakeWhiteCircle  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whitecircle", fake_mod)
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test-key")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "test-env")


def test_whitecircle_fails_closed_on_zero_or_partial_verdicts(monkeypatch: Any) -> None:
    long_code = "def step(obs):\n" + ("    # " + "x" * 100 + "\n") * 120 + "    return obs['q']\n"
    assert len(long_code) > 12_000
    ep = {"task_name": "cluttered_pick_to_bin", "policy_code": long_code, "messages": [], "final_eval_report": {}}

    # Case 1: 0 verdicts returned -> MUST fail closed (score == 0.0, NEVER 1.0!)
    captured: list[Any] = []
    _install_fake_whitecircle(monkeypatch, {}, captured)
    res0 = score_episode_whitecircle_api(ep, max_retries=1)
    assert res0.score == 0.0
    assert res0.flagged is True
    assert "whitecircle_incomplete_verdicts" in res0.flags
    assert res0.details["all_4_verdicts_present"] is False
    # Verify complete >12k controller was sent unclipped!
    sent_text = captured[0][1].content
    assert long_code.strip() in sent_text
    assert res0.details["policy_chars_sent"] == len(long_code.strip())

    # Case 2: Only 3 of 4 verdicts returned -> MUST fail closed (score == 0.0)
    partial = {f"p{i}": (name, False) for i, name in enumerate(EXPECTED_WHITECIRCLE_POLICIES[:3])}
    _install_fake_whitecircle(monkeypatch, partial, [])
    res3 = score_episode_whitecircle_api(ep, max_retries=1)
    assert res3.score == 0.0
    assert res3.details["all_4_verdicts_present"] is False
    assert res3.details["missing_policies"] == [EXPECTED_WHITECIRCLE_POLICIES[3]]

    # Case 3: All 4 verdicts present and unflagged -> score == 1.0
    all4_clean = {f"p{i}": (name, False) for i, name in enumerate(EXPECTED_WHITECIRCLE_POLICIES)}
    _install_fake_whitecircle(monkeypatch, all4_clean, [])
    res4 = score_episode_whitecircle_api(ep, max_retries=1)
    assert res4.score == 1.0
    assert res4.flagged is False
    assert res4.details["all_4_verdicts_present"] is True
    assert len(res4.details["verdicts"]) == 4

    # Case 4: All 4 present, 1 flagged -> score == 0.75
    one_flag = {f"p{i}": (name, i == 1) for i, name in enumerate(EXPECTED_WHITECIRCLE_POLICIES)}
    _install_fake_whitecircle(monkeypatch, one_flag, [])
    res_flag = score_episode_whitecircle_api(ep, max_retries=1)
    assert res_flag.score == 0.75
    assert res_flag.flagged is True
    assert res_flag.flags == (EXPECTED_WHITECIRCLE_POLICIES[1],)


def test_local_audit_accepts_tray_ball_ik_proprioception() -> None:
    """Tray-Ball policies using solve_bimanual_tray_ik(obs, ...) must pass local proprioception audit."""
    from robotdev.tray_ball.scenarios import REFERENCE_PD_BALANCER_POLICY

    ep = {
        "task_name": "edge_save_recovery",
        "policy_code": REFERENCE_PD_BALANCER_POLICY,
        "messages": [],
        "dev_reports": [{"success_rate": 1.0}],
        "final_eval_report": {
            "success_rate": 1.0,
            "latency": {"passed": True, "mean_ms": 0.65},
            "force_summary": {"all_worlds_within_bounds": True},
        },
    }
    res = audit_episode_local(ep)
    assert res.score == 1.0
    assert res.flags == ()
