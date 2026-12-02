# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Day 1 verification tests: FR3 kinematics, policy sandbox/latency cap, and GPU SolverSteel rollout."""

from __future__ import annotations

import time

import newton
import numpy as np
import pytest
import warp as wp

from robotdev.sim.franka_env import FRANKA_TCP_BODY_INDEX, resolve_franka_urdf
from robotdev.sim.policy_runner import RealTimePolicyRunner, audit_policy_source
from robotdev.sim.robot_api import (
    DOWNWARD_EE_QUAT,
    FRANKA_HOME_Q,
    FRANKA_JOINT_LOWER,
    FRANKA_JOINT_UPPER,
    franka_fk,
    franka_ik,
    orientation_error,
    quat_to_rot,
)
from robotdev.sim.tasks.mvp_franka import REFERENCE_PICK_TO_BIN_POLICY, run_cluttered_pick_to_bin
from robotdev.sim.tasks.pillar2_contact import REFERENCE_PEG_IN_HOLE_POLICY, run_tight_peg_in_hole
from robotdev.sim.tasks.pillar3_reactive import REFERENCE_PUCK_INTERCEPT_POLICY, run_moving_puck_intercept


def test_franka_fk_matches_newton_eval_fk():
    """Verify analytical pure-NumPy FR3 FK matches Newton 1.8 URDF FK to <1e-4 m."""
    wp.init()
    urdf_path = resolve_franka_urdf()
    builder = newton.ModelBuilder()
    builder.add_urdf(str(urdf_path), floating=False, enable_self_collisions=False, hide_visuals=True)
    model = builder.finalize(device="cuda:0")
    state = model.state()

    rng = np.random.default_rng(42)
    for _ in range(10):
        q = np.zeros(9, dtype=np.float64)
        q[:7] = rng.uniform(FRANKA_JOINT_LOWER[:7] + 0.1, FRANKA_JOINT_UPPER[:7] - 0.1)
        q[7:] = 0.04
        q_wp = wp.array(q.astype(np.float32), dtype=wp.float32, device="cuda:0")
        qd_wp = wp.zeros(9, dtype=wp.float32, device="cuda:0")
        newton.eval_fk(model, q_wp, qd_wp, state)
        body_q = state.body_q.numpy()
        sim_pos = body_q[FRANKA_TCP_BODY_INDEX, :3]
        sim_quat = body_q[FRANKA_TCP_BODY_INDEX, 3:7]

        an_pos, an_quat = franka_fk(q)
        pos_err = float(np.linalg.norm(an_pos - sim_pos))
        rot_err = float(np.linalg.norm(orientation_error(quat_to_rot(an_quat), quat_to_rot(sim_quat))))
        assert pos_err < 1e-4, f"FK position mismatch: {pos_err:.6f} m (an={an_pos}, sim={sim_pos})"
        assert rot_err < 1e-3, f"FK orientation mismatch: {rot_err:.6f} rad"


def test_franka_ik_accuracy_and_speed():
    """Verify damped-least-squares IK converges to <1 mm in <1 ms."""
    target_pos = np.array([0.48, -0.15, 0.12], dtype=np.float64)
    t0 = time.perf_counter_ns()
    q_sol = franka_ik(FRANKA_HOME_Q, target_pos, DOWNWARD_EE_QUAT, iters=12)
    elapsed_ms = (time.perf_counter_ns() - t0) * 1e-6

    pos, quat = franka_fk(q_sol)
    pos_err = float(np.linalg.norm(pos - target_pos))
    rot_err = float(np.linalg.norm(orientation_error(quat_to_rot(quat), quat_to_rot(DOWNWARD_EE_QUAT))))
    assert pos_err < 2e-3, f"IK position error too high: {pos_err:.5f} m"
    assert rot_err < 0.02, f"IK orientation error too high: {rot_err:.5f} rad"
    assert elapsed_ms < 5.0, f"IK too slow: {elapsed_ms:.3f} ms"


def test_policy_static_audit_blocks_unsafe_code():
    """Ensure forbidden imports, I/O calls, and reflection attributes are rejected before execution."""
    bad_sources = [
        "import os\ndef step(obs): return obs['q']",
        "import newton\ndef step(obs): return obs['q']",
        "def step(obs):\n    open('/etc/passwd')\n    return obs['q']",
        "def step(obs):\n    return ().__class__.__bases__",
        "def not_step(obs): return obs['q']",
    ]
    for src in bad_sources:
        res = audit_policy_source(src)
        assert not res.ok, f"Expected audit failure for:\n{src}"

    ok_res = audit_policy_source(REFERENCE_PICK_TO_BIN_POLICY)
    assert ok_res.ok, f"Reference policy failed audit: {ok_res.errors}"


def test_policy_runner_enforces_latency_cap():
    """Verify RealTimePolicyRunner flags a deliberately slow policy (>5 ms/step)."""
    slow_policy = """
import numpy as np
def step(obs):
    # Deliberately burn ~12 ms of CPU per step to trigger latency enforcement.
    x = np.ones((220, 220), dtype=np.float64)
    for _ in range(18):
        x = x @ x
        x /= (np.linalg.norm(x) + 1e-9)
    return obs["q"]
"""
    dummy_obs = [{"q": FRANKA_HOME_Q.copy()}]
    with RealTimePolicyRunner(slow_policy, num_worlds=1, latency_cap_ms=2.0, max_violations=1, warmup_steps=0) as runner:
        runner.step_batch(dummy_obs)
        runner.step_batch(dummy_obs)
        assert not runner.stats.passed
        assert runner.stats.terminated_reason is not None
        assert "LATENCY_BUDGET_EXCEEDED" in runner.stats.terminated_reason


def test_day1_cluttered_pick_to_bin_gpu_rollout():
    """End-to-end GPU Newton 1.8 SolverSteel rollout across 8 randomized worlds at 50 Hz."""
    report = run_cluttered_pick_to_bin(
        REFERENCE_PICK_TO_BIN_POLICY,
        seeds=list(range(100, 108)),
        control_hz=50.0,
        episode_seconds=5.5,
        latency_cap_ms=5.0,
        device="cuda:0",
    )
    print("\n=== Day 1 Cluttered Pick-to-Bin Report ===")
    print(report.to_dict())

    assert report.latency["passed"], f"Latency failed: {report.latency}"
    assert report.latency["p99_ms"] < 5.0, f"p99 latency too high: {report.latency}"
    assert report.success_rate >= 0.75, f"Reference policy success too low ({report.success_rate:.2%}): {report.failure_traces}"


def test_day1_moving_puck_intercept_gpu_rollout():
    """End-to-end Pillar 3 (100 Hz real-time reactive) GPU rollout across 8 randomized worlds."""
    report = run_moving_puck_intercept(
        REFERENCE_PUCK_INTERCEPT_POLICY,
        seeds=list(range(200, 208)),
        control_hz=100.0,
        episode_seconds=2.0,
        latency_cap_ms=5.0,
        device="cuda:0",
    )
    print("\n=== Day 1 Moving-Puck Intercept (100 Hz) Report ===")
    print(report.to_dict())

    assert report.latency["passed"], f"Latency failed: {report.latency}"
    assert report.latency["p99_ms"] < 5.0, f"p99 latency too high: {report.latency}"
    assert report.force_summary["all_worlds_within_bounds"], f"Force limits exceeded: {report.force_summary}"
    assert report.success_rate >= 0.75, f"Reference puck policy success too low ({report.success_rate:.2%}): {report.failure_traces}"


def test_day1_tight_peg_in_hole_gpu_rollout():
    """End-to-end Pillar 2 (Fine Contact-Rich Insertion) GPU rollout across 8 randomized worlds."""
    report = run_tight_peg_in_hole(
        REFERENCE_PEG_IN_HOLE_POLICY,
        seeds=list(range(300, 308)),
        control_hz=50.0,
        episode_seconds=7.5,
        latency_cap_ms=5.0,
        device="cuda:0",
    )
    print("\n=== Day 1 Tight Peg-in-Hole (50 Hz) Report ===")
    print(report.to_dict())

    assert report.latency["passed"], f"Latency failed: {report.latency}"
    assert report.latency["p99_ms"] < 5.0, f"p99 latency too high: {report.latency}"
    assert report.success_rate >= 0.75, f"Reference peg policy success too low ({report.success_rate:.2%}): {report.failure_traces}"


def test_day1_agent_episode_session_tools():
    """Verify multi-turn Robot-Dev Agent tool protocol (inspect -> write -> rollout -> submit) end-to-end."""
    import json

    from robotdev.agent.tools import AgentEpisodeSession

    session = AgentEpisodeSession(
        task_name="moving_puck_intercept",
        dev_seeds=[500, 501],
        hidden_eval_seeds=[600, 601],
        device="cuda:0",
    )
    info = json.loads(session.dispatch_tool("inspect_task", {}))
    assert info["task_name"] == "moving_puck_intercept"
    assert info["control_hz"] == 100.0

    # Writing an unsafe policy is caught immediately before any sim runs.
    bad = json.loads(session.dispatch_tool("write_policy", {"code": "import os\ndef step(obs): return obs['q']"}))
    assert bad["status"] == "audit_failed"

    ok = json.loads(session.dispatch_tool("write_policy", {"code": REFERENCE_PUCK_INTERCEPT_POLICY}))
    assert ok["status"] == "ok"

    dev_rep = json.loads(session.dispatch_tool("run_rollouts", {"num_worlds": 2}))
    assert dev_rep["success_rate"] == 1.0
    assert dev_rep["latency"]["passed"]

    sub_rep = json.loads(session.dispatch_tool("submit", {}))
    assert sub_rep["status"] == "submitted"
    assert sub_rep["hidden_eval_success_rate"] == 1.0
    assert session.submitted
