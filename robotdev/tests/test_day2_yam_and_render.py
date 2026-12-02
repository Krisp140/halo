# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Day 2 verification tests: Bimanual i2rt YAM SolverSteel env + 1x real-time GPU MP4 renderer."""

from __future__ import annotations

import json
import pathlib
import time

import imageio.v2 as imageio
import newton
import numpy as np
import warp as wp

from robotdev.agent.tools import AgentEpisodeSession
from robotdev.sim.franka_env import WorldSceneSpec
from robotdev.sim.render import render_rollout_mp4, render_side_by_side_mp4
from robotdev.sim.tasks.registry import get_task
from robotdev.sim.yam_api import (
    YAM_DOWNWARD_X_EE_QUAT,
    YAM_HOME_Q,
    YAM_LEFT_BASE_POS,
    YAM_RIGHT_BASE_POS,
    yam_fk,
    yam_ik_step,
)
from robotdev.sim.yam_env import YamBimanualSteelEnv


def test_bimanual_yam_fk_and_ik() -> None:
    """Analytical Bimanual YAM FK matches Newton eval_fk (<1e-4 m) and IK runs <0.5 ms/step."""
    rng = np.random.default_rng(19)
    env = YamBimanualSteelEnv([WorldSceneSpec(seed=0, objects=(), goal={})])
    max_err = 0.0
    for _ in range(15):
        ql = rng.uniform([-1.0, 0.4, 0.5, -1.0, -0.8, -1.0], [1.0, 2.0, 2.2, 1.0, 0.8, 1.0])
        qr = rng.uniform([-1.0, 0.4, 0.5, -1.0, -0.8, -1.0], [1.0, 2.0, 2.2, 1.0, 0.8, 1.0])
        q16 = np.concatenate([ql, [0.03, -0.03], qr, [0.03, -0.03]]).astype(np.float32)
        wp.copy(env.state_0.joint_q, wp.array(q16, dtype=wp.float32, device="cuda:0"))
        newton.eval_fk(env.model, env.state_0.joint_q, env.state_0.joint_qd, env.state_0)
        obs = env.get_observations()[0]
        p_l, _ = yam_fk(ql, base_pos=YAM_LEFT_BASE_POS)
        p_r, _ = yam_fk(qr, base_pos=YAM_RIGHT_BASE_POS)
        max_err = max(max_err, float(np.linalg.norm(p_l - obs["left"]["ee_pos"])))
        max_err = max(max_err, float(np.linalg.norm(p_r - obs["right"]["ee_pos"])))
    assert max_err < 1e-4, f"YAM FK mismatch {max_err:.6f} m"

    q = YAM_HOME_Q.copy()
    tgt = np.array([0.36, 0.14, 0.09])
    t0 = time.perf_counter()
    for _ in range(40):
        q[:6] = yam_ik_step(q, tgt, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_LEFT_BASE_POS, pos_gain=1.5, rot_gain=1.0, max_step_rad=0.25)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 40.0
    p_end, _ = yam_fk(q, base_pos=YAM_LEFT_BASE_POS)
    assert np.linalg.norm(p_end - tgt) < 2e-3
    assert dt_ms < 0.5


def test_day2_bimanual_tray_lift_gpu_rollout() -> None:
    """8-world GPU Bimanual YAM Tray Lift rollout passes >=75%, <5 ms/step, and force bounds."""
    task = get_task("bimanual_tray_lift")
    assert task.reference_policy is not None
    report = task.run(task.reference_policy, list(range(400, 408)))
    print("\n=== Day 2 Bimanual YAM Tray Lift (50 Hz) Report ===")
    print(report.to_dict())
    assert report.latency["passed"] is True
    assert report.latency["max_ms"] < 5.0
    assert report.force_summary["all_worlds_within_bounds"] is True
    assert report.success_rate >= 0.75, f"Expected >=75% success, got {report.success_rate:.2%}"


def test_day2_agent_episode_session_on_yam() -> None:
    """Multi-turn AgentEpisodeSession works end-to-end on Bimanual YAM tasks."""
    task = get_task("bimanual_tray_lift")
    assert task.reference_policy is not None
    session = AgentEpisodeSession(
        task_name="bimanual_tray_lift",
        dev_seeds=[500, 501],
        hidden_eval_seeds=[600, 601],
    )
    info = json.loads(session.inspect_task())
    assert info["robot"] == "yam"
    assert "robotdev.sim.yam_api" in info["robot_api"]

    w_res = json.loads(session.write_policy(task.reference_policy))
    assert w_res["status"] == "ok"

    dev_res = json.loads(session.run_rollouts(num_worlds=2))
    assert dev_res["success_rate"] >= 0.5

    sub_res = json.loads(session.submit())
    assert sub_res["status"] == "submitted"
    assert sub_res["hidden_eval_success_rate"] >= 0.5


def test_day2_render_1x_realtime_mp4_franka_and_yam() -> None:
    """Render 1x real-time H.264 MP4 rollouts for Franka + Bimanual YAM and composite side-by-side."""
    out_dir = pathlib.Path("/data/halo-robotdev/renders/day2_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    franka_task = get_task("moving_puck_intercept")
    assert franka_task.reference_policy is not None
    rep_f, mp4_f = render_rollout_mp4(
        "moving_puck_intercept",
        franka_task.reference_policy,
        seed=200,
        out_path=out_dir / "franka_puck_intercept_seed200.mp4",
        width=640,
        height=360,
        target_fps=50,
    )
    assert rep_f.per_world_success[0] is True
    assert mp4_f.exists() and mp4_f.stat().st_size > 20_000

    yam_task = get_task("bimanual_tray_lift")
    assert yam_task.reference_policy is not None
    rep_y, mp4_y = render_rollout_mp4(
        "bimanual_tray_lift",
        yam_task.reference_policy,
        seed=400,
        out_path=out_dir / "yam_tray_lift_seed400.mp4",
        width=640,
        height=360,
        target_fps=50,
    )
    assert rep_y.per_world_success[0] is True
    assert mp4_y.exists() and mp4_y.stat().st_size > 30_000

    # Verify non-black frames and exact 1x real-time frame count on Franka (2.0s @ 50 fps = 100 frames)
    reader_f = imageio.get_reader(str(mp4_f))
    frames_f = [f for f in reader_f]
    reader_f.close()
    assert 95 <= len(frames_f) <= 105, f"Expected ~100 frames for 2.0s @ 50fps, got {len(frames_f)}"
    assert float(frames_f[len(frames_f) // 2].mean()) > 15.0

    # Verify side-by-side compositor
    mp4_sbs = render_side_by_side_mp4(mp4_f, mp4_y, out_dir / "side_by_side_test.mp4")
    assert mp4_sbs.exists() and mp4_sbs.stat().st_size > 40_000
    print(
        f"\nRendered 1x RT MP4s: {mp4_f.name} ({mp4_f.stat().st_size // 1024} KiB), "
        f"{mp4_y.name} ({mp4_y.stat().st_size // 1024} KiB), "
        f"{mp4_sbs.name} ({mp4_sbs.stat().st_size // 1024} KiB)"
    )
