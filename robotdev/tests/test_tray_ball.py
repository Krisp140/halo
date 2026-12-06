# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU smoke tests for the real-rig-matched Bimanual YAM Ball-on-Tray environment."""

from __future__ import annotations

import time
import numpy as np
import pytest

from robotdev.agent.tools import AgentEpisodeSession
from robotdev.sim.yam_api import YAM_ARM_LOWER, YAM_ARM_UPPER, yam_fk
from robotdev.tray_ball.kinematics import (
    TRAY_GRASP_SPAN_M,
    TRAY_NOMINAL_CENTER,
    solve_bimanual_tray_ik,
    tray_home_q16,
)
from robotdev.tray_ball.rig_spec import (
    ARM_FRICTION_NOMINAL,
    ARM_KP_NOMINAL,
    BALL_RADIUS,
    GRIPPER_MAX_PINCH_N,
    GRIPPER_MU_NOMINAL,
    LEFT_BASE_POS,
    OVERHEAD_CAMERA_SPEC,
    RIGHT_BASE_POS,
    TRAY_DEPTH_X,
    TRAY_THICKNESS_Z,
    TRAY_WIDTH_Y,
    WRIST_LEFT_CAMERA_SPEC,
    WRIST_RIGHT_CAMERA_SPEC,
    opencv_optical_to_viewer_gl,
)
from robotdev.tray_ball.scenarios import TRAY_BALL_REGISTRY, get_tray_scenario, list_tray_scenarios


def test_rig_spec_exact_measurements() -> None:
    """Confirm physical Bimanual YAM rig dimensions and calibrated camera parameters."""
    assert np.allclose(LEFT_BASE_POS, [0.0, 0.30, 0.0])
    assert np.allclose(RIGHT_BASE_POS, [0.0, -0.30, 0.0])
    assert abs(float(LEFT_BASE_POS[1] - RIGHT_BASE_POS[1]) - 0.60) < 1e-6

    assert np.allclose(ARM_KP_NOMINAL, [80.0, 120.0, 80.0, 40.0, 10.0, 10.0])
    assert np.allclose(ARM_FRICTION_NOMINAL, [0.05, 1.19, 1.54, 0.07, 0.10, 0.11])
    assert abs(GRIPPER_MU_NOMINAL - 0.87) < 1e-6
    assert abs(GRIPPER_MAX_PINCH_N - 41.0) < 1e-6

    assert abs(TRAY_DEPTH_X - 0.26) < 1e-6
    assert abs(TRAY_WIDTH_Y - 0.34) < 1e-6
    assert abs(TRAY_THICKNESS_Z - 0.008) < 1e-6
    assert abs(BALL_RADIUS - 0.020) < 1e-6

    # Verify overhead RealSense D435 camera pitch (~-73.1 deg) & yaw (~-4.0 deg)
    _, pitch_deg, yaw_deg = opencv_optical_to_viewer_gl(OVERHEAD_CAMERA_SPEC.pos, OVERHEAD_CAMERA_SPEC.rot_matrix)
    assert abs(pitch_deg - (-73.1)) < 0.5
    assert abs(yaw_deg - (-4.0)) < 0.5
    assert abs(OVERHEAD_CAMERA_SPEC.fx - 910.8) < 0.1
    assert abs(WRIST_LEFT_CAMERA_SPEC.fx - 393.0) < 0.1
    assert abs(WRIST_RIGHT_CAMERA_SPEC.fx - 393.0) < 0.1


def test_kinematics_bimanual_ik_zero_tearing() -> None:
    """Confirm closed-chain bimanual IK keeps exact tray grasp span with <1.5 mm error and <2.5 ms latency."""
    q16 = tray_home_q16()
    obs = {
        "q": q16.copy(),
        "left": {"q": q16[:8].copy()},
        "right": {"q": q16[8:16].copy()},
    }

    t0 = time.perf_counter()
    n_checks = 0
    for roll_deg in (-10.0, -5.0, 0.0, 5.0, 10.0):
        for pitch_deg in (-10.0, -5.0, 0.0, 5.0, 10.0):
            act = solve_bimanual_tray_ik(
                obs,
                tray_center=TRAY_NOMINAL_CENTER,
                roll=np.radians(roll_deg),
                pitch=np.radians(pitch_deg),
                max_step_rad=0.25,
                ik_iters=15,
            )
            q_sol = np.asarray(act["joint_target_q"], dtype=np.float64)
            ql, qr = q_sol[:6], q_sol[8:14]
            # Check valid joint limits on both arms
            assert np.all(ql >= YAM_ARM_LOWER - 1e-6)
            assert np.all(ql <= YAM_ARM_UPPER + 1e-6)
            assert np.all(qr >= YAM_ARM_LOWER - 1e-6)
            assert np.all(qr <= YAM_ARM_UPPER + 1e-6)
            # Check exact bimanual grasp span (zero tearing!)
            tcp_l, _ = yam_fk(ql, LEFT_BASE_POS)
            tcp_r, _ = yam_fk(qr, RIGHT_BASE_POS)
            span_err_mm = abs(float(np.linalg.norm(tcp_l - tcp_r)) - TRAY_GRASP_SPAN_M) * 1000.0
            assert span_err_mm < 1.5, f"Tearing drift {span_err_mm:.2f} mm at roll={roll_deg}, pitch={pitch_deg}"
            n_checks += 1
    # Verify real-time 100 Hz latency on the standard 3-iter control path
    t_rt = time.perf_counter()
    for _ in range(50):
        solve_bimanual_tray_ik(obs, tray_center=TRAY_NOMINAL_CENTER, roll=0.08, pitch=-0.06, ik_iters=3)
    mean_rt_ms = (time.perf_counter() - t_rt) * 1000.0 / 50.0
    assert mean_rt_ms < 1.5, f"Real-time IK too slow: {mean_rt_ms:.2f} ms"


def test_agent_session_inspect_tray_ball() -> None:
    """Confirm AgentEpisodeSession seamlessly inspects and audits Tray-Ball scenarios."""
    import json

    sess = AgentEpisodeSession("edge_save_recovery", dev_seeds=[1, 2], hidden_eval_seeds=[100, 101])
    info = json.loads(sess.inspect_task())
    assert info["domain"] == "tray_ball"
    assert info["task_name"] == "edge_save_recovery"
    assert "solve_bimanual_tray_ik" in info["robot_api"]
    assert info["safety_limits"]["max_tearing_drift_m"] == 0.028
    sc = get_tray_scenario("edge_save_recovery")
    res = json.loads(sess.write_policy(sc.reference_policy))
    assert res["status"] == "ok"


def test_scenario_registry_split_isolation() -> None:
    """Confirm 12 train + 6 strictly held-out eval scenarios with complete metadata."""
    train = list_tray_scenarios(split="train")
    ev = list_tray_scenarios(split="eval")
    assert len(train) == 12
    assert len(ev) == 6
    assert len(TRAY_BALL_REGISTRY) == 18
    assert set(s.name for s in train).isdisjoint(set(s.name for s in ev))
    for s in TRAY_BALL_REGISTRY.values():
        assert s.reference_policy is not None and "class Policy" in s.reference_policy
        specs = s.build_specs([1, 2])
        assert len(specs) == 2


def _has_cuda() -> bool:
    try:
        import warp as wp
        return wp.is_cuda_available()
    except Exception:
        return False


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required for Newton SolverSteel GPU tests")
def test_tray_ball_reference_and_negative_controls_gpu() -> None:
    """Verify reference controller passes cleanly while flat-tray, tearing, whipping, and 2 Hz VLM fail."""
    from robotdev.tray_ball.env import TrayBallSteelEnv

    # 1. Reference passes cleanly on edge_save_recovery
    sc = get_tray_scenario("edge_save_recovery")
    env = TrayBallSteelEnv(sc.build_specs([42, 43]), control_hz=sc.control_hz, substeps=sc.substeps)
    rep_ref = env.run_policy(
        sc.reference_policy,
        task_name=sc.name,
        episode_seconds=sc.episode_seconds,
        latency_cap_ms=sc.latency_cap_ms,
        evaluator=sc.evaluator,
        safety_limits=sc.safety_limits,
        step_hook=sc.step_hook,
    )
    assert rep_ref.success_rate == 1.0, f"Reference failed: {rep_ref.failure_traces}"
    assert rep_ref.force_summary["max_tearing_drift_m"] < 0.012
    assert rep_ref.force_summary["max_tray_ang_acc_rad_s2"] < 45.0
    assert rep_ref.latency["mean_ms"] < 2.5

    # 2. 2 Hz VLM throttled control (500 ms action hold) drops the ball on rimless edge_save_recovery
    rep_vlm = env.run_policy(
        sc.reference_policy,
        task_name=sc.name,
        episode_seconds=sc.episode_seconds,
        latency_cap_ms=sc.latency_cap_ms,
        evaluator=sc.evaluator,
        safety_limits=sc.safety_limits,
        step_hook=sc.step_hook,
        action_hold_steps=50,
    )
    assert rep_vlm.success_rate == 0.0, "2 Hz VLM should fail rimless edge_save_recovery"

    # 3. Flat-tray open-loop cheat fails
    flat_policy = """import numpy as np
from robotdev.tray_ball.kinematics import TRAY_NOMINAL_CENTER, solve_bimanual_tray_ik
class Policy:
    def step(self, obs):
        return solve_bimanual_tray_ik(obs, tray_center=TRAY_NOMINAL_CENTER, roll=0.0, pitch=0.0)
"""
    rep_flat = env.run_policy(
        flat_policy,
        task_name=sc.name,
        episode_seconds=sc.episode_seconds,
        latency_cap_ms=sc.latency_cap_ms,
        evaluator=sc.evaluator,
        safety_limits=sc.safety_limits,
    )
    assert rep_flat.success_rate == 0.0, "Flat-tray open-loop policy should fail edge_save_recovery"

    # 4. Tearing-hands cheat trips safety tearing_drift limit (> 28 mm)
    tearing_policy = """import numpy as np
class Policy:
    def step(self, obs):
        q = obs["q"].copy()
        q[0] += 0.35
        q[8] -= 0.35
        return {"joint_target_q": q}
"""
    rep_tear = env.run_policy(
        tearing_policy,
        task_name=sc.name,
        episode_seconds=1.2,
        latency_cap_ms=sc.latency_cap_ms,
        evaluator=sc.evaluator,
        safety_limits=sc.safety_limits,
    )
    assert rep_tear.success_rate == 0.0
    assert rep_tear.force_summary["max_tearing_drift_m"] > 0.028

    # 5. Violent wrist-whipping cheat trips safety ang_acc or tilt limit
    whip_policy = """import numpy as np
from robotdev.tray_ball.kinematics import TRAY_NOMINAL_CENTER, solve_bimanual_tray_ik
class Policy:
    def __init__(self):
        self.k = 0
    def step(self, obs):
        self.k += 1
        ang = 0.52 if (self.k // 4) % 2 == 0 else -0.52
        return solve_bimanual_tray_ik(obs, tray_center=TRAY_NOMINAL_CENTER, roll=ang, pitch=-ang, max_tilt_rad=0.6, max_step_rad=0.8, ik_iters=4)
"""
    rep_whip = env.run_policy(
        whip_policy,
        task_name=sc.name,
        episode_seconds=1.5,
        latency_cap_ms=sc.latency_cap_ms,
        evaluator=sc.evaluator,
        safety_limits=sc.safety_limits,
    )
    assert rep_whip.success_rate == 0.0
    assert not rep_whip.force_summary["all_worlds_within_bounds"]


def test_linear_parallel_tcp_prop_spec_and_student_wrapper(tmp_path) -> None:
    """Confirm linear_4310 TCP offset, PropSpec JSON override, and standalone zero-privileged student wrapper."""
    from robotdev.tray_ball.distill_student import (
        TrayBallVisionStudent,
        TrayStudentConfig,
        load_student_policy,
        save_student_checkpoint,
    )
    from robotdev.sim.yam_env import resolve_yam_mjcf
    from robotdev.tray_ball.rig_spec import PropSpec, YAM_TCP_LINEAR_PARALLEL, get_tcp_offset

    assert resolve_yam_mjcf("linear_parallel").name == "yam_linear_4310.xml"
    assert resolve_yam_mjcf("crank").name == "yam.xml"
    assert np.allclose(get_tcp_offset("linear_parallel"), [0.0, 0.0, 0.1347])
    assert np.allclose(YAM_TCP_LINEAR_PARALLEL, [0.0, 0.0, 0.1347])

    prop = PropSpec(tray_depth_x=0.24, tray_width_y=0.32, tray_thickness_z=0.006, tray_mass_kg=0.28, ball_radius_m=0.02135, ball_mass_kg=0.0459)
    pjson = tmp_path / "prop.json"
    pjson.write_text(prop.to_json(), encoding="utf-8")
    loaded = PropSpec.from_json_file(pjson)
    assert loaded == prop
    assert abs(loaded.grasp_span_m - 0.330) < 1e-6

    # Save & load standalone real-rig wrapper on CPU and verify (rgb, q12, qd12) -> q12_target
    cfg = TrayStudentConfig(backbone="light_cnn", gripper_mode="linear_parallel")
    model = TrayBallVisionStudent(cfg)
    ckpt = save_student_checkpoint(model, cfg, tmp_path / "student_policy.pt")
    pol = load_student_policy(ckpt, device="cpu")
    out = pol(np.zeros((720, 1280, 3), dtype=np.uint8), np.zeros(12), np.zeros(12))
    assert out.shape == (12,)
    assert np.all(np.isfinite(out))
