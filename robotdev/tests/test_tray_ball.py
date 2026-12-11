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


def test_v2_vertical_linear_4310_grasp_forward_clamp_and_wide_crop(tmp_path) -> None:
    """Confirm v2 vertical linear_4310 jaws (j6=0, yaw=+-35 deg), forward-bite PropSpec, and wide u-crop persistence."""
    from robotdev.tray_ball.distill_student import (
        TrayBallVisionStudent,
        TrayStudentConfig,
        crop_overhead_for_student,
        load_student_policy,
        save_student_checkpoint,
    )
    from robotdev.tray_ball.kinematics import (
        R_LEFT_GRASP_LINEAR,
        R_RIGHT_GRASP_LINEAR,
        get_grasp_orientations,
        resolve_nominal_tray_center,
        solve_bimanual_tray_pose_q16,
        tray_pose_to_hand_targets,
    )
    from robotdev.tray_ball.rig_spec import PropSpec

    # 1. Stage A default PropSpec remains untouched
    p_def = PropSpec()
    assert p_def.grasp_x_local == 0.0
    assert p_def.grasp_span_override_m is None
    assert p_def.tray_nominal_center is None

    # 2. Outward-D405 vertical linear_4310 grasp on unmodified yam_linear_4310.xml:
    #    Left: +X_l6 = [0, 0, -1], +Y_l6 outward (+Y), j6_L = -90 deg
    #    Right: +X_l6 = [0, 0, +1], +Y_l6 outward (-Y), j6_R = +90 deg
    r_l, r_r = get_grasp_orientations("linear_parallel")
    assert np.allclose(r_l, R_LEFT_GRASP_LINEAR)
    assert np.allclose(r_r, R_RIGHT_GRASP_LINEAR)
    assert np.allclose(r_l[:, 0], [0.0, 0.0, -1.0], atol=1e-6)
    assert np.allclose(r_r[:, 0], [0.0, 0.0, +1.0], atol=1e-6)
    assert r_l[1, 1] > 0.7 and r_r[1, 1] < -0.7, "Wrist camera (+Y_l6) must point outward away from board"
    assert np.allclose(r_l[:, 2], [np.cos(np.radians(-35.0)), np.sin(np.radians(-35.0)), 0.0], atol=1e-6)
    assert np.allclose(r_r[:, 2], [np.cos(np.radians(+35.0)), np.sin(np.radians(+35.0)), 0.0], atol=1e-6)

    # 3. 14" x 11" forward-side clamping PropSpec round-trips & places TCPs at x=0.32, y=+-0.163, z=0.22 with j6 = -/+90 deg
    prop = PropSpec(
        tray_depth_x=0.2794,
        tray_width_y=0.3556,
        tray_thickness_z=0.005,
        tray_mass_kg=0.12,
        ball_radius_m=0.02135,
        ball_mass_kg=0.045,
        grasp_span_override_m=0.326,
        grasp_x_local=0.10,
        tray_nominal_center=(0.22, 0.0, 0.22),
    )
    assert PropSpec.from_dict(prop.to_dict()) == prop
    assert abs(prop.grasp_span_m - 0.326) < 1e-9
    c = resolve_nominal_tray_center(prop_spec=prop)
    assert np.allclose(c, [0.22, 0.0, 0.22], atol=1e-6)
    p_l, _, p_r, _ = tray_pose_to_hand_targets(c, 0.0, 0.0, 0.0, gripper_mode="linear_parallel", prop_spec=prop)
    assert np.allclose(p_l, [0.32, +0.163, 0.22], atol=1e-6)
    assert np.allclose(p_r, [0.32, -0.163, 0.22], atol=1e-6)

    q16 = solve_bimanual_tray_pose_q16(c, 0.0, 0.0, 0.0, gripper_mode="linear_parallel", prop_spec=prop, iters=25)
    assert abs(float(np.degrees(q16[5])) - (-90.0)) < 1.0, f"Expected left j6 ~ -90 deg, got {np.degrees(q16[5]):.2f} deg"
    assert abs(float(np.degrees(q16[13])) - (+90.0)) < 1.0, f"Expected right j6 ~ +90 deg, got {np.degrees(q16[13]):.2f} deg"

    # 4. Wide horizontal D435 crop u in [240, 1080] persists in checkpoint config & metadata
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:, 250:1070, 0] = 200  # signal inside [240, 1080], outside old center-square [280, 1000] edges
    cropped = crop_overhead_for_student(img, image_size=128, crop_u_range=(0.1875, 0.84375))
    assert cropped.shape == (128, 128, 3)
    assert cropped[:, 2, 0].mean() > 150 and cropped[:, -3, 0].mean() > 150

    cfg = TrayStudentConfig(
        backbone="light_cnn",
        gripper_mode="linear_parallel",
        control_hz=20.0,
        max_joint_speed_deg_s=60.0,
        crop_u_range=(0.1875, 0.84375),
    )
    model = TrayBallVisionStudent(cfg)
    ckpt = save_student_checkpoint(
        model,
        cfg,
        tmp_path / "student_v2.pt",
        metadata={"prop_spec": prop.to_dict(), "crop_u_range": list(cfg.crop_u_range)},
    )
    pol = load_student_policy(ckpt, device="cpu")
    assert pol.cfg.crop_u_range == (0.1875, 0.84375)
    assert pol.prop_spec == prop
    out = pol(img, np.zeros(12), np.zeros(12))
    assert out.shape == (12,) and np.all(np.isfinite(out))


def test_v5_arm_spacing_camera_override_and_bright_tray_dr(tmp_path) -> None:
    """Verify v5 arm_spacing_m, calibrated D435 override, bright tray_shade_range, and RealRigTrayStudent FK."""
    from robotdev.sim.yam_api import yam_fk
    from robotdev.tray_ball.distill_student import (
        TrayBallDRConfig,
        TrayBallVisionStudent,
        TrayStudentConfig,
        _apply_tray_dynamics_dr,
        build_proprio_from_raw_joints,
        load_student_policy,
        sample_overhead_d435_camera_pose,
        save_student_checkpoint,
    )
    from robotdev.tray_ball.kinematics import solve_bimanual_tray_pose_q16, tray_home_q16
    from robotdev.tray_ball.rig_spec import (
        OVERHEAD_CAMERA_SPEC,
        PropSpec,
        YAM_TCP_LINEAR_PARALLEL,
        resolve_overhead_camera_spec,
    )
    from robotdev.tray_ball.scenarios import get_tray_scenario

    # 1. Stage A default stays bit-for-bit 0.60 m and uses default OVERHEAD_CAMERA_SPEC
    p_def = PropSpec()
    assert abs(p_def.arm_spacing_m - 0.60) < 1e-9
    assert np.allclose(p_def.left_base_pos, [0.0, 0.30, 0.0])
    assert resolve_overhead_camera_spec(p_def) == OVERHEAD_CAMERA_SPEC

    # 2. v5 PropSpec round-trips arm_spacing_m = 0.5904 + new D435 pose and achieves <0.5 mm IK error
    prop_v5 = PropSpec(
        tray_depth_x=0.2794,
        tray_width_y=0.3556,
        tray_thickness_z=0.005,
        tray_mass_kg=0.12,
        ball_radius_m=0.02135,
        ball_mass_kg=0.045,
        grasp_span_override_m=0.342,
        grasp_x_local=0.10,
        tray_nominal_center=(0.22, 0.0, 0.22),
        arm_spacing_m=0.5904,
        overhead_cam_pos=(0.0314, 0.0389, 0.6834),
        overhead_cam_quat_wxyz=(0.1106, -0.6902, 0.7007, -0.1430),
    )
    d = prop_v5.to_dict()
    assert abs(d["arm_spacing_m"] - 0.5904) < 1e-9
    assert PropSpec.from_dict(d) == prop_v5
    assert np.allclose(prop_v5.left_base_pos, [0.0, +0.2952, 0.0])
    assert np.allclose(prop_v5.right_base_pos, [0.0, -0.2952, 0.0])

    q16 = tray_home_q16(gripper_mode="linear_parallel", prop_spec=prop_v5)
    lp, _ = yam_fk(q16[:6], prop_v5.left_base_pos, tcp_offset=YAM_TCP_LINEAR_PARALLEL)
    rp, _ = yam_fk(q16[8:14], prop_v5.right_base_pos, tcp_offset=YAM_TCP_LINEAR_PARALLEL)
    assert np.linalg.norm(lp - np.array([0.32, +0.171, 0.22])) < 1e-3
    assert np.linalg.norm(rp - np.array([0.32, -0.171, 0.22])) < 1e-3

    # Verify build_proprio_from_raw_joints respects arm_spacing_m = 0.5904
    q12 = np.concatenate([q16[:6], q16[8:14]])
    pr_v5 = build_proprio_from_raw_joints(q12, np.zeros(12), gripper_mode="linear_parallel", arm_spacing_m=0.5904)
    assert np.allclose(pr_v5[24:27], lp, atol=1e-5)
    assert np.allclose(pr_v5[31:34], rp, atol=1e-5)

    # 3. Calibrated overhead camera override shifts pose cleanly
    rng = np.random.default_rng(7)
    pos_def, _, _ = sample_overhead_d435_camera_pose(rng, TrayBallDRConfig(enabled=False), prop_spec=p_def)
    pos_v5, _, _ = sample_overhead_d435_camera_pose(rng, TrayBallDRConfig(enabled=False), prop_spec=prop_v5)
    assert np.allclose(pos_def, OVERHEAD_CAMERA_SPEC.pos, atol=1e-5)
    assert np.allclose(pos_v5, prop_v5.overhead_cam_pos, atol=1e-5)

    # 4. Bright overhead tray_shade_range (0.06, 0.58) is NOT clipped at 0.30 and propagates arm_kp_override
    dr_bright = TrayBallDRConfig(
        enabled=True,
        tray_shade_range=(0.54, 0.58),
        arm_kp_override=(80.0, 120.0, 120.0, 30.0, 30.0, 30.0),
    )
    sp = get_tray_scenario("live_poke_recovery").build_specs([1])[0]
    sp_dr = _apply_tray_dynamics_dr(sp, np.random.default_rng(3), dr_bright)
    assert min(sp_dr.tray_color) >= 0.50, f"Tray shade clipped unexpectedly: {sp_dr.tray_color}"
    assert sp_dr.arm_kp_override == (80.0, 120.0, 120.0, 30.0, 30.0, 30.0)

    # 5. Checkpoint persists arm_spacing_m = 0.5904 into RealRigTrayStudent.prop_spec
    cfg = TrayStudentConfig(backbone="light_cnn", gripper_mode="linear_parallel", control_hz=50.0, crop_u_range=(0.1875, 0.84375))
    ckpt = save_student_checkpoint(
        TrayBallVisionStudent(cfg),
        cfg,
        tmp_path / "student_v5.pt",
        metadata={"prop_spec": prop_v5.to_dict(), "crop_u_range": list(cfg.crop_u_range)},
    )
    pol = load_student_policy(ckpt, device="cpu")
    assert abs(pol.prop_spec.arm_spacing_m - 0.5904) < 1e-9
    out = pol(np.zeros((128, 128, 3), dtype=np.uint8), q12, np.zeros(12))
    assert out.shape == (12,) and np.all(np.isfinite(out))


def test_real_blue_tape_maze_asset_and_clearance() -> None:
    """Verify real-to-sim 14x11 blue-tape wooden maze asset, clearance, and Markovian spatial-carrot hook."""
    from robotdev.agent.tools import resolve_task
    from robotdev.tray_ball.real_maze import (
        REAL_MAZE_ALL_SHAPES,
        REAL_MAZE_BLUE_TAPES,
        REAL_MAZE_CARROT_LEAD_BOTTOM_M,
        REAL_MAZE_CARROT_LEAD_NOMINAL_M,
        REAL_MAZE_GOAL_XY,
        REAL_MAZE_POLYLINE,
        REAL_MAZE_PROP_SPEC,
        REAL_MAZE_START_XY,
        REAL_MAZE_WALLS,
        REAL_MAZE_WAYPOINTS,
        compute_maze_spatial_carrot,
        hook_real_blue_tape_maze,
        project_ball_to_maze_polyline,
    )

    # Stage A registry stays strictly 18 scenarios
    assert len(TRAY_BALL_REGISTRY) == 18
    assert "real_blue_tape_maze" not in TRAY_BALL_REGISTRY

    # Extra real-to-sim scenario resolves cleanly through both get_tray_scenario and resolve_task
    sc = resolve_task("real_blue_tape_maze")
    assert sc.name == "real_blue_tape_maze"
    assert sc.step_hook is hook_real_blue_tape_maze
    specs = sc.build_specs([1, 2])
    assert len(specs) == 2
    assert len(REAL_MAZE_WALLS) == 10
    assert len(REAL_MAZE_BLUE_TAPES) == 2
    assert all(w.visual_only is False for w in REAL_MAZE_WALLS)
    assert all(t.visual_only is True for t in REAL_MAZE_BLUE_TAPES)
    assert specs[0].obstacles == REAL_MAZE_ALL_SHAPES
    assert abs(REAL_MAZE_PROP_SPEC.arm_spacing_m - 0.5904) < 1e-9
    assert specs[0].metadata.get("maze_spatial_carrot") is True

    # Bottom hairpin centerline sits at x = -0.106 m (>= 3.3 cm margin above rimless -0.1397 m bottom edge)
    assert REAL_MAZE_POLYLINE[3][0] >= -0.1065
    assert REAL_MAZE_POLYLINE[4][0] >= -0.1065

    # Every waypoint centerline segment has strictly positive clearance for a 42.7 mm golf ball (r=21.35 mm)
    pts = [REAL_MAZE_START_XY] + list(REAL_MAZE_WAYPOINTS)
    for i in range(len(pts) - 1):
        p0 = np.asarray(pts[i], dtype=np.float64)
        p1 = np.asarray(pts[i + 1], dtype=np.float64)
        for s in np.linspace(0.0, 1.0, 21):
            p = (1.0 - s) * p0 + s * p1
            for w in REAL_MAZE_WALLS:
                cx, cy = w.local_xy
                hx, hy, _ = w.size
                dx = max(0.0, abs(p[0] - cx) - hx)
                dy = max(0.0, abs(p[1] - cy) - hy)
                clear = float(np.hypot(dx, dy)) - 0.02135
                assert clear > 0.0, f"Wall {w.name} intrudes into segment {i} (clear={clear*1000:.2f} mm)"

    # Corridor-aware projection never cuts through walls (Col 1 vs Col 2 across w_col1_div)
    _, seg_col1, _ = project_ball_to_maze_polyline((0.0, 0.095))
    _, seg_col2, _ = project_ball_to_maze_polyline((0.0, 0.075))
    assert seg_col1 == 0, f"Expected Col 1 (seg 0), got seg {seg_col1}"
    assert seg_col2 == 2, f"Expected Col 2 (seg 2), got seg {seg_col2}"

    # Spatial carrot maintains ~6 cm nominal lead in Col 1, gentler ~4.2 cm lead approaching bottom hairpin,
    # and decays smoothly to 0 at the final goal blue tape
    c_col1 = compute_maze_spatial_carrot((-0.050, 0.114))
    assert abs(float(np.hypot(c_col1[0] - (-0.050), c_col1[1] - 0.114)) - REAL_MAZE_CARROT_LEAD_NOMINAL_M) < 1e-4

    # Anti-wall-pin guard: approaching a 90-deg corner before clearing the dowel tip keeps 0 sideways pull
    c_col1_tip = compute_maze_spatial_carrot((0.030, 0.114))
    assert abs(c_col1_tip[1] - 0.114) < 1e-6 and c_col1_tip[0] > 0.085
    c_baffle_tip = compute_maze_spatial_carrot((-0.072, -0.102))
    assert abs(c_baffle_tip[1] - (-0.102)) < 1e-6 and c_baffle_tip[0] > -0.015

    c_brake = compute_maze_spatial_carrot((-0.020, 0.055))
    assert abs(float(np.hypot(c_brake[0] - (-0.020), c_brake[1] - 0.055)) - REAL_MAZE_CARROT_LEAD_BOTTOM_M) < 1e-4

    c_goal = compute_maze_spatial_carrot(REAL_MAZE_GOAL_XY)
    assert np.allclose(c_goal, REAL_MAZE_GOAL_XY, atol=1e-6)

    # hook_real_blue_tape_maze updates both target_xy and 1-element waypoints list (zero hidden waypoint_idx state)
    class _DummyEnv:
        def __init__(self) -> None:
            self._dynamic_goals: list[dict] = [{"target_xy": [0.0, 0.0], "waypoints": []}]

        def set_world_goal_target_xy(self, w: int, xy: tuple[float, float]) -> None:
            self._dynamic_goals[w]["target_xy"] = [float(xy[0]), float(xy[1])]

    dummy = _DummyEnv()
    hook_real_blue_tape_maze(
        dummy,  # type: ignore[arg-type]
        0,
        0.0,
        [{"objects": {"ball": {"local_pos": [-0.050, 0.114, 0.025]}}}],
        {},
    )
    assert np.allclose(dummy._dynamic_goals[0]["target_xy"], c_col1, atol=1e-6)
    assert dummy._dynamic_goals[0]["waypoints"] == [dummy._dynamic_goals[0]["target_xy"]]
