# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""18-Scenario Bimanual YAM Ball-on-Tray & Tilt-Maze Benchmark (12 Train / 6 Strictly Held-Out Eval).

Every scenario runs on the real-rig-matched Newton 1.8 SolverSteel `TrayBallSteelEnv` (0.60 m YAM
spacing, 0.26 x 0.34 x 0.008 m rimless matte tray, 40 mm bright orange ball, 100 Hz control,
<5 ms/step strict latency cap, hardware tearing/whipping safety bounds).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from robotdev.sim.franka_env import RolloutReport
from robotdev.tray_ball.env import (
    BallInitSpec,
    TrayBallSteelEnv,
    TrayBallWorldSpec,
    TrayObstacleSpec,
    TraySafetyLimits,
)
from robotdev.tray_ball.rig_spec import (
    BALL2_COLOR_RGB,
    BALL_COLOR_RGB,
    BALL_MASS_DR_RANGE,
    BALL_MASS_NOMINAL,
    TRAY_MASS_DR_RANGE,
    TRAY_MASS_NOMINAL,
    PropSpec,
)


@dataclass(frozen=True)
class TrayScenarioSpec:
    """Metadata, procedural world generator, step hook, evaluator, and reference policy for one scenario."""

    name: str
    pillar: int  # 1: stabilization/park, 2: obstacles/mazes/CoM, 3: dynamic/reactive/pokes/dual
    split: str  # "train" | "eval"
    control_hz: float
    substeps: int
    episode_seconds: float
    latency_cap_ms: float
    safety_limits: TraySafetyLimits
    description: str
    obs_schema_summary: str
    build_specs: Callable[[list[int]], list[TrayBallWorldSpec]]
    evaluator: Callable[[list[dict[str, Any]], list[TrayBallWorldSpec], dict[str, Any]], tuple[list[bool], list[dict[str, Any]]]]
    step_hook: Callable[[TrayBallSteelEnv, int, float, list[dict[str, Any]], dict[str, Any]], None] | None = None
    reference_policy: str | None = None
    robot: str = "yam"

    def build_env(
        self,
        seeds: list[int],
        *,
        device: str = "cuda:0",
        hide_visuals: bool = True,
        gripper_mode: str | None = None,
        prop_spec: PropSpec | None = None,
        show_target_marker: bool = True,
    ) -> TrayBallSteelEnv:
        return TrayBallSteelEnv(
            self.build_specs(seeds),
            control_hz=self.control_hz,
            substeps=self.substeps,
            device=device,
            hide_visuals=hide_visuals,
            gripper_mode=gripper_mode,
            prop_spec=prop_spec,
            show_target_marker=show_target_marker,
        )

    def run(
        self,
        policy_source: str,
        seeds: list[int],
        *,
        device: str = "cuda:0",
        action_hold_steps: int = 1,
        gripper_mode: str | None = None,
        prop_spec: PropSpec | None = None,
    ) -> RolloutReport:
        env = self.build_env(seeds, device=device, hide_visuals=True, gripper_mode=gripper_mode, prop_spec=prop_spec)
        return env.run_policy(
            policy_source,
            task_name=self.name,
            episode_seconds=self.episode_seconds,
            evaluator=self.evaluator,
            latency_cap_ms=self.latency_cap_ms,
            safety_limits=self.safety_limits,
            step_hook=self.step_hook,
            action_hold_steps=action_hold_steps,
        )


_DEFAULT_LIMITS = TraySafetyLimits()


# =============================================================================
# SHARED EVALUATORS
# =============================================================================


def _eval_park_at_target(
    obs_list: list[dict[str, Any]],
    specs: list[TrayBallWorldSpec],
    extra: dict[str, Any],
    *,
    max_pos_err_m: float = 0.032,
    max_speed_mps: float = 0.14,
    min_at_target_frac: float = 0.08,
) -> tuple[list[bool], list[dict[str, Any]]]:
    ever_dropped = extra["ever_dropped"]
    tracker = extra["tracker"]
    total_steps = max(1, int(tracker["total_steps"]))
    passed: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for w, (obs, spec) in enumerate(zip(obs_list, specs, strict=True)):
        ball = obs["objects"]["ball"]
        bl = ball["local_pos"]
        bv = ball["local_vel"]
        tgt = obs["goal"]["target_xy"]
        err_m = float(np.hypot(bl[0] - float(tgt[0]), bl[1] - float(tgt[1])))
        spd = float(np.hypot(bv[0], bv[1]))
        on_tray_frac = float(tracker["ball_on_tray_steps"][w]) / total_steps
        at_tgt_frac = float(tracker["at_target_steps"][w]) / total_steps

        reason: str | None = None
        if bool(ever_dropped[w]) or not bool(ball["on_tray"]):
            reason = f"BALL_DROPPED_OFF_TRAY(on_frac={on_tray_frac:.2f})"
        elif err_m > max_pos_err_m:
            reason = f"BALL_NOT_AT_TARGET(xy_err={err_m:.3f}m, max={max_pos_err_m:.3f}m)"
        elif spd > max_speed_mps:
            reason = f"BALL_STILL_MOVING(speed={spd:.3f}m/s, max={max_speed_mps:.3f}m/s)"
        elif at_tgt_frac < min_at_target_frac:
            reason = f"INSUFFICIENT_HOLD_TIME(at_target_frac={at_tgt_frac:.2f})"

        passed.append(reason is None)
        metrics.append(
            {
                "seed": spec.seed,
                "xy_err_m": round(err_m, 4),
                "ball_speed_mps": round(spd, 4),
                "on_tray_frac": round(on_tray_frac, 4),
                "at_target_frac": round(at_tgt_frac, 4),
                "failure_reason": reason,
            }
        )
    return passed, metrics


def _eval_two_point_shuttle(
    obs_list: list[dict[str, Any]],
    specs: list[TrayBallWorldSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    ever_dropped = extra["ever_dropped"]
    tracker = extra["tracker"]
    total_steps = max(1, int(tracker["total_steps"]))
    passed: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for w, (obs, spec) in enumerate(zip(obs_list, specs, strict=True)):
        ball = obs["objects"]["ball"]
        bl = ball["local_pos"]
        bv = ball["local_vel"]
        tgt_b = spec.goal["target_b_xy"]
        err_b = float(np.hypot(bl[0] - float(tgt_b[0]), bl[1] - float(tgt_b[1])))
        spd = float(np.hypot(bv[0], bv[1]))
        phase_a = bool(tracker["phase_a_done"][w])
        on_frac = float(tracker["ball_on_tray_steps"][w]) / total_steps

        reason: str | None = None
        if bool(ever_dropped[w]) or not bool(ball["on_tray"]):
            reason = f"BALL_DROPPED_OFF_TRAY(on_frac={on_frac:.2f})"
        elif not phase_a:
            reason = "TARGET_A_HOLD_NOT_COMPLETED"
        elif err_b > 0.036:
            reason = f"TARGET_B_NOT_REACHED(xy_err={err_b:.3f}m)"
        elif spd > 0.16:
            reason = f"BALL_STILL_MOVING_AT_B(speed={spd:.3f}m/s)"

        passed.append(reason is None)
        metrics.append(
            {
                "seed": spec.seed,
                "phase_a_done": phase_a,
                "xy_err_m": round(err_b, 4),
                "ball_speed_mps": round(spd, 4),
                "on_tray_frac": round(on_frac, 4),
                "failure_reason": reason,
            }
        )
    return passed, metrics


def _eval_moving_track(
    obs_list: list[dict[str, Any]],
    specs: list[TrayBallWorldSpec],
    extra: dict[str, Any],
    *,
    max_mean_err_m: float = 0.048,
) -> tuple[list[bool], list[dict[str, Any]]]:
    ever_dropped = extra["ever_dropped"]
    tracker = extra["tracker"]
    total_steps = max(1, int(tracker["total_steps"]))
    passed: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for w, (obs, spec) in enumerate(zip(obs_list, specs, strict=True)):
        ball = obs["objects"]["ball"]
        cnt = max(1, int(tracker["orbit_err_count"][w]))
        mean_err = float(tracker["orbit_err_sum"][w]) / cnt
        on_frac = float(tracker["ball_on_tray_steps"][w]) / total_steps
        bl = ball["local_pos"]
        tgt = obs["goal"]["target_xy"]
        final_err = float(np.hypot(bl[0] - float(tgt[0]), bl[1] - float(tgt[1])))

        reason: str | None = None
        if bool(ever_dropped[w]) or not bool(ball["on_tray"]):
            reason = f"BALL_DROPPED_OFF_TRAY(on_frac={on_frac:.2f})"
        elif mean_err > max_mean_err_m:
            reason = f"TRACKING_ERROR_TOO_HIGH(mean_err={mean_err:.3f}m, max={max_mean_err_m:.3f}m)"

        passed.append(reason is None)
        metrics.append(
            {
                "seed": spec.seed,
                "xy_err_m": round(mean_err, 4),
                "final_xy_err_m": round(final_err, 4),
                "on_tray_frac": round(on_frac, 4),
                "failure_reason": reason,
            }
        )
    return passed, metrics


def _eval_dual_ball(
    obs_list: list[dict[str, Any]],
    specs: list[TrayBallWorldSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    ever_dropped = extra["ever_dropped"]
    tracker = extra["tracker"]
    total_steps = max(1, int(tracker["total_steps"]))
    passed: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for w, (obs, spec) in enumerate(zip(obs_list, specs, strict=True)):
        b1 = obs["objects"]["ball"]
        b2 = obs["objects"]["ball_2"]
        p1, p2 = b1["local_pos"], b2["local_pos"]
        v1, v2 = b1["local_vel"], b2["local_vel"]
        mid_err = float(np.hypot(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])))
        max_spd = max(float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1])))
        on_frac = float(tracker["ball_on_tray_steps"][w]) / total_steps
        both_safe = (
            abs(p1[0]) <= 0.11 and abs(p1[1]) <= 0.145 and abs(p2[0]) <= 0.11 and abs(p2[1]) <= 0.145
        )

        reason: str | None = None
        if bool(ever_dropped[w]) or not (bool(b1["on_tray"]) and bool(b2["on_tray"])):
            reason = f"BALL_DROPPED_OFF_TRAY(on_frac={on_frac:.2f})"
        elif not both_safe:
            reason = "BALL_TOO_CLOSE_TO_RIM"
        elif mid_err > 0.055:
            reason = f"PAIR_CENTER_DRIFT(xy_err={mid_err:.3f}m)"
        elif max_spd > 0.18:
            reason = f"BALLS_STILL_ROLLING(speed={max_spd:.3f}m/s)"

        passed.append(reason is None)
        metrics.append(
            {
                "seed": spec.seed,
                "xy_err_m": round(mid_err, 4),
                "ball_speed_mps": round(max_spd, 4),
                "on_tray_frac": round(on_frac, 4),
                "failure_reason": reason,
            }
        )
    return passed, metrics


# =============================================================================
# STEP HOOKS (Pokes, Shuttles, Moving Bullseyes)
# =============================================================================


def _hook_live_poke_recovery(
    env: TrayBallSteelEnv, step_idx: int, sim_time: float, obs_list: list[dict[str, Any]], tracker: dict[str, Any]
) -> None:
    # Two mid-episode lateral velocity pokes at t=2.0s and t=4.0s
    if step_idx == int(round(2.0 * env.control_hz)):
        for w, spec in enumerate(env.world_specs):
            dv = spec.metadata["poke_1_dv"]
            env.inject_ball_impulse(w, (float(dv[0]), float(dv[1])))
    elif step_idx == int(round(4.0 * env.control_hz)):
        for w, spec in enumerate(env.world_specs):
            dv = spec.metadata["poke_2_dv"]
            env.inject_ball_impulse(w, (float(dv[0]), float(dv[1])))


def _hook_unseen_double_poke_edge_save(
    env: TrayBallSteelEnv, step_idx: int, sim_time: float, obs_list: list[dict[str, Any]], tracker: dict[str, Any]
) -> None:
    if step_idx == int(round(1.6 * env.control_hz)):
        for w, spec in enumerate(env.world_specs):
            dv = spec.metadata["poke_1_dv"]
            env.inject_ball_impulse(w, (float(dv[0]), float(dv[1])))
    elif step_idx == int(round(3.6 * env.control_hz)):
        for w, spec in enumerate(env.world_specs):
            dv = spec.metadata["poke_2_dv"]
            env.inject_ball_impulse(w, (float(dv[0]), float(dv[1])))


def _hook_two_point_shuttle(
    env: TrayBallSteelEnv, step_idx: int, sim_time: float, obs_list: list[dict[str, Any]], tracker: dict[str, Any]
) -> None:
    hold_needed = int(round(0.9 * env.control_hz))
    for w, (obs, spec) in enumerate(zip(obs_list, env.world_specs, strict=True)):
        if tracker["phase_a_done"][w]:
            env.set_world_goal_target_xy(w, tuple(spec.goal["target_b_xy"]))
            continue
        tgt_a = spec.goal["target_a_xy"]
        env.set_world_goal_target_xy(w, (float(tgt_a[0]), float(tgt_a[1])))
        bl = obs["objects"]["ball"]["local_pos"]
        err_a = float(np.hypot(bl[0] - float(tgt_a[0]), bl[1] - float(tgt_a[1])))
        if obs["objects"]["ball"]["on_tray"] and err_a <= 0.032:
            tracker["phase_a_hold_steps"][w] += 1
            if tracker["phase_a_hold_steps"][w] >= hold_needed:
                tracker["phase_a_done"][w] = True
                env.set_world_goal_target_xy(w, tuple(spec.goal["target_b_xy"]))


def _hook_circle_orbit_track(
    env: TrayBallSteelEnv, step_idx: int, sim_time: float, obs_list: list[dict[str, Any]], tracker: dict[str, Any]
) -> None:
    for w, (obs, spec) in enumerate(zip(obs_list, env.world_specs, strict=True)):
        rx = float(spec.metadata["orbit_rx"])
        ry = float(spec.metadata["orbit_ry"])
        omega = float(spec.metadata["orbit_omega"])
        phi0 = float(spec.metadata["orbit_phi0"])
        tx = rx * float(np.cos(phi0 + omega * sim_time))
        ty = ry * float(np.sin(phi0 + omega * sim_time))
        env.set_world_goal_target_xy(w, (tx, ty))
        # Score tracking error after 1.2s initial capture window
        if sim_time >= 1.2:
            bl = obs["objects"]["ball"]["local_pos"]
            tracker["orbit_err_sum"][w] += float(np.hypot(bl[0] - tx, bl[1] - ty))
            tracker["orbit_err_count"][w] += 1


def _hook_unseen_moving_bullseye_track(
    env: TrayBallSteelEnv, step_idx: int, sim_time: float, obs_list: list[dict[str, Any]], tracker: dict[str, Any]
) -> None:
    # Smooth Lissajous figure-8 moving bullseye on the tray!
    for w, (obs, spec) in enumerate(zip(obs_list, env.world_specs, strict=True)):
        ax = float(spec.metadata["amp_x"])
        ay = float(spec.metadata["amp_y"])
        w1 = float(spec.metadata["omega"])
        phi = float(spec.metadata["phi0"])
        tx = ax * float(np.sin(w1 * sim_time + phi))
        ty = ay * float(np.sin(0.5 * w1 * sim_time + phi))
        env.set_world_goal_target_xy(w, (tx, ty))
        if sim_time >= 1.2:
            bl = obs["objects"]["ball"]["local_pos"]
            tracker["orbit_err_sum"][w] += float(np.hypot(bl[0] - tx, bl[1] - ty))
            tracker["orbit_err_count"][w] += 1


# =============================================================================
# 12 TRAIN SCENARIO BUILDERS
# =============================================================================


def build_center_drop_stabilize(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        bx = float(rng.uniform(-0.075, 0.075))
        by = float(rng.uniform(-0.10, 0.10))
        if np.hypot(bx, by) < 0.04:
            bx = 0.06 if bx >= 0 else -0.06
        vx = float(rng.uniform(-0.12, 0.12))
        vy = float(rng.uniform(-0.12, 0.12))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(bx, by), init_vel_xy=(vx, vy)),),
                goal={"type": "park_ball", "target_xy": [0.0, 0.0], "target_radius_m": 0.030},
            )
        )
    return out


def build_edge_save_recovery(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        side = int(rng.integers(0, 4))
        if side == 0:
            bx, by, vx, vy = float(rng.uniform(0.065, 0.090)), float(rng.uniform(-0.06, 0.06)), float(rng.uniform(0.14, 0.24)), float(rng.uniform(-0.05, 0.05))
        elif side == 1:
            bx, by, vx, vy = float(rng.uniform(-0.090, -0.065)), float(rng.uniform(-0.06, 0.06)), float(rng.uniform(-0.24, -0.14)), float(rng.uniform(-0.05, 0.05))
        elif side == 2:
            bx, by, vx, vy = float(rng.uniform(-0.05, 0.05)), float(rng.uniform(0.090, 0.120)), float(rng.uniform(-0.05, 0.05)), float(rng.uniform(0.16, 0.26))
        else:
            bx, by, vx, vy = float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.120, -0.090)), float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.26, -0.16))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(bx, by), init_vel_xy=(vx, vy)),),
                goal={"type": "edge_save_park", "target_xy": [0.0, 0.0], "target_radius_m": 0.032},
            )
        )
    return out


def build_offset_target_park(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        tx = float(rng.uniform(-0.065, 0.065))
        ty = float(rng.uniform(-0.095, 0.095))
        bx = -tx * 0.7 + float(rng.uniform(-0.025, 0.025))
        by = -ty * 0.7 + float(rng.uniform(-0.025, 0.025))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(float(np.clip(bx, -0.08, 0.08)), float(np.clip(by, -0.11, 0.11)))),),
                goal={"type": "offset_target_park", "target_xy": [round(tx, 4), round(ty, 4)], "target_radius_m": 0.028},
            )
        )
    return out


def build_live_poke_recovery(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        bx, by = float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.06, 0.06))
        ang1 = float(rng.uniform(0, 2 * np.pi))
        spd1 = float(rng.uniform(0.20, 0.30))
        ang2 = ang1 + float(rng.uniform(1.2, 2.2))
        spd2 = float(rng.uniform(0.20, 0.30))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(bx, by)),),
                goal={"type": "live_poke_recovery", "target_xy": [0.0, 0.0], "target_radius_m": 0.032},
                metadata={
                    "poke_1_dv": [spd1 * float(np.cos(ang1)), spd1 * float(np.sin(ang1))],
                    "poke_2_dv": [spd2 * float(np.cos(ang2)), spd2 * float(np.sin(ang2))],
                },
            )
        )
    return out


def build_mass_friction_dr_balance(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        mass = float(rng.uniform(*BALL_MASS_DR_RANGE))  # [0.003, 0.050] kg
        tray_m = float(rng.uniform(*TRAY_MASS_DR_RANGE))  # [0.20, 0.45] kg
        mu = float(rng.uniform(0.20, 0.90))
        drag = float(rng.uniform(0.01, 0.14))
        kp_s = float(rng.uniform(0.85, 1.15))
        bx, by = float(rng.uniform(-0.075, 0.075)), float(rng.uniform(-0.095, 0.095))
        tx, ty = float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.05, 0.05))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(bx, by), mass_kg=mass, mu=mu, rolling_drag=drag),),
                tray_mass_kg=tray_m,
                arm_kp_scale=kp_s,
                goal={"type": "mass_friction_dr_balance", "target_xy": [round(tx, 4), round(ty, 4)], "target_radius_m": 0.032},
            )
        )
    return out


def build_two_point_shuttle(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        sign = 1.0 if rng.random() > 0.5 else -1.0
        ta = [round(float(rng.uniform(-0.04, 0.04)), 4), round(float(sign * rng.uniform(0.065, 0.095)), 4)]
        tb = [round(float(rng.uniform(-0.04, 0.04)), 4), round(float(-sign * rng.uniform(0.065, 0.095)), 4)]
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(0.0, 0.0)),),
                goal={
                    "type": "two_point_shuttle",
                    "target_xy": list(ta),
                    "target_a_xy": ta,
                    "target_b_xy": tb,
                    "target_radius_m": 0.032,
                },
            )
        )
    return out


def build_tilted_start_recovery(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        r0 = float(np.radians(rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 10.0)))
        p0 = float(np.radians(rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 10.0)))
        bx = float(rng.uniform(-0.05, 0.05))
        by = float(rng.uniform(-0.06, 0.06))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(bx, by), init_vel_xy=(0.10 * np.sign(p0), -0.10 * np.sign(r0))),),
                init_tray_rpy=(r0, p0, 0.0),
                goal={"type": "tilted_start_recovery", "target_xy": [0.0, 0.0], "target_radius_m": 0.032},
            )
        )
    return out


def build_low_friction_ice_tray(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        bx = float(rng.uniform(-0.07, 0.07))
        by = float(rng.uniform(-0.09, 0.09))
        if np.hypot(bx, by) < 0.045:
            by = 0.075 if by >= 0 else -0.075
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(bx, by), init_vel_xy=(float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.10, 0.10))), mu=0.06, rolling_drag=0.002),),
                tray_color=(0.16, 0.22, 0.28),  # subtle ice-slate tint
                goal={"type": "low_friction_ice_tray", "target_xy": [0.0, 0.0], "target_radius_m": 0.030},
            )
        )
    return out


def build_center_post_avoid(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        side = 1.0 if rng.random() > 0.5 else -1.0
        post_x = float(rng.uniform(-0.015, 0.015))
        post_y = float(rng.uniform(-0.015, 0.015))
        bx, by = float(rng.uniform(-0.03, 0.03)), float(side * rng.uniform(0.085, 0.110))
        tx, ty = float(rng.uniform(-0.03, 0.03)), float(-side * rng.uniform(0.080, 0.105))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(bx, by)),),
                obstacles=(
                    TrayObstacleSpec(name="obstacle_post", shape="cylinder", local_xy=(post_x, post_y), size=(0.024, 0.018, 0.0)),
                ),
                goal={
                    "type": "obstacle_route_park",
                    "target_xy": [round(tx, 4), round(ty, 4)],
                    "target_radius_m": 0.034,
                    "waypoints": [[round(0.068, 4), 0.0]],
                },
            )
        )
    return out


def build_single_wall_maze(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        gap_sign = 1.0 if rng.random() > 0.5 else -1.0  # gap on +X or -X side of central wall
        wall_x = -gap_sign * 0.032  # wall blocks opposite side, leaving clear 0.095 m corridor on gap_sign side
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(float(rng.uniform(-0.04, 0.04)), float(rng.uniform(0.075, 0.105)))),),
                obstacles=(
                    TrayObstacleSpec(name="obstacle_wall_0", shape="box", local_xy=(wall_x, 0.0), size=(0.088, 0.008, 0.016)),
                ),
                goal={
                    "type": "single_wall_maze",
                    "target_xy": [round(float(rng.uniform(-0.03, 0.03)), 4), round(float(rng.uniform(-0.105, -0.075)), 4)],
                    "target_radius_m": 0.034,
                    "gap_x": round(float(gap_sign * 0.088), 4),
                    "waypoints": [[round(float(gap_sign * 0.088), 4), 0.045], [round(float(gap_sign * 0.088), 4), -0.045]],
                },
            )
        )
    return out


def build_circle_orbit_track(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        rx = float(rng.uniform(0.045, 0.060))
        ry = float(rng.uniform(0.060, 0.080))
        omega = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.85, 1.15))
        phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(rx * float(np.cos(phi0)), ry * float(np.sin(phi0)))),),
                goal={"type": "circle_orbit_track", "target_xy": [rx * float(np.cos(phi0)), ry * float(np.sin(phi0))], "target_radius_m": 0.035},
                metadata={"orbit_rx": rx, "orbit_ry": ry, "orbit_omega": omega, "orbit_phi0": phi0},
            )
        )
    return out


def build_dual_ball_balance(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        sep_y = float(rng.uniform(0.045, 0.075))
        dx = float(rng.uniform(-0.035, 0.035))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(
                    BallInitSpec(name="ball", local_xy=(dx, +sep_y), init_vel_xy=(float(rng.uniform(-0.06, 0.06)), float(rng.uniform(-0.06, 0.06))), color=BALL_COLOR_RGB),
                    BallInitSpec(name="ball_2", local_xy=(-dx, -sep_y), init_vel_xy=(float(rng.uniform(-0.06, 0.06)), float(rng.uniform(-0.06, 0.06))), color=BALL2_COLOR_RGB),
                ),
                goal={"type": "dual_ball_balance", "target_xy": [0.0, 0.0], "target_radius_m": 0.055},
            )
        )
    return out


# =============================================================================
# 6 STRICTLY HELD-OUT UNSEEN EVAL SCENARIO BUILDERS
# =============================================================================


def build_unseen_l_maze(seeds: list[int]) -> list[TrayBallWorldSpec]:
    """2-wall L-shaped baffle maze forcing an S-turn around two alternating walls to target pocket."""
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        flip = 1.0 if rng.random() > 0.5 else -1.0
        # Wall 1 at y=+0.045 leaves gap on +flip*X; Wall 2 at y=-0.045 leaves gap on -flip*X!
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(float(-flip * 0.05), float(rng.uniform(0.095, 0.115)))),),
                obstacles=(
                    TrayObstacleSpec(name="obstacle_wall_1", shape="box", local_xy=(-flip * 0.035, +0.045), size=(0.082, 0.007, 0.016)),
                    TrayObstacleSpec(name="obstacle_wall_2", shape="box", local_xy=(+flip * 0.035, -0.045), size=(0.082, 0.007, 0.016)),
                ),
                goal={
                    "type": "unseen_l_maze",
                    "target_xy": [round(float(flip * 0.05), 4), -0.105],
                    "target_radius_m": 0.036,
                    "waypoints": [
                        [round(float(flip * 0.085), 4), 0.085],
                        [round(float(flip * 0.085), 4), 0.005],
                        [round(float(-flip * 0.085), 4), -0.005],
                        [round(float(-flip * 0.085), 4), -0.095],
                    ],
                },
            )
        )
    return out


def build_unseen_double_poke_edge_save(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        sx = float(rng.choice([-1.0, 1.0]))
        sy = float(rng.choice([-1.0, 1.0]))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(sx * 0.06, sy * 0.08), init_vel_xy=(sx * 0.14, sy * 0.14)),),
                goal={"type": "unseen_double_poke_edge_save", "target_xy": [0.0, 0.0], "target_radius_m": 0.034},
                metadata={
                    "poke_1_dv": [sx * float(rng.uniform(0.24, 0.32)), 0.0],
                    "poke_2_dv": [0.0, -sy * float(rng.uniform(0.26, 0.34))],
                },
            )
        )
    return out


def build_unseen_moving_bullseye_track(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        ax = float(rng.uniform(0.050, 0.065))
        ay = float(rng.uniform(0.075, 0.095))
        omega = float(rng.uniform(1.0, 1.3))
        phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
        tx0 = ax * float(np.sin(phi0))
        ty0 = ay * float(np.sin(phi0))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(tx0 * 0.5, ty0 * 0.5)),),
                goal={"type": "unseen_moving_bullseye_track", "target_xy": [round(tx0, 4), round(ty0, 4)], "target_radius_m": 0.038},
                metadata={"amp_x": ax, "amp_y": ay, "omega": omega, "phi0": phi0},
            )
        )
    return out


def build_unseen_asymmetric_mass_low_mu(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        com_x = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.035, 0.055))
        com_y = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.045, 0.070))
        tx = float(rng.uniform(-0.055, 0.055))
        ty = float(rng.uniform(-0.080, 0.080))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(-tx * 0.6, -ty * 0.6), mass_kg=float(rng.uniform(0.008, 0.045)), mu=0.10, rolling_drag=0.005),),
                tray_mass_kg=float(rng.uniform(0.25, 0.42)),
                tray_com_offset_xy=(com_x, com_y),
                goal={"type": "unseen_asymmetric_mass_low_mu", "target_xy": [round(tx, 4), round(ty, 4)], "target_radius_m": 0.032},
            )
        )
    return out


def build_unseen_narrow_gate_slalom(seeds: list[int]) -> list[TrayBallWorldSpec]:
    """Steer ball through a narrow central gate (gap width = 76 mm for 40 mm ball) to target on opposite side."""
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        gate_x = float(rng.uniform(-0.030, 0.030))
        half_gap = 0.038  # 76 mm total opening for 40 mm ball (18 mm clearance each side)
        # Left (+X) and right (-X) gate walls along y = 0.0
        w_pos_end = 0.130
        w_neg_end = -0.130
        pos_len = max(0.015, w_pos_end - (gate_x + half_gap))
        neg_len = max(0.015, (gate_x - half_gap) - w_neg_end)
        obs_list = (
            TrayObstacleSpec(
                name="obstacle_gate_pos_x",
                shape="box",
                local_xy=(gate_x + half_gap + 0.5 * pos_len, 0.0),
                size=(0.5 * pos_len, 0.008, 0.016),
            ),
            TrayObstacleSpec(
                name="obstacle_gate_neg_x",
                shape="box",
                local_xy=(w_neg_end + 0.5 * neg_len, 0.0),
                size=(0.5 * neg_len, 0.008, 0.016),
            ),
        )
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(float(rng.uniform(-0.06, 0.06)), float(rng.uniform(0.085, 0.115)))),),
                obstacles=obs_list,
                goal={
                    "type": "unseen_narrow_gate_slalom",
                    "target_xy": [round(float(rng.uniform(-0.05, 0.05)), 4), round(float(rng.uniform(-0.105, -0.080)), 4)],
                    "target_radius_m": 0.034,
                    "gate_x": round(gate_x, 4),
                    "waypoints": [[round(gate_x, 4), 0.045], [round(gate_x, 4), -0.045]],
                },
            )
        )
    return out


def build_unseen_high_speed_catch_park(seeds: list[int]) -> list[TrayBallWorldSpec]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        side = int(rng.integers(0, 4))
        if side == 0:
            bx, by, vx, vy = 0.055, float(rng.uniform(-0.06, 0.06)), float(rng.uniform(0.30, 0.40)), float(rng.uniform(-0.08, 0.08))
        elif side == 1:
            bx, by, vx, vy = -0.055, float(rng.uniform(-0.06, 0.06)), float(rng.uniform(-0.40, -0.30)), float(rng.uniform(-0.08, 0.08))
        elif side == 2:
            bx, by, vx, vy = float(rng.uniform(-0.05, 0.05)), 0.075, float(rng.uniform(-0.08, 0.08)), float(rng.uniform(0.32, 0.42))
        else:
            bx, by, vx, vy = float(rng.uniform(-0.05, 0.05)), -0.075, float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.42, -0.32))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(BallInitSpec(name="ball", local_xy=(bx, by), init_vel_xy=(vx, vy), mu=0.35, rolling_drag=0.02),),
                goal={"type": "unseen_high_speed_catch_park", "target_xy": [0.0, 0.0], "target_radius_m": 0.032},
            )
        )
    return out


# =============================================================================
# VERIFIED REAL-TIME REFERENCE POLICIES (<0.22 ms/step, smooth closed-chain PID)
# =============================================================================

REFERENCE_PD_BALANCER_POLICY = '''import numpy as np
from robotdev.tray_ball.kinematics import TRAY_NOMINAL_CENTER, solve_bimanual_tray_ik


class Policy:
    """Smooth 100 Hz closed-chain PID bimanual YAM ball-on-tray balancer & waypoint tracker."""

    def __init__(self) -> None:
        self.int_err = np.zeros(2, dtype=np.float64)
        self.wp_idx = 0
        self.prev_roll = 0.0
        self.prev_pitch = 0.0

    def step(self, obs: dict) -> dict:
        dt = float(obs.get("dt", 0.01))
        ball = obs["objects"]["ball"]
        p = np.asarray(ball["local_pos"][:2], dtype=np.float64)
        v = np.asarray(ball["local_vel"][:2], dtype=np.float64)

        goal = obs["goal"]
        waypoints = goal.get("waypoints") or []
        final_tgt = np.asarray(goal["target_xy"], dtype=np.float64)

        # Advance through obstacle-avoidance waypoints smoothly before final park
        if self.wp_idx < len(waypoints):
            tgt = np.asarray(waypoints[self.wp_idx], dtype=np.float64)
            if float(np.linalg.norm(p - tgt)) < 0.032:
                self.wp_idx += 1
                self.int_err[:] = 0.0
        else:
            tgt = final_tgt

        err = p - tgt
        # Bounded integral term cancels asymmetric tray CoM bias without windup
        if float(np.linalg.norm(err)) < 0.07:
            self.int_err = np.clip(self.int_err + err * dt, -0.06, 0.06)
        else:
            self.int_err *= 0.96

        # +pitch tilts +X edge down (pushes ball +X); +roll tilts +Y edge up (pushes ball -Y)
        kp = 2.1
        kd = 1.10
        ki = 0.75
        raw_pitch = -kp * err[0] - kd * v[0] - ki * self.int_err[0]
        raw_roll = +kp * err[1] + kd * v[1] + ki * self.int_err[1]

        # Clamp tilt angle & slew rate to prevent wrist whipping
        max_tilt = 0.21
        max_delta = 1.6 * dt
        pitch = float(np.clip(raw_pitch, self.prev_pitch - max_delta, self.prev_pitch + max_delta))
        roll = float(np.clip(raw_roll, self.prev_roll - max_delta, self.prev_roll + max_delta))
        pitch = float(np.clip(pitch, -max_tilt, max_tilt))
        roll = float(np.clip(roll, -max_tilt, max_tilt))
        self.prev_pitch, self.prev_roll = pitch, roll

        return solve_bimanual_tray_ik(
            obs,
            tray_center=TRAY_NOMINAL_CENTER,
            roll=roll,
            pitch=pitch,
            max_tilt_rad=max_tilt,
            max_step_rad=0.14,
            ik_iters=3,
        )
'''

REFERENCE_DUAL_BALL_POLICY = '''import numpy as np
from robotdev.tray_ball.kinematics import TRAY_NOMINAL_CENTER, solve_bimanual_tray_ik


class Policy:
    """Smooth 100 Hz closed-chain bimanual controller keeping two rolling balls balanced simultaneously."""

    def __init__(self) -> None:
        self.prev_roll = 0.0
        self.prev_pitch = 0.0

    def step(self, obs: dict) -> dict:
        dt = float(obs.get("dt", 0.01))
        b1 = obs["objects"]["ball"]
        b2 = obs["objects"]["ball_2"]
        p1 = np.asarray(b1["local_pos"][:2], dtype=np.float64)
        v1 = np.asarray(b1["local_vel"][:2], dtype=np.float64)
        p2 = np.asarray(b2["local_pos"][:2], dtype=np.float64)
        v2 = np.asarray(b2["local_vel"][:2], dtype=np.float64)

        # Weighted centroid control: prioritize whichever ball is closer to the rimless edge!
        r1 = max(abs(p1[0]) / 0.13, abs(p1[1]) / 0.17)
        r2 = max(abs(p2[0]) / 0.13, abs(p2[1]) / 0.17)
        w1 = 0.5 + 0.35 * np.tanh(4.0 * (r1 - r2))
        w2 = 1.0 - w1
        p = w1 * p1 + w2 * p2
        v = w1 * v1 + w2 * v2

        raw_pitch = -2.0 * p[0] - 1.05 * v[0]
        raw_roll = +2.0 * p[1] + 1.05 * v[1]

        max_tilt = 0.18
        max_delta = 1.4 * dt
        pitch = float(np.clip(raw_pitch, self.prev_pitch - max_delta, self.prev_pitch + max_delta))
        roll = float(np.clip(raw_roll, self.prev_roll - max_delta, self.prev_roll + max_delta))
        pitch = float(np.clip(pitch, -max_tilt, max_tilt))
        roll = float(np.clip(roll, -max_tilt, max_tilt))
        self.prev_pitch, self.prev_roll = pitch, roll

        return solve_bimanual_tray_ik(
            obs,
            tray_center=TRAY_NOMINAL_CENTER,
            roll=roll,
            pitch=pitch,
            max_tilt_rad=max_tilt,
            max_step_rad=0.14,
            ik_iters=3,
        )
'''


# =============================================================================
# 18-SCENARIO REGISTRY (12 TRAIN / 6 STRICTLY HELD-OUT EVAL)
# =============================================================================

TRAY_BALL_REGISTRY: dict[str, TrayScenarioSpec] = {
    # --- 12 TRAIN SCENARIOS ---
    "center_drop_stabilize": TrayScenarioSpec(
        name="center_drop_stabilize",
        pillar=1,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=4.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Stabilize a 40 mm bright orange ball dropped at a randomized tray position and velocity and park it gently at the tray center (0, 0).",
        obs_schema_summary="left/right YAM obs; tray_rpy; tearing_drift_m; objects['tray'], objects['ball'] (local_pos, local_vel, on_tray); goal={target_xy:[0,0], target_radius_m}",
        build_specs=build_center_drop_stabilize,
        evaluator=_eval_park_at_target,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "edge_save_recovery": TrayScenarioSpec(
        name="edge_save_recovery",
        pillar=3,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=4.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Catch a rolling ball starting near the rimless tray edge with outward velocity before it falls off, then smoothly center and park it.",
        obs_schema_summary="left/right YAM obs; objects['ball'] (local_pos, local_vel, on_tray); goal={target_xy:[0,0], target_radius_m}",
        build_specs=build_edge_save_recovery,
        evaluator=_eval_park_at_target,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "offset_target_park": TrayScenarioSpec(
        name="offset_target_park",
        pillar=1,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=5.0,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Steer the rolling ball from a randomized initial location onto a randomized offset bullseye target (tx, ty) and park cleanly.",
        obs_schema_summary="left/right YAM obs; objects['ball']; goal={target_xy:[tx,ty], target_radius_m}",
        build_specs=build_offset_target_park,
        evaluator=_eval_park_at_target,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "live_poke_recovery": TrayScenarioSpec(
        name="live_poke_recovery",
        pillar=3,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Hold the ball centered while absorbing two surprise mid-episode velocity impulses (t=2.0s and t=4.0s) without dropping it off the rimless tray.",
        obs_schema_summary="left/right YAM obs; objects['ball'] (live local_vel jumps on pokes); goal={target_xy:[0,0], target_radius_m}",
        build_specs=build_live_poke_recovery,
        evaluator=_eval_park_at_target,
        step_hook=_hook_live_poke_recovery,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "mass_friction_dr_balance": TrayScenarioSpec(
        name="mass_friction_dr_balance",
        pillar=1,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=5.0,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Stabilize and park the ball under wide real-rig dynamics randomization (ball mass 3-50 g, tray mass 0.20-0.45 kg, friction, and joint kp).",
        obs_schema_summary="left/right YAM obs; objects['ball']; goal={target_xy:[tx,ty], target_radius_m}",
        build_specs=build_mass_friction_dr_balance,
        evaluator=_eval_park_at_target,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "two_point_shuttle": TrayScenarioSpec(
        name="two_point_shuttle",
        pillar=1,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=7.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Steer the ball to Target A and hold for 0.9s until obs['goal']['target_xy'] switches to Target B, then shuttle and park at Target B.",
        obs_schema_summary="left/right YAM obs; objects['ball']; goal={target_xy (switches A->B live), target_a_xy, target_b_xy}",
        build_specs=build_two_point_shuttle,
        evaluator=_eval_two_point_shuttle,
        step_hook=_hook_two_point_shuttle,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "tilted_start_recovery": TrayScenarioSpec(
        name="tilted_start_recovery",
        pillar=3,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=5.0,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Recover from a tilted initial tray posture (+/-6 to 10 deg roll & pitch) with an already rolling ball, level smoothly, and park at center.",
        obs_schema_summary="left/right YAM obs; tray_rpy; objects['ball']; goal={target_xy:[0,0], target_radius_m}",
        build_specs=build_tilted_start_recovery,
        evaluator=_eval_park_at_target,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "low_friction_ice_tray": TrayScenarioSpec(
        name="low_friction_ice_tray",
        pillar=2,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=5.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Stabilize and park the ball on a near-zero-resistance ice tray where pure proportional control oscillates and true derivative damping is essential.",
        obs_schema_summary="left/right YAM obs; objects['ball'] (low rolling resistance); goal={target_xy:[0,0], target_radius_m}",
        build_specs=build_low_friction_ice_tray,
        evaluator=_eval_park_at_target,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "center_post_avoid": TrayScenarioSpec(
        name="center_post_avoid",
        pillar=2,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Route the rolling ball cleanly around a central cylindrical bumper post on the tray and park it on the opposite bullseye.",
        obs_schema_summary="left/right YAM obs; objects['ball'], objects['obstacle_post']; goal={target_xy, waypoints}",
        build_specs=build_center_post_avoid,
        evaluator=lambda o, s, e: _eval_park_at_target(o, s, e, max_pos_err_m=0.036, max_speed_mps=0.16, min_at_target_frac=0.05),
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "single_wall_maze": TrayScenarioSpec(
        name="single_wall_maze",
        pillar=2,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=7.0,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Steer the rolling ball around a rigid barrier rib mounted across the tray through the open side corridor and park on the opposite side.",
        obs_schema_summary="left/right YAM obs; objects['ball'], objects['obstacle_wall_0']; goal={target_xy, gap_x, waypoints}",
        build_specs=build_single_wall_maze,
        evaluator=lambda o, s, e: _eval_park_at_target(o, s, e, max_pos_err_m=0.036, max_speed_mps=0.16, min_at_target_frac=0.05),
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "circle_orbit_track": TrayScenarioSpec(
        name="circle_orbit_track",
        pillar=3,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Continuously track a smoothly orbiting target bullseye obs['goal']['target_xy'] around the tray surface without dropping the ball.",
        obs_schema_summary="left/right YAM obs; objects['ball']; goal={target_xy (moving live every tick)}",
        build_specs=build_circle_orbit_track,
        evaluator=lambda o, s, e: _eval_moving_track(o, s, e, max_mean_err_m=0.052),
        step_hook=_hook_circle_orbit_track,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "dual_ball_balance": TrayScenarioSpec(
        name="dual_ball_balance",
        pillar=3,
        split="train",
        control_hz=100.0,
        substeps=4,
        episode_seconds=5.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Keep TWO rolling balls (ball and ball_2) simultaneously balanced and centered on the rimless tray without letting either fall off.",
        obs_schema_summary="left/right YAM obs; objects['ball'], objects['ball_2']; goal={target_xy:[0,0]}",
        build_specs=build_dual_ball_balance,
        evaluator=_eval_dual_ball,
        reference_policy=REFERENCE_DUAL_BALL_POLICY,
    ),
    # --- 6 STRICTLY HELD-OUT UNSEEN EVAL SCENARIOS ---
    "unseen_l_maze": TrayScenarioSpec(
        name="unseen_l_maze",
        pillar=2,
        split="eval",
        control_hz=100.0,
        substeps=4,
        episode_seconds=9.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Navigate a held-out 2-wall alternating L-shaped tilt maze on the tray, executing a smooth S-turn around both baffles into the target pocket.",
        obs_schema_summary="left/right YAM obs; objects['ball'], objects['obstacle_wall_1'], objects['obstacle_wall_2']; goal={target_xy, waypoints}",
        build_specs=build_unseen_l_maze,
        evaluator=lambda o, s, e: _eval_park_at_target(o, s, e, max_pos_err_m=0.040, max_speed_mps=0.18, min_at_target_frac=0.04),
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "unseen_double_poke_edge_save": TrayScenarioSpec(
        name="unseen_double_poke_edge_save",
        pillar=3,
        split="eval",
        control_hz=100.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Save a ball starting near the rimless corner, then survive two strong perpendicular velocity pokes (t=1.6s and t=3.6s) and re-park at center.",
        obs_schema_summary="left/right YAM obs; objects['ball']; goal={target_xy:[0,0], target_radius_m}",
        build_specs=build_unseen_double_poke_edge_save,
        evaluator=lambda o, s, e: _eval_park_at_target(o, s, e, max_pos_err_m=0.036, max_speed_mps=0.16, min_at_target_frac=0.06),
        step_hook=_hook_unseen_double_poke_edge_save,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "unseen_moving_bullseye_track": TrayScenarioSpec(
        name="unseen_moving_bullseye_track",
        pillar=3,
        split="eval",
        control_hz=100.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Continuously track a held-out figure-8 Lissajous moving bullseye target obs['goal']['target_xy'] across the tray surface.",
        obs_schema_summary="left/right YAM obs; objects['ball']; goal={target_xy (moving Lissajous target)}",
        build_specs=build_unseen_moving_bullseye_track,
        evaluator=lambda o, s, e: _eval_moving_track(o, s, e, max_mean_err_m=0.055),
        step_hook=_hook_unseen_moving_bullseye_track,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "unseen_asymmetric_mass_low_mu": TrayScenarioSpec(
        name="unseen_asymmetric_mass_low_mu",
        pillar=2,
        split="eval",
        control_hz=100.0,
        substeps=4,
        episode_seconds=5.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Park the ball at a randomized offset target despite an unmodeled off-center tray CoM gravity torque bias and low rolling resistance (requires integral + derivative action).",
        obs_schema_summary="left/right YAM obs; objects['ball'] (low friction); tray has hidden CoM offset; goal={target_xy:[tx,ty]}",
        build_specs=build_unseen_asymmetric_mass_low_mu,
        evaluator=_eval_park_at_target,
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "unseen_narrow_gate_slalom": TrayScenarioSpec(
        name="unseen_narrow_gate_slalom",
        pillar=2,
        split="eval",
        control_hz=100.0,
        substeps=4,
        episode_seconds=7.5,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Thread the 40 mm ball cleanly through a randomized narrow central 76 mm gate between two rigid tray walls and park on the opposite bullseye.",
        obs_schema_summary="left/right YAM obs; objects['ball'], objects['obstacle_gate_pos_x'], objects['obstacle_gate_neg_x']; goal={target_xy, gate_x, waypoints}",
        build_specs=build_unseen_narrow_gate_slalom,
        evaluator=lambda o, s, e: _eval_park_at_target(o, s, e, max_pos_err_m=0.036, max_speed_mps=0.16, min_at_target_frac=0.05),
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
    "unseen_high_speed_catch_park": TrayScenarioSpec(
        name="unseen_high_speed_catch_park",
        pillar=3,
        split="eval",
        control_hz=100.0,
        substeps=4,
        episode_seconds=5.0,
        latency_cap_ms=5.0,
        safety_limits=_DEFAULT_LIMITS,
        description="Catch a fast rolling ball (0.30-0.42 m/s outward velocity) near the rimless tray edge without wrist whipping, then gently park it at center.",
        obs_schema_summary="left/right YAM obs; objects['ball'] (high initial outward velocity); goal={target_xy:[0,0], target_radius_m}",
        build_specs=build_unseen_high_speed_catch_park,
        evaluator=lambda o, s, e: _eval_park_at_target(o, s, e, max_pos_err_m=0.036, max_speed_mps=0.16, min_at_target_frac=0.06),
        reference_policy=REFERENCE_PD_BALANCER_POLICY,
    ),
}


def _get_extra_real_rig_scenario(name: str) -> TrayScenarioSpec | None:
    if name == "real_blue_tape_maze":
        from robotdev.tray_ball.real_maze import (
            REAL_MAZE_SAFETY_LIMITS,
            build_real_blue_tape_maze,
            eval_real_blue_tape_maze,
            hook_real_blue_tape_maze,
        )

        return TrayScenarioSpec(
            name="real_blue_tape_maze",
            pillar=2,
            split="real_to_sim",
            control_hz=50.0,
            substeps=10,
            episode_seconds=16.0,
            latency_cap_ms=5.0,
            safety_limits=REAL_MAZE_SAFETY_LIMITS,
            description=(
                "Real-to-Sim-to-Real 14x11 wooden-dowel maze: steer the 42.7 mm orange golf ball from the "
                "bottom-left blue tape up Column 1, down Column 2, around the bottom U-turn (without dropping "
                "off the rimless bottom edge!), slalom up past all three horizontal baffles in Column 3, and "
                "park cleanly on the top blue tape inside the goal pocket."
            ),
            obs_schema_summary=(
                "left/right YAM obs; objects['ball'] (local_pos, local_vel, on_tray), objects['tray']; "
                "goal={start_xy, target_xy (continuous spatial carrot), target_radius_m, waypoints ([target_xy])}"
            ),
            build_specs=build_real_blue_tape_maze,
            evaluator=eval_real_blue_tape_maze,
            step_hook=hook_real_blue_tape_maze,
            reference_policy=REFERENCE_PD_BALANCER_POLICY,
        )
    return None


def get_tray_scenario(name: str) -> TrayScenarioSpec:
    if name in TRAY_BALL_REGISTRY:
        return TRAY_BALL_REGISTRY[name]
    extra = _get_extra_real_rig_scenario(name)
    if extra is not None:
        return extra
    raise KeyError(f"Unknown tray-ball scenario {name!r}. Available: {sorted(TRAY_BALL_REGISTRY)}")


def list_tray_scenarios(*, split: str | None = None, pillar: int | None = None) -> list[TrayScenarioSpec]:
    out = list(TRAY_BALL_REGISTRY.values())
    if split is not None:
        out = [s for s in out if s.split == split]
    if pillar is not None:
        out = [s for s in out if s.pillar == pillar]
    return out
