# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Pillar 1 Bimanual YAM MVP task: Bimanual Tray Lift & Transfer."""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.sim.franka_env import ForceLimits, ObjectSpec, RolloutReport, WorldSceneSpec
from robotdev.sim.robot_api import quat_to_rot
from robotdev.sim.yam_api import YAM_HOME_Q
from robotdev.sim.yam_env import YamBimanualSteelEnv


def build_bimanual_tray_lift_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Generate domain-randomized Bimanual Tray Lift & Transfer scenes for dual i2rt YAM arms."""
    specs: list[WorldSceneSpec] = []
    default_home = tuple(float(x) for x in YAM_HOME_Q) * 2
    for seed in seeds:
        rng = np.random.default_rng(seed)

        # Wide tray beam (30-34 cm wide across Y, 36 mm graspable thickness along X, 28 mm tall).
        tray_hx = float(rng.uniform(0.016, 0.019))
        tray_hy = float(rng.uniform(0.145, 0.165))
        tray_hz = 0.014
        tray_x = float(rng.uniform(0.24, 0.28))
        tray_y = float(rng.uniform(-0.025, 0.025))
        tray_density = float(rng.uniform(550.0, 850.0))
        tray_mu = float(rng.uniform(0.85, 1.35))

        # Elevated landing platform forward of the tray (50 mm tall).
        plat_x = float(rng.uniform(0.39, 0.43))
        plat_y = float(rng.uniform(-0.03, 0.03))
        plat_hx = 0.055
        plat_hy = tray_hy + 0.04
        plat_hz = 0.025  # top surface at z = 0.050 m

        objects = (
            ObjectSpec(
                name="tray",
                shape="box",
                pos=(tray_x, tray_y, tray_hz + 0.001),
                half_extents=(tray_hx, tray_hy, tray_hz),
                density=tray_density,
                mu=tray_mu,
                is_static=False,
                color=(0.18, 0.62, 0.86),
            ),
            ObjectSpec(
                name="target_platform",
                shape="box",
                pos=(plat_x, plat_y, plat_hz),
                half_extents=(plat_hx, plat_hy, plat_hz),
                is_static=True,
                mu=0.9,
                color=(0.24, 0.72, 0.42),
            ),
        )

        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "bimanual_tray_transfer",
                    "object": "tray",
                    "platform_center": [plat_x, plat_y, 2.0 * plat_hz],
                    "platform_half_xy": [plat_hx, plat_hy],
                    "platform_top_z": 2.0 * plat_hz,
                    "max_tilt_deg": 12.0,
                },
                home_q=default_home,
                metadata={
                    "pillar": 1,
                    "family": "bimanual_tray_lift",
                    "robot": "yam",
                    "tray_density": tray_density,
                    "tray_mu": tray_mu,
                },
            )
        )
    return specs


def evaluate_bimanual_tray_lift(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    """Grade whether both YAM arms lifted and placed the wide tray level on the raised platform."""
    successes: list[bool] = []
    metrics_list: list[dict[str, Any]] = []

    for obs, spec in zip(final_obs, world_specs, strict=True):
        tray = obs["objects"]["tray"]
        t_pos = np.asarray(tray["pos"], dtype=np.float64)
        t_quat = np.asarray(tray["quat"], dtype=np.float64)
        t_vel = np.asarray(tray["lin_vel"], dtype=np.float64)
        tray_hz = float(tray["half_extents"][2])

        plat_c = np.asarray(spec.goal["platform_center"], dtype=np.float64)
        plat_top_z = float(spec.goal["platform_top_z"])
        max_tilt = float(spec.goal["max_tilt_deg"])

        rot = quat_to_rot(t_quat)
        z_align = abs(float(rot[2, 2]))
        tilt_deg = float(np.degrees(np.arccos(np.clip(z_align, -1.0, 1.0))))
        xy_err = float(np.hypot(t_pos[0] - plat_c[0], t_pos[1] - plat_c[1]))
        expected_z = plat_top_z + tray_hz
        z_err = abs(float(t_pos[2]) - expected_z)
        speed = float(np.linalg.norm(t_vel))

        on_platform = (
            abs(t_pos[0] - plat_c[0]) <= 0.045
            and abs(t_pos[1] - plat_c[1]) <= 0.065
            and z_err <= 0.018
        )
        level = tilt_deg <= max_tilt
        settled = speed <= 0.08
        ok = on_platform and level and settled

        reason = None
        if not on_platform:
            reason = f"TRAY_OFF_PLATFORM(xy_err={xy_err:.3f}m, z={t_pos[2]:.3f}m, expected_z={expected_z:.3f}m)"
        elif not level:
            reason = f"TRAY_TILTED(tilt={tilt_deg:.1f}deg, limit={max_tilt:.1f}deg)"
        elif not settled:
            reason = f"TRAY_NOT_SETTLED(speed={speed:.3f}m/s)"

        successes.append(ok)
        metrics_list.append(
            {
                "seed": spec.seed,
                "tray_xy_error_m": round(xy_err, 4),
                "tray_z_m": round(float(t_pos[2]), 4),
                "tilt_deg": round(tilt_deg, 2),
                "tray_speed_mps": round(speed, 4),
                "failure_reason": reason,
            }
        )
    return successes, metrics_list


REFERENCE_BIMANUAL_TRAY_LIFT_POLICY = '''
import numpy as np
from robotdev.sim.yam_api import (
    YAM_DOWNWARD_X_EE_QUAT,
    YAM_HOME_Q,
    YAM_LEFT_BASE_POS,
    YAM_RIGHT_BASE_POS,
    make_bimanual_yam_action,
    yam_ik_step,
)


class Policy:
    """Synchronized real-time bimanual tray lift & transfer controller (<0.25 ms/step)."""

    def __init__(self):
        self.phase = "approach"
        self.timer = 0.0
        self.grasp_xy = None
        self.handle_y_offset = 0.11

    def step(self, obs):
        dt = obs["dt"]
        ql = obs["left"]["q"]
        qr = obs["right"]["q"]
        eel = obs["left"]["ee_pos"]
        eer = obs["right"]["ee_pos"]

        tray = obs["objects"]["tray"]
        t_pos = tray["pos"]
        tray_hy = float(tray["half_extents"][1])
        tray_hz = float(tray["half_extents"][2])
        plat = np.asarray(obs["goal"]["platform_center"], dtype=np.float64)
        plat_top_z = float(obs["goal"]["platform_top_z"])

        if self.grasp_xy is None:
            self.grasp_xy = t_pos[:2].copy()
            self.handle_y_offset = 0.72 * tray_hy

        safe_z = 0.19
        # YAM rubber finger pads extend 0.040 m below TCP (link_6 +Z), so tcp_z = z_bottom + 0.044 clears the surface by 4 mm.
        grasp_z = 0.044
        place_z = plat_top_z + 0.048
        hy = self.handle_y_offset

        l_pre = np.array([t_pos[0], t_pos[1] + hy, safe_z], dtype=np.float64)
        r_pre = np.array([t_pos[0], t_pos[1] - hy, safe_z], dtype=np.float64)
        l_grasp = np.array([self.grasp_xy[0], self.grasp_xy[1] + hy, grasp_z], dtype=np.float64)
        r_grasp = np.array([self.grasp_xy[0], self.grasp_xy[1] - hy, grasp_z], dtype=np.float64)
        l_lift = np.array([self.grasp_xy[0], self.grasp_xy[1] + hy, safe_z], dtype=np.float64)
        r_lift = np.array([self.grasp_xy[0], self.grasp_xy[1] - hy, safe_z], dtype=np.float64)
        l_above = np.array([plat[0], plat[1] + hy, safe_z], dtype=np.float64)
        r_above = np.array([plat[0], plat[1] - hy, safe_z], dtype=np.float64)
        l_place = np.array([plat[0], plat[1] + hy, place_z], dtype=np.float64)
        r_place = np.array([plat[0], plat[1] - hy, place_z], dtype=np.float64)

        grip_l = 1.0
        grip_r = 1.0
        tgt_l, tgt_r = l_pre, r_pre
        max_step = 0.22

        if self.phase == "approach":
            tgt_l, tgt_r = l_pre, r_pre
            if np.linalg.norm(eel - l_pre) < 0.025 and np.linalg.norm(eer - r_pre) < 0.025:
                self.grasp_xy = t_pos[:2].copy()
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            tgt_l, tgt_r = l_grasp, r_grasp
            max_step = 0.14
            self.timer += dt
            if (np.linalg.norm(eel - l_grasp) < 0.012 and np.linalg.norm(eer - r_grasp) < 0.012) or self.timer > 0.9:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            tgt_l, tgt_r = l_grasp, r_grasp
            grip_l = 0.0
            grip_r = 0.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.28:
                self.phase = "lift"
                self.timer = 0.0
        elif self.phase == "lift":
            # Keep both hands tightly synchronized in Z so the tray stays dead level.
            tgt_l, tgt_r = l_lift, r_lift
            grip_l = 0.0
            grip_r = 0.0
            max_step = 0.11
            if eel[2] >= safe_z - 0.022 and eer[2] >= safe_z - 0.022:
                self.phase = "transport"
                self.timer = 0.0
        elif self.phase == "transport":
            tgt_l, tgt_r = l_above, r_above
            grip_l = 0.0
            grip_r = 0.0
            max_step = 0.11
            if np.linalg.norm(eel[:2] - l_above[:2]) < 0.016 and np.linalg.norm(eer[:2] - r_above[:2]) < 0.016:
                self.phase = "lower"
                self.timer = 0.0
        elif self.phase == "lower":
            tgt_l, tgt_r = l_place, r_place
            grip_l = 0.0
            grip_r = 0.0
            max_step = 0.08
            self.timer += dt
            if (eel[2] <= place_z + 0.014 and eer[2] <= place_z + 0.014) or self.timer > 1.2:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            tgt_l, tgt_r = l_place, r_place
            grip_l = 1.0
            grip_r = 1.0
            max_step = 0.06
            self.timer += dt
            if self.timer >= 0.25:
                self.phase = "retreat"
        else:
            tgt_l, tgt_r = l_above, r_above
            grip_l = 1.0
            grip_r = 1.0

        q_l = yam_ik_step(
            ql,
            tgt_l,
            YAM_DOWNWARD_X_EE_QUAT,
            base_pos=YAM_LEFT_BASE_POS,
            pos_gain=2.0,
            rot_gain=1.2,
            damping=0.05,
            max_step_rad=max_step,
            nullspace_q=YAM_HOME_Q,
        )
        q_r = yam_ik_step(
            qr,
            tgt_r,
            YAM_DOWNWARD_X_EE_QUAT,
            base_pos=YAM_RIGHT_BASE_POS,
            pos_gain=2.0,
            rot_gain=1.2,
            damping=0.05,
            max_step_rad=max_step,
            nullspace_q=YAM_HOME_Q,
        )
        return make_bimanual_yam_action(q_l, grip_l, q_r, grip_r)
'''


def run_bimanual_tray_lift(
    policy_source: str,
    seeds: list[int],
    *,
    control_hz: float = 50.0,
    episode_seconds: float = 6.0,
    latency_cap_ms: float = 5.0,
    device: str = "cuda:0",
) -> RolloutReport:
    """Build batched SolverSteel worlds for Bimanual Tray Lift & Transfer and evaluate a policy.py."""
    specs = build_bimanual_tray_lift_specs(seeds)
    env = YamBimanualSteelEnv(specs, control_hz=control_hz, device=device)
    return env.run_policy(
        policy_source,
        task_name="bimanual_tray_lift",
        episode_seconds=episode_seconds,
        evaluator=evaluate_bimanual_tray_lift,
        latency_cap_ms=latency_cap_ms,
        force_limits=ForceLimits(max_contact_force_n=200.0, max_joint_force_n=300.0, max_object_speed_mps=3.5),
    )
