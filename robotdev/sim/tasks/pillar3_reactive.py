# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Pillar 3 (Real-Time Reactive Control) Franka FR3 task: Moving-Target Puck Intercept."""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.sim.franka_env import ForceLimits, FrankaSteelEnv, ObjectSpec, RolloutReport, WorldSceneSpec


def build_moving_puck_intercept_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Generate domain-randomized Moving-Target Puck Intercept scenes for Franka FR3."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)

        # Spawn puck on the -Y side gliding toward the +Y defense line at randomized speed and angle.
        puck_radius = float(rng.uniform(0.028, 0.036))
        puck_half_h = 0.018
        spawn_x = float(rng.uniform(0.38, 0.56))
        spawn_y = float(rng.uniform(-0.42, -0.34))

        # Target point along the defense line y = +0.22 that the puck is aimed toward.
        aim_x = float(np.clip(spawn_x + rng.uniform(-0.10, 0.10), 0.36, 0.58))
        defense_y = 0.22
        dy = defense_y - spawn_y
        dx = aim_x - spawn_x
        dist = float(np.hypot(dx, dy))
        speed = float(rng.uniform(0.38, 0.65))
        vx = speed * (dx / dist)
        vy = speed * (dy / dist)

        # Low sliding friction air-hockey surface so the puck glides cleanly across the entire workspace.
        puck_mu = float(rng.uniform(0.01, 0.03))
        puck_density = float(rng.uniform(450.0, 850.0))

        objects = (
            ObjectSpec(
                name="puck",
                shape="cylinder",
                pos=(spawn_x, spawn_y, puck_half_h + 0.001),
                half_extents=(puck_radius, puck_half_h, 0.0),
                density=puck_density,
                mu=puck_mu,
                is_static=False,
                color=(0.95, 0.45, 0.10),
                initial_lin_vel=(vx, vy, 0.0),
            ),
        )

        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "intercept_puck",
                    "object": "puck",
                    "defense_y": defense_y,
                    "intercept_y_range": [-0.15, 0.16],
                },
                metadata={
                    "pillar": 3,
                    "family": "moving_puck_intercept",
                    "initial_speed": speed,
                    "puck_mu": puck_mu,
                },
            )
        )
    return specs


def evaluate_moving_puck_intercept(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    """Grade whether the robot physically blocked/stopped the puck before the defense line."""
    successes: list[bool] = []
    metrics_list: list[dict[str, Any]] = []

    for w, (obs, spec) in enumerate(zip(final_obs, world_specs, strict=True)):
        puck = obs["objects"]["puck"]
        puck_pos = np.asarray(puck["pos"], dtype=np.float64)
        puck_vel = np.asarray(puck["lin_vel"], dtype=np.float64)
        defense_y = float(spec.goal["defense_y"])
        peak_contact = float(extra["peak_contact_force_n"][w])

        # Success: puck stayed behind the defense line, was physically intercepted/reversed by the robot,
        # and is no longer moving past the defense line.
        stayed_behind = float(puck_pos[1]) < defense_y
        made_contact = peak_contact > 0.1 or float(puck_vel[1]) < -0.01
        stopped_or_reversed = float(puck_vel[1]) <= 0.10
        ok = stayed_behind and made_contact and stopped_or_reversed

        reason = None
        if not made_contact:
            reason = f"MISSED_PUCK(peak_contact={peak_contact:.2f}N, puck_y={puck_pos[1]:.3f})"
        elif not stayed_behind:
            reason = f"PUCK_CROSSED_DEFENSE_LINE(puck_y={puck_pos[1]:.3f} >= {defense_y:.3f})"
        elif not stopped_or_reversed:
            reason = f"PUCK_STILL_ADVANCING(vy={puck_vel[1]:.3f}m/s)"

        successes.append(ok)
        metrics_list.append(
            {
                "seed": spec.seed,
                "final_puck_pos": [round(float(v), 4) for v in puck_pos],
                "final_puck_vy": round(float(puck_vel[1]), 4),
                "made_contact": made_contact,
                "failure_reason": reason,
            }
        )
    return successes, metrics_list


REFERENCE_PUCK_INTERCEPT_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import (
    DOWNWARD_EE_QUAT,
    FRANKA_HOME_Q,
    franka_ik_step,
    make_joint_action,
)


class Policy:
    """Real-time reactive puck interceptor (<0.2 ms/step): predicts trajectory & blocks cleanly."""

    def step(self, obs):
        q = obs["q"]
        puck = obs["objects"]["puck"]
        p_pos = puck["pos"]
        p_vel = puck["lin_vel"]
        p_r = float(puck["half_extents"][0])
        defense_y = float(obs["goal"]["defense_y"])

        # Intercept plane safely in front of the defense line.
        intercept_y = min(defense_y - 0.14, max(-0.08, float(p_pos[1]) + 0.08))
        vy = float(p_vel[1])
        if vy > 0.08 and p_pos[1] < intercept_y:
            t_hit = np.clip((intercept_y - float(p_pos[1])) / vy, 0.0, 0.8)
            pred_x = float(p_pos[0]) + float(p_vel[0]) * t_hit
            target_y = intercept_y
        else:
            pred_x = float(p_pos[0])
            target_y = float(np.clip(p_pos[1] + p_r + 0.015, -0.25, defense_y - 0.05))

        target_x = float(np.clip(pred_x, 0.30, 0.64))
        # Keep TCP at z=0.038 m so fingertips (~1 cm below TCP + small gravity sag at full reach) clear the floor cleanly.
        target_z = 0.038

        target = np.array([target_x, target_y, target_z], dtype=np.float64)
        q_arm = franka_ik_step(
            q,
            target,
            DOWNWARD_EE_QUAT,
            pos_gain=2.0,
            rot_gain=1.0,
            damping=0.06,
            max_step_rad=0.22,
            nullspace_q=FRANKA_HOME_Q,
            nullspace_gain=0.05,
        )
        # Keep fingers closed tightly into a rigid blocking paddle.
        return make_joint_action(q_arm, gripper_open=0.0)
'''


def run_moving_puck_intercept(
    policy_source: str,
    seeds: list[int],
    *,
    control_hz: float = 100.0,
    episode_seconds: float = 2.0,
    latency_cap_ms: float = 5.0,
    device: str = "cuda:0",
) -> RolloutReport:
    """Build batched SolverSteel worlds for Moving-Target Puck Intercept and evaluate a policy.py."""
    specs = build_moving_puck_intercept_specs(seeds)
    env = FrankaSteelEnv(specs, control_hz=control_hz, substeps=2, ground_mu=0.02, device=device)
    return env.run_policy(
        policy_source,
        task_name="moving_puck_intercept",
        episode_seconds=episode_seconds,
        evaluator=evaluate_moving_puck_intercept,
        latency_cap_ms=latency_cap_ms,
        force_limits=ForceLimits(max_contact_force_n=250.0, max_joint_force_n=400.0, max_object_speed_mps=3.5),
    )
