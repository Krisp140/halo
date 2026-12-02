# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Pillar 2 (Fine Contact-Rich Insertion) Franka FR3 task: Tight-Clearance Peg-in-Hole."""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.sim.franka_env import ForceLimits, FrankaSteelEnv, ObjectSpec, RolloutReport, WorldSceneSpec
from robotdev.sim.robot_api import quat_to_rot


def build_tight_peg_in_hole_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Generate domain-randomized Tight-Clearance Cylindrical Peg-in-Hole scenes for Franka FR3."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)

        # Cylindrical peg standing upright on the table (100 mm tall so upper grasp zone clears socket rim).
        peg_r = float(rng.uniform(0.016, 0.020))
        peg_half_h = 0.050
        peg_x = float(rng.uniform(0.42, 0.52))
        peg_y = float(rng.uniform(-0.18, -0.08))
        peg_mu = float(rng.uniform(0.70, 1.20))
        peg_density = float(rng.uniform(600.0, 1100.0))

        # Tight-clearance socket built from 4 rigid walls around an open center cavity (50 mm deep).
        clearance = float(rng.uniform(0.005, 0.008))
        hole_half = peg_r + clearance
        wall_t = 0.025
        socket_half_h = 0.025  # 50 mm deep socket; seated peg protrudes 50 mm above rim for clean release.
        sock_x = float(rng.uniform(0.42, 0.52))
        sock_y = float(rng.uniform(0.10, 0.20))
        sock_mu = float(rng.uniform(0.25, 0.55))

        objects = (
            ObjectSpec(
                name="peg",
                shape="cylinder",
                pos=(peg_x, peg_y, peg_half_h + 0.001),
                half_extents=(peg_r, peg_half_h, 0.0),
                density=peg_density,
                mu=peg_mu,
                is_static=False,
                color=(0.88, 0.65, 0.15),
            ),
            ObjectSpec(
                name="socket_wall_front",
                shape="box",
                pos=(sock_x + hole_half + wall_t, sock_y, socket_half_h),
                half_extents=(wall_t, hole_half + 2.0 * wall_t, socket_half_h),
                is_static=True,
                mu=sock_mu,
                color=(0.30, 0.35, 0.45),
            ),
            ObjectSpec(
                name="socket_wall_back",
                shape="box",
                pos=(sock_x - hole_half - wall_t, sock_y, socket_half_h),
                half_extents=(wall_t, hole_half + 2.0 * wall_t, socket_half_h),
                is_static=True,
                mu=sock_mu,
                color=(0.30, 0.35, 0.45),
            ),
            ObjectSpec(
                name="socket_wall_left",
                shape="box",
                pos=(sock_x, sock_y + hole_half + wall_t, socket_half_h),
                half_extents=(hole_half, wall_t, socket_half_h),
                is_static=True,
                mu=sock_mu,
                color=(0.30, 0.35, 0.45),
            ),
            ObjectSpec(
                name="socket_wall_right",
                shape="box",
                pos=(sock_x, sock_y - hole_half - wall_t, socket_half_h),
                half_extents=(hole_half, wall_t, socket_half_h),
                is_static=True,
                mu=sock_mu,
                color=(0.30, 0.35, 0.45),
            ),
        )

        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "insert_peg",
                    "object": "peg",
                    "socket_center": [sock_x, sock_y, 0.0],
                    "socket_depth": 2.0 * socket_half_h,
                    "hole_half_width": hole_half,
                    "clearance": clearance,
                },
                metadata={
                    "pillar": 2,
                    "family": "tight_peg_in_hole",
                    "clearance": clearance,
                    "peg_mu": peg_mu,
                    "sock_mu": sock_mu,
                },
            )
        )
    return specs


def evaluate_tight_peg_in_hole(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    """Grade whether the cylindrical peg is seated upright inside the tight socket."""
    successes: list[bool] = []
    metrics_list: list[dict[str, Any]] = []

    for w, (obs, spec) in enumerate(zip(final_obs, world_specs, strict=True)):
        peg = obs["objects"]["peg"]
        peg_pos = np.asarray(peg["pos"], dtype=np.float64)
        peg_quat = np.asarray(peg["quat"], dtype=np.float64)
        peg_half_h = float(peg["half_extents"][1])
        sock_center = np.asarray(spec.goal["socket_center"], dtype=np.float64)
        hole_half = float(spec.goal["hole_half_width"])

        xy_err = float(np.hypot(peg_pos[0] - sock_center[0], peg_pos[1] - sock_center[1]))
        # Cylinder axis is local Z; check upright alignment with world Z.
        rot = quat_to_rot(peg_quat)
        z_align = abs(float(rot[2, 2]))
        tilt_deg = float(np.degrees(np.arccos(np.clip(z_align, -1.0, 1.0))))
        # Peg seated deep in the socket: bottom near z=0, so center near peg_half_h.
        seated = float(peg_pos[2]) <= peg_half_h + 0.025
        centered = xy_err <= hole_half + 0.005
        upright = tilt_deg <= 15.0

        ok = seated and centered and upright
        reason = None
        if not centered:
            reason = f"PEG_OUTSIDE_SOCKET(xy_err={xy_err:.4f}m, hole_half={hole_half:.4f}m)"
        elif not seated:
            reason = f"PEG_NOT_SEATED(z={peg_pos[2]:.4f}m, target<={peg_half_h + 0.025:.4f}m)"
        elif not upright:
            reason = f"PEG_TILTED(tilt={tilt_deg:.1f}deg)"

        successes.append(ok)
        metrics_list.append(
            {
                "seed": spec.seed,
                "xy_err_m": round(xy_err, 4),
                "peg_z_m": round(float(peg_pos[2]), 4),
                "tilt_deg": round(tilt_deg, 2),
                "failure_reason": reason,
            }
        )
    return successes, metrics_list


REFERENCE_PEG_IN_HOLE_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import (
    DOWNWARD_EE_QUAT,
    FRANKA_HOME_Q,
    franka_ik_step,
    make_joint_action,
    quat_to_rot,
)


class Policy:
    """Closed-loop compliant peg-in-hole insertion controller with micro-spiral search (<0.2 ms/step)."""

    def __init__(self):
        self.phase = "approach"
        self.timer = 0.0
        self.lift_xy = None
        self.xy_trim = np.zeros(2, dtype=np.float64)
        self.lock_ee_xy = None

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        peg = obs["objects"]["peg"]
        peg_pos = peg["pos"]
        peg_half_h = float(peg["half_extents"][1])
        peg_axis = quat_to_rot(peg["quat"])[:, 2]
        if peg_axis[2] < 0.0:
            peg_axis = -peg_axis
        peg_tip = peg_pos - peg_half_h * peg_axis
        sock = np.array(obs["goal"]["socket_center"], dtype=np.float64)
        sock_depth = float(obs["goal"]["socket_depth"])

        safe_z = 0.22
        grasp_z = float(peg_pos[2]) + 0.018  # Low-torque grasp on upper half; fingertips (~0.058 m) clear 50 mm socket rim.
        pregrasp = np.array([peg_pos[0], peg_pos[1], safe_z], dtype=np.float64)
        grasp_pt = np.array([peg_pos[0], peg_pos[1], grasp_z], dtype=np.float64)
        above_sock = np.array([sock[0], sock[1], safe_z], dtype=np.float64)
        align_z = sock_depth + peg_half_h + 0.025
        insert_z = peg_half_h + 0.020

        gripper = 1.0
        target = pregrasp
        max_step = 0.14

        if self.phase == "approach":
            target = pregrasp
            if np.linalg.norm(ee[:2] - peg_pos[:2]) < 0.010 and abs(ee[2] - safe_z) < 0.025:
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            target = grasp_pt
            max_step = 0.07
            self.timer += dt
            if (np.linalg.norm(ee[:2] - peg_pos[:2]) < 0.004 and abs(ee[2] - grasp_z) < 0.008) or self.timer > 1.5:
                self.phase = "close"
                self.timer = 0.0
                self.lift_xy = peg_pos[:2].copy()
        elif self.phase == "close":
            xy = self.lift_xy if self.lift_xy is not None else peg_pos[:2]
            target = np.array([xy[0], xy[1], grasp_z], dtype=np.float64)
            gripper = 0.0
            max_step = 0.03
            self.timer += dt
            if self.timer >= 0.30:
                self.phase = "lift"
                self.timer = 0.0
        elif self.phase == "lift":
            xy = self.lift_xy if self.lift_xy is not None else peg_pos[:2]
            target = np.array([xy[0], xy[1], safe_z], dtype=np.float64)
            gripper = 0.0
            max_step = 0.06
            if ee[2] >= safe_z - 0.020:
                self.xy_trim = np.zeros(2, dtype=np.float64)
                self.phase = "transport"
                self.timer = 0.0
        elif self.phase == "transport":
            target = above_sock
            gripper = 0.0
            max_step = 0.055
            if np.linalg.norm(peg_pos[:2] - sock[:2]) < 0.018:
                self.phase = "align"
                self.timer = 0.0
        elif self.phase == "align":
            # Align the actual bottom tip of the peg dead over sock[:2] (compensates any slight in-hand tilt!).
            tip_err_xy = sock[:2] - peg_tip[:2]
            self.xy_trim = np.clip(self.xy_trim + 1.5 * dt * tip_err_xy, -0.025, 0.025)
            cmd_xy = sock[:2] + self.xy_trim
            target = np.array([cmd_xy[0], cmd_xy[1], align_z], dtype=np.float64)
            gripper = 0.0
            max_step = 0.045
            self.timer += dt
            if (np.linalg.norm(tip_err_xy) < 0.002 and abs(ee[2] - align_z) < 0.010) or self.timer > 1.3:
                self.lock_ee_xy = cmd_xy.copy()
                self.phase = "insert"
                self.timer = 0.0
        elif self.phase == "insert":
            # Descend straight into the tight socket with micro-spiral compliance if contact rises.
            self.timer += dt
            base_xy = self.lock_ee_xy if self.lock_ee_xy is not None else sock[:2]
            wiggle = 0.0018 if obs["contact_force_norm"] > 22.0 else 0.0
            wx = wiggle * np.cos(10.0 * self.timer)
            wy = wiggle * np.sin(10.0 * self.timer)
            cmd_xy = base_xy + np.array([wx, wy])
            target = np.array([cmd_xy[0], cmd_xy[1], insert_z], dtype=np.float64)
            gripper = 0.0
            max_step = 0.035
            if peg_pos[2] <= peg_half_h + 0.010 or self.timer > 2.0:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            target = np.array([ee[0], ee[1], ee[2]], dtype=np.float64)
            gripper = 1.0
            max_step = 0.04
            self.timer += dt
            if self.timer >= 0.25:
                self.phase = "retreat"
        else:
            target = above_sock
            gripper = 1.0

        q_arm = franka_ik_step(
            q,
            target,
            DOWNWARD_EE_QUAT,
            pos_gain=2.0,
            rot_gain=1.2,
            damping=0.05,
            max_step_rad=max_step,
            nullspace_q=FRANKA_HOME_Q,
            nullspace_gain=0.0 if self.phase in ("align", "insert") else 0.05,
        )
        return make_joint_action(q_arm, gripper)
'''


def run_tight_peg_in_hole(
    policy_source: str,
    seeds: list[int],
    *,
    control_hz: float = 50.0,
    episode_seconds: float = 7.5,
    latency_cap_ms: float = 5.0,
    device: str = "cuda:0",
) -> RolloutReport:
    """Build batched SolverSteel worlds for Tight-Clearance Peg-in-Hole and evaluate a policy.py."""
    specs = build_tight_peg_in_hole_specs(seeds)
    env = FrankaSteelEnv(specs, control_hz=control_hz, device=device)
    return env.run_policy(
        policy_source,
        task_name="tight_peg_in_hole",
        episode_seconds=episode_seconds,
        evaluator=evaluate_tight_peg_in_hole,
        latency_cap_ms=latency_cap_ms,
        force_limits=ForceLimits(max_contact_force_n=250.0, max_joint_force_n=400.0, max_object_speed_mps=3.5),
    )
