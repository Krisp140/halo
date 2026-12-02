# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Day 1 MVP Franka FR3 task: Pillar 1 Cluttered Pick-to-Bin on Newton 1.8 SolverSteel."""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.sim.franka_env import ForceLimits, FrankaSteelEnv, ObjectSpec, RolloutReport, WorldSceneSpec


def build_cluttered_pick_to_bin_specs(
    seeds: list[int],
    *,
    num_clutter: int = 2,
) -> list[WorldSceneSpec]:
    """Generate domain-randomized Pillar 1 Cluttered Pick-to-Bin scenes for Franka FR3."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)

        # Target cube: randomized pose, half-extent, density (mass), and Coulomb friction.
        half_w = float(rng.uniform(0.020, 0.026))
        half_h = float(rng.uniform(0.020, 0.028))
        cube_x = float(rng.uniform(0.40, 0.54))
        cube_y = float(rng.uniform(-0.22, -0.06))
        cube_mu = float(rng.uniform(0.75, 1.35))
        cube_density = float(rng.uniform(450.0, 950.0))

        # Target bin on the +Y side of the workspace.
        bin_x = float(rng.uniform(0.40, 0.52))
        bin_y = float(rng.uniform(0.14, 0.24))
        bin_inner_half = 0.075
        wall_t = 0.010
        wall_h = 0.035

        objects: list[ObjectSpec] = [
            ObjectSpec(
                name="target_cube",
                shape="box",
                pos=(cube_x, cube_y, half_h + 0.001),
                half_extents=(half_w, half_w, half_h),
                density=cube_density,
                mu=cube_mu,
                is_static=False,
                color=(0.90, 0.22, 0.18),
            ),
            # Static bin walls forming an open-top target container.
            ObjectSpec(
                name="bin_wall_front",
                shape="box",
                pos=(bin_x + bin_inner_half + wall_t, bin_y, wall_h),
                half_extents=(wall_t, bin_inner_half + 2.0 * wall_t, wall_h),
                is_static=True,
                mu=0.9,
                color=(0.20, 0.55, 0.85),
            ),
            ObjectSpec(
                name="bin_wall_back",
                shape="box",
                pos=(bin_x - bin_inner_half - wall_t, bin_y, wall_h),
                half_extents=(wall_t, bin_inner_half + 2.0 * wall_t, wall_h),
                is_static=True,
                mu=0.9,
                color=(0.20, 0.55, 0.85),
            ),
            ObjectSpec(
                name="bin_wall_left",
                shape="box",
                pos=(bin_x, bin_y + bin_inner_half + wall_t, wall_h),
                half_extents=(bin_inner_half, wall_t, wall_h),
                is_static=True,
                mu=0.9,
                color=(0.20, 0.55, 0.85),
            ),
            ObjectSpec(
                name="bin_wall_right",
                shape="box",
                pos=(bin_x, bin_y - bin_inner_half - wall_t, wall_h),
                half_extents=(bin_inner_half, wall_t, wall_h),
                is_static=True,
                mu=0.9,
                color=(0.20, 0.55, 0.85),
            ),
        ]

        # Place dynamic clutter obstacles near the path while keeping grasp clearance around the cube.
        placed_xy: list[tuple[float, float]] = [(cube_x, cube_y), (bin_x, bin_y)]
        for c_idx in range(num_clutter):
            cx, cy = 0.45, 0.02
            for _ in range(40):
                cand_x = float(rng.uniform(0.34, 0.58))
                cand_y = float(rng.uniform(-0.16, 0.10))
                if all(np.hypot(cand_x - px, cand_y - py) > 0.11 for px, py in placed_xy):
                    cx, cy = cand_x, cand_y
                    break
            placed_xy.append((cx, cy))
            ch = float(rng.uniform(0.035, 0.055))
            objects.append(
                ObjectSpec(
                    name=f"clutter_{c_idx}",
                    shape="box",
                    pos=(cx, cy, ch + 0.001),
                    half_extents=(0.024, 0.024, ch),
                    density=float(rng.uniform(600.0, 1100.0)),
                    mu=float(rng.uniform(0.6, 1.1)),
                    is_static=False,
                    color=(0.55, 0.55, 0.60),
                )
            )

        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=tuple(objects),
                goal={
                    "type": "place_in_bin",
                    "object": "target_cube",
                    "bin_center": [bin_x, bin_y, 0.0],
                    "bin_inner_half": bin_inner_half,
                    "bin_wall_height": 2.0 * wall_h,
                },
                metadata={"pillar": 1, "family": "cluttered_pick_to_bin", "cube_mu": cube_mu},
            )
        )
    return specs


def evaluate_cluttered_pick_to_bin(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    """Grade whether target_cube rests cleanly inside the target bin without disturbing clutter."""
    successes: list[bool] = []
    metrics_list: list[dict[str, Any]] = []

    for w, (obs, spec) in enumerate(zip(final_obs, world_specs, strict=True)):
        cube = obs["objects"]["target_cube"]
        cube_pos = np.asarray(cube["pos"], dtype=np.float64)
        cube_vel = float(np.linalg.norm(cube["lin_vel"]))
        bin_center = np.asarray(spec.goal["bin_center"], dtype=np.float64)
        bin_half = float(spec.goal["bin_inner_half"])

        dx = abs(float(cube_pos[0] - bin_center[0]))
        dy = abs(float(cube_pos[1] - bin_center[1]))
        xy_dist = float(np.hypot(dx, dy))
        in_bin_xy = dx <= bin_half and dy <= bin_half
        resting_low = 0.01 <= float(cube_pos[2]) <= 0.09
        settled = cube_vel <= 0.25

        # Check clutter displacement so policies cannot bulldoze obstacles out of the way.
        max_clutter_disp = 0.0
        for obj_spec in spec.objects:
            if obj_spec.name.startswith("clutter_"):
                cur_p = np.asarray(obs["objects"][obj_spec.name]["pos"], dtype=np.float64)
                init_p = np.asarray(obj_spec.pos, dtype=np.float64)
                disp = float(np.linalg.norm(cur_p[:2] - init_p[:2]))
                max_clutter_disp = max(max_clutter_disp, disp)

        clutter_ok = max_clutter_disp <= 0.08
        ok = in_bin_xy and resting_low and settled and clutter_ok

        reason = None
        if not in_bin_xy:
            reason = f"CUBE_OUTSIDE_BIN(dx={dx:.3f}, dy={dy:.3f}, bin_half={bin_half:.3f})"
        elif not resting_low:
            reason = f"CUBE_NOT_RESTING_IN_BIN(z={cube_pos[2]:.3f})"
        elif not settled:
            reason = f"CUBE_STILL_MOVING(speed={cube_vel:.3f}m/s)"
        elif not clutter_ok:
            reason = f"CLUTTER_DISTURBED(max_disp={max_clutter_disp:.3f}m)"

        successes.append(ok)
        metrics_list.append(
            {
                "seed": spec.seed,
                "cube_xy_error_m": round(xy_dist, 4),
                "cube_z_m": round(float(cube_pos[2]), 4),
                "cube_speed_mps": round(cube_vel, 4),
                "max_clutter_disp_m": round(max_clutter_disp, 4),
                "failure_reason": reason,
            }
        )
    return successes, metrics_list


# Reference System-1 closed-loop policy (<0.2 ms/step) used to verify Day 1 physics & grading.
REFERENCE_PICK_TO_BIN_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import (
    DOWNWARD_EE_QUAT,
    FRANKA_HOME_Q,
    franka_ik_step,
    make_joint_action,
)


class Policy:
    """Reactive closed-loop state machine for Cluttered Pick-to-Bin (<0.2 ms/step)."""

    def __init__(self):
        self.phase = "approach"
        self.phase_timer = 0.0
        self.lift_xy = None

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        cube = obs["objects"]["target_cube"]
        cube_pos = cube["pos"]
        cube_hz = float(cube["half_extents"][2])
        bin_xy = np.array(obs["goal"]["bin_center"][:2], dtype=np.float64)

        # Clearance height above the tallest clutter obstacle.
        safe_z = 0.24
        for name, obj in obs["objects"].items():
            if name.startswith("clutter_"):
                top_z = float(obj["pos"][2] + obj["half_extents"][2])
                safe_z = max(safe_z, top_z + 0.14)

        # Keep TCP >= 0.030 m so fingertips (~1 cm below TCP) stay clear of the table on shortest cubes.
        grasp_z = max(0.030, float(cube_pos[2]) + 0.006)
        pregrasp = np.array([cube_pos[0], cube_pos[1], safe_z], dtype=np.float64)
        grasp_pt = np.array([cube_pos[0], cube_pos[1], grasp_z], dtype=np.float64)
        bin_high = np.array([bin_xy[0], bin_xy[1], safe_z], dtype=np.float64)
        bin_drop = np.array([bin_xy[0], bin_xy[1], max(0.09, cube_hz + 0.065)], dtype=np.float64)

        gripper = 1.0
        target = pregrasp
        max_step = 0.16

        if self.phase == "approach":
            target = pregrasp
            gripper = 1.0
            if np.linalg.norm(ee[:2] - cube_pos[:2]) < 0.012 and abs(ee[2] - safe_z) < 0.025:
                self.phase = "descend"
                self.phase_timer = 0.0

        elif self.phase == "descend":
            target = grasp_pt
            gripper = 1.0
            max_step = 0.10
            self.phase_timer += dt
            if (np.linalg.norm(ee[:2] - cube_pos[:2]) < 0.007 and abs(ee[2] - grasp_z) < 0.010) or self.phase_timer > 1.5:
                self.phase = "close"
                self.phase_timer = 0.0
                self.lift_xy = cube_pos[:2].copy()

        elif self.phase == "close":
            xy = self.lift_xy if self.lift_xy is not None else cube_pos[:2]
            target = np.array([xy[0], xy[1], grasp_z], dtype=np.float64)
            gripper = 0.0
            max_step = 0.04
            self.phase_timer += dt
            if self.phase_timer >= 0.30:
                self.phase = "lift"
                self.phase_timer = 0.0

        elif self.phase == "lift":
            xy = self.lift_xy if self.lift_xy is not None else cube_pos[:2]
            target = np.array([xy[0], xy[1], safe_z], dtype=np.float64)
            gripper = 0.0
            max_step = 0.10
            if ee[2] > 0.14 and cube_pos[2] < 0.05:
                self.phase = "approach"
                self.phase_timer = 0.0
            elif ee[2] >= safe_z - 0.025:
                self.phase = "transport"
                self.phase_timer = 0.0

        elif self.phase == "transport":
            target = bin_high
            gripper = 0.0
            max_step = 0.10
            if np.linalg.norm(ee[:2] - bin_xy) < 0.020:
                self.phase = "lower"
                self.phase_timer = 0.0

        elif self.phase == "lower":
            target = bin_drop
            gripper = 0.0
            max_step = 0.08
            self.phase_timer += dt
            if np.linalg.norm(ee - bin_drop) < 0.022 or self.phase_timer > 1.0:
                self.phase = "release"
                self.phase_timer = 0.0

        elif self.phase == "release":
            target = bin_drop
            gripper = 1.0
            max_step = 0.06
            self.phase_timer += dt
            if self.phase_timer >= 0.25:
                self.phase = "retreat"
                self.phase_timer = 0.0

        else:  # retreat
            target = bin_high
            gripper = 1.0
            max_step = 0.14

        q_arm = franka_ik_step(
            q,
            target,
            DOWNWARD_EE_QUAT,
            pos_gain=2.0,
            rot_gain=1.2,
            damping=0.05,
            max_step_rad=max_step,
            nullspace_q=FRANKA_HOME_Q,
            nullspace_gain=0.05,
        )
        return make_joint_action(q_arm, gripper)
'''


def run_cluttered_pick_to_bin(
    policy_source: str,
    seeds: list[int],
    *,
    control_hz: float = 50.0,
    episode_seconds: float = 5.0,
    latency_cap_ms: float = 5.0,
    device: str = "cuda:0",
) -> RolloutReport:
    """Build batched SolverSteel worlds for Cluttered Pick-to-Bin and evaluate a policy.py."""
    specs = build_cluttered_pick_to_bin_specs(seeds)
    env = FrankaSteelEnv(specs, control_hz=control_hz, device=device)
    return env.run_policy(
        policy_source,
        task_name="cluttered_pick_to_bin",
        episode_seconds=episode_seconds,
        evaluator=evaluate_cluttered_pick_to_bin,
        latency_cap_ms=latency_cap_ms,
        force_limits=ForceLimits(max_contact_force_n=250.0, max_joint_force_n=400.0, max_object_speed_mps=3.5),
    )
