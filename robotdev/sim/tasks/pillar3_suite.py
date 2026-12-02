# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Pillar 3 (Real-Time Reactive Control — Core Differentiator vs. Robot-Use) expansion tasks (3 Train + 2 Eval)."""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.sim.franka_env import ObjectSpec, WorldSceneSpec
from robotdev.sim.yam_api import YAM_HOME_Q


# ---------------------------------------------------------------------------
# 1. Mid-Reach Target Nudge & Slip Recovery (Franka, Train)
# ---------------------------------------------------------------------------
def build_mid_reach_nudge_recovery_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Cube is nudged laterally mid-reach (t=0.55s); policy must re-track live pose and place on goal_pad."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        ch = float(rng.uniform(0.020, 0.024))
        cx = float(rng.uniform(0.42, 0.50))
        cy = float(rng.uniform(-0.14, -0.06))
        nudge_dir = 1.0 if rng.random() > 0.5 else -1.0
        nudge_vx = float(rng.uniform(-0.18, 0.18))
        nudge_vy = nudge_dir * float(rng.uniform(0.42, 0.58))

        gx = float(rng.uniform(0.44, 0.52))
        gy = float(rng.uniform(0.14, 0.22))

        objects = (
            ObjectSpec(
                name="target_cube",
                shape="box",
                pos=(cx, cy, ch + 0.001),
                half_extents=(ch, ch, ch),
                density=float(rng.uniform(550.0, 900.0)),
                mu=0.22,  # Low table friction so the mid-reach impulse slides the cube 5-10 cm cleanly
                color=(0.94, 0.36, 0.16),
            ),
            ObjectSpec(
                name="goal_pad",
                shape="box",
                pos=(gx, gy, 0.005),
                half_extents=(0.06, 0.06, 0.005),
                is_static=True,
                mu=1.0,
                color=(0.20, 0.76, 0.44),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "nudge_recovery_pick_place",
                    "object": "target_cube",
                    "pad_center": [gx, gy, 0.010],
                    "pad_radius": 0.060,
                },
                metadata={
                    "pillar": 3,
                    "family": "mid_reach_nudge_recovery",
                    "robot": "franka",
                    "nudge_time": 0.55,
                    "nudge_vel": (nudge_vx, nudge_vy, 0.0),
                },
            )
        )
    return specs


def perturb_mid_reach_nudge(env: Any, step_idx: int, sim_time: float) -> None:
    """Apply a sudden mid-reach lateral velocity impulse to target_cube at t=0.55s."""
    target_step = int(round(0.55 * env.control_hz))
    if step_idx == target_step:
        dvs = [tuple(spec.metadata["nudge_vel"]) for spec in env.world_specs]
        env.apply_object_velocity_impulse("target_cube", dvs)


def evaluate_mid_reach_nudge_recovery(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        c = obs["objects"]["target_cube"]
        cp = np.asarray(c["pos"], dtype=np.float64)
        pad = np.asarray(spec.goal["pad_center"], dtype=np.float64)
        err = float(np.hypot(cp[0] - pad[0], cp[1] - pad[1]))
        spd = float(np.linalg.norm(c["lin_vel"]))
        ok = err <= float(spec.goal["pad_radius"]) and cp[2] <= 0.06 and spd <= 0.08
        reason = None if ok else f"NUDGE_RECOVERY_MISSED(err={err:.3f}m, z={cp[2]:.3f}m, speed={spd:.3f}m/s)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "pad_xy_err_m": round(err, 4), "cube_z_m": round(float(cp[2]), 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_MID_REACH_NUDGE_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import DOWNWARD_EE_QUAT, FRANKA_HOME_Q, franka_ik_step, make_joint_action


class Policy:
    """Continuously reactive pick-and-place controller that re-tracks mid-reach object nudges (<0.2 ms/step)."""

    def __init__(self):
        self.phase = "track"
        self.timer = 0.0

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        cube = obs["objects"]["target_cube"]
        cpos = cube["pos"]
        cvel = cube["lin_vel"]
        ch = float(cube["half_extents"][2])
        pad = np.asarray(obs["goal"]["pad_center"], dtype=np.float64)

        safe_z = 0.18
        grasp_z = max(0.026, float(cpos[2]) + 0.004)
        place_z = float(pad[2]) + ch + 0.018
        # Lead moving target slightly so we stay locked over it through the mid-reach nudge!
        lead_xy = cpos[:2] + 0.10 * cvel[:2]
        c_speed = float(np.linalg.norm(cvel[:2]))

        grip = 1.0
        target = np.array([lead_xy[0], lead_xy[1], safe_z], dtype=np.float64)
        max_step = 0.18

        if self.phase == "track":
            target = np.array([lead_xy[0], lead_xy[1], 0.12], dtype=np.float64)
            # Wait until live cube settles and wrist is centered directly over its live position.
            if obs["t"] >= 0.90 and c_speed < 0.08 and np.linalg.norm(ee[:2] - cpos[:2]) < 0.015:
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            # Keep tracking live cpos[:2] even during descent; abort back to track if nudged again!
            target = np.array([cpos[0], cpos[1], grasp_z], dtype=np.float64)
            max_step = 0.12
            self.timer += dt
            if np.linalg.norm(ee[:2] - cpos[:2]) > 0.045:
                self.phase = "track"
            elif (np.linalg.norm(ee[:2] - cpos[:2]) < 0.012 and abs(ee[2] - grasp_z) < 0.010) or self.timer > 1.0:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            target = np.array([cpos[0], cpos[1], grasp_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.25:
                self.phase = "lift"
        elif self.phase == "lift":
            target = np.array([ee[0], ee[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.14
            if ee[2] >= safe_z - 0.025:
                # Slip check: if cube fell out of hand, immediately re-track!
                if cpos[2] < 0.06:
                    self.phase = "track"
                else:
                    self.phase = "move"
        elif self.phase == "move":
            target = np.array([pad[0], pad[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.15
            if np.linalg.norm(ee[:2] - pad[:2]) < 0.016:
                self.phase = "lower"
                self.timer = 0.0
        elif self.phase == "lower":
            target = np.array([pad[0], pad[1], place_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.09
            self.timer += dt
            if abs(ee[2] - place_z) < 0.012 or self.timer > 0.9:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            target = np.array([pad[0], pad[1], place_z], dtype=np.float64)
            grip = 1.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.22:
                self.phase = "retreat"
        else:
            target = np.array([pad[0], pad[1], safe_z], dtype=np.float64)
            grip = 1.0

        q_arm = franka_ik_step(
            q, target, DOWNWARD_EE_QUAT, pos_gain=2.0, rot_gain=1.0, damping=0.06,
            max_step_rad=max_step, nullspace_q=FRANKA_HOME_Q,
        )
        return make_joint_action(q_arm, grip)
'''


# ---------------------------------------------------------------------------
# 2. Sliding-Object Dynamic Catch (Franka, Train, 100 Hz)
# ---------------------------------------------------------------------------
def build_sliding_object_dynamic_catch_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """A sliding block glides across a slick table; Franka must match its motion, stop/catch it inside the catch zone."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        ch = 0.020
        sx = float(rng.uniform(0.42, 0.54))
        sy = float(rng.uniform(-0.34, -0.26))
        vx = float(rng.uniform(-0.06, 0.06))
        vy = float(rng.uniform(0.30, 0.44))

        objects = (
            ObjectSpec(
                name="slider_block",
                shape="box",
                pos=(sx, sy, ch + 0.001),
                half_extents=(ch, ch, ch),
                density=float(rng.uniform(550.0, 900.0)),
                mu=0.04,
                color=(0.18, 0.68, 0.94),
                initial_lin_vel=(vx, vy, 0.0),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "dynamic_catch",
                    "object": "slider_block",
                    "escape_y": 0.24,
                    "max_final_speed_mps": 0.10,
                },
                metadata={"pillar": 3, "family": "sliding_object_dynamic_catch", "robot": "franka"},
            )
        )
    return specs


def evaluate_sliding_object_dynamic_catch(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        blk = obs["objects"]["slider_block"]
        pos = np.asarray(blk["pos"], dtype=np.float64)
        vel = np.asarray(blk["lin_vel"], dtype=np.float64)
        ee = np.asarray(obs["ee_pos"], dtype=np.float64)
        spd = float(np.linalg.norm(vel))
        dist_ee = float(np.linalg.norm(pos[:2] - ee[:2]))
        in_zone = float(pos[1]) < float(spec.goal["escape_y"])
        caught = spd <= float(spec.goal["max_final_speed_mps"]) and dist_ee <= 0.09
        ok = in_zone and caught
        reason = None if ok else f"SLIDER_ESCAPED_OR_MOVING(y={pos[1]:.3f}m, speed={spd:.3f}m/s, ee_dist={dist_ee:.3f}m)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "final_y_m": round(float(pos[1]), 4), "final_speed_mps": round(spd, 4), "ee_dist_m": round(dist_ee, 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_SLIDING_CATCH_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import DOWNWARD_EE_QUAT, FRANKA_HOME_Q, franka_ik_step, make_joint_action


class Policy:
    """100 Hz predictive dynamic catcher: straddles sliding block, clamps, and brakes to zero velocity (<0.2 ms/step)."""

    def __init__(self):
        self.clamped = False
        self.hold_xy = None
        self.clamp_timer = 0.0

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        blk = obs["objects"]["slider_block"]
        bpos = blk["pos"]
        bvel = blk["lin_vel"]
        escape_y = float(obs["goal"]["escape_y"])

        # Predict block position 0.10 s ahead so open jaws straddle the moving block cleanly.
        pred_xy = bpos[:2] + 0.10 * bvel[:2]
        pred_x = float(np.clip(pred_xy[0], 0.34, 0.56))
        pred_y = float(np.clip(pred_xy[1], -0.32, escape_y - 0.06))
        dist_xy = float(np.linalg.norm(ee[:2] - bpos[:2]))

        if not self.clamped and dist_xy < 0.028 and ee[2] < 0.060:
            self.clamped = True
            self.hold_xy = np.array([float(np.clip(bpos[0], 0.34, 0.56)), float(np.clip(bpos[1], -0.30, escape_y - 0.06))])
            self.clamp_timer = 0.0

        if self.clamped:
            self.clamp_timer += dt
            # If jaws closed on empty air, immediately reopen and re-track!
            if self.clamp_timer > 0.20 and obs["gripper_width"] < 0.015:
                self.clamped = False
                self.hold_xy = None
            hxy = self.hold_xy if self.hold_xy is not None else bpos[:2]
            # Lock XY firmly (brakes block to 0 m/s!) and lift 2 cm off slick table once gripped.
            hold_z = 0.075 if self.clamp_timer > 0.25 else 0.044
            target = np.array([hxy[0], hxy[1], hold_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.10
        else:
            target = np.array([pred_x, pred_y, 0.044], dtype=np.float64)
            grip = 1.0
            max_step = 0.18

        q_arm = franka_ik_step(
            q, target, DOWNWARD_EE_QUAT, pos_gain=2.2, rot_gain=1.0, damping=0.06,
            max_step_rad=max_step, nullspace_q=FRANKA_HOME_Q,
        )
        return make_joint_action(q_arm, grip)
'''


# ---------------------------------------------------------------------------
# 3. Bimanual Tilting-Tray / Rolling-Ball Stabilization (YAM, Train, 100 Hz)
# ---------------------------------------------------------------------------
def build_bimanual_tilting_tray_stabilize_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Both YAM arms lift a tray carrying a rolling ball and actively level/tilt against a mid-air disturbance."""
    specs: list[WorldSceneSpec] = []
    default_home = tuple(float(x) for x in YAM_HOME_Q) * 2
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tray_hx = 0.028  # 56 mm deep along X (fits inside 74 mm YAM jaws while keeping ball stable in X!)
        tray_hy = 0.155
        tray_hz = 0.014
        tray_x = float(rng.uniform(0.28, 0.32))
        tray_y = float(rng.uniform(-0.015, 0.015))
        ball_r = 0.015
        ball_off_y = float(rng.uniform(-0.020, 0.020))
        nudge_vy = (1.0 if rng.random() > 0.5 else -1.0) * float(rng.uniform(0.08, 0.13))

        objects = (
            ObjectSpec(
                name="tray",
                shape="box",
                pos=(tray_x, tray_y, tray_hz + 0.001),
                half_extents=(tray_hx, tray_hy, tray_hz),
                density=650.0,
                mu=1.1,
                color=(0.20, 0.62, 0.86),
            ),
            ObjectSpec(
                name="ball",
                shape="cylinder",
                pos=(tray_x, tray_y + ball_off_y, 2.0 * tray_hz + ball_r + 0.001),
                half_extents=(ball_r, 0.022, 0.0),  # Horizontal roller cylinder aligned along X -> rolls smoothly along +/-Y!
                quat=(0.0, 0.70710678, 0.0, 0.70710678),
                density=550.0,
                mu=0.95,
                color=(0.96, 0.42, 0.14),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "bimanual_ball_balance",
                    "tray_object": "tray",
                    "ball_object": "ball",
                    "min_lift_z": 0.085,
                    "max_ball_y_offset": 0.135,
                },
                home_q=default_home,
                metadata={
                    "pillar": 3,
                    "family": "bimanual_tilting_tray_stabilize",
                    "robot": "yam",
                    "nudge_time": 2.8,
                    "nudge_vel": (0.0, nudge_vy, 0.0),
                },
            )
        )
    return specs


def perturb_bimanual_ball_nudge(env: Any, step_idx: int, sim_time: float) -> None:
    """Apply a lateral rolling disturbance to the ball mid-air at t=2.8s."""
    if step_idx == int(round(2.8 * env.control_hz)):
        dvs = [tuple(spec.metadata["nudge_vel"]) for spec in env.world_specs]
        env.apply_object_velocity_impulse("ball", dvs)


def evaluate_bimanual_tilting_tray_stabilize(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        tray = obs["objects"]["tray"]
        ball = obs["objects"]["ball"]
        tp = np.asarray(tray["pos"], dtype=np.float64)
        bp = np.asarray(ball["pos"], dtype=np.float64)
        lifted = float(tp[2]) >= float(spec.goal["min_lift_z"])
        ball_on_tray = (
            abs(float(bp[0] - tp[0])) <= 0.045
            and abs(float(bp[1] - tp[1])) <= float(spec.goal["max_ball_y_offset"])
            and float(bp[2]) >= float(tp[2]) + 0.005
        )
        ok = lifted and ball_on_tray
        reason = None if ok else f"BALL_DROPPED_OR_TRAY_LOW(tray_z={tp[2]:.3f}m, ball_pos={np.round(bp,3).tolist()})"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "tray_z_m": round(float(tp[2]), 4), "ball_y_off_m": round(float(bp[1] - tp[1]), 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_BIMANUAL_BALL_BALANCE_POLICY = '''
import numpy as np
from robotdev.sim.yam_api import (
    YAM_DOWNWARD_X_EE_QUAT, YAM_HOME_Q, YAM_LEFT_BASE_POS, YAM_RIGHT_BASE_POS,
    make_bimanual_yam_action, yam_ik_step,
)


class Policy:
    """100 Hz reactive bimanual tray-ball balancer using PD differential Z-tilt (<0.25 ms/step)."""

    def __init__(self):
        self.phase = "approach"
        self.timer = 0.0
        self.grasp_xy = None
        self.hy = 0.11

    def step(self, obs):
        dt = obs["dt"]
        eel = obs["left"]["ee_pos"]
        eer = obs["right"]["ee_pos"]
        tray = obs["objects"]["tray"]
        ball = obs["objects"]["ball"]
        tp = tray["pos"]
        bp = ball["pos"]
        bv = ball["lin_vel"]

        if self.grasp_xy is None:
            self.grasp_xy = tp[:2].copy()
            self.hy = 0.72 * float(tray["half_extents"][1])

        hy = self.hy
        grasp_z = 0.044
        hold_z = 0.145
        gl = gr = 1.0
        max_step = 0.22

        l_pre = np.array([tp[0], tp[1] + hy, 0.17], dtype=np.float64)
        r_pre = np.array([tp[0], tp[1] - hy, 0.17], dtype=np.float64)
        l_g = np.array([self.grasp_xy[0], self.grasp_xy[1] + hy, grasp_z], dtype=np.float64)
        r_g = np.array([self.grasp_xy[0], self.grasp_xy[1] - hy, grasp_z], dtype=np.float64)
        tgt_l, tgt_r = l_pre, r_pre

        if self.phase == "approach":
            if np.linalg.norm(eel - l_pre) < 0.025 and np.linalg.norm(eer - r_pre) < 0.025:
                self.grasp_xy = tp[:2].copy()
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            tgt_l, tgt_r = l_g, r_g
            max_step = 0.14
            self.timer += dt
            if (np.linalg.norm(eel - l_g) < 0.012 and np.linalg.norm(eer - r_g) < 0.012) or self.timer > 0.9:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            tgt_l, tgt_r = l_g, r_g
            gl = gr = 0.0
            max_step = 0.04
            self.timer += dt
            if self.timer >= 0.28:
                self.phase = "balance"
                self.timer = 0.0
        else:
            # Smoothly lift tray to hold_z while applying live PD differential Z-tilt to counter ball roll!
            self.timer += dt
            base_z = min(hold_z, grasp_z + 0.055 * self.timer)
            y_err = float(bp[1] - tp[1])
            vy_err = float(bv[1] - tray["lin_vel"][1])
            # Positive y_err (ball drifted toward +Y/left arm) -> raise left arm slightly (+dz) and lower right (-dz).
            dz = float(np.clip(0.32 * y_err + 0.14 * vy_err, -0.020, 0.020))
            tgt_l = np.array([self.grasp_xy[0], self.grasp_xy[1] + hy, base_z + dz], dtype=np.float64)
            tgt_r = np.array([self.grasp_xy[0], self.grasp_xy[1] - hy, base_z - dz], dtype=np.float64)
            gl = gr = 0.0
            max_step = 0.065

        ql = yam_ik_step(obs["left"]["q"], tgt_l, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_LEFT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=max_step, nullspace_q=YAM_HOME_Q)
        qr = yam_ik_step(obs["right"]["q"], tgt_r, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_RIGHT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=max_step, nullspace_q=YAM_HOME_Q)
        return make_bimanual_yam_action(ql, gl, qr, gr)
'''


# ---------------------------------------------------------------------------
# 4. Reactive Puck Redirect into Moving Goal Zone (Franka, HELD-OUT EVAL, 100 Hz)
# ---------------------------------------------------------------------------
def build_reactive_puck_redirect_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Gliding puck enters workspace; Franka must intercept & redirect it into a 3-walled +X hockey goal pocket."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pr = 0.024
        ph = 0.018
        px = float(rng.uniform(0.40, 0.46))
        py = float(rng.uniform(-0.34, -0.26))
        vy = float(rng.uniform(0.32, 0.44))
        vx = float(rng.uniform(-0.04, 0.04))

        # 3-walled hockey goal pocket on the +X side (open mouth facing -X) to capture the redirected puck cleanly!
        goal_x = float(rng.uniform(0.57, 0.62))
        goal_y = float(rng.uniform(0.02, 0.12))
        pocket_hx = 0.055
        pocket_hy = 0.075
        wall_t = 0.012
        wall_h = 0.022

        objects = (
            ObjectSpec(
                name="puck",
                shape="cylinder",
                pos=(px, py, ph + 0.001),
                half_extents=(pr, ph, 0.0),
                density=550.0,
                mu=0.08,  # Low friction so puck glides smoothly across the air-hockey surface on every seed
                color=(0.95, 0.55, 0.10),
                initial_lin_vel=(vx, vy, 0.0),
            ),
            ObjectSpec(
                name="goal_wall_back",
                shape="box",
                pos=(goal_x + pocket_hx + wall_t, goal_y, wall_h),
                half_extents=(wall_t, pocket_hy + 2 * wall_t, wall_h),
                is_static=True,
                mu=0.4,
                color=(0.20, 0.80, 0.44),
            ),
            ObjectSpec(
                name="goal_wall_left",
                shape="box",
                pos=(goal_x, goal_y + pocket_hy + wall_t, wall_h),
                half_extents=(pocket_hx, wall_t, wall_h),
                is_static=True,
                mu=0.4,
                color=(0.20, 0.80, 0.44),
            ),
            ObjectSpec(
                name="goal_wall_right",
                shape="box",
                pos=(goal_x, goal_y - pocket_hy - wall_t, wall_h),
                half_extents=(pocket_hx, wall_t, wall_h),
                is_static=True,
                mu=0.4,
                color=(0.20, 0.80, 0.44),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "redirect_puck_to_goal",
                    "object": "puck",
                    "goal_center": [goal_x, goal_y, 0.0],
                    "pocket_half_xy": [pocket_hx, pocket_hy],
                },
                metadata={"pillar": 3, "family": "reactive_puck_redirect_moving_goal", "robot": "franka"},
            )
        )
    return specs


def evaluate_reactive_puck_redirect(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        p = obs["objects"]["puck"]
        pos = np.asarray(p["pos"], dtype=np.float64)
        gc = np.asarray(spec.goal["goal_center"], dtype=np.float64)
        hx, hy = spec.goal["pocket_half_xy"]
        in_goal = abs(float(pos[0] - gc[0])) <= hx + 0.025 and abs(float(pos[1] - gc[1])) <= hy + 0.015
        ok = in_goal and float(pos[2]) <= 0.06
        reason = None if ok else f"PUCK_OUTSIDE_GOAL_POCKET(pos={np.round(pos[:2],3).tolist()}, goal={np.round(gc[:2],3).tolist()})"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "puck_xy": [round(float(pos[0]), 4), round(float(pos[1]), 4)], "goal_xy": [round(float(gc[0]), 4), round(float(gc[1]), 4)], "failure_reason": reason})
    return successes, metrics


REFERENCE_PUCK_REDIRECT_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import DOWNWARD_EE_QUAT, FRANKA_HOME_Q, franka_ik_step, make_joint_action


class Policy:
    """100 Hz reactive catch-and-redirect controller: intercepts gliding puck and guides it into the +X hockey goal (<0.2 ms/step)."""

    def __init__(self):
        self.phase = "intercept"
        self.timer = 0.0

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        puck = obs["objects"]["puck"]
        pp = puck["pos"]
        pv = puck["lin_vel"]
        gc = np.asarray(obs["goal"]["goal_center"], dtype=np.float64)

        grip = 1.0
        max_step = 0.22
        if self.phase == "intercept":
            pred_xy = pp[:2] + 0.10 * pv[:2]
            tx = float(np.clip(pred_xy[0], 0.34, 0.54))
            ty = float(np.clip(pred_xy[1], -0.34, gc[1] + 0.04))
            target = np.array([tx, ty, 0.042], dtype=np.float64)
            if np.linalg.norm(ee[:2] - pp[:2]) < 0.028 and ee[2] < 0.058:
                self.phase = "clamp"
                self.timer = 0.0
        elif self.phase == "clamp":
            target = np.array([pp[0], pp[1], 0.042], dtype=np.float64)
            grip = 0.0
            max_step = 0.12
            self.timer += dt
            if self.timer >= 0.22:
                # Miss/slip recovery: if jaws closed on empty air (<20 mm), immediately reopen and re-intercept!
                if obs["gripper_width"] < 0.020:
                    self.phase = "intercept"
                else:
                    self.phase = "align_mouth"
                self.timer = 0.0
        elif self.phase == "align_mouth":
            if obs["gripper_width"] < 0.020:
                self.phase = "intercept"
            # Line up cleanly in front of the open -X mouth of the hockey goal while keeping puck corralled on the ice!
            mouth_x = float(gc[0]) - 0.13
            target = np.array([mouth_x, gc[1], 0.042], dtype=np.float64)
            grip = 0.0
            max_step = 0.14
            self.timer += dt
            if np.linalg.norm(ee[:2] - np.array([mouth_x, gc[1]])) < 0.025 or self.timer > 0.7:
                self.phase = "redirect"
                self.timer = 0.0
        elif self.phase == "redirect":
            # Guide puck cleanly through the open -X mouth into the green hockey goal pocket!
            target = np.array([gc[0] - 0.010, gc[1], 0.042], dtype=np.float64)
            grip = 0.0
            max_step = 0.14
            self.timer += dt
            if np.linalg.norm(pp[:2] - gc[:2]) < 0.030 or self.timer > 0.9:
                self.phase = "release"
                self.timer = 0.0
        else:
            target = np.array([gc[0] - 0.02, gc[1], 0.16], dtype=np.float64)
            grip = 1.0
            max_step = 0.16

        q_arm = franka_ik_step(
            q, target, DOWNWARD_EE_QUAT, pos_gain=2.2, rot_gain=1.0, damping=0.06,
            max_step_rad=max_step, nullspace_q=FRANKA_HOME_Q,
        )
        return make_joint_action(q_arm, grip)
'''


# ---------------------------------------------------------------------------
# 5. Bimanual Perturbed Handover Recovery (YAM, HELD-OUT EVAL)
# ---------------------------------------------------------------------------
def build_bimanual_perturbed_handover_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Right YAM delivers parcel to center; a mid-episode nudge shifts parcel 6-9 cm before Left YAM recovers it to goal."""
    specs: list[WorldSceneSpec] = []
    default_home = tuple(float(x) for x in YAM_HOME_Q) * 2
    for seed in seeds:
        rng = np.random.default_rng(seed)
        h = float(rng.uniform(0.017, 0.020))
        px = float(rng.uniform(0.27, 0.33))
        py = float(rng.uniform(-0.22, -0.16))
        gx = float(rng.uniform(0.32, 0.39))
        gy = float(rng.uniform(0.18, 0.25))
        nudge_vx = float(rng.uniform(-0.28, 0.28))
        nudge_vy = float(rng.uniform(0.18, 0.36))

        objects = (
            ObjectSpec(
                name="parcel",
                shape="box",
                pos=(px, py, h + 0.001),
                half_extents=(h, h, h),
                density=650.0,
                mu=0.30,
                color=(0.94, 0.56, 0.16),
            ),
            ObjectSpec(
                name="left_goal_pad",
                shape="box",
                pos=(gx, gy, 0.005),
                half_extents=(0.055, 0.055, 0.005),
                is_static=True,
                mu=1.0,
                color=(0.22, 0.76, 0.46),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "perturbed_bimanual_handover",
                    "object": "parcel",
                    "handover_center": [0.31, 0.0, 0.0],
                    "left_goal": [gx, gy, 0.010],
                    "goal_radius": 0.055,
                },
                home_q=default_home,
                metadata={
                    "pillar": 3,
                    "family": "bimanual_perturbed_handover_recovery",
                    "robot": "yam",
                    "nudge_time": 3.2,
                    "nudge_vel": (nudge_vx, nudge_vy, 0.0),
                },
            )
        )
    return specs


def perturb_bimanual_handover_nudge(env: Any, step_idx: int, sim_time: float) -> None:
    """Nudge parcel laterally right during the handover window at t=3.2s."""
    if step_idx == int(round(3.2 * env.control_hz)):
        dvs = [tuple(spec.metadata["nudge_vel"]) for spec in env.world_specs]
        env.apply_object_velocity_impulse("parcel", dvs)


def evaluate_bimanual_perturbed_handover(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        p = obs["objects"]["parcel"]
        pos = np.asarray(p["pos"], dtype=np.float64)
        g = np.asarray(spec.goal["left_goal"], dtype=np.float64)
        err = float(np.hypot(pos[0] - g[0], pos[1] - g[1]))
        spd = float(np.linalg.norm(p["lin_vel"]))
        ok = err <= float(spec.goal["goal_radius"]) and pos[2] <= 0.06 and spd <= 0.08
        reason = None if ok else f"HANDOVER_RECOVERY_FAILED(err={err:.3f}m, z={pos[2]:.3f}m, speed={spd:.3f}m/s)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "goal_err_m": round(err, 4), "parcel_z_m": round(float(pos[2]), 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_BIMANUAL_PERTURBED_HANDOVER_POLICY = '''
import numpy as np
from robotdev.sim.yam_api import (
    YAM_DOWNWARD_X_EE_QUAT, YAM_HOME_Q, YAM_LEFT_BASE_POS, YAM_RIGHT_BASE_POS,
    make_bimanual_yam_action, yam_ik_step,
)


class Policy:
    """Reactive bimanual handover controller: Left arm continuously re-tracks perturbed parcel (<0.25 ms/step)."""

    def __init__(self):
        self.phase = "r_approach"
        self.timer = 0.0
        self.pick_xy = None

    def step(self, obs):
        dt = obs["dt"]
        eel = obs["left"]["ee_pos"]
        eer = obs["right"]["ee_pos"]
        parcel = obs["objects"]["parcel"]
        pp = parcel["pos"]
        pv = parcel["lin_vel"]
        p_spd = float(np.linalg.norm(pv[:2]))
        ho = np.asarray(obs["goal"]["handover_center"], dtype=np.float64)
        lg = np.asarray(obs["goal"]["left_goal"], dtype=np.float64)

        safe_z = 0.16
        grasp_z = 0.044
        place_z = float(lg[2]) + 0.050
        l_rest = np.array([0.28, 0.24, safe_z], dtype=np.float64)
        r_rest = np.array([0.28, -0.24, safe_z], dtype=np.float64)
        tgt_l, tgt_r = l_rest, r_rest
        gl, gr = 1.0, 1.0
        max_step = 0.22
        px = self.pick_xy if self.pick_xy is not None else pp[:2]

        if self.phase == "r_approach":
            tgt_r = np.array([pp[0], pp[1], safe_z], dtype=np.float64)
            if np.linalg.norm(eer[:2] - pp[:2]) < 0.018 and abs(eer[2] - safe_z) < 0.03:
                self.pick_xy = pp[:2].copy()
                self.phase = "r_descend"
                self.timer = 0.0
        elif self.phase == "r_descend":
            tgt_r = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            max_step = 0.14
            self.timer += dt
            if abs(eer[2] - grasp_z) < 0.010 or self.timer > 0.8:
                self.phase = "r_close"
                self.timer = 0.0
        elif self.phase == "r_close":
            tgt_r = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            gr = 0.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.24:
                self.phase = "r_lift"
        elif self.phase == "r_lift":
            tgt_r = np.array([px[0], px[1], safe_z], dtype=np.float64)
            gr = 0.0
            max_step = 0.14
            if eer[2] >= safe_z - 0.025:
                self.phase = "r_move"
        elif self.phase == "r_move":
            tgt_r = np.array([ho[0], ho[1], safe_z], dtype=np.float64)
            gr = 0.0
            max_step = 0.14
            if np.linalg.norm(eer[:2] - ho[:2]) < 0.016:
                self.phase = "r_lower"
                self.timer = 0.0
        elif self.phase == "r_lower":
            tgt_r = np.array([ho[0], ho[1], grasp_z + 0.008], dtype=np.float64)
            gr = 0.0
            max_step = 0.10
            self.timer += dt
            if eer[2] <= grasp_z + 0.018 or self.timer > 0.8:
                self.phase = "r_release"
                self.timer = 0.0
        elif self.phase == "r_release":
            tgt_r = np.array([ho[0], ho[1], grasp_z + 0.008], dtype=np.float64)
            gr = 1.0
            max_step = 0.06
            self.timer += dt
            if self.timer >= 0.20:
                self.phase = "l_track"
        elif self.phase == "l_track":
            tgt_r = r_rest
            lead = pp[:2] + 0.08 * pv[:2]
            tgt_l = np.array([float(np.clip(lead[0], 0.20, 0.44)), float(np.clip(lead[1], -0.08, 0.28)), 0.12], dtype=np.float64)
            # Wait for any mid-handover nudge to settle while tracking live parcel pose!
            if eer[1] < -0.14 and obs["t"] >= 3.55 and p_spd < 0.06 and np.linalg.norm(eel[:2] - pp[:2]) < 0.016:
                self.phase = "l_descend"
                self.timer = 0.0
        elif self.phase == "l_descend":
            tgt_l = np.array([pp[0], pp[1], grasp_z], dtype=np.float64)
            max_step = 0.14
            self.timer += dt
            if np.linalg.norm(eel[:2] - pp[:2]) > 0.04:
                self.phase = "l_track"
            elif abs(eel[2] - grasp_z) < 0.010 or self.timer > 0.8:
                self.phase = "l_close"
                self.timer = 0.0
        elif self.phase == "l_close":
            tgt_l = np.array([pp[0], pp[1], grasp_z], dtype=np.float64)
            gl = 0.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.24:
                self.phase = "l_lift"
        elif self.phase == "l_lift":
            tgt_l = np.array([eel[0], eel[1], safe_z], dtype=np.float64)
            gl = 0.0
            max_step = 0.14
            if eel[2] >= safe_z - 0.025:
                self.phase = "l_move"
        elif self.phase == "l_move":
            tgt_l = np.array([lg[0], lg[1], safe_z], dtype=np.float64)
            gl = 0.0
            max_step = 0.14
            if np.linalg.norm(eel[:2] - lg[:2]) < 0.016:
                self.phase = "l_lower"
                self.timer = 0.0
        elif self.phase == "l_lower":
            tgt_l = np.array([lg[0], lg[1], place_z], dtype=np.float64)
            gl = 0.0
            max_step = 0.10
            self.timer += dt
            if eel[2] <= place_z + 0.012 or self.timer > 0.9:
                self.phase = "l_release"
                self.timer = 0.0
        elif self.phase == "l_release":
            tgt_l = np.array([lg[0], lg[1], place_z], dtype=np.float64)
            gl = 1.0
            max_step = 0.06
            self.timer += dt
            if self.timer >= 0.22:
                self.phase = "done"
        else:
            tgt_l = np.array([lg[0], lg[1], safe_z], dtype=np.float64)

        ql = yam_ik_step(obs["left"]["q"], tgt_l, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_LEFT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=max_step, nullspace_q=YAM_HOME_Q)
        qr = yam_ik_step(obs["right"]["q"], tgt_r, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_RIGHT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=max_step, nullspace_q=YAM_HOME_Q)
        return make_bimanual_yam_action(ql, gl, qr, gr)
'''
