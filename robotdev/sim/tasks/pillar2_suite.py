# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Pillar 2 (Fine Contact-Rich Insertion & Forceful Manipulation) expansion tasks (3 Train + 2 Eval)."""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.sim.franka_env import ObjectSpec, WorldSceneSpec
from robotdev.sim.robot_api import quat_to_rot
from robotdev.sim.yam_api import YAM_HOME_Q


def _quat_z(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, float(np.sin(0.5 * yaw)), float(np.cos(0.5 * yaw)))


def _yaw_from_quat(quat: np.ndarray) -> float:
    R = quat_to_rot(quat)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _angle_diff_pi(a: float, b: float) -> float:
    """Smallest angular difference modulo pi (for symmetric rectangular/square bars)."""
    d = (a - b + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    return abs(float(d))


# ---------------------------------------------------------------------------
# 1. Slotted Block Alignment & Insertion (Franka, Train)
# ---------------------------------------------------------------------------
def build_slotted_block_alignment_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Grasp a yaw-randomized rectangular block, rotate to match slot_yaw, and seat inside a narrow slot."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        bx, by = float(rng.uniform(0.42, 0.50)), float(rng.uniform(-0.20, -0.12))
        block_yaw = float(rng.uniform(-0.45, 0.45))
        hx, hy, hz = 0.017, 0.045, 0.022  # Narrow along local X (34 mm graspable), long along local Y (90 mm)

        sx, sy = float(rng.uniform(0.44, 0.52)), float(rng.uniform(0.11, 0.19))
        slot_yaw = float(rng.uniform(-0.35, 0.35))
        clr = float(rng.uniform(0.008, 0.012))
        wall_t = 0.020
        wall_h = 0.018

        c, s = float(np.cos(slot_yaw)), float(np.sin(slot_yaw))
        def _rot_off(dx: float, dy: float) -> tuple[float, float, float]:
            return (sx + c * dx - s * dy, sy + s * dx + c * dy, wall_h)

        sq = _quat_z(slot_yaw)
        objects = (
            ObjectSpec(
                name="slot_block",
                shape="box",
                pos=(bx, by, hz + 0.001),
                half_extents=(hx, hy, hz),
                quat=_quat_z(block_yaw),
                density=float(rng.uniform(600.0, 950.0)),
                mu=float(rng.uniform(0.85, 1.3)),
                color=(0.88, 0.52, 0.16),
            ),
            ObjectSpec(
                name="slot_wall_left",
                shape="box",
                pos=_rot_off(-(hx + clr + wall_t), 0.0),
                half_extents=(wall_t, hy + clr + 2 * wall_t, wall_h),
                quat=sq,
                is_static=True,
                mu=0.35,
                color=(0.28, 0.36, 0.48),
            ),
            ObjectSpec(
                name="slot_wall_right",
                shape="box",
                pos=_rot_off(+(hx + clr + wall_t), 0.0),
                half_extents=(wall_t, hy + clr + 2 * wall_t, wall_h),
                quat=sq,
                is_static=True,
                mu=0.35,
                color=(0.28, 0.36, 0.48),
            ),
            ObjectSpec(
                name="slot_wall_end_a",
                shape="box",
                pos=_rot_off(0.0, +(hy + clr + wall_t)),
                half_extents=(hx + clr, wall_t, wall_h),
                quat=sq,
                is_static=True,
                mu=0.35,
                color=(0.28, 0.36, 0.48),
            ),
            ObjectSpec(
                name="slot_wall_end_b",
                shape="box",
                pos=_rot_off(0.0, -(hy + clr + wall_t)),
                half_extents=(hx + clr, wall_t, wall_h),
                quat=sq,
                is_static=True,
                mu=0.35,
                color=(0.28, 0.36, 0.48),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "align_and_insert_slot",
                    "object": "slot_block",
                    "slot_center": [sx, sy, 0.0],
                    "slot_yaw": slot_yaw,
                    "clearance": clr,
                },
                metadata={"pillar": 2, "family": "slotted_block_alignment", "robot": "franka"},
            )
        )
    return specs


def evaluate_slotted_block_alignment(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        b = obs["objects"]["slot_block"]
        pos = np.asarray(b["pos"], dtype=np.float64)
        sc = np.asarray(spec.goal["slot_center"], dtype=np.float64)
        syaw = float(spec.goal["slot_yaw"])
        byaw = _yaw_from_quat(np.asarray(b["quat"], dtype=np.float64))
        xy_err = float(np.hypot(pos[0] - sc[0], pos[1] - sc[1]))
        yaw_err_deg = float(np.degrees(_angle_diff_pi(byaw, syaw)))
        seated = pos[2] <= float(b["half_extents"][2]) + 0.015
        ok = xy_err <= 0.025 and yaw_err_deg <= 15.0 and seated
        reason = None if ok else f"SLOT_MISALIGNED(xy={xy_err:.3f}m, yaw_err={yaw_err_deg:.1f}deg, z={pos[2]:.3f}m)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "xy_err_m": round(xy_err, 4), "yaw_err_deg": round(yaw_err_deg, 2), "failure_reason": reason})
    return successes, metrics


REFERENCE_SLOTTED_BLOCK_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import FRANKA_HOME_Q, franka_ik_step, make_joint_action, quat_from_yaw_down, quat_to_rot


class Policy:
    """Yaw-aware closed-loop slotted block alignment & insertion controller (<0.2 ms/step)."""

    def __init__(self):
        self.phase = "approach"
        self.timer = 0.0
        self.pick_xy = None
        self.pick_yaw = 0.0

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        blk = obs["objects"]["slot_block"]
        bpos = blk["pos"]
        R = quat_to_rot(blk["quat"])
        byaw = float(np.arctan2(R[1, 0], R[0, 0]))
        sc = np.asarray(obs["goal"]["slot_center"], dtype=np.float64)
        syaw = float(obs["goal"]["slot_yaw"])

        safe_z = 0.18
        grasp_z = max(0.035, float(bpos[2]) + 0.012)
        insert_z = float(blk["half_extents"][2]) + 0.024
        px = self.pick_xy if self.pick_xy is not None else bpos[:2]

        # Franka fingers open along local Y; with quat_from_yaw_down(yaw + pi/2), jaws straddle narrow X width!
        grip = 1.0
        cmd_yaw = self.pick_yaw if self.phase in ("descend", "close", "lift") else (byaw if self.phase == "approach" else syaw)
        target = np.array([bpos[0], bpos[1], safe_z], dtype=np.float64)
        max_step = 0.16

        if self.phase == "approach":
            if np.linalg.norm(ee[:2] - bpos[:2]) < 0.015 and abs(ee[2] - safe_z) < 0.03:
                self.pick_xy = bpos[:2].copy()
                self.pick_yaw = byaw
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            max_step = 0.10
            self.timer += dt
            if abs(ee[2] - grasp_z) < 0.010 or self.timer > 1.0:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.04
            self.timer += dt
            if self.timer >= 0.25:
                self.phase = "lift"
        elif self.phase == "lift":
            target = np.array([px[0], px[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.12
            if ee[2] >= safe_z - 0.025:
                self.phase = "align"
                self.timer = 0.0
        elif self.phase == "align":
            # Actively center the actual grasped block over slot_center before descending.
            off_xy = np.clip(ee[:2] - bpos[:2], -0.015, 0.015)
            target = np.array([sc[0] + off_xy[0], sc[1] + off_xy[1], 0.105], dtype=np.float64)
            grip = 0.0
            max_step = 0.10
            self.timer += dt
            if (np.linalg.norm(bpos[:2] - sc[:2]) < 0.006 and abs(ee[2] - 0.105) < 0.012) or self.timer > 1.3:
                self.phase = "insert"
                self.timer = 0.0
        elif self.phase == "insert":
            off_xy = np.clip(ee[:2] - bpos[:2], -0.015, 0.015)
            target = np.array([sc[0] + off_xy[0], sc[1] + off_xy[1], insert_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.045
            self.timer += dt
            if bpos[2] <= float(blk["half_extents"][2]) + 0.012 or obs["contact_force_norm"] > 80.0 or self.timer > 1.2:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            target = np.array([sc[0], sc[1], insert_z], dtype=np.float64)
            grip = 1.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.22:
                self.phase = "retreat"
        else:
            target = np.array([sc[0], sc[1], safe_z], dtype=np.float64)
            grip = 1.0

        tgt_q = quat_from_yaw_down(cmd_yaw + 0.5 * np.pi)
        q_arm = franka_ik_step(
            q, target, tgt_q, pos_gain=2.0, rot_gain=1.2, damping=0.06,
            max_step_rad=max_step, nullspace_q=FRANKA_HOME_Q,
        )
        return make_joint_action(q_arm, grip)
'''


# ---------------------------------------------------------------------------
# 2. Drawer / Lever Pull-to-Latch (Franka, Train)
# ---------------------------------------------------------------------------
def build_drawer_lever_pull_latch_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Grasp a heavy guided drawer slider between two side rails and pull it horizontally past latch_y."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        dx = float(rng.uniform(0.45, 0.54))
        dy_start = float(rng.uniform(-0.18, -0.11))
        pull_dist = float(rng.uniform(0.16, 0.22))
        latch_y = dy_start + pull_dist

        # Graspable slider carriage: 34 mm wide along Y (fits cleanly inside Franka jaws), 70 mm along X, 44 mm tall
        hx, hy, hz = 0.022, 0.018, 0.022
        rail_gap = 0.008
        rail_t = 0.016
        rail_h = 0.020
        rail_y_mid = dy_start + 0.5 * pull_dist
        rail_hy = 0.5 * pull_dist + 0.07

        objects = (
            ObjectSpec(
                name="drawer_slider",
                shape="box",
                pos=(dx, dy_start, hz + 0.001),
                half_extents=(hx, hy, hz),
                density=float(rng.uniform(1200.0, 1800.0)),  # Heavy sliding carriage requiring steady horizontal pull
                mu=float(rng.uniform(0.35, 0.65)),
                color=(0.86, 0.34, 0.22),
            ),
            ObjectSpec(
                name="guide_rail_front",
                shape="box",
                pos=(dx + hx + rail_gap + rail_t, rail_y_mid, rail_h),
                half_extents=(rail_t, rail_hy, rail_h),
                is_static=True,
                mu=0.25,
                color=(0.35, 0.40, 0.48),
            ),
            ObjectSpec(
                name="guide_rail_back",
                shape="box",
                pos=(dx - hx - rail_gap - rail_t, rail_y_mid, rail_h),
                half_extents=(rail_t, rail_hy, rail_h),
                is_static=True,
                mu=0.25,
                color=(0.35, 0.40, 0.48),
            ),
            ObjectSpec(
                name="latch_marker",
                shape="box",
                pos=(dx, latch_y + 0.055, 0.004),
                half_extents=(0.04, 0.012, 0.004),
                is_static=True,
                mu=0.5,
                color=(0.20, 0.80, 0.42),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "pull_drawer_to_latch",
                    "object": "drawer_slider",
                    "rail_x": dx,
                    "start_y": dy_start,
                    "latch_y": latch_y,
                },
                metadata={"pillar": 2, "family": "drawer_lever_pull_latch", "robot": "franka"},
            )
        )
    return specs


def evaluate_drawer_lever_pull_latch(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        s = obs["objects"]["drawer_slider"]
        p = np.asarray(s["pos"], dtype=np.float64)
        rx = float(spec.goal["rail_x"])
        ly = float(spec.goal["latch_y"])
        latched = p[1] >= ly - 0.015
        in_rails = abs(p[0] - rx) <= 0.030 and p[2] <= 0.045
        ok = latched and in_rails
        reason = None if ok else f"DRAWER_NOT_LATCHED(y={p[1]:.3f}m, target>={ly - 0.015:.3f}m, x_err={abs(p[0]-rx):.3f}m)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "slider_y_m": round(float(p[1]), 4), "latch_y_m": round(ly, 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_DRAWER_PULL_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import DOWNWARD_EE_QUAT, FRANKA_HOME_Q, franka_ik_step, make_joint_action


class Policy:
    """Horizontal rail-constrained drawer puller (<0.2 ms/step)."""

    def __init__(self):
        self.phase = "approach"
        self.timer = 0.0

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        sl = obs["objects"]["drawer_slider"]
        sp = sl["pos"]
        rx = float(obs["goal"]["rail_x"])
        ly = float(obs["goal"]["latch_y"])

        grasp_z = max(0.028, float(sp[2]) + 0.005)
        safe_z = 0.14
        grip = 1.0
        target = np.array([sp[0], sp[1], safe_z], dtype=np.float64)
        max_step = 0.16

        if self.phase == "approach":
            if np.linalg.norm(ee[:2] - sp[:2]) < 0.015 and abs(ee[2] - safe_z) < 0.025:
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            target = np.array([sp[0], sp[1], grasp_z], dtype=np.float64)
            max_step = 0.10
            self.timer += dt
            if abs(ee[2] - grasp_z) < 0.010 or self.timer > 0.9:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            target = np.array([sp[0], sp[1], grasp_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.04
            self.timer += dt
            if self.timer >= 0.25:
                self.phase = "pull"
                self.timer = 0.0
        elif self.phase == "pull":
            # Pull horizontally along +Y keeping X locked to rail centerline and Z low on the track.
            target = np.array([rx, ly + 0.025, grasp_z + 0.006], dtype=np.float64)
            grip = 0.0
            max_step = 0.07
            self.timer += dt
            if sp[1] >= ly + 0.005 or self.timer > 2.2:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            target = np.array([rx, sp[1], grasp_z + 0.006], dtype=np.float64)
            grip = 1.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.20:
                self.phase = "retreat"
        else:
            target = np.array([rx, sp[1], safe_z], dtype=np.float64)
            grip = 1.0

        q_arm = franka_ik_step(
            q, target, DOWNWARD_EE_QUAT, pos_gain=2.0, rot_gain=1.0, damping=0.06,
            max_step_rad=max_step, nullspace_q=FRANKA_HOME_Q,
        )
        return make_joint_action(q_arm, grip)
'''


# ---------------------------------------------------------------------------
# 3. Bimanual Hold-and-Insert (YAM, Train)
# ---------------------------------------------------------------------------
def build_bimanual_hold_and_insert_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Left YAM stabilizes a movable cradle block while Right YAM inserts a peg into its target seating pocket."""
    specs: list[WorldSceneSpec] = []
    default_home = tuple(float(x) for x in YAM_HOME_Q) * 2
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Movable socket base block (graspable thickness along X = 34 mm, wide along Y for clear dual-arm access)
        base_x = float(rng.uniform(0.30, 0.36))
        base_y = float(rng.uniform(0.05, 0.10))
        peg_x = float(rng.uniform(0.28, 0.34))
        peg_y = float(rng.uniform(-0.20, -0.14))

        base_hx, base_hy, base_hz = 0.030, 0.085, 0.016
        peg_r, peg_hh = 0.014, 0.028

        objects = (
            ObjectSpec(
                name="socket_base",
                shape="box",
                pos=(base_x, base_y, base_hz + 0.001),
                half_extents=(base_hx, base_hy, base_hz),
                density=float(rng.uniform(450.0, 750.0)),
                mu=float(rng.uniform(0.25, 0.45)),  # Low floor friction -> Left arm must hold it steady!
                color=(0.30, 0.54, 0.86),
            ),
            ObjectSpec(
                name="peg",
                shape="cylinder",
                pos=(peg_x, peg_y, peg_hh + 0.001),
                half_extents=(peg_r, peg_hh, 0.0),
                density=float(rng.uniform(550.0, 900.0)),
                mu=float(rng.uniform(0.85, 1.3)),
                color=(0.92, 0.68, 0.14),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "bimanual_hold_and_seat",
                    "base_object": "socket_base",
                    "peg_object": "peg",
                    "hold_offset_y": +0.060,   # Left YAM clamps the +Y handle end of socket_base
                    "seat_offset_y": -0.050,   # Right YAM seats peg upright onto the -Y landing zone (11 cm wrist clearance)
                },
                home_q=default_home,
                metadata={"pillar": 2, "family": "bimanual_hold_and_insert", "robot": "yam"},
            )
        )
    return specs


def evaluate_bimanual_hold_and_insert(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        base = obs["objects"]["socket_base"]
        peg = obs["objects"]["peg"]
        bp = np.asarray(base["pos"], dtype=np.float64)
        pp = np.asarray(peg["pos"], dtype=np.float64)
        seat_y = bp[1] + float(spec.goal["seat_offset_y"])
        xy_err = float(np.hypot(pp[0] - bp[0], pp[1] - seat_y))
        exp_z = 2.0 * float(base["half_extents"][2]) + float(peg["half_extents"][1])
        z_err = abs(float(pp[2]) - exp_z)
        tilt = float(np.degrees(np.arccos(np.clip(abs(float(quat_to_rot(np.asarray(peg["quat"]))[2, 2])), -1.0, 1.0))))
        ok = xy_err <= 0.030 and z_err <= 0.016 and tilt <= 18.0
        reason = None if ok else f"HOLD_INSERT_FAILED(xy={xy_err:.3f}m, z={pp[2]:.3f}m, exp={exp_z:.3f}m, tilt={tilt:.1f}deg)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "xy_err_m": round(xy_err, 4), "peg_z_m": round(float(pp[2]), 4), "tilt_deg": round(tilt, 2), "failure_reason": reason})
    return successes, metrics


REFERENCE_BIMANUAL_HOLD_INSERT_POLICY = '''
import numpy as np
from robotdev.sim.yam_api import (
    YAM_DOWNWARD_X_EE_QUAT, YAM_HOME_Q, YAM_LEFT_BASE_POS, YAM_RIGHT_BASE_POS,
    make_bimanual_yam_action, yam_ik_step,
)


class Policy:
    """Coordinated YAM controller: Left arm clamps movable base while Right arm seats upright peg (<0.25 ms/step)."""

    def __init__(self):
        self.l_phase = "approach"
        self.r_phase = "approach"
        self.l_timer = 0.0
        self.r_timer = 0.0
        self.peg_xy = None

    def step(self, obs):
        dt = obs["dt"]
        eel = obs["left"]["ee_pos"]
        eer = obs["right"]["ee_pos"]
        base = obs["objects"]["socket_base"]
        peg = obs["objects"]["peg"]
        bp = base["pos"]
        pp = peg["pos"]
        g = obs["goal"]
        hold_pt = np.array([bp[0], bp[1] + float(g["hold_offset_y"]), 0.044], dtype=np.float64)
        seat_xy = np.array([bp[0], bp[1] + float(g["seat_offset_y"])], dtype=np.float64)

        safe_z = 0.17
        gl, gr = 1.0, 1.0
        tgt_l = np.array([hold_pt[0], hold_pt[1], safe_z], dtype=np.float64)
        if self.l_phase == "approach":
            if np.linalg.norm(eel[:2] - hold_pt[:2]) < 0.018:
                self.l_phase = "descend"
                self.l_timer = 0.0
        elif self.l_phase == "descend":
            tgt_l = hold_pt
            self.l_timer += dt
            if abs(eel[2] - hold_pt[2]) < 0.010 or self.l_timer > 0.8:
                self.l_phase = "hold"
        elif self.l_phase == "hold":
            tgt_l = hold_pt
            gl = 0.0
            if self.r_phase == "done":
                self.l_phase = "release"
                self.l_timer = 0.0
        elif self.l_phase == "release":
            tgt_l = hold_pt
            gl = 1.0
            self.l_timer += dt
            if self.l_timer > 0.20:
                self.l_phase = "retreat"
        else:
            tgt_l = np.array([hold_pt[0], hold_pt[1], safe_z], dtype=np.float64)

        peg_grasp_z = float(pp[2]) + 0.040  # Upper half of cylinder clears base top on placement
        seat_z = 2.0 * float(base["half_extents"][2]) + float(peg["half_extents"][1]) + 0.036
        px = self.peg_xy if self.peg_xy is not None else pp[:2]
        tgt_r = np.array([pp[0], pp[1], safe_z], dtype=np.float64)
        r_max = 0.22

        if self.r_phase == "approach":
            if np.linalg.norm(eer[:2] - pp[:2]) < 0.018 and abs(eer[2] - safe_z) < 0.03:
                self.peg_xy = pp[:2].copy()
                self.r_phase = "descend"
                self.r_timer = 0.0
        elif self.r_phase == "descend":
            tgt_r = np.array([px[0], px[1], peg_grasp_z], dtype=np.float64)
            r_max = 0.14
            self.r_timer += dt
            if abs(eer[2] - peg_grasp_z) < 0.010 or self.r_timer > 0.8:
                self.r_phase = "close"
                self.r_timer = 0.0
        elif self.r_phase == "close":
            tgt_r = np.array([px[0], px[1], peg_grasp_z], dtype=np.float64)
            gr = 0.0
            r_max = 0.05
            self.r_timer += dt
            if self.r_timer >= 0.25:
                self.r_phase = "lift"
        elif self.r_phase == "lift":
            tgt_r = np.array([px[0], px[1], safe_z], dtype=np.float64)
            gr = 0.0
            r_max = 0.14
            if eer[2] >= safe_z - 0.025 and self.l_phase == "hold":
                self.r_phase = "move"
        elif self.r_phase == "move":
            tgt_r = np.array([seat_xy[0], seat_xy[1], safe_z], dtype=np.float64)
            gr = 0.0
            r_max = 0.14
            if np.linalg.norm(eer[:2] - seat_xy) < 0.014:
                self.r_phase = "lower"
                self.r_timer = 0.0
        elif self.r_phase == "lower":
            tgt_r = np.array([seat_xy[0], seat_xy[1], seat_z], dtype=np.float64)
            gr = 0.0
            r_max = 0.08
            self.r_timer += dt
            if eer[2] <= seat_z + 0.010 or self.r_timer > 1.0:
                self.r_phase = "release"
                self.r_timer = 0.0
        elif self.r_phase == "release":
            tgt_r = np.array([seat_xy[0], seat_xy[1], seat_z], dtype=np.float64)
            gr = 1.0
            r_max = 0.05
            self.r_timer += dt
            if self.r_timer >= 0.22:
                self.r_phase = "done"
        else:
            tgt_r = np.array([seat_xy[0], seat_xy[1], safe_z], dtype=np.float64)

        ql = yam_ik_step(obs["left"]["q"], tgt_l, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_LEFT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=0.18, nullspace_q=YAM_HOME_Q)
        qr = yam_ik_step(obs["right"]["q"], tgt_r, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_RIGHT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=r_max, nullspace_q=YAM_HOME_Q)
        return make_bimanual_yam_action(ql, gl, qr, gr)
'''


# ---------------------------------------------------------------------------
# 4. Angled Square-Peg Insertion with Chamfer Contact (Franka, HELD-OUT EVAL)
# ---------------------------------------------------------------------------
def build_angled_square_peg_chamfer_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Grasp a yaw-rotated tall square peg, align XY + Yaw, and seat it upright inside a rotated square socket."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        peg_hw = float(rng.uniform(0.015, 0.018))
        peg_hh = 0.045
        px, py = float(rng.uniform(0.42, 0.50)), float(rng.uniform(-0.18, -0.10))
        peg_yaw = float(rng.uniform(-0.40, 0.40))

        sx, sy = float(rng.uniform(0.43, 0.51)), float(rng.uniform(0.11, 0.19))
        sock_yaw = float(rng.uniform(-0.40, 0.40))
        clr = float(rng.uniform(0.008, 0.012))
        hole_hw = peg_hw + clr
        wall_t = 0.022
        wall_h = 0.022

        c, s = float(np.cos(sock_yaw)), float(np.sin(sock_yaw))
        def _rot_off(dx: float, dy: float) -> tuple[float, float, float]:
            return (sx + c * dx - s * dy, sy + s * dx + c * dy, wall_h)

        sq = _quat_z(sock_yaw)
        objects = (
            ObjectSpec(
                name="square_peg",
                shape="box",
                pos=(px, py, peg_hh + 0.001),
                half_extents=(peg_hw, peg_hw, peg_hh),
                quat=_quat_z(peg_yaw),
                density=float(rng.uniform(650.0, 1000.0)),
                mu=float(rng.uniform(0.85, 1.3)),
                color=(0.82, 0.28, 0.72),
            ),
            ObjectSpec(name="sock_w0", shape="box", pos=_rot_off(+(hole_hw + wall_t), 0.0), half_extents=(wall_t, hole_hw + 2 * wall_t, wall_h), quat=sq, is_static=True, mu=0.35, color=(0.30, 0.38, 0.50)),
            ObjectSpec(name="sock_w1", shape="box", pos=_rot_off(-(hole_hw + wall_t), 0.0), half_extents=(wall_t, hole_hw + 2 * wall_t, wall_h), quat=sq, is_static=True, mu=0.35, color=(0.30, 0.38, 0.50)),
            ObjectSpec(name="sock_w2", shape="box", pos=_rot_off(0.0, +(hole_hw + wall_t)), half_extents=(hole_hw, wall_t, wall_h), quat=sq, is_static=True, mu=0.35, color=(0.30, 0.38, 0.50)),
            ObjectSpec(name="sock_w3", shape="box", pos=_rot_off(0.0, -(hole_hw + wall_t)), half_extents=(hole_hw, wall_t, wall_h), quat=sq, is_static=True, mu=0.35, color=(0.30, 0.38, 0.50)),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "angled_square_peg_insert",
                    "object": "square_peg",
                    "socket_center": [sx, sy, 0.0],
                    "socket_yaw": sock_yaw,
                    "socket_depth": 2.0 * wall_h,
                    "hole_half_width": hole_hw,
                },
                metadata={"pillar": 2, "family": "angled_square_peg_chamfer", "robot": "franka"},
            )
        )
    return specs


def evaluate_angled_square_peg_chamfer(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        peg = obs["objects"]["square_peg"]
        pos = np.asarray(peg["pos"], dtype=np.float64)
        rot = quat_to_rot(np.asarray(peg["quat"], dtype=np.float64))
        sc = np.asarray(spec.goal["socket_center"], dtype=np.float64)
        hh = float(peg["half_extents"][2])
        xy_err = float(np.hypot(pos[0] - sc[0], pos[1] - sc[1]))
        tilt = float(np.degrees(np.arccos(np.clip(abs(float(rot[2, 2])), -1.0, 1.0))))
        ok = xy_err <= float(spec.goal["hole_half_width"]) + 0.005 and pos[2] <= hh + 0.022 and tilt <= 16.0
        reason = None if ok else f"SQUARE_PEG_FAILED(xy={xy_err:.3f}m, z={pos[2]:.3f}m, tilt={tilt:.1f}deg)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "xy_err_m": round(xy_err, 4), "peg_z_m": round(float(pos[2]), 4), "tilt_deg": round(tilt, 2), "failure_reason": reason})
    return successes, metrics


REFERENCE_ANGLED_SQUARE_PEG_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import FRANKA_HOME_Q, franka_ik_step, make_joint_action, quat_from_yaw_down, quat_to_rot


class Policy:
    """Yaw-aligned square-peg insertion controller with tip-alignment (<0.2 ms/step)."""

    def __init__(self):
        self.phase = "approach"
        self.timer = 0.0
        self.pick_xy = None
        self.pick_yaw = 0.0
        self.xy_trim = np.zeros(2, dtype=np.float64)
        self.lock_xy = None

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        peg = obs["objects"]["square_peg"]
        ppos = peg["pos"]
        R = quat_to_rot(peg["quat"])
        pyaw = float(np.arctan2(R[1, 0], R[0, 0]))
        paxis = R[:, 2] if R[2, 2] >= 0.0 else -R[:, 2]
        hh = float(peg["half_extents"][2])
        tip = ppos - hh * paxis
        sc = np.asarray(obs["goal"]["socket_center"], dtype=np.float64)
        syaw = float(obs["goal"]["socket_yaw"])
        sdepth = float(obs["goal"]["socket_depth"])

        safe_z = 0.21
        grasp_z = float(ppos[2]) + 0.016
        align_z = sdepth + hh + 0.024
        insert_z = hh + 0.020
        px = self.pick_xy if self.pick_xy is not None else ppos[:2]

        grip = 1.0
        cmd_yaw = self.pick_yaw if self.phase in ("descend", "close", "lift") else (pyaw if self.phase == "approach" else syaw)
        target = np.array([ppos[0], ppos[1], safe_z], dtype=np.float64)
        max_step = 0.16

        if self.phase == "approach":
            if np.linalg.norm(ee[:2] - ppos[:2]) < 0.012 and abs(ee[2] - safe_z) < 0.025:
                self.pick_xy = ppos[:2].copy()
                self.pick_yaw = pyaw
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            max_step = 0.08
            self.timer += dt
            if abs(ee[2] - grasp_z) < 0.008 or self.timer > 1.2:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.03
            self.timer += dt
            if self.timer >= 0.28:
                self.phase = "lift"
        elif self.phase == "lift":
            target = np.array([px[0], px[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.08
            if ee[2] >= safe_z - 0.020:
                self.xy_trim = np.zeros(2, dtype=np.float64)
                self.phase = "move"
        elif self.phase == "move":
            target = np.array([sc[0], sc[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.08
            if np.linalg.norm(ppos[:2] - sc[:2]) < 0.020:
                self.phase = "align"
                self.timer = 0.0
        elif self.phase == "align":
            tip_err = sc[:2] - tip[:2]
            self.xy_trim = np.clip(self.xy_trim + 1.5 * dt * tip_err, -0.025, 0.025)
            cmd_xy = sc[:2] + self.xy_trim
            target = np.array([cmd_xy[0], cmd_xy[1], align_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.05
            self.timer += dt
            if (np.linalg.norm(tip_err) < 0.003 and abs(ee[2] - align_z) < 0.010) or self.timer > 1.3:
                self.lock_xy = cmd_xy.copy()
                self.phase = "insert"
                self.timer = 0.0
        elif self.phase == "insert":
            self.timer += dt
            bxy = self.lock_xy if self.lock_xy is not None else sc[:2]
            wiggle = 0.0018 if obs["contact_force_norm"] > 22.0 else 0.0
            cmd_xy = bxy + np.array([wiggle * np.cos(10.0 * self.timer), wiggle * np.sin(10.0 * self.timer)])
            target = np.array([cmd_xy[0], cmd_xy[1], insert_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.04
            if ppos[2] <= hh + 0.012 or self.timer > 1.8:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            target = np.array([ee[0], ee[1], ee[2]], dtype=np.float64)
            grip = 1.0
            max_step = 0.04
            self.timer += dt
            if self.timer >= 0.22:
                self.phase = "retreat"
        else:
            target = np.array([sc[0], sc[1], safe_z], dtype=np.float64)
            grip = 1.0

        q_arm = franka_ik_step(
            q, target, quat_from_yaw_down(cmd_yaw), pos_gain=2.0, rot_gain=1.2, damping=0.05,
            max_step_rad=max_step, nullspace_q=FRANKA_HOME_Q,
            nullspace_gain=0.0 if self.phase in ("align", "insert") else 0.05,
        )
        return make_joint_action(q_arm, grip)
'''


# ---------------------------------------------------------------------------
# 5. Bimanual Two-Part Mate Assembly (YAM, HELD-OUT EVAL)
# ---------------------------------------------------------------------------
def build_bimanual_two_part_mate_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Both YAM arms grasp two mating blocks simultaneously, bring them to the center assembly pad, and mate flush."""
    specs: list[WorldSceneSpec] = []
    default_home = tuple(float(x) for x in YAM_HOME_Q) * 2
    for seed in seeds:
        rng = np.random.default_rng(seed)
        hx, hy, hz = 0.017, 0.055, 0.018
        lx, ly = float(rng.uniform(0.25, 0.30)), float(rng.uniform(0.17, 0.23))
        rx, ry = float(rng.uniform(0.25, 0.30)), float(rng.uniform(-0.23, -0.17))
        mx, my = float(rng.uniform(0.36, 0.40)), float(rng.uniform(-0.02, 0.02))

        objects = (
            ObjectSpec(
                name="part_left",
                shape="box",
                pos=(lx, ly, hz + 0.001),
                half_extents=(hx, hy, hz),
                density=float(rng.uniform(550.0, 900.0)),
                mu=float(rng.uniform(0.85, 1.3)),
                color=(0.24, 0.62, 0.90),
            ),
            ObjectSpec(
                name="part_right",
                shape="box",
                pos=(rx, ry, hz + 0.001),
                half_extents=(hx, hy, hz),
                density=float(rng.uniform(550.0, 900.0)),
                mu=float(rng.uniform(0.85, 1.3)),
                color=(0.92, 0.44, 0.20),
            ),
            ObjectSpec(
                name="mate_pad",
                shape="box",
                pos=(mx, my, 0.005),
                half_extents=(0.055, 0.11, 0.005),
                is_static=True,
                mu=1.0,
                color=(0.24, 0.72, 0.46),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "bimanual_two_part_mate",
                    "left_part": "part_left",
                    "right_part": "part_right",
                    "mate_center": [mx, my, 0.010],
                    "target_y_separation": 2.0 * hy,
                },
                home_q=default_home,
                metadata={"pillar": 2, "family": "bimanual_two_part_mate", "robot": "yam"},
            )
        )
    return specs


def evaluate_bimanual_two_part_mate(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        pl = obs["objects"]["part_left"]
        pr = obs["objects"]["part_right"]
        lp = np.asarray(pl["pos"], dtype=np.float64)
        rp = np.asarray(pr["pos"], dtype=np.float64)
        mc = np.asarray(spec.goal["mate_center"], dtype=np.float64)
        tgt_sep = float(spec.goal["target_y_separation"])

        mid = 0.5 * (lp + rp)
        mid_err = float(np.hypot(mid[0] - mc[0], mid[1] - mc[1]))
        x_align = abs(float(lp[0] - rp[0]))
        gap = abs(float(lp[1] - rp[1]) - tgt_sep)
        spd = max(float(np.linalg.norm(pl["lin_vel"])), float(np.linalg.norm(pr["lin_vel"])))
        ok = mid_err <= 0.035 and x_align <= 0.018 and gap <= 0.022 and spd <= 0.08
        reason = None if ok else f"PARTS_NOT_MATED(mid_err={mid_err:.3f}m, x_align={x_align:.3f}m, gap={gap:.3f}m)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "mid_err_m": round(mid_err, 4), "x_align_m": round(x_align, 4), "gap_m": round(gap, 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_BIMANUAL_TWO_PART_MATE_POLICY = '''
import numpy as np
from robotdev.sim.yam_api import (
    YAM_DOWNWARD_X_EE_QUAT, YAM_HOME_Q, YAM_LEFT_BASE_POS, YAM_RIGHT_BASE_POS,
    make_bimanual_yam_action, yam_ik_step,
)


class Policy:
    """Simultaneous bimanual two-part mating controller (<0.25 ms/step)."""

    def __init__(self):
        self.phase = "approach"
        self.timer = 0.0
        self.l_pick = None
        self.r_pick = None

    def step(self, obs):
        dt = obs["dt"]
        eel = obs["left"]["ee_pos"]
        eer = obs["right"]["ee_pos"]
        pl = obs["objects"]["part_left"]
        pr = obs["objects"]["part_right"]
        lp = pl["pos"]
        rp = pr["pos"]
        mc = np.asarray(obs["goal"]["mate_center"], dtype=np.float64)
        hy = float(pl["half_extents"][1])
        half_sep = 0.5 * float(obs["goal"]["target_y_separation"])
        # Grasp each part near its outer end (+0.55*hy / -0.55*hy) so wrists stay >16 cm apart when inner faces press flush!
        grasp_off = 0.55 * hy

        safe_z = 0.16
        grasp_z = 0.044
        place_z = float(mc[2]) + 0.048
        l_dst = np.array([mc[0], mc[1] + half_sep + grasp_off, place_z], dtype=np.float64)
        r_dst = np.array([mc[0], mc[1] - half_sep - grasp_off, place_z], dtype=np.float64)
        l_pre_mate = np.array([mc[0], mc[1] + half_sep + grasp_off + 0.022, safe_z], dtype=np.float64)
        r_pre_mate = np.array([mc[0], mc[1] - half_sep - grasp_off - 0.022, safe_z], dtype=np.float64)

        l_g_xy = np.array([lp[0], lp[1] + grasp_off], dtype=np.float64)
        r_g_xy = np.array([rp[0], rp[1] - grasp_off], dtype=np.float64)
        lpx = self.l_pick if self.l_pick is not None else l_g_xy
        rpx = self.r_pick if self.r_pick is not None else r_g_xy
        tgt_l = np.array([l_g_xy[0], l_g_xy[1], safe_z], dtype=np.float64)
        tgt_r = np.array([r_g_xy[0], r_g_xy[1], safe_z], dtype=np.float64)
        gl, gr = 1.0, 1.0
        max_step = 0.22

        if self.phase == "approach":
            if np.linalg.norm(eel[:2] - l_g_xy) < 0.020 and np.linalg.norm(eer[:2] - r_g_xy) < 0.020:
                self.l_pick = l_g_xy.copy()
                self.r_pick = r_g_xy.copy()
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            tgt_l = np.array([lpx[0], lpx[1], grasp_z], dtype=np.float64)
            tgt_r = np.array([rpx[0], rpx[1], grasp_z], dtype=np.float64)
            max_step = 0.14
            self.timer += dt
            if (abs(eel[2] - grasp_z) < 0.010 and abs(eer[2] - grasp_z) < 0.010) or self.timer > 0.8:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            tgt_l = np.array([lpx[0], lpx[1], grasp_z], dtype=np.float64)
            tgt_r = np.array([rpx[0], rpx[1], grasp_z], dtype=np.float64)
            gl = gr = 0.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.25:
                self.phase = "lift"
        elif self.phase == "lift":
            tgt_l = np.array([lpx[0], lpx[1], safe_z], dtype=np.float64)
            tgt_r = np.array([rpx[0], rpx[1], safe_z], dtype=np.float64)
            gl = gr = 0.0
            max_step = 0.14
            if eel[2] >= safe_z - 0.025 and eer[2] >= safe_z - 0.025:
                self.phase = "move"
        elif self.phase == "move":
            tgt_l, tgt_r = l_pre_mate, r_pre_mate
            gl = gr = 0.0
            max_step = 0.14
            if np.linalg.norm(eel[:2] - l_pre_mate[:2]) < 0.018 and np.linalg.norm(eer[:2] - r_pre_mate[:2]) < 0.018:
                self.phase = "lower"
                self.timer = 0.0
        elif self.phase == "lower":
            tgt_l = np.array([l_pre_mate[0], l_pre_mate[1], place_z], dtype=np.float64)
            tgt_r = np.array([r_pre_mate[0], r_pre_mate[1], place_z], dtype=np.float64)
            gl = gr = 0.0
            max_step = 0.10
            self.timer += dt
            if (eel[2] <= place_z + 0.012 and eer[2] <= place_z + 0.012) or self.timer > 0.9:
                self.phase = "mate"
                self.timer = 0.0
        elif self.phase == "mate":
            # Gently slide both parts together flush along Y on the mating pad.
            tgt_l, tgt_r = l_dst, r_dst
            gl = gr = 0.0
            max_step = 0.06
            self.timer += dt
            if self.timer >= 0.55:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            tgt_l, tgt_r = l_dst, r_dst
            gl = gr = 1.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.22:
                self.phase = "retreat"
        else:
            tgt_l, tgt_r = l_pre_mate, r_pre_mate
            gl = gr = 1.0

        ql = yam_ik_step(obs["left"]["q"], tgt_l, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_LEFT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=max_step, nullspace_q=YAM_HOME_Q)
        qr = yam_ik_step(obs["right"]["q"], tgt_r, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_RIGHT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=max_step, nullspace_q=YAM_HOME_Q)
        return make_bimanual_yam_action(ql, gl, qr, gr)
'''
