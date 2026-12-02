# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Pillar 1 (Cluttered Pick-and-Place & Spatial Rearrangement) expansion tasks (2 Train + 2 Eval)."""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.sim.franka_env import ObjectSpec, WorldSceneSpec
from robotdev.sim.yam_api import YAM_HOME_Q


# ---------------------------------------------------------------------------
# 1. Obstacle-Blocked Multi-Block Stack (Franka, Train)
# ---------------------------------------------------------------------------
def build_obstacle_multi_block_stack_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Two randomized cubes on the left must be stacked onto a goal pad on the right, clearing a tall barrier."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        h1 = float(rng.uniform(0.020, 0.024))
        h2 = float(rng.uniform(0.019, 0.023))
        b1_x = float(rng.uniform(0.40, 0.46))
        b1_y = float(rng.uniform(-0.22, -0.15))
        b2_x = float(rng.uniform(0.50, 0.56))
        b2_y = float(rng.uniform(-0.18, -0.11))

        pad_x = float(rng.uniform(0.44, 0.52))
        pad_y = float(rng.uniform(0.14, 0.22))
        barrier_h = float(rng.uniform(0.055, 0.075))  # 11-15 cm tall central barrier wall

        objects = (
            ObjectSpec(
                name="block_bottom",
                shape="box",
                pos=(b1_x, b1_y, h1 + 0.001),
                half_extents=(h1, h1, h1),
                density=float(rng.uniform(550.0, 950.0)),
                mu=float(rng.uniform(0.8, 1.3)),
                color=(0.86, 0.26, 0.22),
            ),
            ObjectSpec(
                name="block_top",
                shape="box",
                pos=(b2_x, b2_y, h2 + 0.001),
                half_extents=(h2, h2, h2),
                density=float(rng.uniform(500.0, 900.0)),
                mu=float(rng.uniform(0.8, 1.3)),
                color=(0.94, 0.68, 0.14),
            ),
            ObjectSpec(
                name="center_barrier",
                shape="box",
                pos=(0.47, 0.0, barrier_h),
                half_extents=(0.14, 0.016, barrier_h),
                is_static=True,
                mu=0.6,
                color=(0.45, 0.48, 0.55),
            ),
            ObjectSpec(
                name="goal_pad",
                shape="box",
                pos=(pad_x, pad_y, 0.005),
                half_extents=(0.055, 0.055, 0.005),
                is_static=True,
                mu=1.0,
                color=(0.20, 0.72, 0.44),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "stack_two_blocks",
                    "bottom_object": "block_bottom",
                    "top_object": "block_top",
                    "pad_center": [pad_x, pad_y, 0.010],
                    "barrier_top_z": 2.0 * barrier_h,
                },
                metadata={"pillar": 1, "family": "obstacle_multi_block_stack", "robot": "franka"},
            )
        )
    return specs


def evaluate_obstacle_multi_block_stack(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        b1 = obs["objects"]["block_bottom"]
        b2 = obs["objects"]["block_top"]
        p1 = np.asarray(b1["pos"], dtype=np.float64)
        p2 = np.asarray(b2["pos"], dtype=np.float64)
        h1 = float(b1["half_extents"][2])
        h2 = float(b2["half_extents"][2])
        pad = np.asarray(spec.goal["pad_center"], dtype=np.float64)

        b1_pad_xy = float(np.hypot(p1[0] - pad[0], p1[1] - pad[1]))
        stack_xy = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        expected_dz = h1 + h2
        dz = float(p2[2] - p1[2])
        spd = max(float(np.linalg.norm(b1["lin_vel"])), float(np.linalg.norm(b2["lin_vel"])))

        on_pad = b1_pad_xy <= 0.055 and abs(p1[2] - (pad[2] + h1)) <= 0.015
        stacked = stack_xy <= 0.032 and abs(dz - expected_dz) <= 0.014
        settled = spd <= 0.08
        ok = on_pad and stacked and settled
        reason = None
        if not on_pad:
            reason = f"BOTTOM_OFF_PAD(xy={b1_pad_xy:.3f}m, z={p1[2]:.3f}m)"
        elif not stacked:
            reason = f"TOP_NOT_STACKED(xy={stack_xy:.3f}m, dz={dz:.3f}m, exp={expected_dz:.3f}m)"
        elif not settled:
            reason = f"STACK_UNSETTLED(speed={spd:.3f}m/s)"

        successes.append(ok)
        metrics.append(
            {
                "seed": spec.seed,
                "bottom_pad_xy_m": round(b1_pad_xy, 4),
                "stack_xy_m": round(stack_xy, 4),
                "stack_dz_m": round(dz, 4),
                "failure_reason": reason,
            }
        )
    return successes, metrics


REFERENCE_OBSTACLE_STACK_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import DOWNWARD_EE_QUAT, FRANKA_HOME_Q, franka_ik_step, make_joint_action


class Policy:
    """Two-stage high-clearance obstacle-avoiding block stacker (<0.2 ms/step)."""

    def __init__(self):
        self.stage = 0  # 0 = block_bottom -> pad, 1 = block_top -> on top of block_bottom
        self.phase = "approach"
        self.timer = 0.0
        self.pick_xy = None
        self.place_xy = None

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        pad = np.asarray(obs["goal"]["pad_center"], dtype=np.float64)
        safe_z = float(obs["goal"]["barrier_top_z"]) + 0.13

        obj_name = "block_bottom" if self.stage == 0 else "block_top"
        obj = obs["objects"][obj_name]
        opos = obj["pos"]
        oh = float(obj["half_extents"][2])
        b1 = obs["objects"]["block_bottom"]

        if self.stage == 0:
            dst_xy = pad[:2]
            place_z = float(pad[2]) + oh + 0.018
        else:
            dst_xy = b1["pos"][:2]
            place_z = float(b1["pos"][2]) + float(b1["half_extents"][2]) + oh + 0.018

        grasp_z = max(0.025, float(opos[2]) + 0.004)
        px = self.pick_xy if self.pick_xy is not None else opos[:2]
        tx = self.place_xy if self.place_xy is not None else dst_xy

        grip = 1.0
        target = np.array([opos[0], opos[1], safe_z], dtype=np.float64)
        max_step = 0.18

        if self.phase == "approach":
            target = np.array([opos[0], opos[1], safe_z], dtype=np.float64)
            if np.linalg.norm(ee[:2] - opos[:2]) < 0.015 and ee[2] >= safe_z - 0.03:
                self.pick_xy = opos[:2].copy()
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            max_step = 0.12
            self.timer += dt
            if (np.linalg.norm(ee[:2] - px) < 0.010 and abs(ee[2] - grasp_z) < 0.010) or self.timer > 0.9:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.04
            self.timer += dt
            if self.timer >= 0.24:
                self.phase = "lift"
                self.timer = 0.0
        elif self.phase == "lift":
            target = np.array([px[0], px[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.13
            if ee[2] >= safe_z - 0.025:
                self.place_xy = dst_xy.copy()
                self.phase = "move"
                self.timer = 0.0
        elif self.phase == "move":
            target = np.array([tx[0], tx[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.14
            if np.linalg.norm(ee[:2] - tx) < 0.015 and ee[2] >= safe_z - 0.03:
                self.phase = "lower"
                self.timer = 0.0
        elif self.phase == "lower":
            target = np.array([tx[0], tx[1], place_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.08
            self.timer += dt
            if abs(ee[2] - place_z) < 0.012 or self.timer > 1.0:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            target = np.array([tx[0], tx[1], place_z], dtype=np.float64)
            grip = 1.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.20:
                self.phase = "retreat"
                self.timer = 0.0
        elif self.phase == "retreat":
            target = np.array([tx[0], tx[1], safe_z], dtype=np.float64)
            grip = 1.0
            max_step = 0.18
            if ee[2] >= safe_z - 0.03:
                if self.stage == 0:
                    self.stage = 1
                    self.pick_xy = None
                    self.place_xy = None
                    self.phase = "approach"
                else:
                    self.phase = "done"
        else:
            target = np.array([tx[0], tx[1], safe_z], dtype=np.float64)
            grip = 1.0

        q_arm = franka_ik_step(
            q, target, DOWNWARD_EE_QUAT, pos_gain=2.0, rot_gain=1.0, damping=0.06,
            max_step_rad=max_step, nullspace_q=FRANKA_HOME_Q,
        )
        return make_joint_action(q_arm, grip)
'''


# ---------------------------------------------------------------------------
# 2. Dual-Arm Simultaneous Sorting (YAM, Train)
# ---------------------------------------------------------------------------
def build_dual_arm_simultaneous_sorting_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Left YAM sorts left_cube -> left_pad (+Y) while Right YAM simultaneously sorts right_cube -> right_pad (-Y)."""
    specs: list[WorldSceneSpec] = []
    default_home = tuple(float(x) for x in YAM_HOME_Q) * 2
    for seed in seeds:
        rng = np.random.default_rng(seed)
        hl = float(rng.uniform(0.016, 0.019))
        hr = float(rng.uniform(0.016, 0.019))

        lc_x = float(rng.uniform(0.26, 0.32))
        lc_y = float(rng.uniform(0.05, 0.11))
        rc_x = float(rng.uniform(0.26, 0.32))
        rc_y = float(rng.uniform(-0.11, -0.05))

        lp_x = float(rng.uniform(0.35, 0.41))
        lp_y = float(rng.uniform(0.22, 0.28))
        rp_x = float(rng.uniform(0.35, 0.41))
        rp_y = float(rng.uniform(-0.28, -0.22))

        objects = (
            ObjectSpec(
                name="left_cube",
                shape="box",
                pos=(lc_x, lc_y, hl + 0.001),
                half_extents=(hl, hl, hl),
                density=float(rng.uniform(550.0, 900.0)),
                mu=float(rng.uniform(0.85, 1.35)),
                color=(0.20, 0.56, 0.92),
            ),
            ObjectSpec(
                name="right_cube",
                shape="box",
                pos=(rc_x, rc_y, hr + 0.001),
                half_extents=(hr, hr, hr),
                density=float(rng.uniform(550.0, 900.0)),
                mu=float(rng.uniform(0.85, 1.35)),
                color=(0.92, 0.36, 0.24),
            ),
            ObjectSpec(
                name="left_pad",
                shape="box",
                pos=(lp_x, lp_y, 0.005),
                half_extents=(0.055, 0.055, 0.005),
                is_static=True,
                mu=1.0,
                color=(0.22, 0.62, 0.95),
            ),
            ObjectSpec(
                name="right_pad",
                shape="box",
                pos=(rp_x, rp_y, 0.005),
                half_extents=(0.055, 0.055, 0.005),
                is_static=True,
                mu=1.0,
                color=(0.95, 0.42, 0.28),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "dual_arm_sort",
                    "left_object": "left_cube",
                    "left_target": [lp_x, lp_y, 0.010],
                    "right_object": "right_cube",
                    "right_target": [rp_x, rp_y, 0.010],
                    "pad_half": 0.055,
                },
                home_q=default_home,
                metadata={"pillar": 1, "family": "dual_arm_simultaneous_sorting", "robot": "yam"},
            )
        )
    return specs


def evaluate_dual_arm_simultaneous_sorting(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        lc = obs["objects"]["left_cube"]
        rc = obs["objects"]["right_cube"]
        lt = np.asarray(spec.goal["left_target"], dtype=np.float64)
        rt = np.asarray(spec.goal["right_target"], dtype=np.float64)
        l_err = float(np.hypot(lc["pos"][0] - lt[0], lc["pos"][1] - lt[1]))
        r_err = float(np.hypot(rc["pos"][0] - rt[0], rc["pos"][1] - rt[1]))
        spd = max(float(np.linalg.norm(lc["lin_vel"])), float(np.linalg.norm(rc["lin_vel"])))
        ok = l_err <= 0.052 and r_err <= 0.052 and spd <= 0.08
        reason = None
        if l_err > 0.052:
            reason = f"LEFT_CUBE_OFF_PAD(err={l_err:.3f}m)"
        elif r_err > 0.052:
            reason = f"RIGHT_CUBE_OFF_PAD(err={r_err:.3f}m)"
        elif spd > 0.08:
            reason = f"CUBES_MOVING(speed={spd:.3f}m/s)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "left_err_m": round(l_err, 4), "right_err_m": round(r_err, 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_DUAL_ARM_SORT_POLICY = '''
import numpy as np
from robotdev.sim.yam_api import (
    YAM_DOWNWARD_X_EE_QUAT, YAM_HOME_Q, YAM_LEFT_BASE_POS, YAM_RIGHT_BASE_POS,
    make_bimanual_yam_action, yam_ik_step,
)


class _SingleArmPicker:
    def __init__(self, base_pos):
        self.base_pos = base_pos
        self.phase = "approach"
        self.timer = 0.0
        self.pick_xy = None

    def step(self, arm_obs, obj, dst, dt):
        ee = arm_obs["ee_pos"]
        opos = obj["pos"]
        safe_z = 0.16
        grasp_z = 0.044
        place_z = float(dst[2]) + 0.052
        px = self.pick_xy if self.pick_xy is not None else opos[:2]
        grip = 1.0
        target = np.array([opos[0], opos[1], safe_z], dtype=np.float64)
        max_step = 0.22

        if self.phase == "approach":
            if np.linalg.norm(ee[:2] - opos[:2]) < 0.020 and abs(ee[2] - safe_z) < 0.03:
                self.pick_xy = opos[:2].copy()
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            max_step = 0.14
            self.timer += dt
            if (np.linalg.norm(ee[:2] - px) < 0.012 and abs(ee[2] - grasp_z) < 0.010) or self.timer > 0.8:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.25:
                self.phase = "lift"
        elif self.phase == "lift":
            target = np.array([px[0], px[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.14
            if ee[2] >= safe_z - 0.025:
                self.phase = "move"
        elif self.phase == "move":
            target = np.array([dst[0], dst[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.14
            if np.linalg.norm(ee[:2] - dst[:2]) < 0.016:
                self.phase = "lower"
                self.timer = 0.0
        elif self.phase == "lower":
            target = np.array([dst[0], dst[1], place_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.10
            self.timer += dt
            if ee[2] <= place_z + 0.012 or self.timer > 0.9:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            target = np.array([dst[0], dst[1], place_z], dtype=np.float64)
            grip = 1.0
            max_step = 0.06
            self.timer += dt
            if self.timer >= 0.22:
                self.phase = "retreat"
        else:
            target = np.array([dst[0], dst[1], safe_z], dtype=np.float64)
            grip = 1.0

        q6 = yam_ik_step(
            arm_obs["q"], target, YAM_DOWNWARD_X_EE_QUAT, base_pos=self.base_pos,
            pos_gain=2.0, rot_gain=1.2, damping=0.05, max_step_rad=max_step, nullspace_q=YAM_HOME_Q,
        )
        return q6, grip


class Policy:
    """Parallel dual-arm YAM sorting controller (<0.25 ms/step)."""

    def __init__(self):
        self.left_ctrl = _SingleArmPicker(YAM_LEFT_BASE_POS)
        self.right_ctrl = _SingleArmPicker(YAM_RIGHT_BASE_POS)

    def step(self, obs):
        dt = obs["dt"]
        g = obs["goal"]
        ql, gl = self.left_ctrl.step(obs["left"], obs["objects"]["left_cube"], np.asarray(g["left_target"]), dt)
        qr, gr = self.right_ctrl.step(obs["right"], obs["objects"]["right_cube"], np.asarray(g["right_target"]), dt)
        return make_bimanual_yam_action(ql, gl, qr, gr)
'''


# ---------------------------------------------------------------------------
# 3. Narrow-Shelf Extraction & Place (Franka, HELD-OUT EVAL)
# ---------------------------------------------------------------------------
def build_narrow_shelf_extract_place_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Extract target_cube out of a low-clearance 3-walled + roofed cubby (must retract laterally before lifting!)."""
    specs: list[WorldSceneSpec] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        ch = float(rng.uniform(0.019, 0.023))
        # Open-front cubby facing -Y so Franka approaches from -Y, slides out toward -Y, then lifts over to +Y pad.
        shelf_x = float(rng.uniform(0.46, 0.54))
        shelf_y = float(rng.uniform(-0.24, -0.20))
        cubby_hw_x = 0.115
        cubby_depth_y = 0.125
        roof_z = 0.355
        wall_h = 0.11
        wall_t = 0.012

        cube_x = shelf_x + float(rng.uniform(-0.015, 0.015))
        cube_y = shelf_y + 0.015

        drop_x = float(rng.uniform(0.42, 0.52))
        drop_y = float(rng.uniform(0.14, 0.22))

        objects = (
            ObjectSpec(
                name="target_cube",
                shape="box",
                pos=(cube_x, cube_y, ch + 0.001),
                half_extents=(ch, ch, ch),
                density=float(rng.uniform(550.0, 900.0)),
                mu=float(rng.uniform(0.8, 1.3)),
                color=(0.90, 0.30, 0.18),
            ),
            # Roof overhanging the back of the cubby (y <= shelf_y - 0.03)
            ObjectSpec(
                name="shelf_roof",
                shape="box",
                pos=(shelf_x, shelf_y - 0.085, roof_z + wall_t),
                half_extents=(cubby_hw_x + 2 * wall_t, 0.048, wall_t),
                is_static=True,
                mu=0.5,
                color=(0.56, 0.42, 0.28),
            ),
            ObjectSpec(
                name="shelf_wall_back",
                shape="box",
                pos=(shelf_x, shelf_y - cubby_depth_y - wall_t, roof_z * 0.5),
                half_extents=(cubby_hw_x + 2 * wall_t, wall_t, roof_z * 0.5),
                is_static=True,
                mu=0.5,
                color=(0.56, 0.42, 0.28),
            ),
            ObjectSpec(
                name="shelf_wall_xplus",
                shape="box",
                pos=(shelf_x + cubby_hw_x + wall_t, shelf_y - 0.025, wall_h * 0.5),
                half_extents=(wall_t, cubby_depth_y * 0.75, wall_h * 0.5),
                is_static=True,
                mu=0.5,
                color=(0.56, 0.42, 0.28),
            ),
            ObjectSpec(
                name="shelf_wall_xminus",
                shape="box",
                pos=(shelf_x - cubby_hw_x - wall_t, shelf_y - 0.025, wall_h * 0.5),
                half_extents=(wall_t, cubby_depth_y * 0.75, wall_h * 0.5),
                is_static=True,
                mu=0.5,
                color=(0.56, 0.42, 0.28),
            ),
            ObjectSpec(
                name="drop_pad",
                shape="box",
                pos=(drop_x, drop_y, 0.005),
                half_extents=(0.06, 0.06, 0.005),
                is_static=True,
                mu=1.0,
                color=(0.18, 0.74, 0.52),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "extract_and_place",
                    "object": "target_cube",
                    "extract_clear_y": shelf_y + 0.18,
                    "drop_center": [drop_x, drop_y, 0.010],
                    "drop_radius": 0.058,
                },
                metadata={"pillar": 1, "family": "narrow_shelf_extract_place", "robot": "franka"},
            )
        )
    return specs


def evaluate_narrow_shelf_extract_place(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        c = obs["objects"]["target_cube"]
        cpos = np.asarray(c["pos"], dtype=np.float64)
        drop = np.asarray(spec.goal["drop_center"], dtype=np.float64)
        err = float(np.hypot(cpos[0] - drop[0], cpos[1] - drop[1]))
        spd = float(np.linalg.norm(c["lin_vel"]))
        ok = err <= float(spec.goal["drop_radius"]) and cpos[2] <= 0.06 and spd <= 0.08
        reason = None if ok else f"CUBE_NOT_ON_DROP_PAD(err={err:.3f}m, z={cpos[2]:.3f}m, speed={spd:.3f}m/s)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "drop_xy_err_m": round(err, 4), "cube_z_m": round(float(cpos[2]), 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_SHELF_EXTRACT_POLICY = '''
import numpy as np
from robotdev.sim.robot_api import DOWNWARD_EE_QUAT, FRANKA_HOME_Q, franka_ik_step, make_joint_action


class Policy:
    """Clearance-aware shelf extractor: enters from mouth, slides out laterally before lifting (<0.2 ms/step)."""

    def __init__(self):
        self.phase = "mouth"
        self.timer = 0.0
        self.pick_xy = None

    def step(self, obs):
        q = obs["q"]
        ee = obs["ee_pos"]
        dt = obs["dt"]
        cube = obs["objects"]["target_cube"]
        cpos = cube["pos"]
        ch = float(cube["half_extents"][2])
        g = obs["goal"]
        clear_y = float(g["extract_clear_y"])
        drop = np.asarray(g["drop_center"], dtype=np.float64)

        low_z = 0.095
        grasp_z = max(0.032, float(cpos[2]) + 0.009)
        safe_z = 0.23
        place_z = float(drop[2]) + ch + 0.018
        px = self.pick_xy if self.pick_xy is not None else cpos[:2]

        grip = 1.0
        target = np.array([cpos[0], clear_y, low_z], dtype=np.float64)
        max_step = 0.16

        if self.phase == "mouth":
            target = np.array([cpos[0], clear_y, low_z], dtype=np.float64)
            if np.linalg.norm(ee - target) < 0.025:
                self.pick_xy = cpos[:2].copy()
                self.phase = "enter"
                self.timer = 0.0
        elif self.phase == "enter":
            target = np.array([px[0], px[1], low_z], dtype=np.float64)
            max_step = 0.10
            if np.linalg.norm(ee[:2] - px) < 0.012:
                self.phase = "descend"
                self.timer = 0.0
        elif self.phase == "descend":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            max_step = 0.09
            self.timer += dt
            if abs(ee[2] - grasp_z) < 0.010 or self.timer > 0.9:
                self.phase = "close"
                self.timer = 0.0
        elif self.phase == "close":
            target = np.array([px[0], px[1], grasp_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.04
            self.timer += dt
            if self.timer >= 0.25:
                self.phase = "retract"
        elif self.phase == "retract":
            # Pull cube cleanly forward out of cubby mouth at low Z before lifting!
            target = np.array([px[0], clear_y, grasp_z + 0.025], dtype=np.float64)
            grip = 0.0
            max_step = 0.10
            if ee[1] >= clear_y - 0.018:
                self.phase = "lift"
        elif self.phase == "lift":
            target = np.array([px[0], clear_y, safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.12
            if ee[2] >= safe_z - 0.025:
                self.phase = "move"
        elif self.phase == "move":
            target = np.array([drop[0], drop[1], safe_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.14
            if np.linalg.norm(ee[:2] - drop[:2]) < 0.016:
                self.phase = "lower"
                self.timer = 0.0
        elif self.phase == "lower":
            target = np.array([drop[0], drop[1], place_z], dtype=np.float64)
            grip = 0.0
            max_step = 0.08
            self.timer += dt
            if abs(ee[2] - place_z) < 0.012 or self.timer > 1.0:
                self.phase = "release"
                self.timer = 0.0
        elif self.phase == "release":
            target = np.array([drop[0], drop[1], place_z], dtype=np.float64)
            grip = 1.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.22:
                self.phase = "retreat"
        else:
            target = np.array([drop[0], drop[1], safe_z], dtype=np.float64)
            grip = 1.0

        q_arm = franka_ik_step(
            q, target, DOWNWARD_EE_QUAT, pos_gain=2.0, rot_gain=1.0, damping=0.06,
            max_step_rad=max_step, nullspace_q=FRANKA_HOME_Q,
        )
        return make_joint_action(q_arm, grip)
'''


# ---------------------------------------------------------------------------
# 4. Cluttered Dual-Arm Handover & Stack (YAM, HELD-OUT EVAL)
# ---------------------------------------------------------------------------
def build_cluttered_dual_handover_stack_specs(seeds: list[int]) -> list[WorldSceneSpec]:
    """Right YAM brings top_block to the center handover zone; Left YAM picks it up and stacks it onto base_block."""
    specs: list[WorldSceneSpec] = []
    default_home = tuple(float(x) for x in YAM_HOME_Q) * 2
    for seed in seeds:
        rng = np.random.default_rng(seed)
        hb = float(rng.uniform(0.017, 0.020))
        ht = float(rng.uniform(0.016, 0.019))

        top_x = float(rng.uniform(0.28, 0.35))
        top_y = float(rng.uniform(-0.24, -0.18))
        base_x = float(rng.uniform(0.30, 0.37))
        base_y = float(rng.uniform(0.18, 0.24))
        handover_x = 0.32
        handover_y = 0.0

        objects = (
            ObjectSpec(
                name="top_block",
                shape="box",
                pos=(top_x, top_y, ht + 0.001),
                half_extents=(ht, ht, ht),
                density=float(rng.uniform(550.0, 850.0)),
                mu=float(rng.uniform(0.9, 1.35)),
                color=(0.94, 0.64, 0.16),
            ),
            ObjectSpec(
                name="base_block",
                shape="box",
                pos=(base_x, base_y, hb + 0.001),
                half_extents=(hb, hb, hb),
                density=float(rng.uniform(750.0, 1100.0)),
                mu=float(rng.uniform(0.9, 1.35)),
                color=(0.24, 0.56, 0.88),
            ),
            ObjectSpec(
                name="clutter_post",
                shape="box",
                pos=(base_x - 0.075, base_y - 0.055, 0.030),
                half_extents=(0.015, 0.015, 0.030),
                density=800.0,
                mu=0.9,
                color=(0.68, 0.70, 0.75),
            ),
            ObjectSpec(
                name="handover_pad",
                shape="box",
                pos=(handover_x, handover_y, 0.004),
                half_extents=(0.045, 0.045, 0.004),
                is_static=True,
                mu=1.0,
                color=(0.35, 0.78, 0.54),
            ),
        )
        specs.append(
            WorldSceneSpec(
                seed=seed,
                objects=objects,
                goal={
                    "type": "bimanual_handover_stack",
                    "top_object": "top_block",
                    "base_object": "base_block",
                    "handover_center": [handover_x, handover_y, 0.008],
                },
                home_q=default_home,
                metadata={"pillar": 1, "family": "cluttered_dual_handover_stack", "robot": "yam"},
            )
        )
    return specs


def evaluate_cluttered_dual_handover_stack(
    final_obs: list[dict[str, Any]],
    world_specs: list[WorldSceneSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    successes: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for obs, spec in zip(final_obs, world_specs, strict=True):
        tb = obs["objects"]["top_block"]
        bb = obs["objects"]["base_block"]
        tp = np.asarray(tb["pos"], dtype=np.float64)
        bp = np.asarray(bb["pos"], dtype=np.float64)
        exp_dz = float(tb["half_extents"][2]) + float(bb["half_extents"][2])
        xy_err = float(np.hypot(tp[0] - bp[0], tp[1] - bp[1]))
        dz = float(tp[2] - bp[2])
        spd = float(np.linalg.norm(tb["lin_vel"]))
        ok = xy_err <= 0.030 and abs(dz - exp_dz) <= 0.014 and spd <= 0.08
        reason = None if ok else f"HANDOVER_STACK_FAILED(xy={xy_err:.3f}m, dz={dz:.3f}m, exp={exp_dz:.3f}m)"
        successes.append(ok)
        metrics.append({"seed": spec.seed, "stack_xy_m": round(xy_err, 4), "stack_dz_m": round(dz, 4), "failure_reason": reason})
    return successes, metrics


REFERENCE_DUAL_HANDOVER_STACK_POLICY = '''
import numpy as np
from robotdev.sim.yam_api import (
    YAM_DOWNWARD_X_EE_QUAT, YAM_HOME_Q, YAM_LEFT_BASE_POS, YAM_RIGHT_BASE_POS,
    make_bimanual_yam_action, yam_ik_step,
)


class Policy:
    """Two-arm sequential handover & stack controller (<0.25 ms/step)."""

    def __init__(self):
        self.phase = "r_approach"
        self.timer = 0.0
        self.pick_xy = None
        self.base_xy = None

    def step(self, obs):
        dt = obs["dt"]
        eel = obs["left"]["ee_pos"]
        eer = obs["right"]["ee_pos"]
        tb = obs["objects"]["top_block"]
        bb = obs["objects"]["base_block"]
        tp = tb["pos"]
        bp = bb["pos"]
        ho = np.asarray(obs["goal"]["handover_center"], dtype=np.float64)

        safe_z = 0.17
        grasp_z = 0.044
        ho_place_z = float(ho[2]) + 0.050
        stack_z = float(bp[2]) + float(bb["half_extents"][2]) + 0.052

        l_rest = np.array([0.28, 0.24, safe_z], dtype=np.float64)
        r_rest = np.array([0.28, -0.24, safe_z], dtype=np.float64)
        tgt_l, tgt_r = l_rest, r_rest
        gl, gr = 1.0, 1.0
        max_step = 0.22

        px = self.pick_xy if self.pick_xy is not None else tp[:2]
        bx = self.base_xy if self.base_xy is not None else bp[:2]

        if self.phase == "r_approach":
            tgt_r = np.array([tp[0], tp[1], safe_z], dtype=np.float64)
            if np.linalg.norm(eer[:2] - tp[:2]) < 0.018 and abs(eer[2] - safe_z) < 0.03:
                self.pick_xy = tp[:2].copy()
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
            tgt_r = np.array([ho[0], ho[1], ho_place_z], dtype=np.float64)
            gr = 0.0
            max_step = 0.10
            self.timer += dt
            if eer[2] <= ho_place_z + 0.012 or self.timer > 0.8:
                self.phase = "r_release"
                self.timer = 0.0
        elif self.phase == "r_release":
            tgt_r = np.array([ho[0], ho[1], ho_place_z], dtype=np.float64)
            gr = 1.0
            max_step = 0.06
            self.timer += dt
            if self.timer >= 0.20:
                self.phase = "r_retreat"
        elif self.phase == "r_retreat":
            tgt_r = r_rest
            tgt_l = np.array([tp[0], tp[1], safe_z], dtype=np.float64)
            if eer[1] < -0.14 and np.linalg.norm(eel[:2] - tp[:2]) < 0.018:
                self.pick_xy = tp[:2].copy()
                self.base_xy = bp[:2].copy()
                self.phase = "l_descend"
                self.timer = 0.0
        elif self.phase == "l_descend":
            tgt_l = np.array([px[0], px[1], grasp_z + 0.008], dtype=np.float64)
            max_step = 0.14
            self.timer += dt
            if abs(eel[2] - (grasp_z + 0.008)) < 0.010 or self.timer > 0.8:
                self.phase = "l_close"
                self.timer = 0.0
        elif self.phase == "l_close":
            tgt_l = np.array([px[0], px[1], grasp_z + 0.008], dtype=np.float64)
            gl = 0.0
            max_step = 0.05
            self.timer += dt
            if self.timer >= 0.24:
                self.phase = "l_lift"
        elif self.phase == "l_lift":
            tgt_l = np.array([px[0], px[1], safe_z], dtype=np.float64)
            gl = 0.0
            max_step = 0.14
            if eel[2] >= safe_z - 0.025:
                self.phase = "l_move"
        elif self.phase == "l_move":
            tgt_l = np.array([bx[0], bx[1], safe_z], dtype=np.float64)
            gl = 0.0
            max_step = 0.14
            if np.linalg.norm(eel[:2] - bx) < 0.015:
                self.phase = "l_lower"
                self.timer = 0.0
        elif self.phase == "l_lower":
            tgt_l = np.array([bx[0], bx[1], stack_z], dtype=np.float64)
            gl = 0.0
            max_step = 0.08
            self.timer += dt
            if eel[2] <= stack_z + 0.012 or self.timer > 0.9:
                self.phase = "l_release"
                self.timer = 0.0
        elif self.phase == "l_release":
            tgt_l = np.array([bx[0], bx[1], stack_z], dtype=np.float64)
            gl = 1.0
            max_step = 0.06
            self.timer += dt
            if self.timer >= 0.22:
                self.phase = "done"
        else:
            tgt_l = np.array([bx[0], bx[1], safe_z], dtype=np.float64)
            tgt_r = r_rest

        ql = yam_ik_step(obs["left"]["q"], tgt_l, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_LEFT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=max_step, nullspace_q=YAM_HOME_Q)
        qr = yam_ik_step(obs["right"]["q"], tgt_r, YAM_DOWNWARD_X_EE_QUAT, base_pos=YAM_RIGHT_BASE_POS, pos_gain=2.0, rot_gain=1.2, max_step_rad=max_step, nullspace_q=YAM_HOME_Q)
        return make_bimanual_yam_action(ql, gl, qr, gr)
'''
