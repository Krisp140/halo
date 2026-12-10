# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Real-to-Sim-to-Real 14" x 11" Wooden-Dowel Blue-Tape Maze asset & scenario.

Extracted via homography rectification directly from the calibrated overhead RealSense D435
photograph of the physical foamboard + square basswood dowel maze held by our physical
bimanual I2RT YAM (`linear_4310`) rig.

Coordinate convention (tray local frame, 14.0" = 0.3556 m Y wide x 11.0" = 0.2794 m X deep):
  +X = forward (top of overhead image, toward gripper clamping line `grasp_x_local = +0.10 m`)
  +Y = left    (left side of overhead image, toward Left YAM arm)
  -Y = right   (right side of overhead image, toward Right YAM arm)
  -X = rear    (bottom of overhead image, rimless open edge!)

Path from bottom-left blue tape -> top blue tape (9-turn serpentine + 3-baffle slalom):
  1. Start on bottom-left blue tape in Column 1 (`x ≈ -0.112, y ≈ +0.114`)
  2. Roll UP (+X) through Column 1 to the gap above `w_col1_div` (`x ≈ +0.056, y ≈ +0.114`)
  3. Turn RIGHT (-Y) into Column 2 (`x ≈ +0.056, y ≈ +0.055`)
  4. Roll DOWN (-X) through Column 2 to the bottom U-turn (`x ≈ -0.114, y ≈ +0.055`) — avoid rimless bottom edge!
  5. Turn RIGHT (-Y) under `w_center_vert` and `w_baffle_bot` (`x ≈ -0.114, y ≈ -0.102`)
  6. Slalom UP (+X) past `w_baffle_bot`'s right tip (`x ≈ -0.057, y ≈ -0.102`)
  7. Turn LEFT (+Y) under `w_baffle_mid` (`x ≈ -0.057, y ≈ -0.011`)
  8. Roll UP (+X) past `w_baffle_mid`'s left tip (`x ≈ +0.001, y ≈ -0.011`)
  9. Turn RIGHT (-Y) under `w_baffle_top` (`x ≈ +0.001, y ≈ -0.099`)
 10. Roll UP (+X) past `w_baffle_top`'s right tip into the upper corridor (`x ≈ +0.116, y ≈ -0.099`)
 11. Roll LEFT (+Y) along `w_top_outer` straight into the Goal Pocket on the top blue tape (`x ≈ +0.116, y ≈ +0.053`)!
"""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.tray_ball.env import (
    BallInitSpec,
    TrayBallWorldSpec,
    TrayObstacleSpec,
    TraySafetyLimits,
)
from robotdev.tray_ball.rig_spec import PropSpec

# Light basswood/balsa dowel color & blue painter's tape color matched to real D435 photo
REAL_MAZE_WALL_COLOR: tuple[float, float, float] = (0.88, 0.85, 0.76)
REAL_MAZE_BLUE_TAPE_COLOR: tuple[float, float, float] = (0.04, 0.36, 0.76)
REAL_MAZE_WALL_HALF_Z: float = 0.0080  # 16 mm tall square dowels


def _wall_box(name: str, x0: float, x1: float, y0: float, y1: float) -> TrayObstacleSpec:
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * abs(x1 - x0), 0.5 * abs(y1 - y0)
    return TrayObstacleSpec(
        name=name,
        shape="box",
        local_xy=(round(cx, 5), round(cy, 5)),
        size=(round(hx, 5), round(hy, 5), REAL_MAZE_WALL_HALF_Z),
        color=REAL_MAZE_WALL_COLOR,
        visual_only=False,
    )


def _blue_tape(name: str, x0: float, x1: float, y0: float, y1: float) -> TrayObstacleSpec:
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * abs(x1 - x0), 0.5 * abs(y1 - y0)
    return TrayObstacleSpec(
        name=name,
        shape="box",
        local_xy=(round(cx, 5), round(cy, 5)),
        size=(round(hx, 5), round(hy, 5), 0.0003),
        color=REAL_MAZE_BLUE_TAPE_COLOR,
        visual_only=True,
    )


# Exact 10 physical wooden-dowel walls (12 mm wide x 16 mm tall; every corridor & turn has 46-74 mm clear width
# so our 42.7 mm orange golf ball rolls cleanly through all 9 turns without pinching!)
REAL_MAZE_WALLS: tuple[TrayObstacleSpec, ...] = (
    # 1. Top outer rim (along forward +X edge)
    _wall_box("w_top_outer", 0.140, 0.152, -0.148, 0.150),
    # 2. Left outer rim (along +Y edge; Col 1 clear width = 138 - 91 = 47.0 mm)
    _wall_box("w_left_outer", -0.138, 0.140, 0.138, 0.150),
    # 3. Right outer rim (along -Y edge)
    _wall_box("w_right_outer", -0.136, 0.140, -0.148, -0.136),
    # 4. Column 1 divider (bottom up to +34 mm -> Gap 1 to w_goal_bottom = 82 - 34 = 48.0 mm)
    _wall_box("w_col1_div", -0.136, 0.034, 0.079, 0.091),
    # 5. Center vertical spine (Col 2 width = 79 - 31 = 48.0 mm; bottom U-turn = -92 to -139.7 = 47.7 mm)
    _wall_box("w_center_vert", -0.092, 0.082, 0.019, 0.031),
    # 6. Top goal pocket left wall (connects w_goal_bottom to w_top_outer)
    _wall_box("w_goal_left", 0.082, 0.140, 0.079, 0.091),
    # 7. Top goal pocket bottom shelf (Goal pocket height = 140 - 94 = 46.0 mm)
    _wall_box("w_goal_bottom", 0.082, 0.094, -0.022, 0.091),
    # 8. Right-bay top baffle (attached to center spine; gap above = 82 - 36 = 46.0 mm; right gap = 74.0 mm)
    _wall_box("w_baffle_top", 0.024, 0.036, -0.062, 0.025),
    # 9. Right-bay middle baffle (attached to right rim; gap above = 24 - (-22) = 46.0 mm; left gap = 61.0 mm)
    _wall_box("w_baffle_mid", -0.034, -0.022, -0.138, -0.042),
    # 10. Right-bay bottom baffle (attached to center spine; gap above = -34 - (-80) = 46.0 mm; right gap = 68.0 mm)
    _wall_box("w_baffle_bot", -0.092, -0.080, -0.068, 0.025),
)

# Exact blue painter's tape start & goal markers (zero-collision visual decals on tray top surface)
REAL_MAZE_BLUE_TAPES: tuple[TrayObstacleSpec, ...] = (
    _blue_tape("blue_tape_start", -0.135, -0.095, 0.098, 0.128),
    _blue_tape("blue_tape_goal", 0.100, 0.130, 0.032, 0.072),
)

REAL_MAZE_ALL_SHAPES: tuple[TrayObstacleSpec, ...] = REAL_MAZE_WALLS + REAL_MAZE_BLUE_TAPES

REAL_MAZE_START_XY: tuple[float, float] = (-0.114, 0.114)
REAL_MAZE_GOAL_XY: tuple[float, float] = (0.116, 0.052)

# Ordered centerline waypoints from bottom-left blue tape -> top blue tape goal pocket
# (~6-8 cm spacing along long straightaways keeps approach speed gentle before turns & the rimless bottom edge!)
REAL_MAZE_WAYPOINTS: tuple[tuple[float, float], ...] = (
    (-0.030, 0.114),  # 0: mid Col 1
    (0.058, 0.114),   # 1: top of Col 1 (above w_col1_div)
    (0.058, 0.055),   # 2: enter top of Col 2
    (-0.025, 0.055),  # 3: mid Col 2 (controlled descent)
    (-0.088, 0.055),  # 4: brake station before rimless bottom U-turn
    (-0.114, 0.055),  # 5: bottom of Col 2 U-turn corner
    (-0.114, -0.030), # 6: cross right under w_center_vert & w_baffle_bot
    (-0.114, -0.102), # 7: bottom-right corner before baffle 1
    (-0.057, -0.102), # 8: turn up around w_baffle_bot right tip
    (-0.057, -0.011), # 9: cross left under w_baffle_mid
    (0.001, -0.011),  # 10: turn up around w_baffle_mid left tip
    (0.001, -0.099),  # 11: cross right under w_baffle_top
    (0.060, -0.099),  # 12: pass up around w_baffle_top right tip
    (0.116, -0.099),  # 13: enter top horizontal corridor along w_top_outer
    (0.116, -0.020),  # 14: approach goal pocket along top rim
    (0.116, 0.052),   # 15: park cleanly on top blue tape inside Goal Pocket!
)

# Exact new-room calibrated physical 14" x 11" PropSpec for real-to-sim-to-real transfer
REAL_MAZE_PROP_SPEC = PropSpec(
    tray_depth_x=0.2794,
    tray_width_y=0.3556,
    tray_thickness_z=0.005,
    tray_mass_kg=0.18,  # foamboard (0.12 kg) + 10 basswood dowels (~0.06 kg)
    ball_radius_m=0.02135,
    ball_mass_kg=0.045,
    grasp_span_override_m=0.342,
    grasp_x_local=0.10,
    tray_nominal_center=(0.22, 0.0, 0.22),
    arm_spacing_m=0.5904,
    overhead_cam_pos=(0.0314, 0.0389, 0.6834),
    overhead_cam_quat_wxyz=(0.1106, -0.6902, 0.7007, -0.1430),
)


def build_real_blue_tape_maze(seeds: list[int]) -> list[TrayBallWorldSpec]:
    """Build deterministic worlds for the exact real-to-sim 14" x 11" blue-tape wooden maze."""
    out: list[TrayBallWorldSpec] = []
    for s in seeds:
        rng = np.random.default_rng(s)
        # Small realistic placement variation inside the bottom-left blue tape start zone
        sx = REAL_MAZE_START_XY[0] + float(rng.uniform(-0.006, 0.010))
        sy = REAL_MAZE_START_XY[1] + float(rng.uniform(-0.0015, 0.0015))
        drag = float(rng.uniform(0.004, 0.022))
        out.append(
            TrayBallWorldSpec(
                seed=s,
                balls=(
                    BallInitSpec(
                        name="ball",
                        local_xy=(sx, sy),
                        init_vel_xy=(0.0, 0.0),
                        mass_kg=0.045,
                        radius=0.02135,
                        rolling_drag=drag,
                    ),
                ),
                goal={
                    "type": "real_blue_tape_maze",
                    "start_xy": [REAL_MAZE_START_XY[0], REAL_MAZE_START_XY[1]],
                    "target_xy": [REAL_MAZE_GOAL_XY[0], REAL_MAZE_GOAL_XY[1]],
                    "target_radius_m": 0.028,
                    "waypoints": [[float(wx), float(wy)] for wx, wy in REAL_MAZE_WAYPOINTS],
                },
                tray_center=(0.22, 0.0, 0.22),
                tray_mass_kg=0.18,
                tray_color=(0.26, 0.28, 0.29),
                table_color=(0.52, 0.40, 0.29),
                obstacles=REAL_MAZE_ALL_SHAPES,
                arm_kp_override=(80.0, 120.0, 120.0, 45.0, 30.0, 30.0),
                arm_kd_override=(6.0, 9.0, 9.0, 3.0, 1.8, 1.8),
                metadata={
                    "maze_corridor_width_mm": 46.0,
                    "num_waypoints": len(REAL_MAZE_WAYPOINTS),
                },
            )
        )
    return out


def eval_real_blue_tape_maze(
    obs_list: list[dict[str, Any]],
    specs: list[TrayBallWorldSpec],
    extra: dict[str, Any],
) -> tuple[list[bool], list[dict[str, Any]]]:
    """Strict physical grading: ball never drops off rimless bottom edge and reaches top blue-tape goal pocket."""
    ever_dropped = extra["ever_dropped"]
    tracker = extra["tracker"]
    total_steps = max(1, int(tracker["total_steps"]))
    passed: list[bool] = []
    metrics: list[dict[str, Any]] = []
    for w, (obs, spec) in enumerate(zip(obs_list, specs, strict=True)):
        ball = obs["objects"]["ball"]
        bl = ball["local_pos"]
        bv = ball["local_vel"]
        tgt = spec.goal["target_xy"]
        err = float(np.hypot(float(bl[0]) - float(tgt[0]), float(bl[1]) - float(tgt[1])))
        spd = float(np.hypot(float(bv[0]), float(bv[1])))
        on_frac = float(tracker["ball_on_tray_steps"][w]) / total_steps
        at_frac = float(tracker["at_target_steps"][w]) / total_steps
        in_goal_pocket = bool(float(bl[0]) >= 0.094 and 0.020 <= float(bl[1]) <= 0.080)

        reason: str | None = None
        if bool(ever_dropped[w]) or not bool(ball["on_tray"]):
            reason = f"BALL_DROPPED_OFF_TRAY(on_frac={on_frac:.2f})"
        elif not (err <= 0.032 or in_goal_pocket):
            reason = f"GOAL_NOT_REACHED(xy_err={err:.3f}m, ball_xy=({float(bl[0]):+.3f},{float(bl[1]):+.3f}))"
        elif spd > 0.22:
            reason = f"BALL_TOO_FAST_AT_GOAL(speed={spd:.3f}m/s)"

        passed.append(reason is None)
        metrics.append(
            {
                "seed": spec.seed,
                "xy_err_m": round(err, 4),
                "ball_speed_mps": round(spd, 4),
                "on_tray_frac": round(on_frac, 4),
                "at_target_frac": round(at_frac, 4),
                "in_goal_pocket": in_goal_pocket,
                "failure_reason": reason,
            }
        )
    return passed, metrics


REAL_MAZE_SAFETY_LIMITS = TraySafetyLimits(
    max_tearing_drift_m=0.028,
    max_tray_ang_acc_rad_s2=85.0,
    max_tray_tilt_deg=28.0,
    max_contact_force_n=120.0,
    max_joint_force_n=220.0,
    max_ball_speed_mps=2.2,
)
