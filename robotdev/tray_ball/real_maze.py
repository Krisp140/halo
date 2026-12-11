# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Real-to-Sim-to-Real 14" x 11" Wooden-Dowel Blue-Tape Maze asset & Markovian spatial-carrot scenario.

Extracted via homography rectification directly from the calibrated overhead RealSense D435
photograph of the physical foamboard + square basswood dowel maze held by our physical
bimanual I2RT YAM (`linear_4310`) rig.

Coordinate convention (tray local frame, 14.0" = 0.3556 m Y wide x 11.0" = 0.2794 m X deep):
  +X = forward (top of overhead image, toward gripper clamping line `grasp_x_local = +0.10 m`)
  +Y = left    (left side of overhead image, toward Left YAM arm)
  -Y = right   (right side of overhead image, toward Right YAM arm)
  -X = rear    (bottom of overhead image, rimless open edge!)

Continuous Markovian spatial-carrot target feed (`hook_real_blue_tape_maze`):
  Every tick, project the ball's `(x, y)` onto the nearest wall-unobstructed segment of
  `REAL_MAZE_POLYLINE` to get arc length `s`, compute a smooth lookahead target
  `polyline(min(s + L_lead(s), L))` (`L_lead = 0.060 m` nominal for crisp ~7-9 deg breakaway
  tilt even from `v = 0`, gently tapering to `0.042 m` approaching the open bottom U-turn so
  downward momentum brakes cleanly before turning right), and write BOTH
  `goal["target_xy"] = target` and `goal["waypoints"] = [target]` so the verbatim Nemotron
  `RFT + White Circle` teacher runs 100% statelessly with zero hidden `waypoint_idx` state!
"""

from __future__ import annotations

from typing import Any

import numpy as np

from robotdev.tray_ball.env import (
    BallInitSpec,
    TrayBallSteelEnv,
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


# Exact 10 physical wooden-dowel walls (~11-12 mm wide x 16 mm tall; every corridor & turn has 45-74 mm
# clear width so the 42.7 mm orange golf ball rolls cleanly through all 9 turns without pinching, and the
# bottom hairpin clears `w_center_vert` / `w_baffle_bot` at x = -0.106 m with 3.4 cm safe margin above
# the rimless -0.1397 m bottom edge!).
REAL_MAZE_WALLS: tuple[TrayObstacleSpec, ...] = (
    # 1. Top outer rim (along forward +X edge)
    _wall_box("w_top_outer", 0.141, 0.153, -0.148, 0.150),
    # 2. Left outer rim (along +Y edge; Col 1 clear width = 138 - 91 = 47.0 mm)
    _wall_box("w_left_outer", -0.138, 0.141, 0.138, 0.150),
    # 3. Right outer rim (along -Y edge)
    _wall_box("w_right_outer", -0.136, 0.141, -0.148, -0.136),
    # 4. Column 1 divider (bottom up to +36 mm -> Gap 1 to w_goal_bottom = 84.5 - 36 = 48.5 mm)
    _wall_box("w_col1_div", -0.136, 0.036, 0.079, 0.091),
    # 5. Center vertical spine (Col 2 width = 79 - 31 = 48.0 mm; ends at -83.5 mm -> hairpin at x = -106 mm!)
    _wall_box("w_center_vert", -0.0835, 0.0845, 0.019, 0.031),
    # 6. Top goal pocket left wall (connects w_goal_bottom to w_top_outer)
    _wall_box("w_goal_left", 0.0845, 0.141, 0.079, 0.091),
    # 7. Top goal pocket bottom shelf (Goal pocket height = 141 - 95.5 = 45.5 mm)
    _wall_box("w_goal_bottom", 0.0845, 0.0955, -0.022, 0.091),
    # 8. Right-bay top baffle (attached to center spine; gap above = 84.5 - 39.5 = 45.0 mm; right gap = 74.0 mm)
    _wall_box("w_baffle_top", 0.0285, 0.0395, -0.062, 0.025),
    # 9. Right-bay middle baffle (attached to right rim; gap above = 28.5 - (-16.5) = 45.0 mm; left gap = 61.0 mm)
    _wall_box("w_baffle_mid", -0.0275, -0.0165, -0.138, -0.042),
    # 10. Right-bay bottom baffle (attached to center spine; gap above = -27.5 - (-72.5) = 45.0 mm; right gap = 68.0 mm)
    _wall_box("w_baffle_bot", -0.0835, -0.0725, -0.068, 0.025),
)

# Exact blue painter's tape start & goal markers (zero-collision visual decals on tray top surface)
REAL_MAZE_BLUE_TAPES: tuple[TrayObstacleSpec, ...] = (
    _blue_tape("blue_tape_start", -0.135, -0.095, 0.098, 0.128),
    _blue_tape("blue_tape_goal", 0.102, 0.132, 0.032, 0.072),
)

REAL_MAZE_ALL_SHAPES: tuple[TrayObstacleSpec, ...] = REAL_MAZE_WALLS + REAL_MAZE_BLUE_TAPES

REAL_MAZE_START_XY: tuple[float, float] = (-0.114, 0.114)
REAL_MAZE_GOAL_XY: tuple[float, float] = (0.118, 0.052)

# Ordered maze centerline polyline vertices (11 straight corridor segments from bottom-left blue tape -> top blue tape).
# Bottom hairpin sits cleanly at x = -0.106 m (+8 mm higher than v1 -> 3.4 cm safe margin from rimless -0.1397 m edge!).
REAL_MAZE_POLYLINE: tuple[tuple[float, float], ...] = (
    (-0.114, 0.114),   # 0: Start (bottom-left blue tape, Col 1)
    (0.060, 0.114),    # 1: Top of Col 1 (above w_col1_div)
    (0.060, 0.055),    # 2: Enter top of Col 2
    (-0.106, 0.055),   # 3: Bottom hairpin corner of Col 2 (+8 mm safer above rimless bottom edge!)
    (-0.106, -0.102),  # 4: Cross right under w_center_vert & w_baffle_bot
    (-0.050, -0.102),  # 5: Turn up around w_baffle_bot right tip
    (-0.050, -0.011),  # 6: Cross left under w_baffle_mid
    (0.006, -0.011),   # 7: Turn up around w_baffle_mid left tip
    (0.006, -0.099),   # 8: Cross right under w_baffle_top
    (0.062, -0.099),   # 9: Pass up around w_baffle_top right tip
    (0.118, -0.099),   # 10: Enter top horizontal corridor along w_top_outer
    (0.118, 0.052),    # 11: Goal (top blue tape inside Goal Pocket!)
)

# Public alias kept for backwards compatibility & unit tests
REAL_MAZE_WAYPOINTS: tuple[tuple[float, float], ...] = REAL_MAZE_POLYLINE[1:]

# Precompute polyline segment arrays & cumulative arc lengths
_POLY_PTS = np.asarray(REAL_MAZE_POLYLINE, dtype=np.float64)
_POLY_DIFFS = _POLY_PTS[1:] - _POLY_PTS[:-1]
_POLY_SEG_LENS = np.linalg.norm(_POLY_DIFFS, axis=1)
_POLY_CUM_S = np.concatenate([[0.0], np.cumsum(_POLY_SEG_LENS)])
REAL_MAZE_TOTAL_LENGTH_M: float = float(_POLY_CUM_S[-1])

# Arc-length indices for Col 2 descent approaching the open bottom edge (vertex 2 -> vertex 3)
_S_COL2_TOP: float = float(_POLY_CUM_S[2])
_S_BOTTOM_HAIRPIN_CORNER: float = float(_POLY_CUM_S[3])
_S_BOTTOM_HAIRPIN_END: float = float(_POLY_CUM_S[4])

# Spatial-carrot lookahead parameters
REAL_MAZE_CARROT_LEAD_NOMINAL_M: float = 0.060  # crisp ~7-9 deg breakaway tilt anywhere in maze
REAL_MAZE_CARROT_LEAD_BOTTOM_M: float = 0.042   # gentler approach approaching open bottom edge

# Wall AABBs (x0, x1, y0, y1) for corridor-aware line-of-sight projection
_WALL_AABBS: tuple[tuple[float, float, float, float], ...] = tuple(
    (
        float(w.local_xy[0] - w.size[0]),
        float(w.local_xy[0] + w.size[0]),
        float(w.local_xy[1] - w.size[1]),
        float(w.local_xy[1] + w.size[1]),
    )
    for w in REAL_MAZE_WALLS
)

# Ball-radius-inflated wall AABBs (r_eff = 18.5 mm, just under 21.35 mm ball radius) so the spatial
# carrot NEVER wraps around a 90-degree wooden dowel corner before the ball physically clears the tip!
_WALL_INFLATE_M: float = 0.0185
_WALL_AABBS_INFLATED: tuple[tuple[float, float, float, float], ...] = tuple(
    (x0 - _WALL_INFLATE_M, x1 + _WALL_INFLATE_M, y0 - _WALL_INFLATE_M, y1 + _WALL_INFLATE_M)
    for x0, x1, y0, y1 in _WALL_AABBS
)

# Unit direction vectors along each of the 11 straight polyline segments
_POLY_UNIT_DIRS = _POLY_DIFFS / np.maximum(_POLY_SEG_LENS[:, None], 1e-9)


def _segment_intersects_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> bool:
    """Exact 2D slab-method intersection test between segment p0->p1 and axis-aligned wall box."""
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    t_min, t_max = 0.0, 1.0
    for origin, delta, lo, hi in (
        (float(p0[0]), dx, x0, x1),
        (float(p0[1]), dy, y0, y1),
    ):
        if abs(delta) < 1e-12:
            if origin < lo or origin > hi:
                return False
        else:
            inv_d = 1.0 / delta
            t1 = (lo - origin) * inv_d
            t2 = (hi - origin) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def _line_of_sight_clear(p0: np.ndarray, p1: np.ndarray) -> bool:
    """Return True iff segment p0->p1 does not cross any of the 10 solid wooden maze walls."""
    for x0, x1, y0, y1 in _WALL_AABBS:
        if _segment_intersects_aabb(p0, p1, x0, x1, y0, y1):
            return False
    return True


def _inflated_los_clear(p0: np.ndarray, p1: np.ndarray) -> bool:
    """Return True iff segment p0->p1 clears all 10 walls inflated by ball-clearance radius."""
    for x0, x1, y0, y1 in _WALL_AABBS_INFLATED:
        if _segment_intersects_aabb(p0, p1, x0, x1, y0, y1):
            return False
    return True


def sample_maze_polyline(s: float) -> tuple[float, float]:
    """Evaluate the maze centerline polyline at arc length `s` in [0, REAL_MAZE_TOTAL_LENGTH_M]."""
    s_clamped = float(np.clip(s, 0.0, REAL_MAZE_TOTAL_LENGTH_M))
    idx = int(np.searchsorted(_POLY_CUM_S, s_clamped, side="right")) - 1
    idx = max(0, min(idx, len(_POLY_SEG_LENS) - 1))
    seg_len = float(_POLY_SEG_LENS[idx])
    alpha = (s_clamped - float(_POLY_CUM_S[idx])) / max(seg_len, 1e-9)
    p = _POLY_PTS[idx] + alpha * _POLY_DIFFS[idx]
    return float(p[0]), float(p[1])


def project_ball_to_maze_polyline(ball_xy: tuple[float, float] | np.ndarray) -> tuple[float, int, float]:
    """Corridor-aware projection of ball `(x, y)` onto `REAL_MAZE_POLYLINE` (never cuts through walls!).

    Returns `(arc_length_s, segment_idx, perp_distance_m)`.
    """
    p = np.asarray(ball_xy[:2], dtype=np.float64)
    best_clear: tuple[float, float, int] | None = None
    best_any: tuple[float, float, int] | None = None
    for i in range(len(_POLY_SEG_LENS)):
        a = _POLY_PTS[i]
        ab = _POLY_DIFFS[i]
        len2 = float(ab[0] * ab[0] + ab[1] * ab[1])
        t = float(np.clip(np.dot(p - a, ab) / max(len2, 1e-12), 0.0, 1.0))
        proj = a + t * ab
        dist = float(np.hypot(p[0] - proj[0], p[1] - proj[1]))
        s_val = float(_POLY_CUM_S[i] + t * _POLY_SEG_LENS[i])
        cand = (dist, s_val, i)
        if best_any is None or dist < best_any[0]:
            best_any = cand
        if _line_of_sight_clear(p, proj):
            if best_clear is None or dist < best_clear[0]:
                best_clear = cand
    chosen = best_clear if best_clear is not None else best_any
    assert chosen is not None
    return chosen[1], chosen[2], chosen[0]


def compute_maze_spatial_carrot(ball_xy: tuple[float, float] | np.ndarray) -> tuple[float, float]:
    """Wall-safe Markovian spatial-carrot target with zero corner-cutting and open-bottom braking."""
    p = np.asarray(ball_xy[:2], dtype=np.float64)
    s, seg_idx, _ = project_ball_to_maze_polyline(p)
    # Use gentler lookahead (~4.2 cm) while descending the lower half of Col 2 toward the rimless bottom edge,
    # gentle goal-pocket entry taper on the final 11 cm, and full ~6.0 cm lookahead everywhere else.
    brake_start = _S_COL2_TOP + 0.055
    rem_goal = REAL_MAZE_TOTAL_LENGTH_M - s
    if brake_start <= s <= _S_BOTTOM_HAIRPIN_CORNER:
        lead = REAL_MAZE_CARROT_LEAD_BOTTOM_M
    elif _S_BOTTOM_HAIRPIN_CORNER < s < _S_BOTTOM_HAIRPIN_CORNER + 0.035:
        alpha = (s - _S_BOTTOM_HAIRPIN_CORNER) / 0.035
        lead = REAL_MAZE_CARROT_LEAD_BOTTOM_M + alpha * (REAL_MAZE_CARROT_LEAD_NOMINAL_M - REAL_MAZE_CARROT_LEAD_BOTTOM_M)
    elif rem_goal < 0.11:
        # Gentle goal-pocket entry: prevents 12 deg slam & ping-pong rebound off w_goal_left
        lead = min(rem_goal, max(0.022, 0.42 * rem_goal))
    else:
        lead = REAL_MAZE_CARROT_LEAD_NOMINAL_M

    s_target = min(s + lead, REAL_MAZE_TOTAL_LENGTH_M)
    cand = np.asarray(sample_maze_polyline(s_target), dtype=np.float64)

    # Anti-wall-pin guard: never pull diagonally through an inflated wooden dowel wall!
    s_seg_end = float(_POLY_CUM_S[seg_idx + 1])
    if not _inflated_los_clear(p, cand):
        proj = np.asarray(sample_maze_polyline(s), dtype=np.float64)
        if s_target > s_seg_end + 1e-6:
            # Step 1: If the ball HAS cleared the immediate corner tip (LOS clear along the NEXT straight
            # corridor, without wrapping a second corner), turn cleanly into the next corridor!
            next_idx = seg_idx + 1
            if next_idx < len(_POLY_SEG_LENS):
                next_lead = min(lead, float(_POLY_SEG_LENS[next_idx]))
                next_cand = _POLY_PTS[next_idx] + next_lead * _POLY_UNIT_DIRS[next_idx]
                if _inflated_los_clear(p, next_cand):
                    return float(next_cand[0]), float(next_cand[1])

            # Step 2: Otherwise the ball has NOT cleared the dividing wall yet -> keep crisp full lookahead
            # strictly straight ahead along the current corridor axis (zero sideways wall-pinning force!).
            straight = proj + lead * _POLY_UNIT_DIRS[seg_idx]
            if seg_idx == 2:
                # Rimless open bottom edge guard: never pull below x = -0.116 m when descending Col 2
                straight[0] = max(float(straight[0]), -0.116)
            return float(straight[0]), float(straight[1])
        # Same segment but ball wandered off-centerline behind a baffle tip -> pull back onto centerline first
        if float(np.hypot(proj[0] - p[0], proj[1] - p[1])) >= 0.015:
            return float(proj[0]), float(proj[1])

    return float(cand[0]), float(cand[1])


def hook_real_blue_tape_maze(
    env: TrayBallSteelEnv,
    step_idx: int,
    sim_time: float,
    obs_list: list[dict[str, Any]],
    tracker: dict[str, Any],
) -> None:
    """Markovian spatial-carrot step hook: replaces discrete waypoint snaps with continuous polyline lookahead."""
    del step_idx, sim_time, tracker
    for w, obs in enumerate(obs_list):
        bl = obs["objects"]["ball"]["local_pos"]
        cx, cy = compute_maze_spatial_carrot((float(bl[0]), float(bl[1])))
        env.set_world_goal_target_xy(w, (cx, cy))
        env._dynamic_goals[w]["waypoints"] = [[cx, cy]]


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
        drag = float(rng.uniform(0.004, 0.065))
        c0x, c0y = compute_maze_spatial_carrot((sx, sy))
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
                    "waypoints": [[c0x, c0y]],
                },
                tray_center=(0.22, 0.0, 0.22),
                tray_mass_kg=0.18,
                tray_color=(0.26, 0.28, 0.29),
                table_color=(0.52, 0.40, 0.29),
                obstacles=REAL_MAZE_ALL_SHAPES,
                arm_kp_override=(80.0, 120.0, 120.0, 45.0, 30.0, 30.0),
                arm_kd_override=(6.0, 9.0, 9.0, 3.0, 1.8, 1.8),
                metadata={
                    "maze_corridor_width_mm": 45.0,
                    "maze_total_length_m": round(REAL_MAZE_TOTAL_LENGTH_M, 4),
                    "maze_spatial_carrot": True,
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
        in_goal_pocket = bool(float(bl[0]) >= 0.0955 and 0.020 <= float(bl[1]) <= 0.080)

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
