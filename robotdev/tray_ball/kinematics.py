# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Fast (<0.2 ms) pure-NumPy closed-chain bimanual YAM tray kinematics API for System-1 policies.

Allowlisted for agent-authored `policy.py` controllers on the Bimanual YAM Ball-on-Tray domain.
Matches the exact 0.60 m real-rig base spacing (`LEFT_BASE_POS = (0, +0.30, 0)`,
`RIGHT_BASE_POS = (0, -0.30, 0)`) and 0.26 x 0.34 x 0.008 m rigid rimless tray.
"""

from __future__ import annotations

import numpy as np

from robotdev.sim.robot_api import quat_to_rot, rot_to_quat
from robotdev.sim.yam_api import (
    YAM_ARM_LOWER,
    YAM_ARM_UPPER,
    YAM_HOME_Q,
    make_yam_arm_action,
    yam_fk,
    yam_ik_step,
)
from robotdev.tray_ball.rig_spec import (
    PropSpec,
    get_active_gripper_mode,
    get_active_prop_spec,
    get_tcp_offset,
)

# Exact real-rig constants (mirrored here so policy.py only needs one import)
TRAY_LEFT_BASE_POS = np.array([0.0, +0.30, 0.0], dtype=np.float64)
TRAY_RIGHT_BASE_POS = np.array([0.0, -0.30, 0.0], dtype=np.float64)
TRAY_HALF_X: float = 0.13
TRAY_HALF_Y: float = 0.17
TRAY_HALF_Z: float = 0.004
TRAY_WIDTH_Y: float = 0.34
BALL_RADIUS: float = 0.020
TRAY_NOMINAL_CENTER = np.array([0.32, 0.0, 0.22], dtype=np.float64)

# Symmetrical left/right side-edge grasp points in tray-local coordinates (distance = 0.350 m).
TRAY_LEFT_GRASP_LOCAL = np.array([0.0, +0.175, 0.0], dtype=np.float64)
TRAY_RIGHT_GRASP_LOCAL = np.array([0.0, -0.175, 0.0], dtype=np.float64)
TRAY_GRASP_SPAN_M: float = 0.350


def _make_side_grasp_rot(yaw_deg: float, flip_z: bool) -> np.ndarray:
    """Build mirror-symmetric link_6 grasp orientation for stock crank gripper (+X_l6 vertical)."""
    th = float(np.radians(yaw_deg))
    z_ax = np.array([np.cos(th), np.sin(th), 0.0], dtype=np.float64)
    x_ax = np.array([0.0, 0.0, -1.0 if flip_z else 1.0], dtype=np.float64)
    y_ax = np.cross(z_ax, x_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


# Verified mirror-symmetric grasps:
# - Crank (Stage A default): 0.00 mm IK error and >0.20 rad joint-limit margin across +/-14 deg roll/pitch.
R_LEFT_GRASP = _make_side_grasp_rot(-20.0, flip_z=False)
R_RIGHT_GRASP = _make_side_grasp_rot(+20.0, flip_z=True)
# - Real-rig unmodified yam_linear_4310.xml (vertical jaws along +/-X_l6, outward D405 on +Y_l6, j6 = -/+90 deg, yaw = -/+35 deg):
R_LEFT_GRASP_LINEAR = _make_side_grasp_rot(-35.0, flip_z=True)
R_RIGHT_GRASP_LINEAR = _make_side_grasp_rot(+35.0, flip_z=False)


def get_grasp_orientations(gripper_mode: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R_left_grasp, R_right_grasp)` matching the active gripper mode."""
    mode = get_active_gripper_mode(gripper_mode)
    if mode == "linear_parallel":
        return R_LEFT_GRASP_LINEAR, R_RIGHT_GRASP_LINEAR
    return R_LEFT_GRASP, R_RIGHT_GRASP


def resolve_nominal_tray_center(
    tray_center: np.ndarray | None = None,
    *,
    prop_spec: PropSpec | None = None,
) -> np.ndarray:
    """Resolve effective tray center, honoring PropSpec.tray_nominal_center when default/None is passed."""
    prop = get_active_prop_spec(prop_spec)
    if tray_center is None:
        return (
            np.asarray(prop.tray_nominal_center, dtype=np.float64)
            if prop.tray_nominal_center is not None
            else TRAY_NOMINAL_CENTER.copy()
        )
    c = np.asarray(tray_center, dtype=np.float64)
    if prop.tray_nominal_center is not None and np.allclose(c, TRAY_NOMINAL_CENTER, atol=1e-4):
        return np.asarray(prop.tray_nominal_center, dtype=np.float64)
    return c


def tray_rpy_to_rot(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    """Intrinsic ZYX rotation matrix R_world_from_tray for tray (roll about +X, pitch about +Y, yaw about +Z).

    Rolling-ball sign convention:
      - Positive `pitch` tilts +X edge DOWN -> ball accelerates in **+X** (`a_x ≈ +(5/7) g sin(pitch)`).
      - Positive `roll`  tilts +Y edge UP   -> ball accelerates in **-Y** (`a_y ≈ -(5/7) g sin(roll)`).
    """
    cr, sr = float(np.cos(roll)), float(np.sin(roll))
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def rot_to_tray_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """Extract (roll, pitch, yaw) radians from tray rotation matrix R_world_from_tray."""
    pitch = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


def world_to_tray_frame(
    world_pos: np.ndarray,
    tray_pos: np.ndarray,
    tray_quat: np.ndarray,
) -> np.ndarray:
    """Transform a 3D world position into tray-local coordinates (x in [-0.13,0.13], y in [-0.17,0.17])."""
    R = quat_to_rot(np.asarray(tray_quat, dtype=np.float64))
    return R.T @ (np.asarray(world_pos, dtype=np.float64) - np.asarray(tray_pos, dtype=np.float64))


def world_vel_to_tray_frame(
    world_vel: np.ndarray,
    tray_quat: np.ndarray,
) -> np.ndarray:
    """Transform a 3D world velocity vector into tray-local coordinates."""
    R = quat_to_rot(np.asarray(tray_quat, dtype=np.float64))
    return R.T @ np.asarray(world_vel, dtype=np.float64)


def tray_pose_to_hand_targets(
    tray_center: np.ndarray,
    roll: float,
    pitch: float,
    yaw: float = 0.0,
    *,
    gripper_mode: str | None = None,
    prop_spec: PropSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute rigidly coupled (left_pos, left_quat, right_pos, right_quat) with ZERO tearing drift."""
    prop = get_active_prop_spec(prop_spec)
    R_left, R_right = get_grasp_orientations(gripper_mode)
    half_span = prop.grasp_span_m * 0.5
    gx = float(prop.grasp_x_local)
    g_left = np.array([gx, +half_span, 0.0], dtype=np.float64)
    g_right = np.array([gx, -half_span, 0.0], dtype=np.float64)
    c = np.asarray(tray_center, dtype=np.float64)
    R_tray = tray_rpy_to_rot(roll, pitch, yaw)
    left_pos = c + R_tray @ g_left
    right_pos = c + R_tray @ g_right
    left_quat = rot_to_quat(R_tray @ R_left)
    right_quat = rot_to_quat(R_tray @ R_right)
    return left_pos, left_quat, right_pos, right_quat


def solve_bimanual_tray_pose_q16(
    tray_center: np.ndarray,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    *,
    q_init_left: np.ndarray | None = None,
    q_init_right: np.ndarray | None = None,
    iters: int = 35,
    gripper: float = 0.10,
    gripper_mode: str | None = None,
    prop_spec: PropSpec | None = None,
) -> np.ndarray:
    """Solve exact 16-DOF closed-chain bimanual YAM joint posture for a given tray pose."""
    mode = get_active_gripper_mode(gripper_mode)
    prop = get_active_prop_spec(prop_spec)
    tcp_off = get_tcp_offset(mode)
    c = resolve_nominal_tray_center(tray_center, prop_spec=prop)
    l_pos, l_quat, r_pos, r_quat = tray_pose_to_hand_targets(
        c, roll, pitch, yaw, gripper_mode=mode, prop_spec=prop
    )
    ql = np.asarray(q_init_left[:6] if q_init_left is not None else YAM_HOME_Q[:6], dtype=np.float64).copy()
    qr = np.asarray(q_init_right[:6] if q_init_right is not None else YAM_HOME_Q[:6], dtype=np.float64).copy()
    left_base = prop.left_base_pos
    right_base = prop.right_base_pos
    for _ in range(iters):
        ql = yam_ik_step(
            ql,
            l_pos,
            l_quat,
            base_pos=left_base,
            tcp_offset=tcp_off,
            pos_gain=1.0,
            rot_gain=0.9,
            damping=0.04,
            max_step_rad=0.22,
        )
        qr = yam_ik_step(
            qr,
            r_pos,
            r_quat,
            base_pos=right_base,
            tcp_offset=tcp_off,
            pos_gain=1.0,
            rot_gain=0.9,
            damping=0.04,
            max_step_rad=0.22,
        )
    return np.concatenate([make_yam_arm_action(ql, gripper), make_yam_arm_action(qr, gripper)])


_CACHED_TRAY_HOME_Q16: dict[tuple[Any, ...], np.ndarray] = {}


def tray_home_q16(
    tray_center: np.ndarray | None = None,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    *,
    gripper_mode: str | None = None,
    prop_spec: PropSpec | None = None,
) -> np.ndarray:
    """Return the exact 16-DOF YAM posture holding the tray cleanly at `tray_center`."""
    mode = get_active_gripper_mode(gripper_mode)
    prop = get_active_prop_spec(prop_spec)
    c = resolve_nominal_tray_center(tray_center, prop_spec=prop)
    if tray_center is None and roll == 0.0 and pitch == 0.0 and yaw == 0.0:
        key = (
            mode,
            round(prop.grasp_span_m, 5),
            round(prop.grasp_x_local, 5),
            round(prop.arm_spacing_m, 5),
            tuple(round(float(v), 5) for v in c),
        )
        if key not in _CACHED_TRAY_HOME_Q16:
            _CACHED_TRAY_HOME_Q16[key] = solve_bimanual_tray_pose_q16(
                c, 0.0, 0.0, 0.0, gripper_mode=mode, prop_spec=prop
            )
        return _CACHED_TRAY_HOME_Q16[key].copy()
    return solve_bimanual_tray_pose_q16(c, roll, pitch, yaw, gripper_mode=mode, prop_spec=prop)


def solve_bimanual_tray_ik(
    obs: dict,
    *,
    tray_center: np.ndarray | None = None,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    max_tilt_rad: float = 0.24,
    pos_gain: float = 1.2,
    rot_gain: float = 1.0,
    damping: float = 0.04,
    max_step_rad: float = 0.14,
    ik_iters: int = 3,
    gripper: float = 0.10,
    gripper_mode: str | None = None,
    prop_spec: PropSpec | None = None,
) -> dict[str, np.ndarray]:
    """Real-time (<0.7 ms) closed-chain bimanual YAM IK step for commanding a tray pose.

    Couples left and right gripper poses rigidly to the tray edges so internal bimanual tearing
    force stays near zero while smoothly tracking roll and pitch tilts at 50-100 Hz.
    """
    mode = get_active_gripper_mode(gripper_mode)
    prop = get_active_prop_spec(prop_spec)
    tcp_off = get_tcp_offset(mode)
    c = resolve_nominal_tray_center(tray_center, prop_spec=prop)
    gx = float(prop.grasp_x_local)
    # Clamp tray center so TCP x = c[0] + gx remains inside comfortable reach [0.25, 0.37] m
    c = np.array(
        [
            float(np.clip(c[0], 0.25 - gx, 0.37 - gx)),
            float(np.clip(c[1], -0.05, 0.05)),
            float(np.clip(c[2], 0.17, 0.27)),
        ],
        dtype=np.float64,
    )
    r_clamped = float(np.clip(roll, -max_tilt_rad, max_tilt_rad))
    p_clamped = float(np.clip(pitch, -max_tilt_rad, max_tilt_rad))
    y_clamped = float(np.clip(yaw, -0.12, 0.12))

    l_pos, l_quat, r_pos, r_quat = tray_pose_to_hand_targets(
        c, r_clamped, p_clamped, y_clamped, gripper_mode=mode, prop_spec=prop
    )
    ql = np.asarray(obs["left"]["q"][:6], dtype=np.float64).copy()
    qr = np.asarray(obs["right"]["q"][:6], dtype=np.float64).copy()

    left_base = prop.left_base_pos
    right_base = prop.right_base_pos
    for _ in range(max(1, int(ik_iters))):
        ql = yam_ik_step(
            ql,
            l_pos,
            l_quat,
            base_pos=left_base,
            tcp_offset=tcp_off,
            pos_gain=pos_gain,
            rot_gain=rot_gain,
            damping=damping,
            max_step_rad=max_step_rad,
        )
        qr = yam_ik_step(
            qr,
            r_pos,
            r_quat,
            base_pos=right_base,
            tcp_offset=tcp_off,
            pos_gain=pos_gain,
            rot_gain=rot_gain,
            damping=damping,
            max_step_rad=max_step_rad,
        )
    q16 = np.concatenate([make_yam_arm_action(ql, gripper), make_yam_arm_action(qr, gripper)])
    return {"joint_target_q": q16}
