# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Fast, pure-NumPy System-1 robot kinematics and control API for Bimanual i2rt YAM arms.

Designed for real-time (< 5 ms/step) closed-loop bimanual policies running at 50-100 Hz.
All kinematic constants match the MIT-licensed ``google-deepmind/mujoco_menagerie/i2rt_yam/yam.xml``
articulation loaded by Newton 1.8.
"""

from __future__ import annotations

import numpy as np

from robotdev.sim.robot_api import orientation_error, quat_to_rot, rot_to_quat

# Official i2rt YAM 6-DOF arm + 2-finger parallel-jaw gripper limits (radians / meters).
YAM_ARM_LOWER = np.array([-2.61799, 0.0, 0.0, -1.5708, -1.5708, -2.0944], dtype=np.float64)
YAM_ARM_UPPER = np.array([3.05433, 3.66519, 3.66519, 1.5708, 1.5708, 2.0944], dtype=np.float64)
YAM_LEFT_FINGER_RANGE = (-0.00205, 0.037524)
YAM_RIGHT_FINGER_RANGE = (-0.037524, 0.00205)

YAM_JOINT_LOWER = np.concatenate([YAM_ARM_LOWER, [YAM_LEFT_FINGER_RANGE[0], YAM_RIGHT_FINGER_RANGE[0]]])
YAM_JOINT_UPPER = np.concatenate([YAM_ARM_UPPER, [YAM_LEFT_FINGER_RANGE[1], YAM_RIGHT_FINGER_RANGE[1]]])
YAM_VEL_LIMIT = np.array([3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 0.25, 0.25], dtype=np.float64)

# Bimanual tabletop base positions (left arm at +Y, right arm at -Y, both facing +X).
YAM_LEFT_BASE_POS = np.array([0.0, 0.26, 0.0], dtype=np.float64)
YAM_RIGHT_BASE_POS = np.array([0.0, -0.26, 0.0], dtype=np.float64)

# Ready tabletop posture for each YAM arm (j1..j6, left_finger, right_finger).
YAM_HOME_Q = np.array([0.0, 1.05, 1.25, -0.50, 0.0, 0.0, 0.037, -0.037], dtype=np.float64)

# Canonical link_6 orientations (xyzw):
# - YAM_FORWARD_EE_QUAT: gripper approach (+Z_l6) along +X, jaw opening (+X_l6) along +Y.
# - YAM_DOWNWARD_Y_EE_QUAT: gripper approach (+Z_l6) straight down (-Z), jaw opening (+X_l6) along +Y.
# - YAM_DOWNWARD_X_EE_QUAT: gripper approach (+Z_l6) straight down (-Z), jaw opening (+X_l6) along +X.
YAM_FORWARD_EE_QUAT = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
YAM_DOWNWARD_Y_EE_QUAT = np.array([0.70710678, 0.70710678, 0.0, 0.0], dtype=np.float64)
YAM_DOWNWARD_X_EE_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

# Midpoint between the two flat rubber finger pads in link_6 local coordinates (verified vs yam.xml).
YAM_TCP_IN_LINK6 = np.array([0.0, -0.044, 0.1065], dtype=np.float64)

# Exact joint_X_p transforms for joints 1..6 from i2rt_yam/yam.xml (p_xyz, q_xyzw); all joint axes are local +Z.
_YAM_JOINT_SPECS: tuple[tuple[tuple[float, float, float], tuple[float, float, float, float]], ...] = (
    ((0.0, 0.0, 0.06310000270605087), (0.0, 0.0, 0.7071067690849304, 0.7071067690849304)),
    ((2.4999997549457476e-05, -0.019999999552965164, 0.04089999943971634), (0.5, 0.5, 0.5, 0.5)),
    ((0.2639999985694885, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ((-0.24500000476837158, -0.06000000238418579, 0.0), (0.0, 0.0, 0.0, 1.0)),
    ((-0.07400000095367432, -0.03949998319149017, 2.498924732208252e-05), (-0.5, 0.5, 0.5, 0.5)),
    ((-7.450580596923828e-09, 0.03529999405145645, 0.03949999809265137), (-0.7071067094802856, 0.0, 0.0, 0.7071067094802856)),
)
_YAM_STATIC_P = [np.array(p, dtype=np.float64) for p, _ in _YAM_JOINT_SPECS]
_YAM_STATIC_R = [quat_to_rot(np.array(q, dtype=np.float64)) for _, q in _YAM_JOINT_SPECS]


def _rot_z(theta: float) -> np.ndarray:
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _yam_chain(
    q: np.ndarray,
    base_pos: np.ndarray,
    *,
    tcp_offset: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Compute world-local TCP position, link_6 rotation, and 6 joint origins/axes."""
    p = np.asarray(base_pos, dtype=np.float64).copy()
    R = np.eye(3, dtype=np.float64)
    origins: list[np.ndarray] = []
    axes: list[np.ndarray] = []
    for i in range(6):
        p = p + R @ _YAM_STATIC_P[i]
        R = R @ _YAM_STATIC_R[i]
        origins.append(p.copy())
        axes.append(R[:, 2].copy())
        R = R @ _rot_z(float(q[i]))
    off = YAM_TCP_IN_LINK6 if tcp_offset is None else np.asarray(tcp_offset, dtype=np.float64)
    tcp_pos = p + R @ off
    return tcp_pos, R, origins, axes


def yam_fk(
    q: np.ndarray,
    base_pos: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    tcp_offset: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical forward kinematics for one YAM arm.

    Returns ``(tcp_pos[3], ee_quat_xyzw[4])`` where ``tcp_pos`` is the exact midpoint between
    the left and right finger pads and ``ee_quat_xyzw`` is the ``link_6`` orientation.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    pos, R, _, _ = _yam_chain(q_arr, np.asarray(base_pos, dtype=np.float64), tcp_offset=tcp_offset)
    return pos, rot_to_quat(R)


def yam_jacobian(
    q: np.ndarray,
    base_pos: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    tcp_offset: np.ndarray | None = None,
) -> np.ndarray:
    """Analytical 6x6 geometric Jacobian mapping joint velocities to TCP ``[v_xyz, w_xyz]``."""
    q_arr = np.asarray(q, dtype=np.float64)
    pos, _, origins, axes = _yam_chain(q_arr, np.asarray(base_pos, dtype=np.float64), tcp_offset=tcp_offset)
    J = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        z = axes[i]
        J[:3, i] = np.cross(z, pos - origins[i])
        J[3:, i] = z
    return J


def yam_ik_step(
    q: np.ndarray,
    target_pos: np.ndarray,
    target_quat: np.ndarray | None = None,
    *,
    base_pos: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    tcp_offset: np.ndarray | None = None,
    pos_gain: float = 1.0,
    rot_gain: float = 0.7,
    damping: float = 0.05,
    max_step_rad: float = 0.18,
    nullspace_q: np.ndarray | None = None,
    nullspace_gain: float = 0.05,
) -> np.ndarray:
    """Single real-time damped-least-squares IK step for one 6-DOF YAM arm (~0.08 ms)."""
    q_arm = np.asarray(q[:6], dtype=np.float64).copy()
    bp = np.asarray(base_pos, dtype=np.float64)
    pos, R, origins, axes = _yam_chain(q_arm, bp, tcp_offset=tcp_offset)

    pos_err = pos_gain * (np.asarray(target_pos, dtype=np.float64) - pos)

    if target_quat is not None:
        R_tgt = quat_to_rot(np.asarray(target_quat, dtype=np.float64))
        rot_err = rot_gain * orientation_error(R, R_tgt)
        err = np.concatenate([pos_err, rot_err])
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            z = axes[i]
            J[:3, i] = np.cross(z, pos - origins[i])
            J[3:, i] = z
        jjt = J @ J.T + (damping * damping) * np.eye(6)
        dq = J.T @ np.linalg.solve(jjt, err)
    else:
        J = np.zeros((3, 6), dtype=np.float64)
        for i in range(6):
            J[:3, i] = np.cross(axes[i], pos - origins[i])
        jjt = J @ J.T + (damping * damping) * np.eye(3)
        dq = J.T @ np.linalg.solve(jjt, pos_err)
        if nullspace_q is not None and nullspace_gain > 0.0:
            J_pinv = J.T @ np.linalg.inv(jjt)
            N = np.eye(6) - J_pinv @ J
            dq = dq + N @ (nullspace_gain * (np.asarray(nullspace_q[:6], dtype=np.float64) - q_arm))

    step_norm = float(np.linalg.norm(dq))
    if step_norm > max_step_rad:
        dq *= max_step_rad / step_norm

    return np.clip(q_arm + dq, YAM_ARM_LOWER, YAM_ARM_UPPER)


def make_yam_arm_action(q_arm: np.ndarray, gripper: float) -> np.ndarray:
    """Build a valid 8-DOF YAM arm joint target from 6 arm joints and normalized gripper in [0=closed, 1=open]."""
    g = float(np.clip(gripper, 0.0, 1.0))
    lf = g * YAM_LEFT_FINGER_RANGE[1]
    rf = -lf
    out = np.empty(8, dtype=np.float64)
    out[:6] = np.clip(np.asarray(q_arm[:6], dtype=np.float64), YAM_ARM_LOWER, YAM_ARM_UPPER)
    out[6] = np.clip(lf, YAM_LEFT_FINGER_RANGE[0], YAM_LEFT_FINGER_RANGE[1])
    out[7] = np.clip(rf, YAM_RIGHT_FINGER_RANGE[0], YAM_RIGHT_FINGER_RANGE[1])
    return out


def make_bimanual_yam_action(
    left_q_arm: np.ndarray,
    left_gripper: float,
    right_q_arm: np.ndarray,
    right_gripper: float,
) -> np.ndarray:
    """Concatenate left (8-DOF) and right (8-DOF) YAM targets into a 16-DOF bimanual action vector."""
    return np.concatenate(
        [
            make_yam_arm_action(left_q_arm, left_gripper),
            make_yam_arm_action(right_q_arm, right_gripper),
        ]
    )


__all__ = [
    "YAM_ARM_LOWER",
    "YAM_ARM_UPPER",
    "YAM_DOWNWARD_X_EE_QUAT",
    "YAM_DOWNWARD_Y_EE_QUAT",
    "YAM_FORWARD_EE_QUAT",
    "YAM_HOME_Q",
    "YAM_JOINT_LOWER",
    "YAM_JOINT_UPPER",
    "YAM_LEFT_BASE_POS",
    "YAM_RIGHT_BASE_POS",
    "YAM_TCP_IN_LINK6",
    "YAM_VEL_LIMIT",
    "make_bimanual_yam_action",
    "make_yam_arm_action",
    "orientation_error",
    "quat_to_rot",
    "rot_to_quat",
    "yam_fk",
    "yam_ik_step",
    "yam_jacobian",
]
