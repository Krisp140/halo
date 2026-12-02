# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Clean, fast (<0.2 ms) System-1 robotics API importable by agent-authored policy.py controllers."""

from __future__ import annotations

import numpy as np

# Franka FR3 (fr3_franka_hand.urdf) home pose and hardware joint limits.
FRANKA_HOME_Q = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.785398, 0.04, 0.04], dtype=np.float64)
FRANKA_JOINT_LOWER = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159, 0.0, 0.0], dtype=np.float64)
FRANKA_JOINT_UPPER = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159, 0.04, 0.04], dtype=np.float64)
FRANKA_VEL_LIMIT = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26, 0.2, 0.2], dtype=np.float64)

# TCP orientation pointing straight down (-Z) with fingers aligned along world Y (quat xyzw).
DOWNWARD_EE_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

# Exact joint-origin transforms from Newton 1.8 fr3_franka_hand.urdf: (parent_p, parent_quat_xyzw).
_SQRT1_2 = 0.7071067811865476
_SIN_PI_8 = 0.3826834323650898
_COS_PI_8 = 0.9238795325112867

_FR3_JOINT_ORIGINS: tuple[tuple[tuple[float, float, float], tuple[float, float, float, float]], ...] = (
    ((0.0, 0.0, 0.333), (0.0, 0.0, 0.0, 1.0)),  # joint1
    ((0.0, 0.0, 0.0), (-_SQRT1_2, 0.0, 0.0, _SQRT1_2)),  # joint2
    ((0.0, -0.316, 0.0), (_SQRT1_2, 0.0, 0.0, _SQRT1_2)),  # joint3
    ((0.0825, 0.0, 0.0), (_SQRT1_2, 0.0, 0.0, _SQRT1_2)),  # joint4
    ((-0.0825, 0.384, 0.0), (-_SQRT1_2, 0.0, 0.0, _SQRT1_2)),  # joint5
    ((0.0, 0.0, 0.0), (_SQRT1_2, 0.0, 0.0, _SQRT1_2)),  # joint6
    ((0.088, 0.0, 0.0), (_SQRT1_2, 0.0, 0.0, _SQRT1_2)),  # joint7
)
# Fixed chain from link7 -> link8 (0,0,0.107) -> hand (Rz(-pi/4)) -> hand_tcp (0,0,0.1034).
_FR3_TCP_FIXED_P = np.array([0.0, 0.0, 0.2104], dtype=np.float64)
_FR3_TCP_FIXED_Q = np.array([0.0, 0.0, -_SIN_PI_8, _COS_PI_8], dtype=np.float64)


def quat_to_rot(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [x, y, z, w] to a 3x3 rotation matrix."""
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n > 0.0:
        x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rot_to_quat(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [x, y, z, w]."""
    tr = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_from_yaw_down(yaw: float) -> np.ndarray:
    """Return a downward-pointing TCP quaternion rotated by `yaw` radians around world Z."""
    # R_world = Rz(yaw) @ Rx(pi)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array(
        [
            [c, s, 0.0],
            [s, -c, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    return rot_to_quat(rot)


def orientation_error(current_rot: np.ndarray, target_rot: np.ndarray) -> np.ndarray:
    """Compute world-frame 3D orientation error vector driving current_rot -> target_rot."""
    # Exact small-to-large angle axis-angle error from R_err = R_target @ R_current^T.
    r_err = target_rot @ current_rot.T
    skew = 0.5 * np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )
    sin_norm = float(np.linalg.norm(skew))
    cos_val = float(np.clip(0.5 * (np.trace(r_err) - 1.0), -1.0, 1.0))
    if sin_norm < 1e-8:
        if cos_val > 0.0:
            return skew
        # 180-degree rotation fallback: pick the column with largest diagonal entry.
        diag = np.diag(r_err)
        k = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[k] = 1.0
        v = r_err[:, k] + axis
        vn = float(np.linalg.norm(v))
        return np.pi * (v / vn) if vn > 1e-8 else np.array([np.pi, 0.0, 0.0], dtype=np.float64)
    angle = float(np.arctan2(sin_norm, cos_val))
    return (angle / sin_norm) * skew


# Precompute constant rotation matrices for the FR3 kinematic chain.
_FR3_FIXED_ROTS: tuple[np.ndarray, ...] = tuple(quat_to_rot(np.array(q)) for _, q in _FR3_JOINT_ORIGINS)
_FR3_FIXED_PS: tuple[np.ndarray, ...] = tuple(np.array(p, dtype=np.float64) for p, _ in _FR3_JOINT_ORIGINS)
_FR3_TCP_ROT: np.ndarray = quat_to_rot(_FR3_TCP_FIXED_Q)


def _franka_fk_and_axes(q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute TCP position, TCP rotation matrix, joint origins (7, 3), and joint Z axes (7, 3)."""
    p = np.zeros(3, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    joint_ps = np.empty((7, 3), dtype=np.float64)
    joint_axes = np.empty((7, 3), dtype=np.float64)

    for i in range(7):
        p = p + rot @ _FR3_FIXED_PS[i]
        rot = rot @ _FR3_FIXED_ROTS[i]
        joint_ps[i] = p
        joint_axes[i] = rot[:, 2]
        qi = float(q_arm[i])
        c, s = np.cos(qi), np.sin(qi)
        # Post-multiply by Rz(qi) without allocating a full 3x3 matrix.
        r0 = rot[:, 0].copy()
        r1 = rot[:, 1].copy()
        rot[:, 0] = c * r0 + s * r1
        rot[:, 1] = -s * r0 + c * r1

    tcp_p = p + rot @ _FR3_TCP_FIXED_P
    tcp_rot = rot @ _FR3_TCP_ROT
    return tcp_p, tcp_rot, joint_ps, joint_axes


def franka_fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics for Franka FR3 TCP: returns (pos[3], quat_xyzw[4])."""
    tcp_p, tcp_rot, _, _ = _franka_fk_and_axes(np.asarray(q, dtype=np.float64)[:7])
    return tcp_p, rot_to_quat(tcp_rot)


def franka_jacobian(q: np.ndarray) -> np.ndarray:
    """Geometric 6x7 Jacobian [linear; angular] of the Franka FR3 TCP in world frame."""
    tcp_p, _, joint_ps, joint_axes = _franka_fk_and_axes(np.asarray(q, dtype=np.float64)[:7])
    jac = np.empty((6, 7), dtype=np.float64)
    diff = tcp_p[None, :] - joint_ps
    jac[:3, :] = np.cross(joint_axes, diff).T
    jac[3:, :] = joint_axes.T
    return jac


def franka_ik_step(
    q: np.ndarray,
    target_pos: np.ndarray,
    target_quat: np.ndarray | None = None,
    *,
    pos_gain: float = 1.0,
    rot_gain: float = 0.7,
    damping: float = 0.06,
    max_step_rad: float = 0.15,
    nullspace_q: np.ndarray | None = None,
    nullspace_gain: float = 0.05,
) -> np.ndarray:
    """Single fast (~0.06 ms) damped-least-squares IK step returning new 7-DOF arm joint targets."""
    q_arm = np.asarray(q, dtype=np.float64)[:7].copy()
    tcp_p, tcp_rot, joint_ps, joint_axes = _franka_fk_and_axes(q_arm)
    diff = tcp_p[None, :] - joint_ps

    pos_err = np.asarray(target_pos, dtype=np.float64) - tcp_p
    if target_quat is not None:
        target_rot = quat_to_rot(np.asarray(target_quat, dtype=np.float64))
        rot_err = orientation_error(tcp_rot, target_rot)
        err = np.concatenate([pos_gain * pos_err, rot_gain * rot_err])
        jac = np.empty((6, 7), dtype=np.float64)
        jac[:3, :] = np.cross(joint_axes, diff).T
        jac[3:, :] = joint_axes.T
        jjt = jac @ jac.T + (damping * damping) * np.eye(6)
        j_pinv = jac.T @ np.linalg.solve(jjt, np.eye(6))
    else:
        err = pos_gain * pos_err
        jac = np.cross(joint_axes, diff).T  # (3, 7)
        jjt = jac @ jac.T + (damping * damping) * np.eye(3)
        j_pinv = jac.T @ np.linalg.solve(jjt, np.eye(3))

    dq = j_pinv @ err
    if nullspace_q is not None and nullspace_gain > 0.0:
        ns_ref = np.asarray(nullspace_q, dtype=np.float64)[:7]
        null_proj = np.eye(7) - j_pinv @ jac
        dq = dq + nullspace_gain * (null_proj @ (ns_ref - q_arm))

    max_abs = float(np.max(np.abs(dq)))
    if max_abs > max_step_rad:
        dq = dq * (max_step_rad / max_abs)

    return np.clip(q_arm + dq, FRANKA_JOINT_LOWER[:7], FRANKA_JOINT_UPPER[:7])


def franka_ik(
    q_init: np.ndarray,
    target_pos: np.ndarray,
    target_quat: np.ndarray | None = None,
    *,
    iters: int = 8,
    damping: float = 0.05,
    max_step_rad: float = 0.35,
    nullspace_q: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-iteration (<0.4 ms) damped-least-squares IK returning 7-DOF arm target."""
    q_cur = np.asarray(q_init, dtype=np.float64)[:7].copy()
    ref = FRANKA_HOME_Q[:7] if nullspace_q is None else np.asarray(nullspace_q, dtype=np.float64)[:7]
    for _ in range(iters):
        q_cur = franka_ik_step(
            q_cur,
            target_pos,
            target_quat,
            pos_gain=1.0,
            rot_gain=1.0,
            damping=damping,
            max_step_rad=max_step_rad,
            nullspace_q=ref,
            nullspace_gain=0.05,
        )
    return q_cur


def make_joint_action(q_arm: np.ndarray, gripper_open: float = 1.0) -> np.ndarray:
    """Pack a 7-DOF arm target and gripper openness in [0.0 (closed), 1.0 (open)] into a 9-DOF target."""
    finger = float(np.clip(gripper_open, 0.0, 1.0)) * 0.04
    q_out = np.empty(9, dtype=np.float64)
    q_out[:7] = np.clip(np.asarray(q_arm, dtype=np.float64)[:7], FRANKA_JOINT_LOWER[:7], FRANKA_JOINT_UPPER[:7])
    q_out[7] = finger
    q_out[8] = finger
    return q_out
