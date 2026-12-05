# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Exact physical bimanual i2rt YAM rig measurements & RealSense camera calibrations.

World frame:
  - Table plane at z = 0.0 m
  - Both I2RT YAM arms mounted facing +X, spaced 0.60 m apart:
      Left base:  (0.0, +0.30, 0.0) m
      Right base: (0.0, -0.30, 0.0) m
  - Comfortable reach radius from each base axis: [0.15 m, 0.47 m]
  - Tray held centered around x = 0.30 m, y = 0.0 m, z = 0.21 m
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robotdev.sim.robot_api import quat_to_rot

# --- Arm Base Geometry (0.60 m spacing, facing +X) ---
ARM_SPACING_M: float = 0.60
LEFT_BASE_POS = np.array([0.0, +0.30, 0.0], dtype=np.float64)
RIGHT_BASE_POS = np.array([0.0, -0.30, 0.0], dtype=np.float64)
COMFORTABLE_REACH_MIN_M: float = 0.15
COMFORTABLE_REACH_MAX_M: float = 0.47

# --- Measured Arm & Gripper Dynamics (DR centers) ---
ARM_KP_NOMINAL = np.array([80.0, 120.0, 80.0, 40.0, 10.0, 10.0], dtype=np.float64)
ARM_KD_NOMINAL = np.array([9.0, 13.0, 9.0, 5.0, 1.8, 1.8], dtype=np.float64)
ARM_FRICTION_NOMINAL = np.array([0.05, 1.19, 1.54, 0.07, 0.10, 0.11], dtype=np.float64)
GRIPPER_MU_NOMINAL: float = 0.87
GRIPPER_MAX_PINCH_N: float = 41.0

# --- Rigid Matte Tray & High-Contrast Orange Ball ---
TRAY_DEPTH_X: float = 0.26
TRAY_WIDTH_Y: float = 0.34
TRAY_THICKNESS_Z: float = 0.008
TRAY_HALF_X: float = TRAY_DEPTH_X * 0.5  # 0.13 m
TRAY_HALF_Y: float = TRAY_WIDTH_Y * 0.5  # 0.17 m
TRAY_HALF_Z: float = TRAY_THICKNESS_Z * 0.5  # 0.004 m
TRAY_MASS_NOMINAL: float = 0.30  # kg
TRAY_MASS_DR_RANGE: tuple[float, float] = (0.20, 0.45)
TRAY_COLOR_RGB: tuple[float, float, float] = (0.12, 0.13, 0.15)  # Dark matte charcoal

BALL_DIAMETER_M: float = 0.040
BALL_RADIUS: float = 0.020
BALL_MASS_NOMINAL: float = 0.035  # kg
BALL_MASS_DR_RANGE: tuple[float, float] = (0.003, 0.050)  # ping-pong to rubber/golf
BALL_COLOR_RGB: tuple[float, float, float] = (0.98, 0.36, 0.03)  # Vivid high-contrast safety orange
BALL2_COLOR_RGB: tuple[float, float, float] = (0.96, 0.78, 0.05)  # High-contrast yellow for dual-ball

# Nominal held tray center in world frame (within [0.15, 0.47] m reach of both bases)
TRAY_NOMINAL_CENTER = np.array([0.30, 0.0, 0.21], dtype=np.float64)


@dataclass(frozen=True)
class CalibratedCameraSpec:
    """Calibrated RealSense camera intrinsics and extrinsics (OpenCV optical frame: +x right, +y down, +z fwd)."""

    name: str
    width: int
    height: int
    fps: float
    fx: float
    fy: float
    cx: float
    cy: float
    pos: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    pos_dr_m: float = 0.020
    angle_dr_deg: float = 5.0

    @property
    def vfov_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan((self.height * 0.5) / self.fy)))

    @property
    def hfov_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan((self.width * 0.5) / self.fx)))

    @property
    def quat_xyzw(self) -> np.ndarray:
        w, x, y, z = self.quat_wxyz
        q = np.array([x, y, z, w], dtype=np.float64)
        return q / np.linalg.norm(q)

    @property
    def rot_matrix(self) -> np.ndarray:
        return quat_to_rot(self.quat_xyzw)


# Overhead Front RealSense D435 (1280x720, 30 fps) — exact measured pose in base frame
OVERHEAD_CAMERA_SPEC = CalibratedCameraSpec(
    name="overhead_d435",
    width=1280,
    height=720,
    fps=30.0,
    fx=910.8,
    fy=911.2,
    cx=652.1,
    cy=364.4,
    pos=(0.026, 0.021, 0.676),
    quat_wxyz=(0.0977, -0.6928, 0.7060, -0.1102),
    pos_dr_m=0.020,
    angle_dr_deg=5.0,
)

# Left & Right Wrist RealSense Cameras (640x480, 30 fps) — grasp_from_camera in grasp_site frame
WRIST_LEFT_CAMERA_SPEC = CalibratedCameraSpec(
    name="wrist_left",
    width=640,
    height=480,
    fps=30.0,
    fx=393.0,
    fy=392.3,
    cx=318.6,
    cy=243.5,
    pos=(-0.068, +0.004, -0.063),
    quat_wxyz=(0.684, -0.153, 0.154, -0.697),
    pos_dr_m=0.010,
    angle_dr_deg=3.0,
)

WRIST_RIGHT_CAMERA_SPEC = CalibratedCameraSpec(
    name="wrist_right",
    width=640,
    height=480,
    fps=30.0,
    fx=393.0,
    fy=392.3,
    cx=318.6,
    cy=243.5,
    pos=(-0.063, -0.001, -0.056),
    quat_wxyz=(0.688, -0.156, 0.138, -0.695),
    pos_dr_m=0.010,
    angle_dr_deg=3.0,
)


def opencv_optical_to_viewer_gl(
    pos: np.ndarray,
    R_world_from_cam: np.ndarray,
) -> tuple[tuple[float, float, float], float, float]:
    """Convert OpenCV optical camera pose (world_from_cam, +z forward) to Newton ViewerGL (pos, pitch_deg, yaw_deg)."""
    fwd = R_world_from_cam @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    pitch_deg = float(np.degrees(np.arcsin(np.clip(fwd[2], -1.0, 1.0))))
    yaw_deg = float(np.degrees(np.arctan2(fwd[1], fwd[0])))
    return (float(pos[0]), float(pos[1]), float(pos[2])), pitch_deg, yaw_deg
