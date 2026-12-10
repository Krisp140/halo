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

import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from robotdev.sim.robot_api import quat_to_rot

# --- Arm Base Geometry (0.60 m spacing, facing +X) ---
ARM_SPACING_M: float = 0.60
LEFT_BASE_POS = np.array([0.0, +0.30, 0.0], dtype=np.float64)
RIGHT_BASE_POS = np.array([0.0, -0.30, 0.0], dtype=np.float64)
COMFORTABLE_REACH_MIN_M: float = 0.15
COMFORTABLE_REACH_MAX_M: float = 0.47

# --- Gripper Modes: Stock MuJoCo Crank vs. Physical Real-Rig `linear_4310` Parallel-Jaw ---
YAM_TCP_CRANK = np.array([0.0, -0.044, 0.1065], dtype=np.float64)
YAM_TCP_LINEAR_PARALLEL = np.array([0.0, 0.0, 0.1347], dtype=np.float64)
# Physical `linear_4310` finger pad face: 10.8 mm (along +Z_l6) x 9.0 mm (along Y_l6), 6.0 mm pad thickness (along X_l6)
LINEAR_PAD_FACE_Z_M: float = 0.0108
LINEAR_PAD_FACE_Y_M: float = 0.0090
LINEAR_PAD_THICK_X_M: float = 0.0060
GRIPPER_MODE_ENV_VAR = "TRAY_BALL_GRIPPER_MODE"
PROP_SPEC_ENV_VAR = "TRAY_BALL_PROP_SPEC_JSON"


def get_tcp_offset(gripper_mode: str = "crank") -> np.ndarray:
    """Return exact link_6 -> TCP offset in meters for 'crank' or 'linear_parallel' (`linear_4310`)."""
    mode = str(gripper_mode).strip().lower()
    if mode in ("linear_parallel", "linear_4310", "linear"):
        return YAM_TCP_LINEAR_PARALLEL.copy()
    if mode == "crank":
        return YAM_TCP_CRANK.copy()
    raise ValueError(f"Unsupported gripper_mode {gripper_mode!r}; expected 'crank' or 'linear_parallel'")


def get_active_gripper_mode(explicit: str | None = None) -> str:
    """Resolve active gripper mode (explicit arg > env var > 'crank' default for Stage A compatibility)."""
    raw = explicit if explicit is not None else os.environ.get(GRIPPER_MODE_ENV_VAR, "crank")
    mode = str(raw).strip().lower()
    return "linear_parallel" if mode in ("linear_parallel", "linear_4310", "linear") else "crank"


@dataclass(frozen=True)
class PropSpec:
    """Parameterized physical tray & ball measurements for one-command real-prop re-distillation.

    When optional grasp/center overrides (`grasp_span_override_m`, `grasp_x_local`,
    `tray_nominal_center`) are None / 0.0, all Stage A defaults are preserved bit-for-bit.
    """

    tray_depth_x: float = 0.26
    tray_width_y: float = 0.34
    tray_thickness_z: float = 0.008
    tray_mass_kg: float = 0.30
    ball_radius_m: float = 0.020
    ball_mass_kg: float = 0.035
    grasp_span_override_m: float | None = None
    grasp_x_local: float = 0.0
    tray_nominal_center: tuple[float, float, float] | None = None
    arm_spacing_m: float = ARM_SPACING_M
    overhead_cam_pos: tuple[float, float, float] | None = None
    overhead_cam_quat_wxyz: tuple[float, float, float, float] | None = None

    @property
    def left_base_pos(self) -> np.ndarray:
        return np.array([0.0, +0.5 * float(self.arm_spacing_m), 0.0], dtype=np.float64)

    @property
    def right_base_pos(self) -> np.ndarray:
        return np.array([0.0, -0.5 * float(self.arm_spacing_m), 0.0], dtype=np.float64)

    @property
    def tray_half_x(self) -> float:
        return self.tray_depth_x * 0.5

    @property
    def tray_half_y(self) -> float:
        return self.tray_width_y * 0.5

    @property
    def tray_half_z(self) -> float:
        return self.tray_thickness_z * 0.5

    @property
    def grasp_span_m(self) -> float:
        if self.grasp_span_override_m is not None:
            return float(self.grasp_span_override_m)
        # Default Stage A: grasp pads sit 5 mm outside each nominal tray edge (0.34 m tray -> 0.350 m span)
        return self.tray_width_y + 0.010

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "tray_depth_x": float(self.tray_depth_x),
            "tray_width_y": float(self.tray_width_y),
            "tray_thickness_z": float(self.tray_thickness_z),
            "tray_mass_kg": float(self.tray_mass_kg),
            "ball_radius_m": float(self.ball_radius_m),
            "ball_mass_kg": float(self.ball_mass_kg),
            "grasp_x_local": float(self.grasp_x_local),
            "grasp_span_m": float(self.grasp_span_m),
            "arm_spacing_m": float(self.arm_spacing_m),
        }
        if self.grasp_span_override_m is not None:
            d["grasp_span_override_m"] = float(self.grasp_span_override_m)
        if self.tray_nominal_center is not None:
            d["tray_nominal_center"] = [float(v) for v in self.tray_nominal_center]
        if self.overhead_cam_pos is not None:
            d["overhead_cam_pos"] = [float(v) for v in self.overhead_cam_pos]
        if self.overhead_cam_quat_wxyz is not None:
            d["overhead_cam_quat_wxyz"] = [float(v) for v in self.overhead_cam_quat_wxyz]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PropSpec:
        if not data:
            return cls()
        float_fields = (
            "tray_depth_x",
            "tray_width_y",
            "tray_thickness_z",
            "tray_mass_kg",
            "ball_radius_m",
            "ball_mass_kg",
            "grasp_x_local",
            "arm_spacing_m",
        )
        kwargs: dict[str, Any] = {k: float(data[k]) for k in float_fields if k in data and data[k] is not None}
        # Accept either explicit `grasp_span_override_m` or `grasp_span_m` (when it differs from default width+0.010)
        if data.get("grasp_span_override_m") is not None:
            kwargs["grasp_span_override_m"] = float(data["grasp_span_override_m"])
        elif data.get("grasp_span_m") is not None:
            w_y = float(kwargs.get("tray_width_y", cls.tray_width_y))
            span_val = float(data["grasp_span_m"])
            if abs(span_val - (w_y + 0.010)) > 1e-6:
                kwargs["grasp_span_override_m"] = span_val
        if data.get("tray_nominal_center") is not None:
            tc = data["tray_nominal_center"]
            kwargs["tray_nominal_center"] = (float(tc[0]), float(tc[1]), float(tc[2]))
        if data.get("overhead_cam_pos") is not None:
            cp = data["overhead_cam_pos"]
            kwargs["overhead_cam_pos"] = (float(cp[0]), float(cp[1]), float(cp[2]))
        if data.get("overhead_cam_quat_wxyz") is not None:
            cq = data["overhead_cam_quat_wxyz"]
            kwargs["overhead_cam_quat_wxyz"] = (float(cq[0]), float(cq[1]), float(cq[2]), float(cq[3]))
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> PropSpec:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


DEFAULT_PROP_SPEC = PropSpec()


def get_active_prop_spec(explicit: PropSpec | None = None) -> PropSpec:
    """Resolve active PropSpec (explicit arg > TRAY_BALL_PROP_SPEC_JSON env var > DEFAULT_PROP_SPEC)."""
    if explicit is not None:
        return explicit
    raw = os.environ.get(PROP_SPEC_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_PROP_SPEC
    return PropSpec.from_dict(json.loads(raw))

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


def resolve_overhead_camera_spec(prop_spec: PropSpec | None = None) -> CalibratedCameraSpec:
    """Return calibrated overhead D435 spec, honoring optional PropSpec extrinsics overrides."""
    prop = get_active_prop_spec(prop_spec)
    if prop.overhead_cam_pos is None and prop.overhead_cam_quat_wxyz is None:
        return OVERHEAD_CAMERA_SPEC
    return replace(
        OVERHEAD_CAMERA_SPEC,
        pos=prop.overhead_cam_pos if prop.overhead_cam_pos is not None else OVERHEAD_CAMERA_SPEC.pos,
        quat_wxyz=(
            prop.overhead_cam_quat_wxyz if prop.overhead_cam_quat_wxyz is not None else OVERHEAD_CAMERA_SPEC.quat_wxyz
        ),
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
