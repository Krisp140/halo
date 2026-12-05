# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Bimanual YAM Ball-on-Tray Balancer & Tilt-Maze (Real-Rig Matched, Newton 1.8 SolverSteel)."""

from robotdev.tray_ball.rig_spec import (
    ARM_FRICTION_NOMINAL,
    ARM_KP_NOMINAL,
    BALL_MASS_DR_RANGE,
    BALL_MASS_NOMINAL,
    BALL_RADIUS,
    GRIPPER_MAX_PINCH_N,
    GRIPPER_MU_NOMINAL,
    LEFT_BASE_POS,
    OVERHEAD_CAMERA_SPEC,
    RIGHT_BASE_POS,
    TRAY_DEPTH_X,
    TRAY_MASS_DR_RANGE,
    TRAY_MASS_NOMINAL,
    TRAY_THICKNESS_Z,
    TRAY_WIDTH_Y,
    WRIST_LEFT_CAMERA_SPEC,
    WRIST_RIGHT_CAMERA_SPEC,
)

__all__ = [
    "ARM_FRICTION_NOMINAL",
    "ARM_KP_NOMINAL",
    "BALL_MASS_DR_RANGE",
    "BALL_MASS_NOMINAL",
    "BALL_RADIUS",
    "GRIPPER_MAX_PINCH_N",
    "GRIPPER_MU_NOMINAL",
    "LEFT_BASE_POS",
    "OVERHEAD_CAMERA_SPEC",
    "RIGHT_BASE_POS",
    "TRAY_DEPTH_X",
    "TRAY_MASS_DR_RANGE",
    "TRAY_MASS_NOMINAL",
    "TRAY_THICKNESS_Z",
    "TRAY_WIDTH_Y",
    "WRIST_LEFT_CAMERA_SPEC",
    "WRIST_RIGHT_CAMERA_SPEC",
]
