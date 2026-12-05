# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Stage B: Zero-privileged-state 50-100 Hz RGB+proprio visuomotor student distillation."""

from robotdev.student.policy import (
    SpatialSoftmax,
    VisuomotorActionChunkPolicy,
    VisuomotorStudentConfig,
    extract_proprio,
    proprio_dim_for_robot,
    action_dim_for_robot,
)

__all__ = [
    "SpatialSoftmax",
    "VisuomotorActionChunkPolicy",
    "VisuomotorStudentConfig",
    "extract_proprio",
    "proprio_dim_for_robot",
    "action_dim_for_robot",
]
