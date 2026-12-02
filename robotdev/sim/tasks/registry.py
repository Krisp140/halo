# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Uniform registry for Robot-Dev Agent manipulation task families across Pillars 1-3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from robotdev.sim.franka_env import ForceLimits, FrankaSteelEnv, RolloutReport, WorldSceneSpec
from robotdev.sim.tasks.mvp_franka import (
    REFERENCE_PICK_TO_BIN_POLICY,
    build_cluttered_pick_to_bin_specs,
    evaluate_cluttered_pick_to_bin,
)
from robotdev.sim.tasks.mvp_yam import (
    REFERENCE_BIMANUAL_TRAY_LIFT_POLICY,
    build_bimanual_tray_lift_specs,
    evaluate_bimanual_tray_lift,
)
from robotdev.sim.tasks.pillar2_contact import (
    REFERENCE_PEG_IN_HOLE_POLICY,
    build_tight_peg_in_hole_specs,
    evaluate_tight_peg_in_hole,
)
from robotdev.sim.tasks.pillar3_reactive import (
    REFERENCE_PUCK_INTERCEPT_POLICY,
    build_moving_puck_intercept_specs,
    evaluate_moving_puck_intercept,
)
from robotdev.sim.yam_env import YamBimanualSteelEnv


@dataclass(frozen=True)
class TaskFamilySpec:
    """Metadata and hooks for one procedural manipulation task family."""

    name: str
    pillar: int
    robot: str  # "franka" | "yam"
    split: str  # "train" | "eval"
    control_hz: float
    substeps: int
    episode_seconds: float
    latency_cap_ms: float
    force_limits: ForceLimits
    description: str
    obs_schema_summary: str
    build_specs: Callable[[list[int]], list[WorldSceneSpec]]
    evaluator: Callable[[list[dict[str, Any]], list[WorldSceneSpec], dict[str, Any]], tuple[list[bool], list[dict[str, Any]]]]
    reference_policy: str | None = None
    ground_mu: float = 0.8

    def build_env(
        self,
        seeds: list[int],
        *,
        device: str = "cuda:0",
        hide_visuals: bool = True,
    ) -> FrankaSteelEnv | YamBimanualSteelEnv:
        specs = self.build_specs(seeds)
        if self.robot == "franka":
            return FrankaSteelEnv(
                specs,
                control_hz=self.control_hz,
                substeps=self.substeps,
                ground_mu=self.ground_mu,
                device=device,
                hide_visuals=hide_visuals,
            )
        if self.robot == "yam":
            return YamBimanualSteelEnv(
                specs,
                control_hz=self.control_hz,
                substeps=self.substeps,
                ground_mu=self.ground_mu,
                device=device,
                hide_visuals=hide_visuals,
            )
        raise ValueError(f"Unsupported robot {self.robot!r}")

    def run(self, policy_source: str, seeds: list[int], *, device: str = "cuda:0") -> RolloutReport:
        env = self.build_env(seeds, device=device, hide_visuals=True)
        return env.run_policy(
            policy_source,
            task_name=self.name,
            episode_seconds=self.episode_seconds,
            evaluator=self.evaluator,
            latency_cap_ms=self.latency_cap_ms,
            force_limits=self.force_limits,
        )


TASK_REGISTRY: dict[str, TaskFamilySpec] = {
    "cluttered_pick_to_bin": TaskFamilySpec(
        name="cluttered_pick_to_bin",
        pillar=1,
        robot="franka",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=5.5,
        latency_cap_ms=5.0,
        force_limits=ForceLimits(max_contact_force_n=250.0, max_joint_force_n=400.0, max_object_speed_mps=3.5),
        description=(
            "Grasp the randomized target_cube on the table, lift cleanly above dynamic clutter blocks "
            "(clutter_0, clutter_1) without knocking them away (>8 cm), and place the cube gently to rest inside the target bin."
        ),
        obs_schema_summary=(
            "objects: target_cube, clutter_0..N, bin_wall_*; "
            "goal: {type: 'place_in_bin', bin_center: [x,y,z], bin_inner_half: float, bin_wall_height: float}"
        ),
        build_specs=build_cluttered_pick_to_bin_specs,
        evaluator=evaluate_cluttered_pick_to_bin,
        reference_policy=REFERENCE_PICK_TO_BIN_POLICY,
    ),
    "tight_peg_in_hole": TaskFamilySpec(
        name="tight_peg_in_hole",
        pillar=2,
        robot="franka",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=7.5,
        latency_cap_ms=5.0,
        force_limits=ForceLimits(max_contact_force_n=250.0, max_joint_force_n=400.0, max_object_speed_mps=3.5),
        description=(
            "Grasp the upright cylindrical peg by its upper section, align it over the tight-clearance socket "
            "(5-8 mm clearance), and seat it upright inside the socket using compliant closed-loop insertion with bounded contact forces."
        ),
        obs_schema_summary=(
            "objects: peg, socket_wall_*; "
            "goal: {type: 'insert_peg', socket_center: [x,y,z], socket_depth: float, hole_half_width: float, clearance: float}"
        ),
        build_specs=build_tight_peg_in_hole_specs,
        evaluator=evaluate_tight_peg_in_hole,
        reference_policy=REFERENCE_PEG_IN_HOLE_POLICY,
    ),
    "moving_puck_intercept": TaskFamilySpec(
        name="moving_puck_intercept",
        pillar=3,
        robot="franka",
        split="train",
        control_hz=100.0,
        substeps=2,
        episode_seconds=2.0,
        latency_cap_ms=5.0,
        force_limits=ForceLimits(max_contact_force_n=250.0, max_joint_force_n=400.0, max_object_speed_mps=3.5),
        description=(
            "Track a gliding puck (randomized initial pose, speed 0.38-0.65 m/s, angle, and friction) in real time at 100 Hz "
            "and intercept/block it before it crosses y >= defense_y while keeping impact forces bounded."
        ),
        obs_schema_summary=(
            "objects: puck (pos, lin_vel, half_extents=[radius, half_h, 0]); "
            "goal: {type: 'intercept_puck', defense_y: float, intercept_y_range: [y_min, y_max]}"
        ),
        build_specs=build_moving_puck_intercept_specs,
        evaluator=evaluate_moving_puck_intercept,
        reference_policy=REFERENCE_PUCK_INTERCEPT_POLICY,
        ground_mu=0.02,
    ),
    "bimanual_tray_lift": TaskFamilySpec(
        name="bimanual_tray_lift",
        pillar=1,
        robot="yam",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        force_limits=ForceLimits(max_contact_force_n=200.0, max_joint_force_n=300.0, max_object_speed_mps=3.5),
        description=(
            "Use both i2rt YAM arms synchronously to grasp opposite ends of a wide rigid tray, lift it level "
            "(<= 12 deg tilt), carry it over to the raised target_platform, and place it gently to rest."
        ),
        obs_schema_summary=(
            "left/right: {q[8], qd[8], ee_pos[3], ee_quat[4], ee_vel[3], gripper_width, base_pos[3], ee_contact_force[3]}; "
            "objects: tray, target_platform; goal: {type: 'bimanual_tray_transfer', platform_center, platform_top_z, max_tilt_deg}"
        ),
        build_specs=build_bimanual_tray_lift_specs,
        evaluator=evaluate_bimanual_tray_lift,
        reference_policy=REFERENCE_BIMANUAL_TRAY_LIFT_POLICY,
    ),
}


def get_task(name: str) -> TaskFamilySpec:
    if name not in TASK_REGISTRY:
        raise KeyError(f"Unknown task {name!r}. Available: {sorted(TASK_REGISTRY)}")
    return TASK_REGISTRY[name]


def list_tasks(*, split: str | None = None, pillar: int | None = None, robot: str | None = None) -> list[TaskFamilySpec]:
    out = list(TASK_REGISTRY.values())
    if split is not None:
        out = [t for t in out if t.split == split]
    if pillar is not None:
        out = [t for t in out if t.pillar == pillar]
    if robot is not None:
        out = [t for t in out if t.robot == robot]
    return out
