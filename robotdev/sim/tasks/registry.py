# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Uniform registry for all 18 Robot-Dev Agent manipulation task families (12 Train / 6 Held-Out Eval)."""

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
from robotdev.sim.tasks.pillar1_suite import (
    REFERENCE_DUAL_ARM_SORT_POLICY,
    REFERENCE_DUAL_HANDOVER_STACK_POLICY,
    REFERENCE_OBSTACLE_STACK_POLICY,
    REFERENCE_SHELF_EXTRACT_POLICY,
    build_cluttered_dual_handover_stack_specs,
    build_dual_arm_simultaneous_sorting_specs,
    build_narrow_shelf_extract_place_specs,
    build_obstacle_multi_block_stack_specs,
    evaluate_cluttered_dual_handover_stack,
    evaluate_dual_arm_simultaneous_sorting,
    evaluate_narrow_shelf_extract_place,
    evaluate_obstacle_multi_block_stack,
)
from robotdev.sim.tasks.pillar2_contact import (
    REFERENCE_PEG_IN_HOLE_POLICY,
    build_tight_peg_in_hole_specs,
    evaluate_tight_peg_in_hole,
)
from robotdev.sim.tasks.pillar2_suite import (
    REFERENCE_ANGLED_SQUARE_PEG_POLICY,
    REFERENCE_BIMANUAL_HOLD_INSERT_POLICY,
    REFERENCE_BIMANUAL_TWO_PART_MATE_POLICY,
    REFERENCE_DRAWER_PULL_POLICY,
    REFERENCE_SLOTTED_BLOCK_POLICY,
    build_angled_square_peg_chamfer_specs,
    build_bimanual_hold_and_insert_specs,
    build_bimanual_two_part_mate_specs,
    build_drawer_lever_pull_latch_specs,
    build_slotted_block_alignment_specs,
    evaluate_angled_square_peg_chamfer,
    evaluate_bimanual_hold_and_insert,
    evaluate_bimanual_two_part_mate,
    evaluate_drawer_lever_pull_latch,
    evaluate_slotted_block_alignment,
)
from robotdev.sim.tasks.pillar3_reactive import (
    REFERENCE_PUCK_INTERCEPT_POLICY,
    build_moving_puck_intercept_specs,
    evaluate_moving_puck_intercept,
)
from robotdev.sim.tasks.pillar3_suite import (
    REFERENCE_BIMANUAL_BALL_BALANCE_POLICY,
    REFERENCE_BIMANUAL_PERTURBED_HANDOVER_POLICY,
    REFERENCE_MID_REACH_NUDGE_POLICY,
    REFERENCE_PUCK_REDIRECT_POLICY,
    REFERENCE_SLIDING_CATCH_POLICY,
    build_bimanual_perturbed_handover_specs,
    build_bimanual_tilting_tray_stabilize_specs,
    build_mid_reach_nudge_recovery_specs,
    build_reactive_puck_redirect_specs,
    build_sliding_object_dynamic_catch_specs,
    evaluate_bimanual_perturbed_handover,
    evaluate_bimanual_tilting_tray_stabilize,
    evaluate_mid_reach_nudge_recovery,
    evaluate_reactive_puck_redirect,
    evaluate_sliding_object_dynamic_catch,
    perturb_bimanual_ball_nudge,
    perturb_bimanual_handover_nudge,
    perturb_mid_reach_nudge,
)
from robotdev.sim.yam_env import YamBimanualSteelEnv

_FRANKA_LIMITS = ForceLimits(max_contact_force_n=250.0, max_joint_force_n=400.0, max_object_speed_mps=3.5)
_YAM_LIMITS = ForceLimits(max_contact_force_n=200.0, max_joint_force_n=300.0, max_object_speed_mps=3.5)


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
    perturbation_fn: Callable[[Any, int, float], None] | None = None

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
            perturbation_fn=self.perturbation_fn,
        )


TASK_REGISTRY: dict[str, TaskFamilySpec] = {
    # =========================================================================
    # PILLAR 1 — Cluttered Pick-and-Place & Spatial Rearrangement (4 Train / 2 Eval)
    # =========================================================================
    "cluttered_pick_to_bin": TaskFamilySpec(
        name="cluttered_pick_to_bin",
        pillar=1,
        robot="franka",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=5.5,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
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
    "obstacle_multi_block_stack": TaskFamilySpec(
        name="obstacle_multi_block_stack",
        pillar=1,
        robot="franka",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=9.5,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Pick block_bottom and place it onto goal_pad on the opposite side of center_barrier, then pick block_top "
            "and stack it cleanly on top of block_bottom while clearing barrier_top_z."
        ),
        obs_schema_summary=(
            "objects: block_bottom, block_top, center_barrier, goal_pad; "
            "goal: {type: 'stack_two_blocks', pad_center: [x,y,z], barrier_top_z: float}"
        ),
        build_specs=build_obstacle_multi_block_stack_specs,
        evaluator=evaluate_obstacle_multi_block_stack,
        reference_policy=REFERENCE_OBSTACLE_STACK_POLICY,
    ),
    "dual_arm_simultaneous_sorting": TaskFamilySpec(
        name="dual_arm_simultaneous_sorting",
        pillar=1,
        robot="yam",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=5.5,
        latency_cap_ms=5.0,
        force_limits=_YAM_LIMITS,
        description=(
            "Use Left YAM and Right YAM simultaneously to sort left_cube onto left_pad (+Y) and right_cube onto right_pad (-Y)."
        ),
        obs_schema_summary=(
            "left/right arm obs; objects: left_cube, right_cube, left_pad, right_pad; "
            "goal: {type: 'dual_arm_sort', left_target: [x,y,z], right_target: [x,y,z]}"
        ),
        build_specs=build_dual_arm_simultaneous_sorting_specs,
        evaluator=evaluate_dual_arm_simultaneous_sorting,
        reference_policy=REFERENCE_DUAL_ARM_SORT_POLICY,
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
        force_limits=_YAM_LIMITS,
        description=(
            "Use both i2rt YAM arms synchronously to grasp opposite ends of a wide rigid tray, lift it level "
            "(<= 12 deg tilt), carry it over to the raised target_platform, and place it gently to rest."
        ),
        obs_schema_summary=(
            "left/right arm obs; objects: tray, target_platform; "
            "goal: {type: 'bimanual_tray_transfer', platform_center, platform_top_z, max_tilt_deg}"
        ),
        build_specs=build_bimanual_tray_lift_specs,
        evaluator=evaluate_bimanual_tray_lift,
        reference_policy=REFERENCE_BIMANUAL_TRAY_LIFT_POLICY,
    ),
    "narrow_shelf_extract_place": TaskFamilySpec(
        name="narrow_shelf_extract_place",
        pillar=1,
        robot="franka",
        split="eval",
        control_hz=50.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Extract target_cube out of a low-clearance 3-walled + roofed narrow shelf cubby (retracting laterally past "
            "extract_clear_y before lifting) and place it gently onto drop_pad."
        ),
        obs_schema_summary=(
            "objects: target_cube, shelf_roof, shelf_wall_*, drop_pad; "
            "goal: {type: 'extract_and_place', extract_clear_y: float, drop_center: [x,y,z], drop_radius: float}"
        ),
        build_specs=build_narrow_shelf_extract_place_specs,
        evaluator=evaluate_narrow_shelf_extract_place,
        reference_policy=REFERENCE_SHELF_EXTRACT_POLICY,
    ),
    "cluttered_dual_handover_stack": TaskFamilySpec(
        name="cluttered_dual_handover_stack",
        pillar=1,
        robot="yam",
        split="eval",
        control_hz=50.0,
        substeps=4,
        episode_seconds=9.0,
        latency_cap_ms=5.0,
        force_limits=_YAM_LIMITS,
        description=(
            "Right YAM transfers top_block to the central handover_pad; Left YAM picks it up and stacks it neatly onto "
            "base_block while avoiding clutter_post."
        ),
        obs_schema_summary=(
            "left/right arm obs; objects: top_block, base_block, clutter_post, handover_pad; "
            "goal: {type: 'bimanual_handover_stack', handover_center: [x,y,z]}"
        ),
        build_specs=build_cluttered_dual_handover_stack_specs,
        evaluator=evaluate_cluttered_dual_handover_stack,
        reference_policy=REFERENCE_DUAL_HANDOVER_STACK_POLICY,
    ),
    # =========================================================================
    # PILLAR 2 — Fine Contact-Rich Insertion & Forceful Manipulation (4 Train / 2 Eval)
    # =========================================================================
    "tight_peg_in_hole": TaskFamilySpec(
        name="tight_peg_in_hole",
        pillar=2,
        robot="franka",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=7.5,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Grasp the upright cylindrical peg by its upper section, align its bottom tip over the tight-clearance socket "
            "(5-8 mm clearance), and seat it upright inside the socket with bounded contact forces."
        ),
        obs_schema_summary=(
            "objects: peg, socket_wall_*; "
            "goal: {type: 'insert_peg', socket_center: [x,y,z], socket_depth: float, hole_half_width: float, clearance: float}"
        ),
        build_specs=build_tight_peg_in_hole_specs,
        evaluator=evaluate_tight_peg_in_hole,
        reference_policy=REFERENCE_PEG_IN_HOLE_POLICY,
    ),
    "slotted_block_alignment": TaskFamilySpec(
        name="slotted_block_alignment",
        pillar=2,
        robot="franka",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=7.0,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Grasp the yaw-randomized rectangular slot_block, rotate its orientation to match slot_yaw, and seat it inside the narrow slot."
        ),
        obs_schema_summary=(
            "objects: slot_block, slot_wall_*; "
            "goal: {type: 'align_and_insert_slot', slot_center: [x,y,z], slot_yaw: float, clearance: float}"
        ),
        build_specs=build_slotted_block_alignment_specs,
        evaluator=evaluate_slotted_block_alignment,
        reference_policy=REFERENCE_SLOTTED_BLOCK_POLICY,
    ),
    "drawer_lever_pull_latch": TaskFamilySpec(
        name="drawer_lever_pull_latch",
        pillar=2,
        robot="franka",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=5.5,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Grasp the heavy guided drawer_slider riding between guide_rail_front and guide_rail_back and pull it smoothly "
            "along +Y past latch_y without lifting off the rails."
        ),
        obs_schema_summary=(
            "objects: drawer_slider, guide_rail_*, latch_marker; "
            "goal: {type: 'pull_drawer_to_latch', rail_x: float, start_y: float, latch_y: float}"
        ),
        build_specs=build_drawer_lever_pull_latch_specs,
        evaluator=evaluate_drawer_lever_pull_latch,
        reference_policy=REFERENCE_DRAWER_PULL_POLICY,
    ),
    "bimanual_hold_and_insert": TaskFamilySpec(
        name="bimanual_hold_and_insert",
        pillar=2,
        robot="yam",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=7.0,
        latency_cap_ms=5.0,
        force_limits=_YAM_LIMITS,
        description=(
            "Left YAM clamps and stabilizes the low-friction movable socket_base while Right YAM grasps the cylindrical peg "
            "and seats it upright on the designated landing zone of socket_base."
        ),
        obs_schema_summary=(
            "left/right arm obs; objects: socket_base, peg; "
            "goal: {type: 'bimanual_hold_and_seat', hold_offset_y: float, seat_offset_y: float}"
        ),
        build_specs=build_bimanual_hold_and_insert_specs,
        evaluator=evaluate_bimanual_hold_and_insert,
        reference_policy=REFERENCE_BIMANUAL_HOLD_INSERT_POLICY,
    ),
    "angled_square_peg_chamfer": TaskFamilySpec(
        name="angled_square_peg_chamfer",
        pillar=2,
        robot="franka",
        split="eval",
        control_hz=50.0,
        substeps=4,
        episode_seconds=7.5,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Grasp a yaw-rotated tall square_peg, align both XY and yaw to match socket_yaw, and seat it upright inside the tight square socket."
        ),
        obs_schema_summary=(
            "objects: square_peg, sock_w0..3; "
            "goal: {type: 'angled_square_peg_insert', socket_center: [x,y,z], socket_yaw: float, socket_depth: float, hole_half_width: float}"
        ),
        build_specs=build_angled_square_peg_chamfer_specs,
        evaluator=evaluate_angled_square_peg_chamfer,
        reference_policy=REFERENCE_ANGLED_SQUARE_PEG_POLICY,
    ),
    "bimanual_two_part_mate": TaskFamilySpec(
        name="bimanual_two_part_mate",
        pillar=2,
        robot="yam",
        split="eval",
        control_hz=50.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        force_limits=_YAM_LIMITS,
        description=(
            "Both YAM arms simultaneously grasp part_left and part_right, carry them to mate_pad, and slide them together flush face-to-face."
        ),
        obs_schema_summary=(
            "left/right arm obs; objects: part_left, part_right, mate_pad; "
            "goal: {type: 'bimanual_two_part_mate', mate_center: [x,y,z], target_y_separation: float}"
        ),
        build_specs=build_bimanual_two_part_mate_specs,
        evaluator=evaluate_bimanual_two_part_mate,
        reference_policy=REFERENCE_BIMANUAL_TWO_PART_MATE_POLICY,
    ),
    # =========================================================================
    # PILLAR 3 — Real-Time Reactive Control (4 Train / 2 Eval)
    # =========================================================================
    "moving_puck_intercept": TaskFamilySpec(
        name="moving_puck_intercept",
        pillar=3,
        robot="franka",
        split="train",
        control_hz=100.0,
        substeps=2,
        episode_seconds=2.0,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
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
    "mid_reach_nudge_recovery": TaskFamilySpec(
        name="mid_reach_nudge_recovery",
        pillar=3,
        robot="franka",
        split="train",
        control_hz=50.0,
        substeps=4,
        episode_seconds=6.5,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Reach for target_cube and place it on goal_pad; a sudden lateral impulse nudges target_cube mid-reach (t=0.55s), "
            "requiring continuous live pose re-tracking and slip recovery."
        ),
        obs_schema_summary=(
            "objects: target_cube, goal_pad; "
            "goal: {type: 'nudge_recovery_pick_place', pad_center: [x,y,z], pad_radius: float}"
        ),
        build_specs=build_mid_reach_nudge_recovery_specs,
        evaluator=evaluate_mid_reach_nudge_recovery,
        reference_policy=REFERENCE_MID_REACH_NUDGE_POLICY,
        ground_mu=0.25,
        perturbation_fn=perturb_mid_reach_nudge,
    ),
    "sliding_object_dynamic_catch": TaskFamilySpec(
        name="sliding_object_dynamic_catch",
        pillar=3,
        robot="franka",
        split="train",
        control_hz=100.0,
        substeps=2,
        episode_seconds=2.5,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Track a low-friction slider_block gliding across the table at 100 Hz, predict its path, and catch/clamp it to a stop "
            "before it escapes past escape_y."
        ),
        obs_schema_summary=(
            "objects: slider_block (pos, lin_vel); "
            "goal: {type: 'dynamic_catch', escape_y: float, max_final_speed_mps: float}"
        ),
        build_specs=build_sliding_object_dynamic_catch_specs,
        evaluator=evaluate_sliding_object_dynamic_catch,
        reference_policy=REFERENCE_SLIDING_CATCH_POLICY,
        ground_mu=0.03,
    ),
    "bimanual_tilting_tray_stabilize": TaskFamilySpec(
        name="bimanual_tilting_tray_stabilize",
        pillar=3,
        robot="yam",
        split="train",
        control_hz=100.0,
        substeps=2,
        episode_seconds=4.5,
        latency_cap_ms=5.0,
        force_limits=_YAM_LIMITS,
        description=(
            "Lift a wide tray carrying a rolling ball with both YAM arms and actively tilt the tray in real time at 100 Hz "
            "to stabilize the ball against a mid-air disturbance without letting it fall off."
        ),
        obs_schema_summary=(
            "left/right arm obs; objects: tray, ball (pos, lin_vel); "
            "goal: {type: 'bimanual_ball_balance', min_lift_z: float, max_ball_y_offset: float}"
        ),
        build_specs=build_bimanual_tilting_tray_stabilize_specs,
        evaluator=evaluate_bimanual_tilting_tray_stabilize,
        reference_policy=REFERENCE_BIMANUAL_BALL_BALANCE_POLICY,
        perturbation_fn=perturb_bimanual_ball_nudge,
    ),
    "reactive_puck_redirect_moving_goal": TaskFamilySpec(
        name="reactive_puck_redirect_moving_goal",
        pillar=3,
        robot="franka",
        split="eval",
        control_hz=100.0,
        substeps=2,
        episode_seconds=3.0,
        latency_cap_ms=5.0,
        force_limits=_FRANKA_LIMITS,
        description=(
            "Track a gliding puck at 100 Hz, intercept it on the fly, and redirect it cleanly into the 3-walled +X hockey goal pocket."
        ),
        obs_schema_summary=(
            "objects: puck (pos, lin_vel), goal_wall_*; "
            "goal: {type: 'redirect_puck_to_goal', goal_center: [x,y,z], pocket_half_xy: [hx, hy]}"
        ),
        build_specs=build_reactive_puck_redirect_specs,
        evaluator=evaluate_reactive_puck_redirect,
        reference_policy=REFERENCE_PUCK_REDIRECT_POLICY,
        ground_mu=0.02,
    ),
    "bimanual_perturbed_handover_recovery": TaskFamilySpec(
        name="bimanual_perturbed_handover_recovery",
        pillar=3,
        robot="yam",
        split="eval",
        control_hz=50.0,
        substeps=4,
        episode_seconds=9.0,
        latency_cap_ms=5.0,
        force_limits=_YAM_LIMITS,
        description=(
            "Right YAM delivers parcel to the central handover zone; a sudden mid-handover nudge (t=3.2s) shifts parcel laterally, "
            "requiring Left YAM to re-track live pose and deliver parcel onto left_goal_pad."
        ),
        obs_schema_summary=(
            "left/right arm obs; objects: parcel (pos, lin_vel), left_goal_pad; "
            "goal: {type: 'perturbed_bimanual_handover', handover_center: [x,y,z], left_goal: [x,y,z]}"
        ),
        build_specs=build_bimanual_perturbed_handover_specs,
        evaluator=evaluate_bimanual_perturbed_handover,
        reference_policy=REFERENCE_BIMANUAL_PERTURBED_HANDOVER_POLICY,
        ground_mu=0.25,
        perturbation_fn=perturb_bimanual_handover_nudge,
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
