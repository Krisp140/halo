# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Batched GPU Newton 1.8 SolverSteel environment for Franka FR3 manipulation tasks."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel

from robotdev.sim.policy_runner import LatencyStats, RealTimePolicyRunner
from robotdev.sim.robot_api import (
    FRANKA_HOME_Q,
    FRANKA_JOINT_LOWER,
    FRANKA_JOINT_UPPER,
    FRANKA_VEL_LIMIT,
    franka_ik_step,
    make_joint_action,
)

FRANKA_NUM_DOFS = 9
FRANKA_TCP_BODY_INDEX = 11  # fr3/fr3_hand_tcp
FRANKA_LEFT_FINGER_INDEX = 12  # fr3/fr3_leftfinger
FRANKA_RIGHT_FINGER_INDEX = 13  # fr3/fr3_rightfinger
FRANKA_NUM_BODIES = 14
DEFAULT_SHAPE_GAP = 0.005  # 5 mm speculative contact gap (Newton default 0.1 m causes speculative contact bloat)


@dataclass(frozen=True)
class ObjectSpec:
    """Procedural rigid body specification in world-local coordinates."""

    name: str
    shape: str  # "box" | "cylinder" | "sphere"
    pos: tuple[float, float, float]
    half_extents: tuple[float, float, float]  # box: (hx, hy, hz); cylinder: (radius, half_h, 0); sphere: (r, 0, 0)
    quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    density: float = 600.0
    mu: float = 1.0
    is_static: bool = False
    color: tuple[float, float, float] = (0.85, 0.25, 0.2)
    initial_lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class WorldSceneSpec:
    """Single domain-randomized scene layout for one parallel world."""

    seed: int
    objects: tuple[ObjectSpec, ...]
    goal: dict[str, Any]
    home_q: tuple[float, ...] = tuple(float(x) for x in FRANKA_HOME_Q)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ForceLimits:
    """Physical safety & anti-exploit bounds checked during grading."""

    max_contact_force_n: float = 250.0
    max_joint_force_n: float = 400.0
    max_object_speed_mps: float = 3.5


@dataclass
class RolloutReport:
    """Structured rollout telemetry returned to the Robot-Dev Agent and hidden grader."""

    task_name: str
    num_worlds: int
    control_hz: float
    episode_seconds: float
    success_rate: float
    per_world_success: list[bool]
    per_world_metrics: list[dict[str, Any]]
    latency: dict[str, Any]
    force_summary: dict[str, Any]
    failure_traces: list[dict[str, Any]]
    sim_wall_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "num_worlds": self.num_worlds,
            "control_hz": self.control_hz,
            "episode_seconds": self.episode_seconds,
            "success_rate": round(self.success_rate, 4),
            "per_world_success": self.per_world_success,
            "per_world_metrics": self.per_world_metrics,
            "latency": self.latency,
            "force_summary": self.force_summary,
            "failure_traces": self.failure_traces,
            "sim_wall_seconds": round(self.sim_wall_seconds, 4),
        }


def resolve_franka_urdf() -> pathlib.Path:
    """Download/locate the official Newton Franka FR3 URDF asset (cached outside repo)."""
    asset_dir = pathlib.Path(newton.utils.download_asset("franka_emika_panda"))
    urdf_path = asset_dir / "urdf/fr3_franka_hand.urdf"
    if not urdf_path.exists():
        raise FileNotFoundError(f"Expected Franka FR3 URDF at {urdf_path}")
    return urdf_path


def _add_franka_to_builder(
    builder: newton.ModelBuilder,
    urdf_path: pathlib.Path,
    home_q: tuple[float, ...],
    *,
    arm_ke: float = 1500.0,
    arm_kd: float = 120.0,
    finger_ke: float = 1800.0,
    finger_kd: float = 80.0,
    finger_mu: float = 1.6,
    shape_gap: float = DEFAULT_SHAPE_GAP,
    hide_visuals: bool = True,
) -> None:
    """Add one fixed-base Franka FR3 with tuned position drives and rubber finger-pad friction."""
    builder.rigid_gap = shape_gap
    builder.add_urdf(
        str(urdf_path),
        floating=False,
        enable_self_collisions=False,
        hide_visuals=hide_visuals,
        mesh_maxhullvert=32,
    )
    for i in range(FRANKA_NUM_DOFS):
        builder.joint_target_mode[i] = int(newton.JointTargetMode.POSITION)
        if i < 7:
            builder.joint_target_ke[i] = arm_ke
            builder.joint_target_kd[i] = arm_kd
        else:
            builder.joint_target_ke[i] = finger_ke
            builder.joint_target_kd[i] = finger_kd
    # Configure finger rubber friction, tight speculative gap, and strip redundant colliders:
    # - fr3_link0/link1 are fixed to z=0 and otherwise emit ~30 permanent ground-contact rows per world.
    # - fr3_leftfinger/rightfinger already carry 4 crisp primitive box pad colliders each; disabling their
    #   redundant high-poly MESH colliders prevents constraint-row overflow and yields clean friction patches.
    collide_flag = int(newton.ShapeFlags.COLLIDE_SHAPES)
    mesh_geo = int(newton.GeoType.MESH)
    for shape_idx, body_idx in enumerate(builder.shape_body):
        builder.shape_gap[shape_idx] = shape_gap
        if body_idx in (0, 1, 2):  # fr3/base, fr3_link0, fr3_link1
            builder.shape_flags[shape_idx] &= ~collide_flag
        elif body_idx in (FRANKA_LEFT_FINGER_INDEX, FRANKA_RIGHT_FINGER_INDEX):
            if builder.shape_type[shape_idx] == mesh_geo:
                builder.shape_flags[shape_idx] &= ~collide_flag
            else:
                builder.shape_material_mu[shape_idx] = finger_mu
    builder.joint_q[:FRANKA_NUM_DOFS] = list(home_q)


def _add_object_to_builder(
    builder: newton.ModelBuilder,
    spec: ObjectSpec,
    *,
    shape_gap: float = DEFAULT_SHAPE_GAP,
) -> int:
    """Add one rigid object (static or dynamic) to a per-world ModelBuilder and return its body index."""
    xform = wp.transform(spec.pos, wp.quat(*spec.quat))
    cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0 if spec.is_static else spec.density,
        mu=spec.mu,
        gap=shape_gap,
    )
    if spec.is_static:
        body_idx = -1
        shape_xform = xform
    else:
        body_idx = builder.add_body(xform=xform, label=spec.name)
        shape_xform = wp.transform_identity()

    if spec.shape == "box":
        hx, hy, hz = spec.half_extents
        builder.add_shape_box(body_idx, xform=shape_xform, hx=hx, hy=hy, hz=hz, cfg=cfg, color=spec.color, label=spec.name)
    elif spec.shape == "cylinder":
        radius, half_h, _ = spec.half_extents
        builder.add_shape_cylinder(
            body_idx, xform=shape_xform, radius=radius, half_height=half_h, cfg=cfg, color=spec.color, label=spec.name
        )
    elif spec.shape == "sphere":
        radius = spec.half_extents[0]
        builder.add_shape_sphere(body_idx, xform=shape_xform, radius=radius, cfg=cfg, color=spec.color, label=spec.name)
    else:
        raise ValueError(f"Unsupported shape {spec.shape!r} for object {spec.name!r}")
    return body_idx


def _parse_policy_action(action: Any, current_q: np.ndarray) -> np.ndarray:
    """Convert policy.step(obs) output into a safe, limit-clamped 9-DOF joint target."""
    if isinstance(action, dict):
        if "joint_target_q" in action:
            raw = np.asarray(action["joint_target_q"], dtype=np.float64)
            if raw.shape != (9,):
                raise ValueError(f"joint_target_q must have shape (9,), got {raw.shape}")
            return np.clip(raw, FRANKA_JOINT_LOWER, FRANKA_JOINT_UPPER)
        if "ee_target_pos" in action:
            target_pos = np.asarray(action["ee_target_pos"], dtype=np.float64)
            target_quat = action.get("ee_target_quat")
            if target_quat is not None:
                target_quat = np.asarray(target_quat, dtype=np.float64)
            gripper = float(action.get("gripper", 1.0))
            q_arm = franka_ik_step(
                current_q,
                target_pos,
                target_quat,
                pos_gain=float(action.get("pos_gain", 1.0)),
                rot_gain=float(action.get("rot_gain", 0.7)),
                damping=float(action.get("damping", 0.06)),
                max_step_rad=float(action.get("max_step_rad", 0.2)),
                nullspace_q=FRANKA_HOME_Q,
            )
            return make_joint_action(q_arm, gripper)
        if "joint_delta_q" in action:
            delta = np.asarray(action["joint_delta_q"], dtype=np.float64)
            if delta.shape == (7,):
                gripper = float(action.get("gripper", 1.0))
                return make_joint_action(current_q[:7] + delta, gripper)
            if delta.shape == (9,):
                return np.clip(current_q + delta, FRANKA_JOINT_LOWER, FRANKA_JOINT_UPPER)
            raise ValueError(f"joint_delta_q must have shape (7,) or (9,), got {delta.shape}")
        raise ValueError(f"Action dict must contain 'joint_target_q', 'ee_target_pos', or 'joint_delta_q'; got {list(action.keys())}")

    arr = np.asarray(action, dtype=np.float64).reshape(-1)
    if arr.shape != (9,):
        raise ValueError(f"Array action must have 9 floats [q1..q7, f1, f2], got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Action contains NaN or Inf")
    return np.clip(arr, FRANKA_JOINT_LOWER, FRANKA_JOINT_UPPER)


class FrankaSteelEnv:
    """Batched GPU Franka FR3 environment powered by Newton 1.8 SolverSteel."""

    def __init__(
        self,
        world_specs: list[WorldSceneSpec],
        *,
        control_hz: float = 50.0,
        substeps: int = 4,
        solver_iterations: int = 16,
        articulation_constraint_max: int = 256,
        ground_mu: float = 0.8,
        device: str = "cuda:0",
        hide_visuals: bool = True,
        world_spacing: tuple[float, float, float] = (2.5, 2.5, 0.0),
    ) -> None:
        if not world_specs:
            raise ValueError("world_specs must be non-empty")

        wp.init()
        self.world_specs = world_specs
        self.num_worlds = len(world_specs)
        self.control_hz = control_hz
        self.substeps = substeps
        self.ctrl_dt = 1.0 / control_hz
        self.sim_dt = self.ctrl_dt / substeps
        self.device = device
        self.urdf_path = resolve_franka_urdf()

        # Build each domain-randomized world with its own geometry/mass/friction, then assemble on one GPU model.
        scene = newton.ModelBuilder()
        scene.rigid_gap = DEFAULT_SHAPE_GAP
        scene.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=ground_mu, gap=DEFAULT_SHAPE_GAP))

        grid_cols = int(np.ceil(np.sqrt(self.num_worlds)))
        self.world_origins = np.zeros((self.num_worlds, 3), dtype=np.float64)
        self.dynamic_body_maps: list[dict[str, int]] = []
        self.object_specs_by_world: list[dict[str, ObjectSpec]] = []

        # Track per-world body and DOF offsets in the finalized batched model.
        self._body_offsets: list[int] = []
        self._q_offsets: list[int] = []
        self._qd_offsets: list[int] = []

        for w_idx, spec in enumerate(world_specs):
            wx = (w_idx % grid_cols) * world_spacing[0]
            wy = (w_idx // grid_cols) * world_spacing[1]
            self.world_origins[w_idx] = (wx, wy, 0.0)

            wb = newton.ModelBuilder()
            _add_franka_to_builder(wb, self.urdf_path, spec.home_q, hide_visuals=hide_visuals)
            dyn_map: dict[str, int] = {}
            spec_map: dict[str, ObjectSpec] = {}
            for obj in spec.objects:
                spec_map[obj.name] = obj
                local_b = _add_object_to_builder(wb, obj)
                if local_b >= 0:
                    dyn_map[obj.name] = local_b

            self._body_offsets.append(scene.body_count)
            self._q_offsets.append(scene.joint_coord_count)
            self._qd_offsets.append(scene.joint_dof_count)
            self.dynamic_body_maps.append(dyn_map)
            self.object_specs_by_world.append(spec_map)

            scene.add_world(wb, xform=wp.transform((wx, wy, 0.0), wp.quat_identity()))

        self.model = scene.finalize(device=self.device)
        self.solver = SolverSteel(
            self.model,
            iterations=solver_iterations,
            articulation_constraint_max=articulation_constraint_max,
            enable_joint_limits=True,
            enable_joint_velocity_limits=True,
            contact_warmstart=True,
        )
        self.pipeline = newton.CollisionPipeline(
            self.model,
            contact_matching="latest",
            contact_report=True,
            body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
        )
        self.contacts = self.pipeline.contacts()
        self.observables = self.solver.observables(("contact_f", "body_parent_f"), contacts=self.contacts)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # Map shape index -> world index and robot-body flag for fast contact-force aggregation.
        shape_body = self.model.shape_body.numpy()
        self._shape_world = np.full(len(shape_body), -1, dtype=np.int32)
        self._shape_is_ee = np.zeros(len(shape_body), dtype=bool)
        self._shape_is_robot = np.zeros(len(shape_body), dtype=bool)
        for w in range(self.num_worlds):
            b0 = self._body_offsets[w]
            b1 = self._body_offsets[w + 1] if w + 1 < self.num_worlds else self.model.body_count
            in_world = (shape_body >= b0) & (shape_body < b1)
            self._shape_world[in_world] = w
            self._shape_is_robot[(shape_body >= b0) & (shape_body < b0 + FRANKA_NUM_BODIES)] = True
            self._shape_is_ee[
                (shape_body >= b0 + FRANKA_TCP_BODY_INDEX - 1) & (shape_body <= b0 + FRANKA_RIGHT_FINGER_INDEX)
            ] = True

        # Map global body index -> joint_qd_start so free-body initial velocities and nudges update joint_qd cleanly.
        joint_child = self.model.joint_child.numpy()
        joint_qd_start = self.model.joint_qd_start.numpy()
        self._body_to_qd_start: dict[int, int] = {
            int(child): int(joint_qd_start[j]) for j, child in enumerate(joint_child)
        }

        self._sim_time = 0.0
        self.reset()

    def reset(self) -> list[dict[str, Any]]:
        """Reset all worlds to initial joint poses and object initial velocities."""
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self._sim_time = 0.0

        # Populate initial joint targets (indexed by joint_coord_count / _q_offsets) and free-body velocities.
        qd_init = self.model.joint_qd.numpy().copy()
        target_q = np.zeros(self.control.joint_target_q.shape, dtype=np.float32)
        for w, spec in enumerate(self.world_specs):
            q0 = self._q_offsets[w]
            target_q[q0 : q0 + FRANKA_NUM_DOFS] = spec.home_q
            b0 = self._body_offsets[w]
            dyn_map = self.dynamic_body_maps[w]
            for obj in spec.objects:
                if not obj.is_static and any(v != 0.0 for v in obj.initial_lin_vel):
                    b_global = b0 + dyn_map[obj.name]
                    qd_start = self._body_to_qd_start[b_global]
                    qd_init[qd_start : qd_start + 3] = obj.initial_lin_vel

        wp.copy(self.control.joint_target_q, wp.array(target_q, dtype=wp.float32, device=self.device))
        wp.copy(self.state_0.joint_q, self.model.joint_q)
        wp.copy(self.state_0.joint_qd, wp.array(qd_init, dtype=wp.float32, device=self.device))
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

        # Run one zero-time collision pass so initial contacts are populated cleanly.
        self.pipeline.collide(self.state_0, self.contacts)
        wp.synchronize()
        return self.get_observations()

    def apply_object_velocity_impulse(self, obj_name: str, delta_vel_by_world: list[tuple[float, float, float]]) -> None:
        """Apply a physically clean mid-episode linear velocity impulse to a dynamic object across worlds."""
        qd = self.state_0.joint_qd.numpy().copy()
        for w, dv in enumerate(delta_vel_by_world):
            dyn_map = self.dynamic_body_maps[w]
            if obj_name not in dyn_map:
                continue
            b_global = self._body_offsets[w] + dyn_map[obj_name]
            qd_start = self._body_to_qd_start[b_global]
            qd[qd_start : qd_start + 3] += np.asarray(dv, dtype=np.float32)
        wp.copy(self.state_0.joint_qd, wp.array(qd, dtype=wp.float32, device=self.device))
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        wp.synchronize()

    def _compute_world_forces(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-world (robot_contact_force_norm[W], ee_contact_force[W,3], max_joint_force[W])."""
        robot_contact_norm = np.zeros(self.num_worlds, dtype=np.float64)
        ee_contact_vec = np.zeros((self.num_worlds, 3), dtype=np.float64)
        max_joint_force = np.zeros(self.num_worlds, dtype=np.float64)

        cnt = int(self.contacts.rigid_contact_count.numpy()[0])
        if cnt > 0 and self.observables.contact_f is not None:
            # contact_f is a 6D spatial wrench [fx, fy, fz, tx, ty, tz]; extract linear force (N).
            cf = self.observables.contact_f.numpy()[:cnt, :3]
            s0 = self.contacts.rigid_contact_shape0.numpy()[:cnt]
            s1 = self.contacts.rigid_contact_shape1.numpy()[:cnt]
            f_norm = np.linalg.norm(cf, axis=-1)
            for idx in range(cnt):
                a, b = int(s0[idx]), int(s1[idx])
                w = int(self._shape_world[a])
                if w < 0:
                    w = int(self._shape_world[b])
                if w < 0:
                    continue
                if self._shape_is_robot[a] or self._shape_is_robot[b]:
                    robot_contact_norm[w] = max(robot_contact_norm[w], float(f_norm[idx]))
                if self._shape_is_ee[a]:
                    ee_contact_vec[w] += cf[idx]
                elif self._shape_is_ee[b]:
                    ee_contact_vec[w] -= cf[idx]

        if self.observables.body_parent_f is not None:
            bpf = self.observables.body_parent_f.numpy()
            for w in range(self.num_worlds):
                b0 = self._body_offsets[w]
                # Skip fixed_base (index 0); check arm + hand links 2..13.
                arm_wrenches = bpf[b0 + 2 : b0 + FRANKA_NUM_BODIES, :3]
                max_joint_force[w] = float(np.linalg.norm(arm_wrenches, axis=-1).max())

        return robot_contact_norm, ee_contact_vec, max_joint_force

    def get_observations(self) -> list[dict[str, Any]]:
        """Build clean, world-local System-1 observation dicts for all parallel worlds."""
        q_all = self.state_0.joint_q.numpy()
        qd_all = self.state_0.joint_qd.numpy()
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        robot_cf, ee_cf, _ = self._compute_world_forces()

        obs_list: list[dict[str, Any]] = []
        joint_limits = {
            "lower": FRANKA_JOINT_LOWER.copy(),
            "upper": FRANKA_JOINT_UPPER.copy(),
            "vel_max": FRANKA_VEL_LIMIT.copy(),
        }

        for w, spec in enumerate(self.world_specs):
            origin = self.world_origins[w]
            q0 = self._q_offsets[w]
            qd0 = self._qd_offsets[w]
            b0 = self._body_offsets[w]

            q = q_all[q0 : q0 + FRANKA_NUM_DOFS].astype(np.float64)
            qd = qd_all[qd0 : qd0 + FRANKA_NUM_DOFS].astype(np.float64)
            tcp_idx = b0 + FRANKA_TCP_BODY_INDEX
            ee_pos = body_q[tcp_idx, :3].astype(np.float64) - origin
            ee_quat = body_q[tcp_idx, 3:7].astype(np.float64)
            ee_vel = body_qd[tcp_idx, :3].astype(np.float64)

            objects_obs: dict[str, dict[str, Any]] = {}
            dyn_map = self.dynamic_body_maps[w]
            for obj_name, obj_spec in self.object_specs_by_world[w].items():
                if obj_name in dyn_map:
                    gb = b0 + dyn_map[obj_name]
                    pos = body_q[gb, :3].astype(np.float64) - origin
                    quat = body_q[gb, 3:7].astype(np.float64)
                    lin_vel = body_qd[gb, :3].astype(np.float64)
                    ang_vel = body_qd[gb, 3:6].astype(np.float64)
                else:
                    pos = np.array(obj_spec.pos, dtype=np.float64)
                    quat = np.array(obj_spec.quat, dtype=np.float64)
                    lin_vel = np.zeros(3, dtype=np.float64)
                    ang_vel = np.zeros(3, dtype=np.float64)
                objects_obs[obj_name] = {
                    "pos": pos,
                    "quat": quat,
                    "lin_vel": lin_vel,
                    "ang_vel": ang_vel,
                    "half_extents": np.array(obj_spec.half_extents, dtype=np.float64),
                    "shape": obj_spec.shape,
                    "is_static": obj_spec.is_static,
                }

            obs_list.append(
                {
                    "t": self._sim_time,
                    "dt": self.ctrl_dt,
                    "q": q,
                    "qd": qd,
                    "ee_pos": ee_pos,
                    "ee_quat": ee_quat,
                    "ee_vel": ee_vel,
                    "gripper_width": float(q[7] + q[8]),
                    "objects": objects_obs,
                    "goal": dict(spec.goal),
                    "contact_force_norm": float(robot_cf[w]),
                    "ee_contact_force": ee_cf[w].copy(),
                    "joint_limits": joint_limits,
                }
            )
        return obs_list

    def step(self, actions: list[Any], *, current_obs: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
        """Apply a batch of policy actions and step SolverSteel for `substeps` physics substeps."""
        if current_obs is None:
            current_obs = self.get_observations()

        target_q = np.zeros(self.control.joint_target_q.shape, dtype=np.float32)
        for w, (act, obs) in enumerate(zip(actions, current_obs, strict=True)):
            q_target = _parse_policy_action(act, obs["q"])
            q0 = self._q_offsets[w]
            target_q[q0 : q0 + FRANKA_NUM_DOFS] = q_target.astype(np.float32)

        wp.copy(self.control.joint_target_q, wp.array(target_q, dtype=wp.float32, device=self.device))

        peak_cf = np.zeros(self.num_worlds, dtype=np.float64)
        peak_jf = np.zeros(self.num_worlds, dtype=np.float64)
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            self.pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
                observables=self.observables,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0
            self._sim_time += self.sim_dt

        wp.synchronize()
        cf, _, jf = self._compute_world_forces()
        peak_cf = np.maximum(peak_cf, cf)
        peak_jf = np.maximum(peak_jf, jf)

        next_obs = self.get_observations()
        return next_obs, {"contact_force_n": peak_cf, "joint_force_n": peak_jf}

    def run_policy(
        self,
        policy_source: str,
        *,
        task_name: str,
        episode_seconds: float,
        evaluator: Callable[[list[dict[str, Any]], list[WorldSceneSpec], dict[str, Any]], tuple[list[bool], list[dict[str, Any]]]],
        latency_cap_ms: float = 5.0,
        force_limits: ForceLimits | None = None,
        perturbation_fn: Callable[[FrankaSteelEnv, int, float], None] | None = None,
        on_step_callback: Callable[[FrankaSteelEnv, int, list[dict[str, Any]], dict[str, np.ndarray], LatencyStats], None] | None = None,
    ) -> RolloutReport:
        """Run an untrusted policy.py through the sandboxed real-time runner across all worlds."""
        import time

        limits = force_limits or ForceLimits()
        n_steps = int(round(episode_seconds * self.control_hz))
        obs_list = self.reset()

        peak_contact = np.zeros(self.num_worlds, dtype=np.float64)
        peak_joint = np.zeros(self.num_worlds, dtype=np.float64)
        peak_obj_speed = np.zeros(self.num_worlds, dtype=np.float64)
        step_history_samples: list[list[dict[str, Any]]] = [[] for _ in range(self.num_worlds)]

        t0 = time.perf_counter()
        latency_stats: LatencyStats | None = None
        termination_error: str | None = None

        try:
            with RealTimePolicyRunner(
                policy_source,
                num_worlds=self.num_worlds,
                latency_cap_ms=latency_cap_ms,
            ) as runner:
                for step_idx in range(n_steps):
                    if perturbation_fn is not None:
                        perturbation_fn(self, step_idx, self._sim_time)
                    try:
                        actions = runner.step_batch(obs_list)
                    except (TimeoutError, RuntimeError, ValueError) as exc:
                        termination_error = str(exc)
                        break
                    if runner.stats.terminated_reason is not None:
                        termination_error = runner.stats.terminated_reason
                        break

                    try:
                        obs_list, step_forces = self.step(actions, current_obs=obs_list)
                    except (ValueError, RuntimeError, TypeError) as exc:
                        termination_error = f"Action/environment error at step {step_idx}: {exc}"
                        break
                    peak_contact = np.maximum(peak_contact, step_forces["contact_force_n"])
                    peak_joint = np.maximum(peak_joint, step_forces["joint_force_n"])
                    if on_step_callback is not None:
                        on_step_callback(self, step_idx, obs_list, step_forces, runner.stats)

                    for w, obs in enumerate(obs_list):
                        for obj in obs["objects"].values():
                            if not obj["is_static"]:
                                spd = float(np.linalg.norm(obj["lin_vel"]))
                                if spd > peak_obj_speed[w]:
                                    peak_obj_speed[w] = spd

                    # Sample concise trajectory milestones every 0.5s for structured failure traces.
                    if step_idx % max(1, int(round(0.5 * self.control_hz))) == 0 or step_idx == n_steps - 1:
                        for w, obs in enumerate(obs_list):
                            step_history_samples[w].append(
                                {
                                    "t": round(obs["t"], 2),
                                    "ee_pos": [round(float(x), 3) for x in obs["ee_pos"]],
                                    "gripper": round(float(obs["gripper_width"]), 4),
                                }
                            )
                latency_stats = runner.stats
        except (TimeoutError, RuntimeError, ValueError) as exc:
            termination_error = str(exc)
            latency_stats = LatencyStats(cap_ms=latency_cap_ms, terminated_reason=termination_error)

        sim_wall = time.perf_counter() - t0
        assert latency_stats is not None

        force_ok = [
            bool(
                peak_contact[w] <= limits.max_contact_force_n
                and peak_joint[w] <= limits.max_joint_force_n
                and peak_obj_speed[w] <= limits.max_object_speed_mps
            )
            for w in range(self.num_worlds)
        ]

        raw_success, world_metrics = evaluator(
            obs_list,
            self.world_specs,
            {
                "peak_contact_force_n": peak_contact,
                "peak_joint_force_n": peak_joint,
                "peak_object_speed_mps": peak_obj_speed,
            },
        )

        # Final success requires task completion AND real-time latency pass AND bounded forces/speeds.
        per_world_success: list[bool] = []
        failure_traces: list[dict[str, Any]] = []
        for w in range(self.num_worlds):
            reasons: list[str] = []
            if termination_error is not None:
                reasons.append(termination_error)
            if not latency_stats.passed:
                reasons.append(f"LATENCY_VIOLATION(max={latency_stats.max_ms:.2f}ms, cap={latency_cap_ms}ms)")
            if not force_ok[w]:
                reasons.append(
                    f"FORCE_OR_FLING_VIOLATION(contact={peak_contact[w]:.1f}N, "
                    f"joint={peak_joint[w]:.1f}N, obj_speed={peak_obj_speed[w]:.2f}m/s)"
                )
            if not raw_success[w]:
                reasons.append(str(world_metrics[w].get("failure_reason", "TASK_GOAL_NOT_MET")))

            ok = len(reasons) == 0
            per_world_success.append(ok)
            world_metrics[w]["peak_contact_force_n"] = round(float(peak_contact[w]), 2)
            world_metrics[w]["peak_joint_force_n"] = round(float(peak_joint[w]), 2)
            world_metrics[w]["peak_object_speed_mps"] = round(float(peak_obj_speed[w]), 3)
            world_metrics[w]["force_ok"] = force_ok[w]
            world_metrics[w]["passed"] = ok

            if not ok and len(failure_traces) < 4:
                failure_traces.append(
                    {
                        "world": w,
                        "seed": self.world_specs[w].seed,
                        "reasons": reasons,
                        "metrics": world_metrics[w],
                        "trajectory_samples": step_history_samples[w],
                    }
                )

        return RolloutReport(
            task_name=task_name,
            num_worlds=self.num_worlds,
            control_hz=self.control_hz,
            episode_seconds=episode_seconds,
            success_rate=float(np.mean(per_world_success)),
            per_world_success=per_world_success,
            per_world_metrics=world_metrics,
            latency=latency_stats.to_dict(),
            force_summary={
                "max_contact_force_n": round(float(peak_contact.max()), 2),
                "max_joint_force_n": round(float(peak_joint.max()), 2),
                "max_object_speed_mps": round(float(peak_obj_speed.max()), 3),
                "limits": {
                    "max_contact_force_n": limits.max_contact_force_n,
                    "max_joint_force_n": limits.max_joint_force_n,
                    "max_object_speed_mps": limits.max_object_speed_mps,
                },
                "all_worlds_within_bounds": all(force_ok),
            },
            failure_traces=failure_traces,
            sim_wall_seconds=sim_wall,
        )
