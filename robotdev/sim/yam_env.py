# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Batched GPU Newton 1.8 SolverSteel environment for Bimanual i2rt YAM manipulation tasks."""

from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.request
from typing import Any, Callable

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel

from robotdev.sim.franka_env import (
    DEFAULT_SHAPE_GAP,
    ForceLimits,
    ObjectSpec,
    RolloutReport,
    WorldSceneSpec,
    _add_object_to_builder,
)
from robotdev.sim.policy_runner import LatencyStats, RealTimePolicyRunner
from robotdev.sim.robot_api import quat_to_rot
from robotdev.sim.yam_api import (
    YAM_HOME_Q,
    YAM_JOINT_LOWER,
    YAM_JOINT_UPPER,
    YAM_LEFT_BASE_POS,
    YAM_RIGHT_BASE_POS,
    YAM_TCP_IN_LINK6,
    YAM_VEL_LIMIT,
    make_yam_arm_action,
    yam_ik_step,
)

YAM_DOFS_PER_ARM = 8
YAM_BIMANUAL_DOFS = 16
YAM_BODIES_PER_ARM = 13
YAM_BIMANUAL_BODIES = 26
YAM_LINK6_LOCAL_BODY = 6
YAM_FINGER_LOCAL_BODIES = (7, 8, 9, 10, 11, 12)

_MENAGERIE_YAM_API = "https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/i2rt_yam"


def resolve_yam_mjcf(variant: str = "crank") -> pathlib.Path:
    """Download/locate the MIT-licensed i2rt YAM MJCF asset in external cache (never inside git).

    Args:
        variant: ``"crank"`` for ``yam.xml`` (default crank gripper) or ``"linear_parallel"`` /
            ``"linear_4310"`` for the official ``yam_linear_4310.xml`` + ``assets/linear_4310/*.stl``
            meshes (including wrist RealSense D405).
    """
    cache_root = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache"))
    dst = cache_root / "i2rt_yam"
    use_linear = str(variant).strip().lower() in ("linear_parallel", "linear_4310", "linear")
    xml_name = "yam_linear_4310.xml" if use_linear else "yam.xml"
    xml_path = dst / xml_name
    marker_mesh = dst / ("assets/linear_4310/gripper.stl" if use_linear else "assets/model2.stl")
    if xml_path.exists() and marker_mesh.exists():
        return xml_path

    dst.mkdir(parents=True, exist_ok=True)

    def _fetch_dir(api_url: str, out_dir: pathlib.Path) -> None:
        req = urllib.request.Request(api_url, headers={"User-Agent": "halo-robotdev"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            items = json.loads(resp.read().decode())
        for item in items:
            if item["type"] == "file":
                p = out_dir / item["name"]
                if not p.exists():
                    urllib.request.urlretrieve(item["download_url"], p)
            elif item["type"] == "dir":
                sub = out_dir / item["name"]
                sub.mkdir(exist_ok=True)
                _fetch_dir(item["url"], sub)

    _fetch_dir(_MENAGERIE_YAM_API, dst)
    if not xml_path.exists() or not marker_mesh.exists():
        raise FileNotFoundError(f"Failed to download i2rt YAM MJCF ({xml_name}) to {xml_path}")
    return xml_path


def _add_bimanual_yam_to_builder(
    builder: newton.ModelBuilder,
    mjcf_path: pathlib.Path,
    left_home_q: tuple[float, ...],
    right_home_q: tuple[float, ...],
    *,
    arm_ke: float = 320.0,
    arm_kd: float = 32.0,
    finger_ke: float = 900.0,
    finger_kd: float = 45.0,
    finger_mu: float = 1.8,
    shape_gap: float = DEFAULT_SHAPE_GAP,
    hide_visuals: bool = True,
) -> None:
    """Add left (+Y) and right (-Y) fixed-base i2rt YAM arms with crisp box finger pads."""
    builder.rigid_gap = shape_gap
    for base_pos in (YAM_LEFT_BASE_POS, YAM_RIGHT_BASE_POS):
        builder.add_mjcf(
            str(mjcf_path),
            xform=wp.transform(tuple(float(v) for v in base_pos), wp.quat_identity()),
            floating=False,
            enable_self_collisions=False,
            hide_visuals=hide_visuals,
        )

    for arm_idx in range(2):
        q_off = arm_idx * YAM_DOFS_PER_ARM
        for j in range(YAM_DOFS_PER_ARM):
            dof = q_off + j
            builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
            if j < 6:
                builder.joint_target_ke[dof] = arm_ke
                builder.joint_target_kd[dof] = arm_kd
            else:
                builder.joint_target_ke[dof] = finger_ke
                builder.joint_target_kd[dof] = finger_kd

    # Configure tight speculative gap, rubber finger-pad friction, and strip floor-grinding base + micro-sphere colliders.
    collide_flag = int(newton.ShapeFlags.COLLIDE_SHAPES)
    sphere_geo = int(newton.GeoType.SPHERE)
    for shape_idx, body_idx in enumerate(builder.shape_body):
        builder.shape_gap[shape_idx] = shape_gap
        local_b = body_idx % YAM_BODIES_PER_ARM
        if local_b == 0:  # fixed base pedestal
            builder.shape_flags[shape_idx] &= ~collide_flag
        elif local_b in YAM_FINGER_LOCAL_BODIES:
            if builder.shape_type[shape_idx] == sphere_geo:
                # Disable the 6 tiny 0.6 mm MuJoCo sphere beads per finger; keep crisp box pad colliders.
                builder.shape_flags[shape_idx] &= ~collide_flag
            else:
                builder.shape_material_mu[shape_idx] = finger_mu

    builder.joint_q[0:YAM_DOFS_PER_ARM] = list(left_home_q)
    builder.joint_q[YAM_DOFS_PER_ARM:YAM_BIMANUAL_DOFS] = list(right_home_q)


def _parse_bimanual_action(action: Any, obs: dict[str, Any]) -> np.ndarray:
    """Convert policy.step(obs) output into a safe, limit-clamped 16-DOF bimanual YAM target."""
    if isinstance(action, dict):
        if "joint_target_q" in action:
            raw = np.asarray(action["joint_target_q"], dtype=np.float64).reshape(-1)
            if raw.shape != (YAM_BIMANUAL_DOFS,):
                raise ValueError(f"joint_target_q must have shape (16,), got {raw.shape}")
            left = np.clip(raw[:8], YAM_JOINT_LOWER, YAM_JOINT_UPPER)
            right = np.clip(raw[8:], YAM_JOINT_LOWER, YAM_JOINT_UPPER)
            return np.concatenate([left, right])
        if "left" in action and "right" in action:
            parts: list[np.ndarray] = []
            for side, base_pos in (("left", YAM_LEFT_BASE_POS), ("right", YAM_RIGHT_BASE_POS)):
                sub = action[side]
                cur_q = obs[side]["q"]
                if isinstance(sub, dict):
                    if "joint_target_q" in sub:
                        parts.append(np.clip(np.asarray(sub["joint_target_q"], dtype=np.float64), YAM_JOINT_LOWER, YAM_JOINT_UPPER))
                    elif "ee_target_pos" in sub:
                        tgt_quat = sub.get("ee_target_quat")
                        q_arm = yam_ik_step(
                            cur_q,
                            np.asarray(sub["ee_target_pos"], dtype=np.float64),
                            np.asarray(tgt_quat, dtype=np.float64) if tgt_quat is not None else None,
                            base_pos=base_pos,
                            pos_gain=float(sub.get("pos_gain", 1.5)),
                            rot_gain=float(sub.get("rot_gain", 1.0)),
                            damping=float(sub.get("damping", 0.05)),
                            max_step_rad=float(sub.get("max_step_rad", 0.18)),
                            nullspace_q=YAM_HOME_Q,
                        )
                        parts.append(make_yam_arm_action(q_arm, float(sub.get("gripper", 1.0))))
                    else:
                        raise ValueError(f"Side dict {side!r} needs 'joint_target_q' or 'ee_target_pos'")
                else:
                    arr = np.asarray(sub, dtype=np.float64).reshape(-1)
                    if arr.shape != (8,):
                        raise ValueError(f"Side array {side!r} must have 8 floats, got {arr.shape}")
                    parts.append(np.clip(arr, YAM_JOINT_LOWER, YAM_JOINT_UPPER))
            return np.concatenate(parts)
        raise ValueError(f"Action dict must contain 'joint_target_q' or ('left', 'right'); got {list(action.keys())}")

    arr = np.asarray(action, dtype=np.float64).reshape(-1)
    if arr.shape != (YAM_BIMANUAL_DOFS,):
        raise ValueError(f"Array action must have 16 floats [left_q0..7, right_q0..7], got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Action contains NaN or Inf")
    left = np.clip(arr[:8], YAM_JOINT_LOWER, YAM_JOINT_UPPER)
    right = np.clip(arr[8:], YAM_JOINT_LOWER, YAM_JOINT_UPPER)
    return np.concatenate([left, right])


class YamBimanualSteelEnv:
    """Batched GPU Bimanual i2rt YAM environment powered by Newton 1.8 SolverSteel."""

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
        self.mjcf_path = resolve_yam_mjcf()

        scene = newton.ModelBuilder()
        scene.rigid_gap = DEFAULT_SHAPE_GAP
        scene.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=ground_mu, gap=DEFAULT_SHAPE_GAP))

        grid_cols = int(np.ceil(np.sqrt(self.num_worlds)))
        self.world_origins = np.zeros((self.num_worlds, 3), dtype=np.float64)
        self.dynamic_body_maps: list[dict[str, int]] = []
        self.object_specs_by_world: list[dict[str, ObjectSpec]] = []

        self._body_offsets: list[int] = []
        self._q_offsets: list[int] = []
        self._qd_offsets: list[int] = []

        default_bimanual_home = tuple(float(x) for x in YAM_HOME_Q) * 2
        for w_idx, spec in enumerate(world_specs):
            wx = (w_idx % grid_cols) * world_spacing[0]
            wy = (w_idx // grid_cols) * world_spacing[1]
            self.world_origins[w_idx] = (wx, wy, 0.0)

            home_q = spec.home_q if len(spec.home_q) == YAM_BIMANUAL_DOFS else default_bimanual_home
            wb = newton.ModelBuilder()
            _add_bimanual_yam_to_builder(
                wb,
                self.mjcf_path,
                home_q[:YAM_DOFS_PER_ARM],
                home_q[YAM_DOFS_PER_ARM:YAM_BIMANUAL_DOFS],
                hide_visuals=hide_visuals,
            )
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

        # Map shape index -> world, robot flag, left/right EE flags for contact-force aggregation.
        shape_body = self.model.shape_body.numpy()
        self._shape_world = np.full(len(shape_body), -1, dtype=np.int32)
        self._shape_is_robot = np.zeros(len(shape_body), dtype=bool)
        self._shape_is_left_ee = np.zeros(len(shape_body), dtype=bool)
        self._shape_is_right_ee = np.zeros(len(shape_body), dtype=bool)
        for w in range(self.num_worlds):
            b0 = self._body_offsets[w]
            b1 = self._body_offsets[w + 1] if w + 1 < self.num_worlds else self.model.body_count
            self._shape_world[(shape_body >= b0) & (shape_body < b1)] = w
            self._shape_is_robot[(shape_body >= b0) & (shape_body < b0 + YAM_BIMANUAL_BODIES)] = True
            self._shape_is_left_ee[
                (shape_body >= b0 + YAM_LINK6_LOCAL_BODY) & (shape_body < b0 + YAM_BODIES_PER_ARM)
            ] = True
            self._shape_is_right_ee[
                (shape_body >= b0 + YAM_BODIES_PER_ARM + YAM_LINK6_LOCAL_BODY)
                & (shape_body < b0 + YAM_BIMANUAL_BODIES)
            ] = True

        joint_child = self.model.joint_child.numpy()
        joint_qd_start = self.model.joint_qd_start.numpy()
        self._body_to_qd_start: dict[int, int] = {
            int(child): int(joint_qd_start[j]) for j, child in enumerate(joint_child)
        }

        self._sim_time = 0.0
        self.reset()

    def reset(self) -> list[dict[str, Any]]:
        """Reset all worlds to initial bimanual poses and object velocities."""
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self._sim_time = 0.0

        default_bimanual_home = tuple(float(x) for x in YAM_HOME_Q) * 2
        qd_init = self.model.joint_qd.numpy().copy()
        target_q = np.zeros(self.control.joint_target_q.shape, dtype=np.float32)
        for w, spec in enumerate(self.world_specs):
            q0 = self._q_offsets[w]
            home_q = spec.home_q if len(spec.home_q) == YAM_BIMANUAL_DOFS else default_bimanual_home
            target_q[q0 : q0 + YAM_BIMANUAL_DOFS] = home_q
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

    def _compute_world_forces(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return per-world (robot_contact_norm[W], left_ee_cf[W,3], right_ee_cf[W,3], max_joint_force[W])."""
        robot_cf = np.zeros(self.num_worlds, dtype=np.float64)
        left_ee_cf = np.zeros((self.num_worlds, 3), dtype=np.float64)
        right_ee_cf = np.zeros((self.num_worlds, 3), dtype=np.float64)
        max_jf = np.zeros(self.num_worlds, dtype=np.float64)

        cnt = int(self.contacts.rigid_contact_count.numpy()[0])
        if cnt > 0 and self.observables.contact_f is not None:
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
                    robot_cf[w] = max(robot_cf[w], float(f_norm[idx]))
                if self._shape_is_left_ee[a]:
                    left_ee_cf[w] += cf[idx]
                elif self._shape_is_left_ee[b]:
                    left_ee_cf[w] -= cf[idx]
                if self._shape_is_right_ee[a]:
                    right_ee_cf[w] += cf[idx]
                elif self._shape_is_right_ee[b]:
                    right_ee_cf[w] -= cf[idx]

        if self.observables.body_parent_f is not None:
            bpf = self.observables.body_parent_f.numpy()
            for w in range(self.num_worlds):
                b0 = self._body_offsets[w]
                left_w = bpf[b0 + 1 : b0 + YAM_BODIES_PER_ARM, :3]
                right_w = bpf[b0 + YAM_BODIES_PER_ARM + 1 : b0 + YAM_BIMANUAL_BODIES, :3]
                max_jf[w] = float(
                    max(
                        np.linalg.norm(left_w, axis=-1).max(),
                        np.linalg.norm(right_w, axis=-1).max(),
                    )
                )

        return robot_cf, left_ee_cf, right_ee_cf, max_jf

    def get_observations(self) -> list[dict[str, Any]]:
        """Build clean, world-local bimanual System-1 observation dicts for all parallel worlds."""
        q_all = self.state_0.joint_q.numpy()
        qd_all = self.state_0.joint_qd.numpy()
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        robot_cf, left_cf, right_cf, _ = self._compute_world_forces()

        joint_limits = {
            "lower": YAM_JOINT_LOWER.copy(),
            "upper": YAM_JOINT_UPPER.copy(),
            "vel_max": YAM_VEL_LIMIT.copy(),
        }

        obs_list: list[dict[str, Any]] = []
        for w, spec in enumerate(self.world_specs):
            origin = self.world_origins[w]
            q0 = self._q_offsets[w]
            qd0 = self._qd_offsets[w]
            b0 = self._body_offsets[w]

            q16 = q_all[q0 : q0 + YAM_BIMANUAL_DOFS].astype(np.float64)
            qd16 = qd_all[qd0 : qd0 + YAM_BIMANUAL_DOFS].astype(np.float64)

            def _arm_obs(arm_idx: int, base_pos: np.ndarray, ee_cf_vec: np.ndarray) -> dict[str, Any]:
                l6_idx = b0 + arm_idx * YAM_BODIES_PER_ARM + YAM_LINK6_LOCAL_BODY
                l6_pos = body_q[l6_idx, :3].astype(np.float64) - origin
                l6_quat = body_q[l6_idx, 3:7].astype(np.float64)
                l6_R = quat_to_rot(l6_quat)
                tcp_pos = l6_pos + l6_R @ YAM_TCP_IN_LINK6
                l6_lin = body_qd[l6_idx, :3].astype(np.float64)
                l6_ang = body_qd[l6_idx, 3:6].astype(np.float64)
                tcp_vel = l6_lin + np.cross(l6_ang, l6_R @ YAM_TCP_IN_LINK6)
                qa = q16[arm_idx * 8 : (arm_idx + 1) * 8]
                qda = qd16[arm_idx * 8 : (arm_idx + 1) * 8]
                return {
                    "q": qa,
                    "qd": qda,
                    "ee_pos": tcp_pos,
                    "ee_quat": l6_quat,
                    "ee_vel": tcp_vel,
                    "gripper_width": float(qa[6] - qa[7]),
                    "base_pos": base_pos.copy(),
                    "ee_contact_force": ee_cf_vec.copy(),
                }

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
                    "q": q16,
                    "qd": qd16,
                    "left": _arm_obs(0, YAM_LEFT_BASE_POS, left_cf[w]),
                    "right": _arm_obs(1, YAM_RIGHT_BASE_POS, right_cf[w]),
                    "objects": objects_obs,
                    "goal": dict(spec.goal),
                    "contact_force_norm": float(robot_cf[w]),
                    "joint_limits": joint_limits,
                }
            )
        return obs_list

    def step(
        self,
        actions: list[Any],
        *,
        current_obs: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
        """Apply batched 16-DOF bimanual actions and step SolverSteel."""
        if current_obs is None:
            current_obs = self.get_observations()

        target_q = np.zeros(self.control.joint_target_q.shape, dtype=np.float32)
        for w, (act, obs) in enumerate(zip(actions, current_obs, strict=True)):
            q_target = _parse_bimanual_action(act, obs)
            q0 = self._q_offsets[w]
            target_q[q0 : q0 + YAM_BIMANUAL_DOFS] = q_target.astype(np.float32)

        wp.copy(self.control.joint_target_q, wp.array(target_q, dtype=wp.float32, device=self.device))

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
        cf, _, _, jf = self._compute_world_forces()
        next_obs = self.get_observations()
        return next_obs, {"contact_force_n": cf, "joint_force_n": jf}

    def run_policy(
        self,
        policy_source: str,
        *,
        task_name: str,
        episode_seconds: float,
        evaluator: Callable[[list[dict[str, Any]], list[WorldSceneSpec], dict[str, Any]], tuple[list[bool], list[dict[str, Any]]]],
        latency_cap_ms: float = 5.0,
        force_limits: ForceLimits | None = None,
        perturbation_fn: Callable[[YamBimanualSteelEnv, int, float], None] | None = None,
        on_step_callback: Callable[[YamBimanualSteelEnv, int, list[dict[str, Any]], dict[str, np.ndarray], LatencyStats], None] | None = None,
    ) -> RolloutReport:
        """Run an untrusted bimanual policy.py through the sandboxed real-time runner."""
        limits = force_limits or ForceLimits(max_contact_force_n=200.0, max_joint_force_n=300.0, max_object_speed_mps=3.5)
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

                    if step_idx % max(1, int(round(0.5 * self.control_hz))) == 0 or step_idx == n_steps - 1:
                        for w, obs in enumerate(obs_list):
                            step_history_samples[w].append(
                                {
                                    "t": round(obs["t"], 2),
                                    "left_ee": [round(float(x), 3) for x in obs["left"]["ee_pos"]],
                                    "right_ee": [round(float(x), 3) for x in obs["right"]["ee_pos"]],
                                    "left_g": round(float(obs["left"]["gripper_width"]), 4),
                                    "right_g": round(float(obs["right"]["gripper_width"]), 4),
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
