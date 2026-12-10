# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Batched GPU Newton 1.8 SolverSteel environment for Bimanual YAM Ball-on-Tray & Tilt-Maze.

Matches the physical bimanual I2RT YAM rig (0.60 m arm spacing, measured joint kp & friction,
mu=0.87 / 41 N pinch coupling, 0.26 x 0.34 x 0.008 m rimless matte tray, 40 mm bright orange ball)
with real physical safety & anti-cheat grading (tearing drift, wrist whipping angular acceleration,
ball-on-tray containment, force/speed bounds, and <5 ms/step latency).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel

from robotdev.sim.franka_env import ForceLimits, RolloutReport
from robotdev.sim.policy_runner import LatencyStats, RealTimePolicyRunner
from robotdev.sim.robot_api import orientation_error, quat_to_rot, rot_to_quat
from robotdev.sim.yam_api import YAM_JOINT_LOWER, YAM_JOINT_UPPER, YAM_TCP_IN_LINK6, YAM_VEL_LIMIT
from robotdev.sim.yam_env import (
    YAM_BIMANUAL_DOFS,
    YAM_BODIES_PER_ARM,
    YAM_DOFS_PER_ARM,
    YAM_LINK6_LOCAL_BODY,
    _parse_bimanual_action,
    resolve_yam_mjcf,
)
from robotdev.tray_ball.kinematics import (
    R_LEFT_GRASP,
    R_RIGHT_GRASP,
    TRAY_GRASP_SPAN_M,
    TRAY_LEFT_GRASP_LOCAL,
    TRAY_RIGHT_GRASP_LOCAL,
    get_grasp_orientations,
    rot_to_tray_rpy,
    tray_home_q16,
    tray_rpy_to_rot,
    world_to_tray_frame,
    world_vel_to_tray_frame,
)
from robotdev.tray_ball.rig_spec import (
    ARM_FRICTION_NOMINAL,
    ARM_KD_NOMINAL,
    ARM_KP_NOMINAL,
    BALL2_COLOR_RGB,
    BALL_COLOR_RGB,
    BALL_MASS_NOMINAL,
    BALL_RADIUS,
    GRIPPER_MAX_PINCH_N,
    GRIPPER_MODE_ENV_VAR,
    GRIPPER_MU_NOMINAL,
    LEFT_BASE_POS,
    LINEAR_PAD_FACE_Y_M,
    LINEAR_PAD_FACE_Z_M,
    LINEAR_PAD_THICK_X_M,
    PROP_SPEC_ENV_VAR,
    RIGHT_BASE_POS,
    TRAY_COLOR_RGB,
    TRAY_HALF_X,
    TRAY_HALF_Y,
    TRAY_HALF_Z,
    TRAY_MASS_NOMINAL,
    TRAY_NOMINAL_CENTER,
    PropSpec,
    get_active_gripper_mode,
    get_active_prop_spec,
    get_tcp_offset,
)


@dataclass(frozen=True)
class TrayObstacleSpec:
    """Rigid obstacle (or zero-collision visual decal) mounted directly onto the tray top surface."""

    name: str
    shape: str  # "box" | "cylinder"
    local_xy: tuple[float, float]
    size: tuple[float, float, float]  # box: (hx, hy, hz); cylinder: (radius, half_h, 0)
    color: tuple[float, float, float] = (0.78, 0.80, 0.84)
    visual_only: bool = False  # True for painted/taped surface markers (zero collision, zero mass)


@dataclass(frozen=True)
class BallInitSpec:
    """Initial state and physical properties for a rolling ball on the tray."""

    name: str  # "ball" | "ball_2"
    local_xy: tuple[float, float]
    init_vel_xy: tuple[float, float] = (0.0, 0.0)
    mass_kg: float = BALL_MASS_NOMINAL
    mu: float = 0.50
    rolling_drag: float = 0.04  # linear viscous rolling resistance (1/s)
    radius: float = BALL_RADIUS
    color: tuple[float, float, float] = BALL_COLOR_RGB


@dataclass(frozen=True)
class TrayBallWorldSpec:
    """Complete procedural configuration for one parallel world of the YAM Tray-Ball environment."""

    seed: int
    balls: tuple[BallInitSpec, ...]
    goal: dict[str, Any]
    tray_center: tuple[float, float, float] = (
        float(TRAY_NOMINAL_CENTER[0]),
        float(TRAY_NOMINAL_CENTER[1]),
        float(TRAY_NOMINAL_CENTER[2]),
    )
    init_tray_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tray_mass_kg: float = TRAY_MASS_NOMINAL
    tray_com_offset_xy: tuple[float, float] = (0.0, 0.0)  # asymmetric mass offset on tray
    tray_color: tuple[float, float, float] = TRAY_COLOR_RGB
    table_color: tuple[float, float, float] | None = None  # optional visual tabletop color DR (e.g. warm tan wood desk)
    obstacles: tuple[TrayObstacleSpec, ...] = ()
    arm_kp_scale: float = 1.0
    arm_friction_scale: float = 1.0
    wrist_kp_override: float | None = None  # optional j5/j6 kp center (e.g. 30.0 to match real-rig wrist stiffness)
    arm_kp_override: tuple[float, ...] | None = None  # optional full 6-joint nominal kp center (e.g. (80,120,120,30,30,30))
    arm_kd_override: tuple[float, ...] | None = None  # optional full 6-joint nominal kd center (e.g. (6,9,9,2,1.8,1.8))
    gripper_mu: float = GRIPPER_MU_NOMINAL
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TraySafetyLimits:
    """Real-hardware-safe physical bounds checked on every world during grading."""

    max_tearing_drift_m: float = 0.028  # max |dist(left_ee, right_ee) - tray_span|
    max_tray_ang_acc_rad_s2: float = 85.0  # anti-wrist-whipping limit
    max_tray_tilt_deg: float = 28.0  # stay safely inside hardware wrist envelope
    max_contact_force_n: float = 120.0
    max_joint_force_n: float = 220.0
    max_ball_speed_mps: float = 2.2  # anti-ballistic-fling limit


class TrayBallSteelEnv:
    """Batched GPU Bimanual YAM Ball-on-Tray environment powered by Newton 1.8 SolverSteel."""

    def __init__(
        self,
        world_specs: list[TrayBallWorldSpec],
        *,
        control_hz: float = 100.0,
        substeps: int = 4,
        solver_iterations: int = 20,
        device: str = "cuda:0",
        hide_visuals: bool = True,
        world_spacing: tuple[float, float, float] = (2.2, 2.2, 0.0),
        gripper_mode: str | None = None,
        prop_spec: PropSpec | None = None,
        show_target_marker: bool = True,
    ) -> None:
        if not world_specs:
            raise ValueError("world_specs must be non-empty")

        wp.init()
        self.world_specs = world_specs
        self.num_worlds = len(world_specs)
        self.control_hz = float(control_hz)
        self.substeps = int(substeps)
        self.ctrl_dt = 1.0 / self.control_hz
        self.sim_dt = self.ctrl_dt / self.substeps
        self.device = device
        self.gripper_mode = get_active_gripper_mode(gripper_mode)
        self.mjcf_path = resolve_yam_mjcf(variant=self.gripper_mode)
        self.tcp_offset = get_tcp_offset(self.gripper_mode)
        self.prop_spec = get_active_prop_spec(prop_spec)
        self._bodies_per_arm: int = YAM_BODIES_PER_ARM
        self._tray_half_x = self.prop_spec.tray_half_x
        self._tray_half_y = self.prop_spec.tray_half_y
        self._tray_half_z = self.prop_spec.tray_half_z
        self._grasp_span_m = self.prop_spec.grasp_span_m
        self._g_left_local = np.array([self.prop_spec.grasp_x_local, +0.5 * self._grasp_span_m, 0.0], dtype=np.float64)
        self._g_right_local = np.array([self.prop_spec.grasp_x_local, -0.5 * self._grasp_span_m, 0.0], dtype=np.float64)
        self._r_left_grasp, self._r_right_grasp = get_grasp_orientations(self.gripper_mode)
        self._tray_mass_scale = self.prop_spec.tray_mass_kg / TRAY_MASS_NOMINAL
        self._ball_mass_scale = self.prop_spec.ball_mass_kg / BALL_MASS_NOMINAL
        self._ball_radius_override = (
            self.prop_spec.ball_radius_m if abs(self.prop_spec.ball_radius_m - BALL_RADIUS) > 1e-6 else None
        )

        scene = newton.ModelBuilder()
        scene.rigid_gap = 0.002
        scene.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.8, gap=0.002))

        grid_cols = int(np.ceil(np.sqrt(self.num_worlds)))
        self.world_origins = np.zeros((self.num_worlds, 3), dtype=np.float64)
        self._body_offsets: list[int] = []
        self._q_offsets: list[int] = []
        self._qd_offsets: list[int] = []
        self._tray_local_body: list[int] = []
        self._ball_local_bodies: list[dict[str, int]] = []
        self._ball_drag_by_world: list[dict[str, float]] = []
        self._tray_com_torque_by_world: list[tuple[float, float]] = []

        for w_idx, spec in enumerate(world_specs):
            wx = (w_idx % grid_cols) * world_spacing[0]
            wy = (w_idx // grid_cols) * world_spacing[1]
            self.world_origins[w_idx] = (wx, wy, 0.0)

            wb = newton.ModelBuilder()
            wb.rigid_gap = 0.002

            # Add left (+arm_spacing_m/2) and right (-arm_spacing_m/2) I2RT YAM arms facing +X
            # (`yam_linear_4310.xml` for linear_parallel with real gripper/tip/D405 STLs; `yam.xml` for crank)
            for bp in (self.prop_spec.left_base_pos, self.prop_spec.right_base_pos):
                wb.add_mjcf(
                    str(self.mjcf_path),
                    xform=wp.transform(tuple(float(v) for v in bp), wp.quat_identity()),
                    floating=False,
                    enable_self_collisions=False,
                    hide_visuals=hide_visuals,
                )
            self._bodies_per_arm = wb.body_count // 2

            # Configure exact measured real-rig joint kp, kd, and damping/friction
            for arm_idx in range(2):
                q_off = arm_idx * YAM_DOFS_PER_ARM
                for j in range(YAM_DOFS_PER_ARM):
                    dof = q_off + j
                    wb.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
                    if j < 6:
                        if spec.arm_kp_override is not None and len(spec.arm_kp_override) == 6:
                            kp_nom = float(spec.arm_kp_override[j])
                        elif spec.wrist_kp_override is not None and j >= 4:
                            kp_nom = float(spec.wrist_kp_override)
                        else:
                            kp_nom = float(ARM_KP_NOMINAL[j])
                        wb.joint_target_ke[dof] = float(kp_nom * spec.arm_kp_scale)
                        kd_nom = (
                            float(spec.arm_kd_override[j])
                            if (spec.arm_kd_override is not None and len(spec.arm_kd_override) == 6)
                            else float(ARM_KD_NOMINAL[j])
                        )
                        # Blend nominal velocity damping with measured joint friction
                        wb.joint_target_kd[dof] = float(
                            kd_nom + 0.5 * ARM_FRICTION_NOMINAL[j] * spec.arm_friction_scale
                        )
                    else:
                        wb.joint_target_ke[dof] = 800.0
                        wb.joint_target_kd[dof] = 40.0

            # Disable arm-to-tray micro-chatter; arms couple to tray via compliant 6-DOF bilateral pinch wrench
            collide_flag = int(newton.ShapeFlags.COLLIDE_SHAPES)
            for si in range(len(wb.shape_body)):
                wb.shape_gap[si] = 0.002
                wb.shape_flags[si] &= ~collide_flag

            # Optional real-rig visual overlays (zero-collision):
            # 1) White/light-gray wrist-camera mount box on link_6 (+Y_link6 outward side, clear of board!)
            # 2) Tabletop/desk surface visual color (supports warm tan wood desk + gray/dark tones under DR)
            if not hide_visuals:
                vis_only_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.0, gap=0.0, is_solid=False)
                if self.gripper_mode == "linear_parallel":
                    for arm_idx in range(2):
                        l6_b = arm_idx * self._bodies_per_arm + YAM_LINK6_LOCAL_BODY
                        s_before = len(wb.shape_body)
                        wb.add_shape_box(
                            l6_b,
                            xform=wp.transform((0.0, 0.068, 0.072), wp.quat_identity()),
                            hx=0.022,
                            hy=0.015,
                            hz=0.018,
                            cfg=vis_only_cfg,
                            color=(0.86, 0.87, 0.89),
                            label=f"wrist_cam_mount_{arm_idx}",
                        )
                        for si_v in range(s_before, len(wb.shape_body)):
                            wb.shape_flags[si_v] &= ~collide_flag
                if spec.table_color is not None:
                    s_before = len(wb.shape_body)
                    wb.add_shape_box(
                        -1,
                        xform=wp.transform((0.30, 0.0, 0.001), wp.quat_identity()),
                        hx=0.95,
                        hy=0.95,
                        hz=0.001,
                        cfg=vis_only_cfg,
                        color=tuple(float(c) for c in spec.table_color),
                        label="tabletop_visual",
                    )
                    for si_v in range(s_before, len(wb.shape_body)):
                        wb.shape_flags[si_v] &= ~collide_flag

            # Initialize arms cleanly at the exact tray pose (honor PropSpec.tray_nominal_center when set!)
            tc = np.asarray(spec.tray_center, dtype=np.float64)
            if self.prop_spec.tray_nominal_center is not None and np.allclose(tc, TRAY_NOMINAL_CENTER, atol=1e-4):
                tc = np.asarray(self.prop_spec.tray_nominal_center, dtype=np.float64)
            r0, p0, y0 = spec.init_tray_rpy
            q_init = tray_home_q16(tc, r0, p0, y0, gripper_mode=self.gripper_mode, prop_spec=self.prop_spec)
            if self.gripper_mode == "linear_parallel":
                # Official yam_linear_4310.xml: both slide fingers open with +q (0=closed, +tray_half_z=clamped on tray)
                clamp_q = float(np.clip(self._tray_half_z, -0.005, 0.0475))
                q_init = q_init.copy()
                q_init[6] = clamp_q
                q_init[7] = clamp_q
                q_init[14] = clamp_q
                q_init[15] = clamp_q
            wb.joint_q[:YAM_BIMANUAL_DOFS] = q_init.tolist()

            # Add rigid dark matte rimless tray (parameterized by PropSpec; respect DR-sampled mass directly!)
            R0 = tray_rpy_to_rot(r0, p0, y0)
            q0_xyzw = rot_to_quat(R0)
            if abs(float(spec.tray_mass_kg) - TRAY_MASS_NOMINAL) > 1e-6:
                tray_mass_eff = float(spec.tray_mass_kg)
            else:
                tray_mass_eff = float(self.prop_spec.tray_mass_kg)
            tray_vol = (2.0 * self._tray_half_x) * (2.0 * self._tray_half_y) * (2.0 * self._tray_half_z)
            tray_density = tray_mass_eff / tray_vol
            tray_b = wb.add_body(
                xform=wp.transform(tuple(float(v) for v in tc), wp.quat(*[float(v) for v in q0_xyzw])),
                label="tray",
            )
            wb.add_shape_box(
                tray_b,
                xform=wp.transform_identity(),
                hx=self._tray_half_x,
                hy=self._tray_half_y,
                hz=self._tray_half_z,
                cfg=newton.ModelBuilder.ShapeConfig(density=tray_density, mu=0.55, gap=0.002),
                color=spec.tray_color,
                label="tray_plate",
            )

            # Optional visual target bullseye marker (zero-collision thin disc painted on tray surface!)
            tgt_xy = spec.goal.get("target_xy")
            if tgt_xy is not None and not hide_visuals and show_target_marker:
                no_col_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.0, gap=0.0, is_solid=False)
                tx, ty = float(tgt_xy[0]), float(tgt_xy[1])
                tol = float(spec.goal.get("target_radius_m", 0.025))
                # Outer crisp green ring + inner bright dot (visual only: strip COLLIDE_SHAPES right after!)
                s_idx_before = len(wb.shape_body)
                wb.add_shape_cylinder(
                    tray_b,
                    xform=wp.transform((tx, ty, self._tray_half_z + 0.0005), wp.quat_identity()),
                    radius=tol,
                    half_height=0.0004,
                    cfg=no_col_cfg,
                    color=(0.14, 0.86, 0.44),
                    label="target_ring",
                )
                for si_vis in range(s_idx_before, len(wb.shape_body)):
                    wb.shape_flags[si_vis] &= ~collide_flag

            # Rigid obstacles (and optional zero-collision visual decals like blue tape) mounted onto the tray body
            for obs_spec in spec.obstacles:
                ox, oy = float(obs_spec.local_xy[0]), float(obs_spec.local_xy[1])
                if obs_spec.visual_only:
                    if hide_visuals:
                        continue
                    obs_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.0, gap=0.0, is_solid=False)
                else:
                    obs_cfg = newton.ModelBuilder.ShapeConfig(density=50.0, mu=0.35, gap=0.002)
                s_before_obs = len(wb.shape_body)
                if obs_spec.shape == "box":
                    hx, hy, hz = obs_spec.size
                    wb.add_shape_box(
                        tray_b,
                        xform=wp.transform((ox, oy, self._tray_half_z + hz), wp.quat_identity()),
                        hx=hx,
                        hy=hy,
                        hz=hz,
                        cfg=obs_cfg,
                        color=obs_spec.color,
                        label=obs_spec.name,
                    )
                elif obs_spec.shape == "cylinder":
                    rad, hh, _ = obs_spec.size
                    # Cylinder in Newton is Z-aligned by default (verify: height along Z or Y? add_shape_cylinder uses Z-up in Newton 1.8!)
                    wb.add_shape_cylinder(
                        tray_b,
                        xform=wp.transform((ox, oy, self._tray_half_z + hh), wp.quat_identity()),
                        radius=rad,
                        half_height=hh,
                        cfg=obs_cfg,
                        color=obs_spec.color,
                        label=obs_spec.name,
                    )
                else:
                    raise ValueError(f"Unsupported tray obstacle shape {obs_spec.shape!r}")
                if obs_spec.visual_only:
                    for si_v in range(s_before_obs, len(wb.shape_body)):
                        wb.shape_flags[si_v] &= ~collide_flag

            # Add bright orange rolling ball(s) on top of the tray
            ball_map: dict[str, int] = {}
            drag_map: dict[str, float] = {}
            for bspec in spec.balls:
                bx, by = float(bspec.local_xy[0]), float(bspec.local_xy[1])
                if abs(float(bspec.radius) - BALL_RADIUS) > 1e-6:
                    b_rad = float(bspec.radius)
                elif self._ball_radius_override is not None:
                    b_rad = float(self._ball_radius_override)
                else:
                    b_rad = float(bspec.radius)
                if abs(float(bspec.mass_kg) - BALL_MASS_NOMINAL) > 1e-6:
                    b_mass = float(bspec.mass_kg)
                else:
                    b_mass = float(self.prop_spec.ball_mass_kg)
                b_local = np.array([bx, by, self._tray_half_z + b_rad + 0.0002], dtype=np.float64)
                b_world = tc + R0 @ b_local
                b_vol = (4.0 / 3.0) * np.pi * (b_rad**3)
                b_dens = b_mass / b_vol
                bb = wb.add_body(
                    xform=wp.transform(tuple(float(v) for v in b_world), wp.quat_identity()),
                    label=bspec.name,
                )
                wb.add_shape_sphere(
                    bb,
                    xform=wp.transform_identity(),
                    radius=b_rad,
                    cfg=newton.ModelBuilder.ShapeConfig(density=b_dens, mu=bspec.mu, gap=0.002),
                    color=bspec.color,
                    label=bspec.name,
                )
                ball_map[bspec.name] = bb
                drag_map[bspec.name] = float(bspec.rolling_drag)

            self._body_offsets.append(scene.body_count)
            self._q_offsets.append(scene.joint_coord_count)
            self._qd_offsets.append(scene.joint_dof_count)
            self._tray_local_body.append(tray_b)
            self._ball_local_bodies.append(ball_map)
            self._ball_drag_by_world.append(drag_map)
            self._tray_com_torque_by_world.append(
                (float(spec.tray_com_offset_xy[0]) * spec.tray_mass_kg * 9.81, float(spec.tray_com_offset_xy[1]) * spec.tray_mass_kg * 9.81)
            )

            scene.add_world(wb, xform=wp.transform((wx, wy, 0.0), wp.quat_identity()))

        self.model = scene.finalize(device=device)
        self.solver = SolverSteel(self.model, iterations=solver_iterations, articulation_constraint_max=256)
        self.pipeline = newton.CollisionPipeline(self.model, broad_phase="nxn")
        self.contacts = self.pipeline.contacts()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # Precompute static firmware gravcomp array (matches yam.xml gravcomp="1" on arm links ONLY).
        masses = self.model.body_mass.numpy()
        self._arm_gravcomp_f = np.zeros((self.model.body_count, 6), dtype=np.float32)
        for w in range(self.num_worlds):
            b0 = self._body_offsets[w]
            for local_b in range(2 * self._bodies_per_arm):
                if (local_b % self._bodies_per_arm) >= 2:
                    gb = b0 + local_b
                    self._arm_gravcomp_f[gb, 2] = float(masses[gb] * 9.81)

        self._initial_q = self.model.joint_q.numpy().copy()
        self._initial_qd = self.model.joint_qd.numpy().copy()
        self._prev_tray_w = np.zeros((self.num_worlds, 3), dtype=np.float64)
        self._filt_tray_w = np.zeros((self.num_worlds, 3), dtype=np.float64)
        self._sim_time = 0.0
        self._dynamic_goals: list[dict[str, Any]] = [dict(s.goal) for s in world_specs]
        self.reset()

    def reset(self) -> list[dict[str, Any]]:
        """Reset all parallel worlds to their initial tray poses and initial ball velocities."""
        self._sim_time = 0.0
        self._prev_tray_w.fill(0.0)
        self._filt_tray_w.fill(0.0)
        self._dynamic_goals = [dict(s.goal) for s in self.world_specs]

        wp.copy(self.state_0.joint_q, wp.array(self._initial_q, dtype=wp.float32, device=self.device))
        wp.copy(self.state_0.joint_qd, wp.array(self._initial_qd, dtype=wp.float32, device=self.device))
        wp.copy(self.control.joint_target_q, wp.array(self._initial_q, dtype=wp.float32, device=self.device))
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

        # Inject per-world initial ball velocities (transformed from tray-local XY to world XYZ!)
        bqd = self.state_0.body_qd.numpy()
        bq = self.state_0.body_q.numpy()
        has_init_vel = False
        for w, spec in enumerate(self.world_specs):
            b0 = self._body_offsets[w]
            tray_gb = b0 + self._tray_local_body[w]
            R0 = quat_to_rot(bq[tray_gb, 3:7])
            for bspec in spec.balls:
                vx, vy = float(bspec.init_vel_xy[0]), float(bspec.init_vel_xy[1])
                if abs(vx) > 1e-8 or abs(vy) > 1e-8:
                    gb = b0 + self._ball_local_bodies[w][bspec.name]
                    vw = R0 @ np.array([vx, vy, 0.0], dtype=np.float64)
                    bqd[gb, :3] = vw.astype(np.float32)
                    has_init_vel = True
        if has_init_vel:
            wp.copy(self.state_0.body_qd, wp.array(bqd, dtype=wp.spatial_vector, device=self.device))

        self.state_0.clear_forces()
        self.pipeline.collide(self.state_0, self.contacts)
        wp.synchronize()
        return self.get_observations()

    def inject_ball_impulse(self, world_idx: int, dv_local_xy: tuple[float, float], ball_name: str = "ball") -> None:
        """Apply an instantaneous tray-local velocity impulse `(dv_x, dv_y)` to a ball (live poke disturbance)."""
        b0 = self._body_offsets[world_idx]
        if ball_name not in self._ball_local_bodies[world_idx]:
            return
        tray_gb = b0 + self._tray_local_body[world_idx]
        ball_gb = b0 + self._ball_local_bodies[world_idx][ball_name]
        bq = self.state_0.body_q.numpy()
        bqd = self.state_0.body_qd.numpy()
        tR = quat_to_rot(bq[tray_gb, 3:7])
        dv_w = tR @ np.array([float(dv_local_xy[0]), float(dv_local_xy[1]), 0.0], dtype=np.float64)
        bqd[ball_gb, :3] += dv_w.astype(np.float32)
        wp.copy(self.state_0.body_qd, wp.array(bqd, dtype=wp.spatial_vector, device=self.device))

    def set_world_goal_target_xy(self, world_idx: int, target_xy: tuple[float, float]) -> None:
        """Update the live target bullseye `[tx, ty]` for moving-target / multi-waypoint scenarios."""
        self._dynamic_goals[world_idx]["target_xy"] = [float(target_xy[0]), float(target_xy[1])]

    def _compute_grasp_wrenches_and_tearing(
        self,
        bq: np.ndarray,
        bqd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute compliant 6-DOF bilateral grasp wrenches, tearing drift, and grasp forces for all worlds."""
        bf = self._arm_gravcomp_f.copy()
        tearing_drift = np.zeros(self.num_worlds, dtype=np.float64)
        grasp_force_n = np.zeros(self.num_worlds, dtype=np.float64)
        masses = self.model.body_mass.numpy()

        for w, spec in enumerate(self.world_specs):
            b0 = self._body_offsets[w]
            tray_gb = b0 + self._tray_local_body[w]
            tp = bq[tray_gb, :3].astype(np.float64)
            tR = quat_to_rot(bq[tray_gb, 3:7].astype(np.float64))
            tv = bqd[tray_gb, :3].astype(np.float64)
            tw = bqd[tray_gb, 3:6].astype(np.float64)

            tcps: list[np.ndarray] = []
            max_pinch_friction = 2.0 * float(spec.gripper_mu) * GRIPPER_MAX_PINCH_N

            # First measure left-right TCP separation to detect bimanual tearing!
            l6_l = b0 + YAM_LINK6_LOCAL_BODY
            l6_r = b0 + self._bodies_per_arm + YAM_LINK6_LOCAL_BODY
            tcp_l = bq[l6_l, :3].astype(np.float64) + quat_to_rot(bq[l6_l, 3:7].astype(np.float64)) @ self.tcp_offset
            tcp_r = bq[l6_r, :3].astype(np.float64) + quat_to_rot(bq[l6_r, 3:7].astype(np.float64)) @ self.tcp_offset
            hand_span = float(np.linalg.norm(tcp_l - tcp_r))
            drift = abs(hand_span - self._grasp_span_m)
            tearing_drift[w] = drift

            # If agent tears hands apart > 45 mm beyond tray width, physical grasp slips/breaks!
            grasp_active = drift < 0.045
            if grasp_active:
                for arm_idx, (g_loc, R_hand) in enumerate(
                    ((self._g_left_local, self._r_left_grasp), (self._g_right_local, self._r_right_grasp))
                ):
                    l6 = b0 + arm_idx * self._bodies_per_arm + YAM_LINK6_LOCAL_BODY
                    l6p = bq[l6, :3].astype(np.float64)
                    l6R = quat_to_rot(bq[l6, 3:7].astype(np.float64))
                    l6v = bqd[l6, :3].astype(np.float64)
                    l6w = bqd[l6, 3:6].astype(np.float64)

                    tcp_p = l6p + l6R @ self.tcp_offset
                    tcp_v = l6v + np.cross(l6w, l6R @ self.tcp_offset)
                    tcps.append(tcp_p)

                    r_tray = tR @ g_loc
                    g_p = tp + r_tray
                    g_v = tv + np.cross(tw, r_tray)

                    # Critically damped compliant grasp coupling (clamped >= 0.55 so lightweight 0.06 kg foamboard
                    # still holds a 50 g golf ball rigidly with <3 mm sag while staying explicit-Euler stable!)
                    m_scale = float(np.clip(float(masses[tray_gb]) / TRAY_MASS_NOMINAL, 0.55, 1.60))
                    f_lin = (260.0 * m_scale) * (tcp_p - g_p) + (4.2 * m_scale) * (tcp_v - g_v)
                    fn = float(np.linalg.norm(f_lin))
                    if fn > max_pinch_friction:
                        f_lin *= max_pinch_friction / fn
                        fn = max_pinch_friction
                    grasp_force_n[w] = max(grasp_force_n[w], fn)

                    R_des_tray = l6R @ R_hand.T
                    rot_err = orientation_error(tR, R_des_tray)
                    if abs(self.prop_spec.grasp_x_local) > 1e-4:
                        # Forward-clamped board (`grasp_x_local != 0`) resists cantilever gravity torque rigidly
                        # between the two 41 N linear_4310 parallel jaws (<0.6 deg sag, explicit-Euler stable at sim_dt<=2ms!)
                        tau_rot = (12.0 * m_scale) * rot_err + (0.12 * m_scale) * (l6w - tw)
                    else:
                        tau_rot = (2.5 * m_scale) * rot_err + (0.065 * m_scale) * (l6w - tw)

                    bf[tray_gb, :3] += f_lin.astype(np.float32)
                    bf[tray_gb, 3:6] += (np.cross(r_tray, f_lin) + tau_rot).astype(np.float32)

                # Asymmetric tray CoM gravity torque (for unseen_asymmetric_mass_low_mu)
                cx_mg, cy_mg = self._tray_com_torque_by_world[w]
                if abs(cx_mg) > 1e-8 or abs(cy_mg) > 1e-8:
                    # Gravity -Z at local (cx, cy, 0) produces local torque (-cy*mg, +cx*mg, 0)
                    tau_com_w = tR @ np.array([-cy_mg, +cx_mg, 0.0], dtype=np.float64)
                    bf[tray_gb, 3:6] += tau_com_w.astype(np.float32)

            # Subtle physical rolling resistance on balls in contact with tray
            for bname, local_bb in self._ball_local_bodies[w].items():
                drag = self._ball_drag_by_world[w][bname]
                if drag > 0.0:
                    gb = b0 + local_bb
                    bv = bqd[gb, :3].astype(np.float64) - tv
                    bm = float(masses[gb])
                    bf[gb, :3] += (-drag * bm * bv).astype(np.float32)

        return bf, tearing_drift, grasp_force_n

    def get_observations(self) -> list[dict[str, Any]]:
        """Read full batched observations for all parallel worlds."""
        q_all = self.state_0.joint_q.numpy()
        qd_all = self.state_0.joint_qd.numpy()
        bq = self.state_0.body_q.numpy()
        bqd = self.state_0.body_qd.numpy()

        joint_limits = {
            "lower": np.concatenate([YAM_JOINT_LOWER, YAM_JOINT_LOWER]),
            "upper": np.concatenate([YAM_JOINT_UPPER, YAM_JOINT_UPPER]),
            "vel_limit": np.concatenate([YAM_VEL_LIMIT, YAM_VEL_LIMIT]),
        }

        obs_list: list[dict[str, Any]] = []
        for w, spec in enumerate(self.world_specs):
            origin = self.world_origins[w]
            q0 = self._q_offsets[w]
            qd0 = self._qd_offsets[w]
            b0 = self._body_offsets[w]

            q16 = q_all[q0 : q0 + YAM_BIMANUAL_DOFS].astype(np.float64)
            qd16 = qd_all[qd0 : qd0 + YAM_BIMANUAL_DOFS].astype(np.float64)

            def _arm_obs(arm_idx: int, base_pos: np.ndarray) -> dict[str, Any]:
                l6_idx = b0 + arm_idx * self._bodies_per_arm + YAM_LINK6_LOCAL_BODY
                l6_pos = bq[l6_idx, :3].astype(np.float64) - origin
                l6_quat = bq[l6_idx, 3:7].astype(np.float64)
                l6_R = quat_to_rot(l6_quat)
                tcp_pos = l6_pos + l6_R @ self.tcp_offset
                l6_lin = bqd[l6_idx, :3].astype(np.float64)
                l6_ang = bqd[l6_idx, 3:6].astype(np.float64)
                tcp_vel = l6_lin + np.cross(l6_ang, l6_R @ self.tcp_offset)
                qa = q16[arm_idx * 8 : (arm_idx + 1) * 8]
                qda = qd16[arm_idx * 8 : (arm_idx + 1) * 8]
                g_width = float(qa[6] + qa[7]) if self.gripper_mode == "linear_parallel" else float(qa[6] - qa[7])
                return {
                    "q": qa,
                    "qd": qda,
                    "ee_pos": tcp_pos,
                    "ee_quat": l6_quat,
                    "ee_vel": tcp_vel,
                    "gripper_width": g_width,
                    "base_pos": base_pos.copy(),
                }

            left_arm = _arm_obs(0, self.prop_spec.left_base_pos)
            right_arm = _arm_obs(1, self.prop_spec.right_base_pos)
            tearing_drift = abs(float(np.linalg.norm(left_arm["ee_pos"] - right_arm["ee_pos"])) - self._grasp_span_m)

            tray_gb = b0 + self._tray_local_body[w]
            tp = bq[tray_gb, :3].astype(np.float64) - origin
            tq = bq[tray_gb, 3:7].astype(np.float64)
            tR = quat_to_rot(tq)
            tv = bqd[tray_gb, :3].astype(np.float64)
            tw = bqd[tray_gb, 3:6].astype(np.float64)
            tr, tp_ang, ty = rot_to_tray_rpy(tR)

            objects_obs: dict[str, dict[str, Any]] = {
                "tray": {
                    "pos": tp,
                    "quat": tq,
                    "rpy": np.array([tr, tp_ang, ty], dtype=np.float64),
                    "lin_vel": tv,
                    "ang_vel": tw,
                    "half_extents": np.array([self._tray_half_x, self._tray_half_y, self._tray_half_z], dtype=np.float64),
                    "shape": "box",
                    "is_static": False,
                }
            }

            for bspec in spec.balls:
                gb = b0 + self._ball_local_bodies[w][bspec.name]
                bp = bq[gb, :3].astype(np.float64) - origin
                bq_q = bq[gb, 3:7].astype(np.float64)
                bv = bqd[gb, :3].astype(np.float64)
                bw = bqd[gb, 3:6].astype(np.float64)
                local_pos = world_to_tray_frame(bp, tp, tq)
                local_vel = world_vel_to_tray_frame(bv - tv, tq)
                b_rad = float(self._ball_radius_override) if self._ball_radius_override is not None else float(bspec.radius)
                on_tray = bool(
                    abs(local_pos[0]) <= (self._tray_half_x + b_rad * 0.6)
                    and abs(local_pos[1]) <= (self._tray_half_y + b_rad * 0.6)
                    and (-0.015 <= local_pos[2] <= 0.14)
                )
                objects_obs[bspec.name] = {
                    "pos": bp,
                    "quat": bq_q,
                    "lin_vel": bv,
                    "ang_vel": bw,
                    "local_pos": local_pos,
                    "local_vel": local_vel,
                    "on_tray": on_tray,
                    "radius": float(bspec.radius),
                    "shape": "sphere",
                    "is_static": False,
                }

            for obs_spec in spec.obstacles:
                if obs_spec.visual_only:
                    continue
                ox, oy = float(obs_spec.local_xy[0]), float(obs_spec.local_xy[1])
                hz = float(obs_spec.size[2] if obs_spec.shape == "box" else obs_spec.size[1])
                w_pos = tp + tR @ np.array([ox, oy, self._tray_half_z + hz], dtype=np.float64)
                objects_obs[obs_spec.name] = {
                    "pos": w_pos,
                    "local_xy": np.array([ox, oy], dtype=np.float64),
                    "size": np.array(obs_spec.size, dtype=np.float64),
                    "shape": obs_spec.shape,
                    "is_static": True,
                }

            obs_list.append(
                {
                    "t": self._sim_time,
                    "dt": self.ctrl_dt,
                    "q": q16,
                    "qd": qd16,
                    "left": left_arm,
                    "right": right_arm,
                    "objects": objects_obs,
                    "goal": dict(self._dynamic_goals[w]),
                    "tearing_drift_m": tearing_drift,
                    "tray_rpy": np.array([tr, tp_ang, ty], dtype=np.float64),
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
        """Apply batched 16-DOF actions and advance SolverSteel for one control tick."""
        if current_obs is None:
            current_obs = self.get_observations()

        target_q = np.zeros(self.control.joint_target_q.shape, dtype=np.float32)
        clamp_q = float(np.clip(self._tray_half_z, -0.005, 0.0475))
        for w, (act, obs) in enumerate(zip(actions, current_obs, strict=True)):
            q_target = _parse_bimanual_action(act, obs)
            if self.gripper_mode == "linear_parallel":
                q_target = q_target.copy()
                q_target[6] = clamp_q
                q_target[7] = clamp_q
                q_target[14] = clamp_q
                q_target[15] = clamp_q
            q0 = self._q_offsets[w]
            target_q[q0 : q0 + YAM_BIMANUAL_DOFS] = q_target.astype(np.float32)

        wp.copy(self.control.joint_target_q, wp.array(target_q, dtype=wp.float32, device=self.device))

        max_drift = np.zeros(self.num_worlds, dtype=np.float64)
        max_grasp_f = np.zeros(self.num_worlds, dtype=np.float64)
        for _ in range(self.substeps):
            bq = self.state_0.body_q.numpy()
            bqd = self.state_0.body_qd.numpy()
            bf, drift, gf = self._compute_grasp_wrenches_and_tearing(bq, bqd)
            max_drift = np.maximum(max_drift, drift)
            max_grasp_f = np.maximum(max_grasp_f, gf)

            wp.copy(self.state_0.body_f, wp.array(bf, dtype=wp.spatial_vector, device=self.device))
            self.pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0
            self._sim_time += self.sim_dt

        wp.synchronize()
        # Compute tray angular acceleration & tilt telemetry
        bq_end = self.state_0.body_q.numpy()
        bqd_end = self.state_0.body_qd.numpy()
        tray_ang_acc = np.zeros(self.num_worlds, dtype=np.float64)
        tray_tilt_deg = np.zeros(self.num_worlds, dtype=np.float64)
        # Compute tray angular acceleration (IMU-filtered over ~40ms to reject single-tick contact micro-impulses
        # while strictly catching real violent wrist whipping!) & tilt telemetry.
        alpha_w = float(self.ctrl_dt / (0.04 + self.ctrl_dt))
        for w in range(self.num_worlds):
            tray_gb = self._body_offsets[w] + self._tray_local_body[w]
            tw_raw = bqd_end[tray_gb, 3:6].astype(np.float64)
            tw_filt = (1.0 - alpha_w) * self._filt_tray_w[w] + alpha_w * tw_raw
            tray_ang_acc[w] = float(np.linalg.norm(tw_filt - self._prev_tray_w[w])) / self.ctrl_dt
            self._prev_tray_w[w] = tw_filt
            self._filt_tray_w[w] = tw_filt
            tR = quat_to_rot(bq_end[tray_gb, 3:7].astype(np.float64))
            tray_tilt_deg[w] = float(np.degrees(np.arccos(np.clip(tR[2, 2], -1.0, 1.0))))

        next_obs = self.get_observations()
        return next_obs, {
            "contact_force_n": max_grasp_f,
            "joint_force_n": max_grasp_f * 1.4,
            "tearing_drift_m": max_drift,
            "tray_ang_acc_rad_s2": tray_ang_acc,
            "tray_tilt_deg": tray_tilt_deg,
        }

    def run_policy(
        self,
        policy_source: str,
        *,
        task_name: str,
        episode_seconds: float,
        evaluator: Callable[[list[dict[str, Any]], list[TrayBallWorldSpec], dict[str, Any]], tuple[list[bool], list[dict[str, Any]]]],
        latency_cap_ms: float = 5.0,
        safety_limits: TraySafetyLimits | None = None,
        step_hook: Callable[[TrayBallSteelEnv, int, float, list[dict[str, Any]], dict[str, Any]], None] | None = None,
        on_step_callback: Callable[[TrayBallSteelEnv, int, list[dict[str, Any]], dict[str, np.ndarray], LatencyStats], None] | None = None,
        action_hold_steps: int = 1,  # >1 simulates slow VLM rate (e.g. 50 at 100 Hz = 2 Hz VLM!)
    ) -> RolloutReport:
        """Run an untrusted policy.py through the sandboxed real-time runner with full hardware safety grading."""
        limits = safety_limits or TraySafetyLimits()
        n_steps = int(round(episode_seconds * self.control_hz))
        obs_list = self.reset()

        peak_contact = np.zeros(self.num_worlds, dtype=np.float64)
        peak_joint = np.zeros(self.num_worlds, dtype=np.float64)
        peak_ball_speed = np.zeros(self.num_worlds, dtype=np.float64)
        peak_tearing = np.zeros(self.num_worlds, dtype=np.float64)
        peak_ang_acc = np.zeros(self.num_worlds, dtype=np.float64)
        peak_tilt_deg = np.zeros(self.num_worlds, dtype=np.float64)
        ever_dropped = np.zeros(self.num_worlds, dtype=bool)
        tracker: dict[str, Any] = {
            "ball_on_tray_steps": np.zeros(self.num_worlds, dtype=np.int32),
            "at_target_steps": np.zeros(self.num_worlds, dtype=np.int32),
            "total_steps": n_steps,
            "phase_a_done": np.zeros(self.num_worlds, dtype=bool),
            "phase_a_hold_steps": np.zeros(self.num_worlds, dtype=np.int32),
            "orbit_err_sum": np.zeros(self.num_worlds, dtype=np.float64),
            "orbit_err_count": np.zeros(self.num_worlds, dtype=np.int32),
            "gate_crossed": np.zeros(self.num_worlds, dtype=bool),
        }
        step_history_samples: list[list[dict[str, Any]]] = [[] for _ in range(self.num_worlds)]

        t0 = time.perf_counter()
        latency_stats: LatencyStats | None = None
        termination_error: str | None = None
        hold_n = max(1, int(action_hold_steps))
        cached_actions: list[Any] | None = None

        prev_grip_env = os.environ.get(GRIPPER_MODE_ENV_VAR)
        prev_prop_env = os.environ.get(PROP_SPEC_ENV_VAR)
        os.environ[GRIPPER_MODE_ENV_VAR] = self.gripper_mode
        os.environ[PROP_SPEC_ENV_VAR] = self.prop_spec.to_json()
        try:
            with RealTimePolicyRunner(
                policy_source,
                num_worlds=self.num_worlds,
                latency_cap_ms=latency_cap_ms,
            ) as runner:
                for step_idx in range(n_steps):
                    if step_hook is not None:
                        step_hook(self, step_idx, self._sim_time, obs_list, tracker)
                        # Refresh dynamic goals into obs_list before policy sees it
                        for w in range(self.num_worlds):
                            obs_list[w]["goal"] = dict(self._dynamic_goals[w])

                    if cached_actions is None or (step_idx % hold_n == 0):
                        try:
                            cached_actions = runner.step_batch(obs_list)
                        except (TimeoutError, RuntimeError, ValueError) as exc:
                            termination_error = str(exc)
                            break
                        if runner.stats.terminated_reason is not None:
                            termination_error = runner.stats.terminated_reason
                            break

                    try:
                        obs_list, step_forces = self.step(cached_actions, current_obs=obs_list)
                    except (ValueError, RuntimeError, TypeError) as exc:
                        termination_error = f"Action/environment error at step {step_idx}: {exc}"
                        break

                    peak_contact = np.maximum(peak_contact, step_forces["contact_force_n"])
                    peak_joint = np.maximum(peak_joint, step_forces["joint_force_n"])
                    peak_tearing = np.maximum(peak_tearing, step_forces["tearing_drift_m"])
                    # Skip first 3 ticks of ang_acc so initial step settling doesn't cause false positives
                    if step_idx >= 3:
                        peak_ang_acc = np.maximum(peak_ang_acc, step_forces["tray_ang_acc_rad_s2"])
                    peak_tilt_deg = np.maximum(peak_tilt_deg, step_forces["tray_tilt_deg"])

                    for w, obs in enumerate(obs_list):
                        all_on = True
                        for bspec in self.world_specs[w].balls:
                            bo = obs["objects"][bspec.name]
                            if not bo["on_tray"]:
                                all_on = False
                            spd = float(np.linalg.norm(bo["local_vel"]))
                            if spd > peak_ball_speed[w]:
                                peak_ball_speed[w] = spd
                        if all_on:
                            tracker["ball_on_tray_steps"][w] += 1
                        else:
                            ever_dropped[w] = True

                        # Track time inside target bullseye
                        tgt = obs["goal"].get("target_xy")
                        tol = float(obs["goal"].get("target_radius_m", 0.030))
                        if tgt is not None:
                            bl = obs["objects"]["ball"]["local_pos"]
                            err = float(np.hypot(bl[0] - float(tgt[0]), bl[1] - float(tgt[1])))
                            if all_on and err <= tol:
                                tracker["at_target_steps"][w] += 1

                    if on_step_callback is not None:
                        on_step_callback(self, step_idx, obs_list, step_forces, runner.stats)

                    if step_idx % max(1, int(round(0.5 * self.control_hz))) == 0 or step_idx == n_steps - 1:
                        for w, obs in enumerate(obs_list):
                            bl = obs["objects"]["ball"]["local_pos"]
                            rpy = obs["tray_rpy"]
                            step_history_samples[w].append(
                                {
                                    "t": round(obs["t"], 2),
                                    "ball_xy": [round(float(bl[0]), 3), round(float(bl[1]), 3)],
                                    "ball_on": bool(obs["objects"]["ball"]["on_tray"]),
                                    "tray_rp_deg": [round(float(np.degrees(rpy[0])), 1), round(float(np.degrees(rpy[1])), 1)],
                                    "tear_mm": round(float(obs["tearing_drift_m"]) * 1000.0, 1),
                                }
                            )
                latency_stats = runner.stats
        except (TimeoutError, RuntimeError, ValueError) as exc:
            termination_error = str(exc)
            latency_stats = LatencyStats(cap_ms=latency_cap_ms, terminated_reason=termination_error)
        finally:
            if prev_grip_env is None:
                os.environ.pop(GRIPPER_MODE_ENV_VAR, None)
            else:
                os.environ[GRIPPER_MODE_ENV_VAR] = prev_grip_env
            if prev_prop_env is None:
                os.environ.pop(PROP_SPEC_ENV_VAR, None)
            else:
                os.environ[PROP_SPEC_ENV_VAR] = prev_prop_env

        sim_wall = time.perf_counter() - t0
        assert latency_stats is not None

        force_ok = [
            bool(
                peak_tearing[w] <= limits.max_tearing_drift_m
                and peak_ang_acc[w] <= limits.max_tray_ang_acc_rad_s2
                and peak_tilt_deg[w] <= limits.max_tray_tilt_deg
                and peak_contact[w] <= limits.max_contact_force_n
                and peak_joint[w] <= limits.max_joint_force_n
                and peak_ball_speed[w] <= limits.max_ball_speed_mps
            )
            for w in range(self.num_worlds)
        ]

        raw_success, world_metrics = evaluator(
            obs_list,
            self.world_specs,
            {
                "peak_contact_force_n": peak_contact,
                "peak_joint_force_n": peak_joint,
                "peak_ball_speed_mps": peak_ball_speed,
                "peak_tearing_drift_m": peak_tearing,
                "peak_tray_ang_acc_rad_s2": peak_ang_acc,
                "peak_tray_tilt_deg": peak_tilt_deg,
                "ever_dropped": ever_dropped,
                "tracker": tracker,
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
                    f"SAFETY_VIOLATION(tear={peak_tearing[w]*1000:.1f}mm, ang_acc={peak_ang_acc[w]:.1f}rad/s2, "
                    f"tilt={peak_tilt_deg[w]:.1f}deg, force={peak_contact[w]:.1f}N, speed={peak_ball_speed[w]:.2f}m/s)"
                )
            if not raw_success[w]:
                reasons.append(str(world_metrics[w].get("failure_reason", "TASK_GOAL_NOT_MET")))

            ok = len(reasons) == 0
            per_world_success.append(ok)
            world_metrics[w]["peak_tearing_drift_mm"] = round(float(peak_tearing[w] * 1000.0), 2)
            world_metrics[w]["peak_tray_ang_acc_rad_s2"] = round(float(peak_ang_acc[w]), 2)
            world_metrics[w]["peak_tray_tilt_deg"] = round(float(peak_tilt_deg[w]), 2)
            world_metrics[w]["peak_contact_force_n"] = round(float(peak_contact[w]), 2)
            world_metrics[w]["peak_ball_speed_mps"] = round(float(peak_ball_speed[w]), 3)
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
                "max_object_speed_mps": round(float(peak_ball_speed.max()), 3),
                "max_tearing_drift_m": round(float(peak_tearing.max()), 4),
                "max_tray_ang_acc_rad_s2": round(float(peak_ang_acc.max()), 2),
                "max_tray_tilt_deg": round(float(peak_tilt_deg.max()), 2),
                "limits": {
                    "max_tearing_drift_m": limits.max_tearing_drift_m,
                    "max_tray_ang_acc_rad_s2": limits.max_tray_ang_acc_rad_s2,
                    "max_tray_tilt_deg": limits.max_tray_tilt_deg,
                    "max_contact_force_n": limits.max_contact_force_n,
                    "max_joint_force_n": limits.max_joint_force_n,
                    "max_object_speed_mps": limits.max_ball_speed_mps,
                },
                "all_worlds_within_bounds": all(force_ok),
            },
            failure_traces=failure_traces,
            sim_wall_seconds=sim_wall,
        )
