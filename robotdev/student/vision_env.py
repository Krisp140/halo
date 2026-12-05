# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Multi-view (overhead + dynamic wrist) Newton 1.8 RGB renderer and Domain Randomization utilities."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
from typing import Any

import newton.viewer as nv
import numpy as np
import warp as wp

from robotdev.sim.franka_env import ObjectSpec, WorldSceneSpec
from robotdev.sim.render import CameraSpec, look_at_pitch_yaw
from robotdev.sim.robot_api import quat_to_rot
from robotdev.sim.tasks.registry import TaskFamilySpec


@dataclass(frozen=True)
class DomainRandConfig:
    """Visual, camera, dynamics, and latency Domain Randomization config for Stage B."""

    enabled: bool = True
    # Scene/dynamics DR
    mass_scale_range: tuple[float, float] = (0.80, 1.20)
    friction_scale_range: tuple[float, float] = (0.75, 1.25)
    object_color_jitter: float = 0.18
    # Camera extrinsics DR (applied per episode)
    camera_pos_jitter_m: float = 0.022
    camera_angle_jitter_deg: float = 3.0
    # Image photometric DR (applied per step / during training)
    brightness_jitter: float = 0.18
    contrast_jitter: float = 0.18
    pixel_noise_std: float = 5.0
    cutout_prob: float = 0.20
    # Control delay DR (ticks of 1/control_hz delay)
    action_delay_steps_range: tuple[int, int] = (0, 2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


OVERHEAD_CAMERAS: dict[str, CameraSpec] = {
    "franka": CameraSpec(pos=(0.95, -0.52, 0.88), target=(0.42, 0.0, 0.12)),
    "yam": CameraSpec(pos=(0.92, -0.42, 0.78), target=(0.28, 0.0, 0.12)),
}


def apply_scene_domain_randomization(
    spec: WorldSceneSpec,
    rng: np.random.Generator,
    dr: DomainRandConfig,
) -> tuple[WorldSceneSpec, float]:
    """Return a domain-randomized copy of `spec` (mass, friction, RGB colors) and randomized ground_mu."""
    if not dr.enabled:
        return spec, 0.8

    new_objects: list[ObjectSpec] = []
    for obj in spec.objects:
        density = obj.density
        if not obj.is_static and density > 0.0:
            density = float(density * rng.uniform(*dr.mass_scale_range))
        mu = float(np.clip(obj.mu * rng.uniform(*dr.friction_scale_range), 0.15, 2.5))
        c = np.asarray(obj.color, dtype=np.float64) + rng.uniform(-dr.object_color_jitter, dr.object_color_jitter, size=3)
        c = np.clip(c, 0.08, 0.96)
        new_objects.append(
            replace(
                obj,
                density=density,
                mu=mu,
                color=(float(c[0]), float(c[1]), float(c[2])),
            )
        )
    ground_mu = float(np.clip(0.8 * rng.uniform(*dr.friction_scale_range), 0.02, 1.5))
    return replace(spec, objects=tuple(new_objects)), ground_mu


def compute_wrist_camera(obs: dict[str, Any], robot: str) -> CameraSpec:
    """Compute a dynamic wrist/close-up camera from strictly non-privileged proprioception (`ee_pos`, `ee_quat`)."""
    if robot == "franka":
        ee_pos = np.asarray(obs["ee_pos"], dtype=np.float64)
        ee_quat = np.asarray(obs["ee_quat"], dtype=np.float64)
        R = quat_to_rot(ee_quat)
        # Look along gripper +Z approach direction from a collar mount slightly behind/above the wrist.
        cam_pos = ee_pos - R @ np.array([0.10, 0.0, 0.14], dtype=np.float64) + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        target = ee_pos + R @ np.array([0.0, 0.0, 0.14], dtype=np.float64)
        cam_pos[2] = max(cam_pos[2], 0.08)
        return CameraSpec(
            pos=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
            target=(float(target[0]), float(target[1]), float(target[2])),
        )
    if robot == "yam":
        l_pos = np.asarray(obs["left"]["ee_pos"], dtype=np.float64)
        r_pos = np.asarray(obs["right"]["ee_pos"], dtype=np.float64)
        mid = 0.5 * (l_pos + r_pos)
        # Dynamic close-up front-wrist camera tracking the bimanual manipulation zone with full workspace framing.
        cam_pos = np.array([mid[0] + 0.56, mid[1] + 0.04, max(mid[2] + 0.36, 0.34)], dtype=np.float64)
        target = np.array([mid[0], mid[1], max(mid[2] - 0.06, 0.04)], dtype=np.float64)
        return CameraSpec(
            pos=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
            target=(float(target[0]), float(target[1]), float(target[2])),
        )
    raise ValueError(f"Unsupported robot {robot!r}")


def apply_photometric_jitter(
    img_uint8: np.ndarray,
    rng: np.random.Generator,
    dr: DomainRandConfig,
) -> np.ndarray:
    """Apply lightweight per-episode/per-frame photometric jitter (brightness, contrast, noise)."""
    if not dr.enabled:
        return img_uint8
    arr = img_uint8.astype(np.float32)
    alpha = float(1.0 + rng.uniform(-dr.contrast_jitter, dr.contrast_jitter))
    beta = float(rng.uniform(-dr.brightness_jitter, dr.brightness_jitter) * 255.0)
    arr = (arr - 127.5) * alpha + 127.5 + beta
    if dr.pixel_noise_std > 0.0:
        arr = arr + rng.normal(0.0, dr.pixel_noise_std, size=arr.shape).astype(np.float32)
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


class MultiViewNewtonRenderer:
    """Headless 2-view (overhead + wrist) RGB renderer on a single OpenGL context."""

    def __init__(
        self,
        env: Any,
        robot: str,
        *,
        image_size: int = 128,
        dr: DomainRandConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.env = env
        self.robot = robot
        self.image_size = image_size
        self.dr = dr or DomainRandConfig(enabled=False)
        self.rng = rng or np.random.default_rng(0)

        self.viewer = nv.ViewerGL(width=image_size, height=image_size, headless=True)
        self.viewer.set_model(env.model)

        base_ov = OVERHEAD_CAMERAS[robot]
        if self.dr.enabled:
            dp = self.rng.uniform(-self.dr.camera_pos_jitter_m, self.dr.camera_pos_jitter_m, size=3)
            self._ov_pos = tuple(float(base_ov.pos[i] + dp[i]) for i in range(3))
            base_pitch, base_yaw = look_at_pitch_yaw(self._ov_pos, base_ov.target)
            self._ov_pitch = base_pitch + float(self.rng.uniform(-self.dr.camera_angle_jitter_deg, self.dr.camera_angle_jitter_deg))
            self._ov_yaw = base_yaw + float(self.rng.uniform(-self.dr.camera_angle_jitter_deg, self.dr.camera_angle_jitter_deg))
            self._wrist_pos_jitter = self.rng.uniform(-0.012, 0.012, size=3)
            self._wrist_ang_jitter = self.rng.uniform(-2.0, 2.0, size=2)
        else:
            self._ov_pos = base_ov.pos
            self._ov_pitch, self._ov_yaw = look_at_pitch_yaw(base_ov.pos, base_ov.target)
            self._wrist_pos_jitter = np.zeros(3, dtype=np.float64)
            self._wrist_ang_jitter = np.zeros(2, dtype=np.float64)

    def capture_views(self, obs: dict[str, Any], sim_time: float, *, apply_jitter: bool = False) -> np.ndarray:
        """Render [overhead, wrist] RGB frames as uint8 array of shape (2, H, W, 3)."""
        # View 0: Overhead
        self.viewer.set_camera(wp.vec3(*self._ov_pos), self._ov_pitch, self._ov_yaw)
        self.viewer.begin_frame(sim_time)
        self.viewer.log_state(self.env.state_0)
        self.viewer.end_frame()
        ov_rgb = self.viewer.get_frame(render_ui=False).numpy().copy()

        # View 1: Dynamic Wrist / Close-Up (depends ONLY on proprioceptive ee_pos/ee_quat!)
        wcam = compute_wrist_camera(obs, self.robot)
        w_pos = tuple(float(wcam.pos[i] + self._wrist_pos_jitter[i]) for i in range(3))
        w_pitch, w_yaw = look_at_pitch_yaw(w_pos, wcam.target)
        w_pitch += float(self._wrist_ang_jitter[0])
        w_yaw += float(self._wrist_ang_jitter[1])
        self.viewer.set_camera(wp.vec3(*w_pos), w_pitch, w_yaw)
        self.viewer.begin_frame(sim_time)
        self.viewer.log_state(self.env.state_0)
        self.viewer.end_frame()
        wr_rgb = self.viewer.get_frame(render_ui=False).numpy().copy()

        if apply_jitter and self.dr.enabled:
            ov_rgb = apply_photometric_jitter(ov_rgb, self.rng, self.dr)
            wr_rgb = apply_photometric_jitter(wr_rgb, self.rng, self.dr)

        return np.stack([ov_rgb, wr_rgb], axis=0)

    def close(self) -> None:
        self.viewer.close()


class ActionDelayBuffer:
    """Simulates realistic 0..k tick real-world actuator/control latency."""

    def __init__(self, delay_steps: int, initial_q: np.ndarray) -> None:
        self.delay_steps = max(0, int(delay_steps))
        self._buf: deque[np.ndarray] = deque(
            [np.asarray(initial_q, dtype=np.float64).copy() for _ in range(self.delay_steps + 1)],
            maxlen=self.delay_steps + 1,
        )

    def push_and_pop(self, target_q: np.ndarray) -> np.ndarray:
        self._buf.append(np.asarray(target_q, dtype=np.float64).copy())
        return self._buf[0]


def build_randomized_single_env(
    task: TaskFamilySpec,
    seed: int,
    *,
    dr: DomainRandConfig,
    rng: np.random.Generator,
    device: str = "cuda:0",
) -> Any:
    """Build a single-world Newton 1.8 env with visuals enabled and optional dynamics/color DR."""
    from robotdev.sim.franka_env import FrankaSteelEnv
    from robotdev.sim.yam_env import YamBimanualSteelEnv

    base_spec = task.build_specs([seed])[0]
    if dr.enabled:
        spec, rand_ground_mu = apply_scene_domain_randomization(base_spec, rng, dr)
        # Preserve low-friction sliding tasks (e.g., ground_mu < 0.1) around their nominal mu.
        if task.ground_mu < 0.1:
            ground_mu = float(np.clip(task.ground_mu * rng.uniform(*dr.friction_scale_range), 0.005, 0.08))
        else:
            ground_mu = rand_ground_mu
    else:
        spec = base_spec
        ground_mu = task.ground_mu

    if task.robot == "franka":
        return FrankaSteelEnv(
            [spec],
            control_hz=task.control_hz,
            substeps=task.substeps,
            ground_mu=ground_mu,
            device=device,
            hide_visuals=False,
        )
    if task.robot == "yam":
        return YamBimanualSteelEnv(
            [spec],
            control_hz=task.control_hz,
            substeps=task.substeps,
            ground_mu=ground_mu,
            device=device,
            hide_visuals=False,
        )
    raise ValueError(f"Unsupported robot {task.robot!r}")
