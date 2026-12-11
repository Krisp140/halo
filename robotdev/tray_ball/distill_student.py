# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Stage B: Zero-Privileged-State 50 Hz Real-Rig Vision Student Distillation for Bimanual YAM Tray-Ball.

Distills Nemotron-authored Stage A closed-loop controllers (100% synthetic Newton 1.8 SolverSteel
rollouts, ZERO human demos) into a fast (<3 ms GPU) 50 Hz ResNet-18 + SpatialSoftmax + ACT vision
student matched directly to the physical bimanual I2RT YAM rig (`linear_4310` parallel-jaw grippers,
calibrated 30 Hz overhead RealSense D435 RGB, heavy camera/visual/occluder/dynamics/latency DR).

Standalone real-rig deployment wrapper (20 lines of glue code):
    from robotdev.tray_ball.distill_student import load_student_policy
    policy = load_student_policy("/path/to/student_policy.pt", device="cuda")
    policy.reset()
    q12_target = policy(rgb_hwc_uint8, q12, qd12)
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, replace
import json
import os
import pathlib
import time
from typing import Any

import imageio.v2 as imageio
import newton.viewer as nv
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import warp as wp

from robotdev.sim.policy_runner import RealTimePolicyRunner, _instantiate_policy, audit_policy_source
from robotdev.sim.render import CameraSpec, _load_font, look_at_pitch_yaw, render_side_by_side_mp4
from robotdev.sim.yam_api import YAM_ARM_LOWER, YAM_ARM_UPPER, make_yam_arm_action, yam_fk
from robotdev.sim.yam_env import _parse_bimanual_action
from robotdev.student.policy import SpatialSoftmax, _VisualEncoder
import torchvision.models as tv_models
from robotdev.student.vision_env import ActionDelayBuffer
from robotdev.tray_ball.env import BallInitSpec, TrayBallSteelEnv, TrayBallWorldSpec
from robotdev.tray_ball.rig_spec import (
    ARM_SPACING_M,
    BALL_MASS_DR_RANGE,
    GRIPPER_MODE_ENV_VAR,
    LEFT_BASE_POS,
    OVERHEAD_CAMERA_SPEC,
    PROP_SPEC_ENV_VAR,
    RIGHT_BASE_POS,
    TRAY_MASS_DR_RANGE,
    PropSpec,
    get_active_gripper_mode,
    get_tcp_offset,
    opencv_optical_to_viewer_gl,
    resolve_overhead_camera_spec,
)
from robotdev.tray_ball.scenarios import TrayScenarioSpec, get_tray_scenario

# Strict 12-DoF arm joint limits (left 6 + right 6)
YAM_ARM12_LOWER = np.concatenate([YAM_ARM_LOWER, YAM_ARM_LOWER]).astype(np.float64)
YAM_ARM12_UPPER = np.concatenate([YAM_ARM_UPPER, YAM_ARM_UPPER]).astype(np.float64)
TRAY_PROPRIO_DIM: int = 38  # q12 + qd12 + left_ee(7) + right_ee(7)
TRAY_ACTION_DIM: int = 12  # 12 arm joints (grippers stay clamped on tray)
DEFAULT_CLAMP_GRIPPER: float = 0.10


@dataclass(frozen=True)
class TrayBallDRConfig:
    """Heavy sim-to-real Domain Randomization config matched to physical Bimanual YAM + RealSense D435."""

    enabled: bool = True
    # Calibrated overhead RealSense D435 pose DR about table pivot (0.30, 0.0, 0.0)
    cam_pos_jitter_m: float = 0.020  # +/-20 mm shift
    cam_tilt_jitter_deg: float = 5.0  # +/-5.0 deg tilt about table pivot
    # Visual / photometric DR
    tray_shade_range: tuple[float, float] = (0.06, 0.24)
    ball_color_jitter: float = 0.10
    brightness_jitter: float = 0.22
    contrast_jitter: float = 0.22
    channel_gain_jitter: float = 0.12
    color_temp_jitter: float = 0.0  # warm/cool white-balance shift (R+/B- opposed)
    bg_brightness_jitter: float = 0.0  # directional tabletop/room lighting gradient
    glare_prob: float = 0.0  # soft Gaussian overhead-LED specular glare patches
    pixel_noise_std: float = 6.0
    cutout_prob: float = 0.35  # rectangular + bar occluders (simulating poke-stick / hand)
    # Dynamics DR
    ball_mass_range: tuple[float, float] = BALL_MASS_DR_RANGE  # [0.003, 0.050] kg
    ball_radius_range: tuple[float, float] | None = None  # optional e.g. (0.020, 0.0215) for 40-43 mm
    tray_mass_range: tuple[float, float] = TRAY_MASS_DR_RANGE  # [0.20, 0.45] kg
    friction_drag_jitter_frac: float = 0.30  # +/-30% rolling drag & friction
    rolling_drag_range: tuple[float, float] | None = None  # optional explicit rolling_drag range (e.g. (0.01, 0.06) for slick golf ball)
    arm_kp_jitter_frac: float = 0.15  # +/-15% arm kp
    wrist_kp_override: float | None = None  # optional j5/j6 kp center (e.g. 30.0 matching physical rig)
    arm_kp_override: tuple[float, ...] | None = None  # optional 6-joint nominal kp center (e.g. (80,120,120,30,30,30))
    arm_kd_override: tuple[float, ...] | None = None  # optional 6-joint nominal kd center (e.g. (6,9,9,2,1.8,1.8))
    # Action delay DR (1-2 steps at 50 Hz = 20-40 ms; 0-1 steps at 20 Hz = 0-50 ms)
    action_delay_steps_range: tuple[int, int] = (1, 2)
    # Simulated RealSense D435 camera refresh rate (30 Hz)
    camera_fps: float = 30.0
    # Warm tan wood desk + neutral gray/dark tabletop color DR
    table_wood_dr: bool = False
    # Training-only wider initial (ball_pos, ball_vel) excitation for full-board velocity coverage (NEVER used in eval!)
    init_state_dr: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrayStudentConfig:
    """Architecture and temporal-ensembling config for the Tray-Ball vision student."""

    image_size: int = 128
    chunk_size: int = 6
    exec_steps: int = 1
    temporal_ensemble_k: float = 1.40
    num_keypoints: int = 32
    hidden_dim: int = 256
    dropout: float = 0.05
    backbone: str = "resnet18_s8"  # stride-8 16x16 SpatialSoftmax for crisp 40 mm ball localization!
    control_hz: float = 50.0
    gripper_mode: str = "linear_parallel"
    proprio_dim: int = TRAY_PROPRIO_DIM
    action_dim: int = TRAY_ACTION_DIM
    rgb_history_stride: int = 2  # compare curr vs 2 camera ticks ago (~67 ms @ 30 Hz) for 2x sharper velocity SNR
    max_joint_speed_deg_s: float = 0.0  # optional hardware joint speed cap (e.g. 60.0 deg/s at 20 Hz)
    # Proportional horizontal ROI [u_min, u_max] on 16:9 overhead D435 frames:
    # default (0.21875, 0.78125) = center square [280:1000] on 1280x720;
    # wide real-rig 14x11 profile uses (0.1875, 0.84375) = [240:1080] (840x720 -> 128x128).
    crop_u_range: tuple[float, float] = (0.21875, 0.78125)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["crop_u_range"] = [float(self.crop_u_range[0]), float(self.crop_u_range[1])]
        return d


# =============================================================================
# IMAGE CROPPING, PROPRIO EXTRACTION & HEAVY VISUAL AUGMENTATIONS
# =============================================================================


def crop_overhead_for_student(
    rgb_hwc_uint8: np.ndarray,
    image_size: int = 128,
    crop_u_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Crop a 16:9 RealSense D435 frame horizontally (default center-square, or [u_min*W : u_max*W]) -> image_size."""
    arr = np.asarray(rgb_hwc_uint8, dtype=np.uint8)
    h, w, _ = arr.shape
    if h != w:
        if w > h:
            if crop_u_range is not None:
                x0 = max(0, min(w - 1, int(round(float(crop_u_range[0]) * w))))
                x1 = max(x0 + 1, min(w, int(round(float(crop_u_range[1]) * w))))
                arr = arr[:, x0:x1, :]
            else:
                x0 = (w - h) // 2
                arr = arr[:, x0 : x0 + h, :]
        else:
            y0 = (h - w) // 2
            arr = arr[y0 : y0 + w, :, :]
    if arr.shape[0] != image_size or arr.shape[1] != image_size:
        arr = np.asarray(
            Image.fromarray(arr, mode="RGB").resize((image_size, image_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    return arr


def extract_tray_proprio(obs: dict[str, Any]) -> np.ndarray:
    """Extract strictly non-privileged 38-D arm proprioception (ZERO obs['objects'] / obs['goal'])."""
    ql = np.asarray(obs["left"]["q"][:6], dtype=np.float32)
    qr = np.asarray(obs["right"]["q"][:6], dtype=np.float32)
    qdl = np.asarray(obs["left"]["qd"][:6], dtype=np.float32)
    qdr = np.asarray(obs["right"]["qd"][:6], dtype=np.float32)
    l_pos = np.asarray(obs["left"]["ee_pos"], dtype=np.float32).reshape(3)
    l_quat = np.asarray(obs["left"]["ee_quat"], dtype=np.float32).reshape(4)
    r_pos = np.asarray(obs["right"]["ee_pos"], dtype=np.float32).reshape(3)
    r_quat = np.asarray(obs["right"]["ee_quat"], dtype=np.float32).reshape(4)
    return np.concatenate([ql, qr, qdl, qdr, l_pos, l_quat, r_pos, r_quat], axis=0)


def extract_q12_from_q16(q16: np.ndarray) -> np.ndarray:
    q = np.asarray(q16, dtype=np.float64).reshape(16)
    return np.concatenate([q[:6], q[8:14]], axis=0)


def expand_q12_to_q16(q12: np.ndarray, gripper: float = DEFAULT_CLAMP_GRIPPER) -> np.ndarray:
    q = np.clip(np.asarray(q12, dtype=np.float64).reshape(12), YAM_ARM12_LOWER, YAM_ARM12_UPPER)
    return np.concatenate([make_yam_arm_action(q[:6], gripper), make_yam_arm_action(q[6:12], gripper)], axis=0)


def build_proprio_from_raw_joints(
    q12: np.ndarray,
    qd12: np.ndarray,
    *,
    gripper_mode: str = "linear_parallel",
    arm_spacing_m: float = ARM_SPACING_M,
) -> np.ndarray:
    """Compute exact 38-D proprioception vector from raw real-rig (q12, qd12) via analytical YAM FK."""
    q = np.asarray(q12, dtype=np.float64).reshape(12)
    qd = np.asarray(qd12, dtype=np.float64).reshape(12)
    tcp_off = get_tcp_offset(gripper_mode)
    half_span = 0.5 * float(arm_spacing_m)
    left_base = np.array([0.0, +half_span, 0.0], dtype=np.float64)
    right_base = np.array([0.0, -half_span, 0.0], dtype=np.float64)
    l_pos, l_quat = yam_fk(q[:6], left_base, tcp_offset=tcp_off)
    r_pos, r_quat = yam_fk(q[6:12], right_base, tcp_offset=tcp_off)
    return np.concatenate(
        [
            q.astype(np.float32),
            qd.astype(np.float32),
            l_pos.astype(np.float32),
            l_quat.astype(np.float32),
            r_pos.astype(np.float32),
            r_quat.astype(np.float32),
        ],
        axis=0,
    )


def apply_heavy_visual_dr(
    img_uint8: np.ndarray,
    rng: np.random.Generator,
    dr: TrayBallDRConfig,
    *,
    episode_photometric: tuple[float, float, np.ndarray] | None = None,
    episode_spatial: tuple[float, float, list[tuple[float, float, float, float]]] | None = None,
) -> np.ndarray:
    """Apply photometric jitter, color-temp/lighting gradients, specular glare, noise, and dowel/hand cutouts."""
    if not dr.enabled:
        return img_uint8
    arr = img_uint8.astype(np.float32)
    h, w, _ = arr.shape
    if episode_photometric is not None:
        alpha, beta, ch_gain = episode_photometric
    else:
        alpha = float(1.0 + rng.uniform(-dr.contrast_jitter, dr.contrast_jitter))
        beta = float(rng.uniform(-dr.brightness_jitter, dr.brightness_jitter) * 255.0)
        ch_gain = (1.0 + rng.uniform(-dr.channel_gain_jitter, dr.channel_gain_jitter, size=(1, 1, 3))).astype(np.float32)
        if dr.color_temp_jitter > 0.0:
            ct = float(rng.uniform(-dr.color_temp_jitter, dr.color_temp_jitter))
            ch_gain = ch_gain * np.array([[[1.0 + ct, 1.0, 1.0 - ct]]], dtype=np.float32)

    arr = ((arr - 127.5) * alpha + 127.5 + beta) * ch_gain

    # Directional room/tabletop lighting gradient (consistent across 50 ms frame pairs when episode_spatial is given)
    if episode_spatial is not None:
        gx, gy, glares = episode_spatial
        if gx != 0.0 or gy != 0.0:
            xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :, None]
            ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None, None]
            arr = arr + gx * xs + gy * ys
        if glares:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            for cx_f, cy_f, sig_f, amp in glares:
                cx, cy, sig = cx_f * w, cy_f * h, sig_f * w
                blob = amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
                arr = arr + blob[:, :, None]
    else:
        if dr.bg_brightness_jitter > 0.0:
            gx = float(rng.uniform(-dr.bg_brightness_jitter, dr.bg_brightness_jitter)) * 110.0
            gy = float(rng.uniform(-dr.bg_brightness_jitter, dr.bg_brightness_jitter)) * 110.0
            xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :, None]
            ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None, None]
            arr = arr + gx * xs + gy * ys

        if dr.glare_prob > 0.0 and float(rng.random()) < dr.glare_prob:
            n_glare = int(rng.integers(1, 3))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            for _ in range(n_glare):
                cx = float(rng.uniform(0.08 * w, 0.92 * w))
                cy = float(rng.uniform(0.05 * h, 0.85 * h))
                sig = float(rng.uniform(max(6.0, w * 0.06), max(14.0, w * 0.18)))
                amp = float(rng.uniform(22.0, 72.0))
                blob = amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
                arr = arr + blob[:, :, None]

    if dr.pixel_noise_std > 0.0:
        arr = arr + rng.normal(0.0, dr.pixel_noise_std, size=arr.shape).astype(np.float32)

    out = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if dr.cutout_prob > 0.0 and float(rng.random()) < dr.cutout_prob:
        if float(rng.random()) < 0.60:
            # Thin bar occluder simulating a wooden poke-stick / dowel or human hand entering from frame edge
            bar_color = rng.integers(75, 225, size=(3,), dtype=np.uint8)
            if float(rng.random()) < 0.5:
                bh = int(rng.integers(max(4, h // 26), max(8, h // 11)))
                bw = int(rng.integers(w // 3, int(w * 0.88)))
                y0 = int(rng.integers(0, max(1, h - bh)))
                x0 = 0 if float(rng.random()) < 0.5 else max(0, w - bw)
            else:
                bw = int(rng.integers(max(4, w // 26), max(8, w // 11)))
                bh = int(rng.integers(h // 3, int(h * 0.88)))
                x0 = int(rng.integers(0, max(1, w - bw)))
                y0 = 0 if float(rng.random()) < 0.5 else max(0, h - bh)
            out[y0 : y0 + bh, x0 : x0 + bw, :] = bar_color
        else:
            # Rectangular shadow/occluder patch
            cw = int(rng.integers(max(8, w // 10), max(14, w // 4)))
            ch = int(rng.integers(max(8, h // 10), max(14, h // 4)))
            x0 = int(rng.integers(0, max(1, w - cw)))
            y0 = int(rng.integers(0, max(1, h - ch)))
            patch_val = rng.integers(10, 95, size=(3,), dtype=np.uint8)
            out[y0 : y0 + ch, x0 : x0 + cw, :] = patch_val
    return out


# =============================================================================
# 2-FRAME RESNET-18 + SPATIALSOFTMAX + ACT VISION STUDENT (<3 MS GPU)
# =============================================================================


class _HighResResNetEncoder(nn.Module):
    """Stride-8 ResNet-18 (stem + layer1 + layer2 -> 16x16 on 128x128) + SpatialSoftmax (<0.8 ms GPU)."""

    def __init__(self, image_size: int, num_keypoints: int) -> None:
        super().__init__()
        base = tv_models.resnet18(weights=None)
        self.trunk = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2)
        feat_hw = max(1, image_size // 8)
        self.proj = nn.Conv2d(128, num_keypoints, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(feat_hw, feat_hw, num_keypoints)
        self.out_dim = 2 * num_keypoints

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_softmax(self.proj(self.trunk(x)))


class TrayBallVisionStudent(nn.Module):
    """2-frame 30 Hz Overhead D435 RGB + 38-D Proprio -> 12-DoF Action Chunking Policy (<3 ms GPU).

    Feeds `[kp_curr, kp_prev, kp_curr - kp_prev]` from a shared ResNet-18 + SpatialSoftmax encoder
    so the MLP receives explicit pixel-space ball position AND velocity directly from 30 Hz RGB.
    Predicts zero-drift absolute 12-DoF arm joint targets `q12_target[t+k]` (normalized around home).
    """

    def __init__(self, cfg: TrayStudentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.backbone == "resnet18_s8":
            self.encoder: nn.Module = _HighResResNetEncoder(cfg.image_size, cfg.num_keypoints)
        else:
            self.encoder = _VisualEncoder(cfg.image_size, cfg.num_keypoints, backbone=cfg.backbone)
        vis_dim = 3 * int(self.encoder.out_dim)  # curr + prev + (curr - prev)

        self.proprio_net = nn.Sequential(
            nn.Linear(cfg.proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(vis_dim + 128, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.chunk_size * cfg.action_dim),
        )
        # Training-time-only auxiliary ball-state head on visual features (UNUSED at inference / real-rig deployment!)
        self.aux_ball_head = nn.Sequential(
            nn.Linear(vis_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 4),
        )

        self.register_buffer("proprio_mean", torch.zeros(cfg.proprio_dim))
        self.register_buffer("proprio_std", torch.ones(cfg.proprio_dim))
        self.register_buffer("delta_mean", torch.zeros(cfg.action_dim))
        self.register_buffer("delta_std", torch.ones(cfg.action_dim))

    def set_normalizers(
        self,
        proprio_mean: np.ndarray,
        proprio_std: np.ndarray,
        delta_mean: np.ndarray,
        delta_std: np.ndarray,
    ) -> None:
        self.proprio_mean.copy_(torch.as_tensor(proprio_mean, dtype=torch.float32))
        self.proprio_std.copy_(torch.as_tensor(np.maximum(proprio_std, 1e-4), dtype=torch.float32))
        self.delta_mean.copy_(torch.as_tensor(delta_mean, dtype=torch.float32))
        self.delta_std.copy_(torch.as_tensor(np.maximum(delta_std, 1e-4), dtype=torch.float32))

    def forward_with_aux(self, img_pair: torch.Tensor, proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict normalized absolute 12-DoF joint targets `(B, chunk_size, 12)` and training-only aux ball `(B, 4)`."""
        b, _, c, h, w = img_pair.shape
        flat = img_pair.reshape(b * 2, c, h, w)
        kp = self.encoder(flat).reshape(b, 2, -1)
        kp_prev = kp[:, 0]
        kp_curr = kp[:, 1]
        vis = torch.cat([kp_curr, kp_prev, kp_curr - kp_prev], dim=-1)
        norm_p = (proprio - self.proprio_mean) / self.proprio_std
        p_feat = self.proprio_net(norm_p)
        out = self.head(torch.cat([vis, p_feat], dim=-1)).reshape(b, self.cfg.chunk_size, self.cfg.action_dim)
        aux_ball = self.aux_ball_head(vis)
        return out, aux_ball

    def forward(self, img_pair: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Predict normalized absolute 12-DoF joint targets of shape (B, chunk_size, 12)."""
        out, _ = self.forward_with_aux(img_pair, proprio)
        return out

    @torch.inference_mode()
    def predict_q12_chunk(
        self,
        rgb_prev_128: np.ndarray,
        rgb_curr_128: np.ndarray,
        proprio: np.ndarray,
        current_q12: np.ndarray,
        *,
        device: torch.device | str = "cuda",
    ) -> np.ndarray:
        """Predict an unnormalized, joint-limit-clamped (chunk_size, 12) arm joint target chunk."""
        del current_q12  # Absolute zero-drift target prediction (normalized around nominal tray pose)
        pair = np.stack([rgb_prev_128, rgb_curr_128], axis=0)  # (2, H, W, 3)
        pair_t = (
            torch.from_numpy(np.transpose(pair, (0, 3, 1, 2)).astype(np.float32) * (1.0 / 255.0))
            .unsqueeze(0)
            .to(device=device, non_blocking=True)
        )
        prop_t = torch.from_numpy(proprio.astype(np.float32)).unsqueeze(0).to(device=device, non_blocking=True)
        use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            norm_q = self.forward(pair_t, prop_t)[0].float()
        q_abs = (norm_q * self.delta_std + self.delta_mean).cpu().numpy().astype(np.float64)
        return np.clip(q_abs, YAM_ARM12_LOWER[None, :], YAM_ARM12_UPPER[None, :])


class RealRigTrayStudent:
    """Standalone real-rig 50 Hz inference wrapper with automatic 30 Hz RGB history + temporal ensembling.

    Usage on physical bimanual I2RT YAM rig:
        policy = load_student_policy("student_policy.pt", device="cuda")
        policy.reset()
        q12_target = policy(rgb_hwc_uint8, q12, qd12)
    """

    def __init__(self, model: TrayBallVisionStudent, cfg: TrayStudentConfig, device: str = "cuda") -> None:
        self.model = model.to(device).eval()
        self.cfg = cfg
        self.device = device
        self.metadata: dict[str, Any] = {}
        self.prop_spec: PropSpec = PropSpec()
        self._rgb_hist: deque[np.ndarray] = deque(maxlen=max(2, int(cfg.rgb_history_stride) + 1))
        self._last_rgb_128: np.ndarray | None = None
        self._last_cmd_q12: np.ndarray | None = None
        self._step_idx: int = 0
        # Buffer mapping future tick_idx -> list of predicted q12 targets for exponential temporal ensembling
        self._chunk_votes: dict[int, list[np.ndarray]] = {}

    def reset(self) -> None:
        self._rgb_hist.clear()
        self._last_rgb_128 = None
        self._last_cmd_q12 = None
        self._step_idx = 0
        self._chunk_votes.clear()

    def _update_rgb_history(self, rgb_hwc_uint8: np.ndarray, *, force_new_frame: bool = False) -> tuple[np.ndarray, np.ndarray]:
        rgb_128 = crop_overhead_for_student(
            rgb_hwc_uint8,
            image_size=self.cfg.image_size,
            crop_u_range=self.cfg.crop_u_range,
        )
        if self._last_rgb_128 is None:
            self._rgb_hist.clear()
            self._rgb_hist.append(rgb_128)
            self._last_rgb_128 = rgb_128
        elif force_new_frame or not np.array_equal(rgb_128, self._last_rgb_128):
            self._rgb_hist.append(rgb_128)
            self._last_rgb_128 = rgb_128
        return self._rgb_hist[0], self._rgb_hist[-1]

    def step_with_proprio(
        self,
        rgb_hwc_uint8: np.ndarray,
        proprio_38: np.ndarray,
        q12: np.ndarray,
        *,
        is_new_camera_frame: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Run one 50 Hz control tick, returning `(q12_target, inference_ms)`."""
        t0 = time.perf_counter()
        prev_128, curr_128 = self._update_rgb_history(rgb_hwc_uint8, force_new_frame=is_new_camera_frame)
        t = self._step_idx
        if (t % max(1, self.cfg.exec_steps)) == 0 or t not in self._chunk_votes:
            chunk = self.model.predict_q12_chunk(
                prev_128,
                curr_128,
                proprio_38,
                np.asarray(q12, dtype=np.float64).reshape(12),
                device=self.device,
            )
            for k in range(self.cfg.chunk_size):
                self._chunk_votes.setdefault(t + k, []).append(chunk[k])

        votes = self._chunk_votes.pop(t)
        if len(votes) == 1:
            q_out = votes[0]
        else:
            # Exponential temporal ensembling (newest prediction gets highest weight)
            m = float(self.cfg.temporal_ensemble_k)
            ws = np.array([np.exp(-m * (len(votes) - 1 - i)) for i in range(len(votes))], dtype=np.float64)
            ws /= ws.sum()
            q_out = sum(w * v for w, v in zip(ws, votes, strict=True))

        self._step_idx += 1
        q_out = np.clip(q_out, YAM_ARM12_LOWER, YAM_ARM12_UPPER)
        # Coordinated proportional target-slew-rate cap (preserves closed-chain bimanual sync & obeys <= 60 deg/s!)
        if float(self.cfg.max_joint_speed_deg_s) > 0.0:
            q_ref = self._last_cmd_q12 if self._last_cmd_q12 is not None else np.asarray(q12, dtype=np.float64).reshape(12)
            max_step = float(np.radians(self.cfg.max_joint_speed_deg_s)) / max(1.0, float(self.cfg.control_hz))
            dq = q_out - q_ref
            max_dq = float(np.max(np.abs(dq)))
            if max_dq > max_step:
                dq = dq * (max_step / max_dq)
            q_out = np.clip(q_ref + dq, YAM_ARM12_LOWER, YAM_ARM12_UPPER)
        self._last_cmd_q12 = q_out.copy()
        inf_ms = (time.perf_counter() - t0) * 1000.0
        return q_out, inf_ms

    def __call__(self, rgb_hwc_uint8: np.ndarray, q12: np.ndarray, qd12: np.ndarray) -> np.ndarray:
        """Clean real-rig entrypoint: `(rgb_hwc_uint8, q12, qd12) -> q12_target` (<3 ms on GPU)."""
        q12_arr = np.asarray(q12, dtype=np.float64).reshape(12)
        qd12_arr = np.asarray(qd12, dtype=np.float64).reshape(12)
        proprio = build_proprio_from_raw_joints(
            q12_arr,
            qd12_arr,
            gripper_mode=self.cfg.gripper_mode,
            arm_spacing_m=self.prop_spec.arm_spacing_m,
        )
        q_target, _ = self.step_with_proprio(rgb_hwc_uint8, proprio, q12_arr)
        return q_target


def save_student_checkpoint(
    model: TrayBallVisionStudent,
    cfg: TrayStudentConfig,
    path: str | pathlib.Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> pathlib.Path:
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        str(out),
    )
    return out


def load_student_policy(ckpt_path: str | pathlib.Path, *, device: str = "cuda") -> RealRigTrayStudent:
    """Load a standalone Stage B Tray-Ball vision student for real-rig or sim deployment."""
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    ckpt = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    raw_cfg = dict(ckpt["config"])
    if "crop_u_range" in raw_cfg and raw_cfg["crop_u_range"] is not None:
        raw_cfg["crop_u_range"] = (float(raw_cfg["crop_u_range"][0]), float(raw_cfg["crop_u_range"][1]))
    cfg = TrayStudentConfig(**raw_cfg)
    model = TrayBallVisionStudent(cfg)
    model.load_state_dict(ckpt["state_dict"])
    wrapper = RealRigTrayStudent(model, cfg, device=dev)
    meta = dict(ckpt.get("metadata") or {})
    wrapper.metadata = meta  # type: ignore[attr-defined]
    wrapper.prop_spec = PropSpec.from_dict(meta.get("prop_spec")) if meta.get("prop_spec") else PropSpec()  # type: ignore[attr-defined]
    # Warm up CUDA kernels so first real-rig tick is already <3 ms
    dummy_rgb = np.zeros((cfg.image_size, cfg.image_size, 3), dtype=np.uint8)
    dummy_q = np.zeros(12, dtype=np.float64)
    wrapper(dummy_rgb, dummy_q, dummy_q)
    wrapper.reset()
    return wrapper


# =============================================================================
# DOMAIN-RANDOMIZED SIM ENV & 30 HZ CALIBRATED OVERHEAD D435 RENDERER
# =============================================================================


def _apply_tray_dynamics_dr(
    spec: TrayBallWorldSpec,
    rng: np.random.Generator,
    dr: TrayBallDRConfig,
) -> TrayBallWorldSpec:
    """Randomize tray mass/shade, ball mass/friction/drag/tint, and arm kp/friction for real-rig robustness."""
    if not dr.enabled:
        return spec
    shade = float(rng.uniform(*dr.tray_shade_range))
    tray_tint = rng.uniform(-0.02, 0.02, size=3)
    max_tray_rgb = max(0.30, float(dr.tray_shade_range[1]) + 0.04)
    tray_color = tuple(float(np.clip(shade + tray_tint[i], 0.04, max_tray_rgb)) for i in range(3))

    new_balls: list[BallInitSpec] = []
    for b in spec.balls:
        b_mass = float(rng.uniform(*dr.ball_mass_range))
        b_rad = float(rng.uniform(*dr.ball_radius_range)) if dr.ball_radius_range is not None else float(b.radius)
        b_mu = float(np.clip(b.mu * rng.uniform(1.0 - dr.friction_drag_jitter_frac, 1.0 + dr.friction_drag_jitter_frac), 0.08, 1.2))
        if dr.rolling_drag_range is not None:
            b_drag = float(rng.uniform(*dr.rolling_drag_range))
        else:
            b_drag = float(np.clip(b.rolling_drag * rng.uniform(1.0 - dr.friction_drag_jitter_frac, 1.0 + dr.friction_drag_jitter_frac), 0.005, 0.20))
        bc = np.asarray(b.color, dtype=np.float64) + rng.uniform(-dr.ball_color_jitter, dr.ball_color_jitter, size=3)
        bc = np.clip(bc, 0.02, 1.0)
        new_balls.append(
            replace(
                b,
                mass_kg=b_mass,
                radius=b_rad,
                mu=b_mu,
                rolling_drag=b_drag,
                color=(float(bc[0]), float(bc[1]), float(bc[2])),
            )
        )

    tray_mass = float(rng.uniform(*dr.tray_mass_range))
    kp_scale = float(rng.uniform(1.0 - dr.arm_kp_jitter_frac, 1.0 + dr.arm_kp_jitter_frac))
    fric_scale = float(rng.uniform(1.0 - dr.arm_kp_jitter_frac, 1.0 + dr.arm_kp_jitter_frac))
    table_color: tuple[float, float, float] | None = spec.table_color
    if dr.table_wood_dr:
        u_tbl = float(rng.random())
        if u_tbl < 0.60:
            # Warm tan wood desk tones matching physical tabletop: rgb in (0.50..0.75, 0.40..0.65, 0.30..0.52)
            r_t = float(rng.uniform(0.50, 0.75))
            g_t = float(np.clip(rng.uniform(0.40, 0.65), 0.36, r_t - 0.03))
            b_t = float(np.clip(rng.uniform(0.30, 0.52), 0.25, g_t - 0.03))
            table_color = (r_t, g_t, b_t)
        elif u_tbl < 0.85:
            # Neutral gray / dark matte tabletop tones
            g_n = float(rng.uniform(0.14, 0.52))
            tint = rng.uniform(-0.04, 0.04, size=3)
            table_color = tuple(float(np.clip(g_n + tint[i], 0.08, 0.65)) for i in range(3))
        else:
            # Keep default Newton floor (15%) so both wood-desk DR and nominal eval generalize cleanly
            table_color = None
    return replace(
        spec,
        balls=tuple(new_balls),
        tray_mass_kg=tray_mass,
        tray_color=tray_color,
        table_color=table_color,
        arm_kp_scale=kp_scale,
        arm_friction_scale=fric_scale,
        wrist_kp_override=dr.wrist_kp_override if dr.wrist_kp_override is not None else spec.wrist_kp_override,
        arm_kp_override=dr.arm_kp_override if dr.arm_kp_override is not None else spec.arm_kp_override,
        arm_kd_override=dr.arm_kd_override if dr.arm_kd_override is not None else spec.arm_kd_override,
    )


def sample_overhead_d435_camera_pose(
    rng: np.random.Generator,
    dr: TrayBallDRConfig,
    prop_spec: PropSpec | None = None,
) -> tuple[tuple[float, float, float], float, float]:
    """Sample calibrated RealSense D435 overhead pose with +/-20 mm shift & +/-5 deg tilt about table pivot."""
    cam_spec = resolve_overhead_camera_spec(prop_spec)
    base_pos = np.array(cam_spec.pos, dtype=np.float64)
    base_R = cam_spec.rot_matrix.copy()
    if dr.enabled:
        pivot = np.array([0.30, 0.0, 0.0], dtype=np.float64)
        # Random small tilt about table pivot (+/-5 deg in pitch/roll/yaw)
        d_roll = float(np.radians(rng.uniform(-dr.cam_tilt_jitter_deg, dr.cam_tilt_jitter_deg)))
        d_pitch = float(np.radians(rng.uniform(-dr.cam_tilt_jitter_deg, dr.cam_tilt_jitter_deg)))
        d_yaw = float(np.radians(rng.uniform(-dr.cam_tilt_jitter_deg * 0.6, dr.cam_tilt_jitter_deg * 0.6)))
        cr, sr = np.cos(d_roll), np.sin(d_roll)
        cp, sp = np.cos(d_pitch), np.sin(d_pitch)
        cy, sy = np.cos(d_yaw), np.sin(d_yaw)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
        R_jit = Rz @ Ry @ Rx
        pos = pivot + R_jit @ (base_pos - pivot) + rng.uniform(-dr.cam_pos_jitter_m, dr.cam_pos_jitter_m, size=3)
        R_wc = R_jit @ base_R
    else:
        pos = base_pos
        R_wc = base_R
    return opencv_optical_to_viewer_gl(pos, R_wc)


def _create_overhead_viewer(width: int = 320, height: int = 180) -> nv.ViewerGL:
    """Create a reusable headless OpenGL viewer matched to the 16:9 RealSense D435 vertical FOV."""
    return nv.ViewerGL(width=width, height=height, headless=True)


def _attach_overhead_model(viewer: nv.ViewerGL, model: Any) -> None:
    """Attach Newton model, disable ViewerGL's auto world-offset shift, and lock RealSense D435 vFOV."""
    viewer.set_model(model)
    if hasattr(viewer, "set_world_offsets"):
        viewer.set_world_offsets((0.0, 0.0, 0.0))
    if hasattr(viewer, "camera") and hasattr(viewer.camera, "fov"):
        viewer.camera.fov = float(OVERHEAD_CAMERA_SPEC.vfov_deg)


def _render_overhead_128(
    viewer: nv.ViewerGL,
    env: TrayBallSteelEnv,
    sim_time: float,
    image_size: int = 128,
    crop_u_range: tuple[float, float] | None = None,
) -> np.ndarray:
    viewer.begin_frame(sim_time)
    viewer.log_state(env.state_0)
    viewer.end_frame()
    raw = viewer.get_frame(render_ui=False).numpy().copy()
    return crop_overhead_for_student(raw, image_size=image_size, crop_u_range=crop_u_range)


# =============================================================================
# TEACHER ROLLOUT COLLECTION (ZERO HUMAN DEMOS, 50 HZ CONTROL + 30 HZ CAMERA)
# =============================================================================


@dataclass
class TrayEpisodeData:
    seed: int
    rgb_prev: np.ndarray  # (T, H, W, 3) uint8
    rgb_curr: np.ndarray  # (T, H, W, 3) uint8
    proprio: np.ndarray  # (T, 38) float32
    q12_curr: np.ndarray  # (T, 12) float32
    q12_target: np.ndarray  # (T, 12) float32
    ball_aux: np.ndarray  # (T, 4) float32 training-only aux [lx*10, ly*10, vx*2, vy*2]
    strict_passed: bool
    force_ok: bool
    delay_steps: int
    source: str  # "teacher" | "dagger_r1"


def _make_stage_b_env(
    scenario: TrayScenarioSpec,
    seed: int,
    *,
    control_hz: float,
    dr: TrayBallDRConfig,
    rng: np.random.Generator,
    gripper_mode: str,
    prop_spec: PropSpec,
    device: str,
    show_target_marker: bool = False,
) -> TrayBallSteelEnv:
    base_spec = scenario.build_specs([seed])[0]
    rand_spec = _apply_tray_dynamics_dr(base_spec, rng, dr)
    # Keep sim_dt <= 0.002 s (100 Hz / 5 substeps, 50 Hz / 10 substeps, 20 Hz / 25 substeps -> stable down to 0.06 kg!)
    substeps = max(4, int(round(500.0 / float(control_hz))))
    return TrayBallSteelEnv(
        [rand_spec],
        control_hz=control_hz,
        substeps=substeps,
        device=device,
        hide_visuals=False,
        gripper_mode=gripper_mode,
        prop_spec=prop_spec,
        show_target_marker=show_target_marker,
    )


def _init_tracker(n_steps: int) -> dict[str, Any]:
    return {
        "ball_on_tray_steps": np.zeros(1, dtype=np.int32),
        "at_target_steps": np.zeros(1, dtype=np.int32),
        "total_steps": n_steps,
        "phase_a_done": np.zeros(1, dtype=bool),
        "phase_a_hold_steps": np.zeros(1, dtype=np.int32),
        "orbit_err_sum": np.zeros(1, dtype=np.float64),
        "orbit_err_count": np.zeros(1, dtype=np.int32),
        "gate_crossed": np.zeros(1, dtype=bool),
    }


def _sample_episode_spatial_lighting(
    rng: np.random.Generator, dr: TrayBallDRConfig
) -> tuple[float, float, list[tuple[float, float, float, float]]]:
    """Sample episode-consistent lighting gradient & LED glare patches (physically static across 50 ms frames)."""
    if not dr.enabled:
        return (0.0, 0.0, [])
    gx = float(rng.uniform(-dr.bg_brightness_jitter, dr.bg_brightness_jitter)) * 110.0 if dr.bg_brightness_jitter > 0.0 else 0.0
    gy = float(rng.uniform(-dr.bg_brightness_jitter, dr.bg_brightness_jitter)) * 110.0 if dr.bg_brightness_jitter > 0.0 else 0.0
    glares: list[tuple[float, float, float, float]] = []
    if dr.glare_prob > 0.0 and float(rng.random()) < dr.glare_prob:
        for _ in range(int(rng.integers(1, 3))):
            glares.append(
                (
                    float(rng.uniform(0.08, 0.92)),
                    float(rng.uniform(0.05, 0.85)),
                    float(rng.uniform(0.06, 0.18)),
                    float(rng.uniform(22.0, 72.0)),
                )
            )
    return (gx, gy, glares)


def _sample_episode_photometric(rng: np.random.Generator, dr: TrayBallDRConfig) -> tuple[float, float, np.ndarray]:
    if not dr.enabled:
        return (1.0, 0.0, np.ones((1, 1, 3), dtype=np.float32))
    alpha = float(1.0 + rng.uniform(-dr.contrast_jitter, dr.contrast_jitter))
    beta = float(rng.uniform(-dr.brightness_jitter, dr.brightness_jitter) * 255.0)
    ch = (1.0 + rng.uniform(-dr.channel_gain_jitter, dr.channel_gain_jitter, size=(1, 1, 3))).astype(np.float32)
    if dr.color_temp_jitter > 0.0:
        ct = float(rng.uniform(-dr.color_temp_jitter, dr.color_temp_jitter))
        ch = ch * np.array([[[1.0 + ct, 1.0, 1.0 - ct]]], dtype=np.float32)
    return (alpha, beta, ch)


def collect_teacher_episodes(
    scenario: TrayScenarioSpec,
    teacher_policy_code: str,
    seeds: list[int],
    *,
    control_hz: float = 50.0,
    image_size: int = 128,
    dr: TrayBallDRConfig,
    gripper_mode: str = "linear_parallel",
    prop_spec: PropSpec | None = None,
    device: str = "cuda:0",
    keep_only_strict_clean: bool = True,
    base_rng_seed: int = 1000,
    batch_worlds: int = 12,
    rgb_history_stride: int = 2,
    max_joint_speed_deg_s: float = 0.0,
    crop_u_range: tuple[float, float] | None = None,
) -> tuple[list[TrayEpisodeData], dict[str, Any]]:
    """Collect heavy-DR 50 Hz / 30 Hz-camera teacher trajectories using batched GPU Newton worlds (10x faster!)."""
    audit = audit_policy_source(teacher_policy_code)
    if not audit.ok:
        raise ValueError(f"Teacher policy failed static audit: {audit.errors}")

    prop = prop_spec or PropSpec()
    rng = np.random.default_rng(base_rng_seed)
    viewer = _create_overhead_viewer(320, 180)
    episodes: list[TrayEpisodeData] = []
    n_attempted = 0
    n_strict = 0
    n_force_ok = 0

    prev_grip_env = os.environ.get(GRIPPER_MODE_ENV_VAR)
    prev_prop_env = os.environ.get(PROP_SPEC_ENV_VAR)
    os.environ[GRIPPER_MODE_ENV_VAR] = gripper_mode
    os.environ[PROP_SPEC_ENV_VAR] = prop.to_json()

    substeps = max(4, int(round(500.0 / float(control_hz))))
    n_steps = int(round(scenario.episode_seconds * control_hz))

    try:
        for b_start in range(0, len(seeds), max(1, int(batch_worlds))):
            b_seeds = seeds[b_start : b_start + max(1, int(batch_worlds))]
            B = len(b_seeds)
            n_attempted += B

            base_specs = scenario.build_specs(b_seeds)
            rand_specs = [_apply_tray_dynamics_dr(sp, rng, dr) for sp in base_specs]
            if dr.enabled and dr.init_state_dr:
                # Training-only full-board (pos, vel) excitation so the student sees rich 2-frame motion across the whole tray
                for wi, sp in enumerate(rand_specs):
                    if len(sp.balls) != 1:
                        continue
                    if "orbit_rx" in sp.metadata:
                        # Orbit-aligned Markovian excitation: keeps (ball_pos, ball_vel) -> tilt single-valued CCW!
                        orx = float(sp.metadata["orbit_rx"])
                        ory = float(sp.metadata["orbit_ry"])
                        phi0 = float(sp.metadata["orbit_phi0"])
                        u_orb = float(rng.random())
                        if u_orb < 0.35:
                            # On-ellipse start with small velocity perturbation
                            bx, by = orx * float(np.cos(phi0)), ory * float(np.sin(phi0))
                            vx, vy = float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03))
                            new_phi0 = phi0
                        elif u_orb < 0.60:
                            # Inner-ring capture perturbation (pull outward onto ellipse)
                            r_sc = float(rng.uniform(0.45, 0.90))
                            bx, by = r_sc * orx * float(np.cos(phi0)), r_sc * ory * float(np.sin(phi0))
                            vx, vy = float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03))
                            new_phi0 = phi0
                        elif u_orb < 0.90:
                            # Outer-ring inward-recovery perturbation (prevents centrifugal outward spiral!)
                            r_sc = float(rng.uniform(1.08, 1.48))
                            bx, by = r_sc * orx * float(np.cos(phi0)), r_sc * ory * float(np.sin(phi0))
                            vx, vy = float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04))
                            new_phi0 = phi0
                        else:
                            # Near-center start with deterministic escape phase phi0=0.0 (eliminates center dead-spot!)
                            bx, by = float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.015, 0.015))
                            vx, vy = float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.02, 0.02))
                            new_phi0 = 0.0
                        new_meta = dict(sp.metadata)
                        new_meta["orbit_phi0"] = float(new_phi0)
                        new_goal = dict(sp.goal)
                        new_goal["target_xy"] = [orx * float(np.cos(new_phi0)), ory * float(np.sin(new_phi0))]
                        rand_specs[wi] = replace(
                            sp,
                            balls=(replace(sp.balls[0], local_xy=(bx, by), init_vel_xy=(vx, vy)),),
                            goal=new_goal,
                            metadata=new_meta,
                        )
                    elif sp.metadata.get("maze_spatial_carrot"):
                        # 40% standstill (v=0) spawns at random arc-lengths along the entire maze polyline
                        # so the student learns crisp ~7-9 deg breakaway tilts from a dead stop everywhere!
                        if float(rng.random()) < 0.40:
                            from robotdev.tray_ball.real_maze import (
                                REAL_MAZE_TOTAL_LENGTH_M,
                                compute_maze_spatial_carrot,
                                sample_maze_polyline,
                            )

                            s_spawn = float(rng.uniform(0.02, max(0.05, REAL_MAZE_TOTAL_LENGTH_M - 0.035)))
                            sx, sy = sample_maze_polyline(s_spawn)
                            sx += float(rng.uniform(-0.001, 0.001))
                            sy += float(rng.uniform(-0.001, 0.001))
                            cx, cy = compute_maze_spatial_carrot((sx, sy))
                            new_goal = dict(sp.goal)
                            new_goal["waypoints"] = [[cx, cy]]
                            rand_specs[wi] = replace(
                                sp,
                                balls=(replace(sp.balls[0], local_xy=(sx, sy), init_vel_xy=(0.0, 0.0)),),
                                goal=new_goal,
                            )
                    elif len(sp.obstacles) == 0 and float(rng.random()) < 0.55:
                        bx = float(rng.uniform(-0.075, 0.075))
                        by = float(rng.uniform(-0.095, 0.095))
                        vx = float(rng.uniform(-0.09, 0.09))
                        vy = float(rng.uniform(-0.09, 0.09))
                        # Keep high initial velocity from launching immediately off the nearest rimless edge
                        if bx * vx > 0.003:
                            vx = -abs(vx) * np.sign(bx) * 0.7
                        if by * vy > 0.004:
                            vy = -abs(vy) * np.sign(by) * 0.7
                        rand_specs[wi] = replace(sp, balls=(replace(sp.balls[0], local_xy=(bx, by), init_vel_xy=(vx, vy)),))
            env = TrayBallSteelEnv(
                rand_specs,
                control_hz=control_hz,
                substeps=substeps,
                device=device,
                hide_visuals=False,
                world_spacing=(4.0, 4.0, 0.0),
                gripper_mode=gripper_mode,
                prop_spec=prop,
                show_target_marker=False,
            )
            obs_list = env.reset()
            _attach_overhead_model(viewer, env.model)

            # Per-world randomized camera pose (shifted by world_origin), photometric tone, and action delay
            cam_poses = [sample_overhead_d435_camera_pose(rng, dr, prop_spec=prop) for _ in range(B)]
            ep_photos = [_sample_episode_photometric(rng, dr) for _ in range(B)]
            ep_spatials = [_sample_episode_spatial_lighting(rng, dr) for _ in range(B)]
            delay_steps_list = [
                int(rng.integers(dr.action_delay_steps_range[0], dr.action_delay_steps_range[1] + 1)) if dr.enabled else 0
                for _ in range(B)
            ]
            delay_bufs = [
                ActionDelayBuffer(delay_steps_list[w], np.asarray(obs_list[w]["q"], dtype=np.float64)) for w in range(B)
            ]

            tracker = {
                "ball_on_tray_steps": np.zeros(B, dtype=np.int32),
                "at_target_steps": np.zeros(B, dtype=np.int32),
                "total_steps": n_steps,
                "phase_a_done": np.zeros(B, dtype=bool),
                "phase_a_hold_steps": np.zeros(B, dtype=np.int32),
                "orbit_err_sum": np.zeros(B, dtype=np.float64),
                "orbit_err_count": np.zeros(B, dtype=np.int32),
                "gate_crossed": np.zeros(B, dtype=bool),
            }
            peak_tear = np.zeros(B, dtype=np.float64)
            peak_acc = np.zeros(B, dtype=np.float64)
            peak_tilt = np.zeros(B, dtype=np.float64)
            peak_contact = np.zeros(B, dtype=np.float64)
            peak_joint = np.zeros(B, dtype=np.float64)
            peak_ball_spd = np.zeros(B, dtype=np.float64)
            ever_dropped = np.zeros(B, dtype=bool)
            crashed = np.zeros(B, dtype=bool)

            rgb_hist_deques: list[deque[np.ndarray]] = [deque(maxlen=max(2, int(rgb_history_stride) + 1)) for _ in range(B)]
            prev_cmds = [extract_q12_from_q16(obs_list[w]["q"]) for w in range(B)]
            max_step_rad = (
                float(np.radians(max_joint_speed_deg_s)) / max(1.0, float(control_hz))
                if float(max_joint_speed_deg_s) > 0.0
                else 0.0
            )
            last_cam_tick = -1

            rgb_prev_bufs: list[list[np.ndarray]] = [[] for _ in range(B)]
            rgb_curr_bufs: list[list[np.ndarray]] = [[] for _ in range(B)]
            proprio_bufs: list[list[np.ndarray]] = [[] for _ in range(B)]
            q12_curr_bufs: list[list[np.ndarray]] = [[] for _ in range(B)]
            q12_tgt_bufs: list[list[np.ndarray]] = [[] for _ in range(B)]
            ball_aux_bufs: list[list[np.ndarray]] = [[] for _ in range(B)]

            step_fns = _instantiate_policy(teacher_policy_code, B)

            for step_idx in range(n_steps):
                if scenario.step_hook is not None:
                    scenario.step_hook(env, step_idx, env._sim_time, obs_list, tracker)
                    for w in range(B):
                        obs_list[w]["goal"] = dict(env._dynamic_goals[w])

                cam_tick = int(np.floor(env._sim_time * dr.camera_fps + 1e-6))
                if len(rgb_hist_deques[0]) == 0 or cam_tick > last_cam_tick:
                    batch_orange_sigs: list[int] = []
                    for w in range(B):
                        cpos, cpitch, cyaw = cam_poses[w]
                        wo = env.world_origins[w]
                        viewer.set_camera(wp.vec3(cpos[0] + wo[0], cpos[1] + wo[1], cpos[2] + wo[2]), cpitch, cyaw)
                        raw_128 = _render_overhead_128(
                            viewer, env, env._sim_time, image_size=image_size, crop_u_range=crop_u_range
                        )
                        if b_start == 0 and step_idx == 0:
                            batch_orange_sigs.append(
                                int((raw_128[:, :, 0].astype(np.int16) - raw_128[:, :, 2].astype(np.int16)).max())
                            )
                        aug_128 = apply_heavy_visual_dr(
                            raw_128, rng, dr, episode_photometric=ep_photos[w], episode_spatial=ep_spatials[w]
                        )
                        rgb_hist_deques[w].append(aug_128)
                    if b_start == 0 and step_idx == 0:
                        n_vis = sum(1 for s in batch_orange_sigs if s >= 60)
                        if n_vis < max(1, (B * 3) // 4):
                            raise RuntimeError(
                                f"Fail-loud camera check: bright orange ball visible in only {n_vis}/{B} overhead D435 worlds "
                                f"(sigs={batch_orange_sigs})"
                            )
                    last_cam_tick = cam_tick

                actions_batch: list[dict[str, np.ndarray]] = []
                for w in range(B):
                    obs = obs_list[w]
                    if crashed[w]:
                        actions_batch.append({"joint_target_q": np.asarray(obs["q"], dtype=np.float64)})
                        continue
                    try:
                        raw_act = step_fns[w](obs)
                        q16_tgt = _parse_bimanual_action(raw_act, obs)
                        q12_raw_w = extract_q12_from_q16(q16_tgt)
                        if max_step_rad > 0.0:
                            dq_w = q12_raw_w - prev_cmds[w]
                            m_dq = float(np.max(np.abs(dq_w)))
                            if m_dq > max_step_rad:
                                dq_w = dq_w * (max_step_rad / m_dq)
                            q12_cap_w = np.clip(prev_cmds[w] + dq_w, YAM_ARM12_LOWER, YAM_ARM12_UPPER)
                            q16_tgt = q16_tgt.copy()
                            q16_tgt[:6] = q12_cap_w[:6]
                            q16_tgt[8:14] = q12_cap_w[6:12]
                            prev_cmds[w] = q12_cap_w
                        else:
                            prev_cmds[w] = q12_raw_w
                    except Exception:
                        crashed[w] = True
                        actions_batch.append({"joint_target_q": np.asarray(obs["q"], dtype=np.float64)})
                        continue

                    pr = rgb_hist_deques[w][0]
                    cr = rgb_hist_deques[w][-1]
                    rgb_prev_bufs[w].append(pr)
                    rgb_curr_bufs[w].append(cr)
                    proprio_bufs[w].append(extract_tray_proprio(obs))
                    q12_curr_bufs[w].append(extract_q12_from_q16(obs["q"]).astype(np.float32))
                    # Supervise on the un-slewed Markov target q12_raw_w (prevents slew-state gain collapse);
                    # RealRigTrayStudent enforces the exact same coordinated hardware slew cap at inference.
                    q12_tgt_bufs[w].append(np.clip(q12_raw_w, YAM_ARM12_LOWER, YAM_ARM12_UPPER).astype(np.float32))
                    bo_now = obs["objects"]["ball"]
                    bl_now = bo_now["local_pos"]
                    bv_now = bo_now["local_vel"]
                    ball_aux_bufs[w].append(
                        np.array([bl_now[0] * 10.0, bl_now[1] * 10.0, bv_now[0] * 6.0, bv_now[1] * 6.0], dtype=np.float32)
                    )
                    delayed_q16 = delay_bufs[w].push_and_pop(q16_tgt)
                    actions_batch.append({"joint_target_q": delayed_q16})

                obs_list, sf = env.step(actions_batch, current_obs=obs_list)

                peak_contact = np.maximum(peak_contact, sf["contact_force_n"])
                peak_joint = np.maximum(peak_joint, sf["joint_force_n"])
                peak_tear = np.maximum(peak_tear, sf["tearing_drift_m"])
                if step_idx >= 3:
                    peak_acc = np.maximum(peak_acc, sf["tray_ang_acc_rad_s2"])
                peak_tilt = np.maximum(peak_tilt, sf["tray_tilt_deg"])

                for w in range(B):
                    bo = obs_list[w]["objects"]["ball"]
                    peak_ball_spd[w] = max(peak_ball_spd[w], float(np.linalg.norm(bo["local_vel"])))
                    if bo["on_tray"]:
                        tracker["ball_on_tray_steps"][w] += 1
                    else:
                        ever_dropped[w] = True
                    tgt = obs_list[w]["goal"].get("target_xy")
                    tol = float(obs_list[w]["goal"].get("target_radius_m", 0.030))
                    if tgt is not None:
                        bl = bo["local_pos"]
                        if bo["on_tray"] and float(np.hypot(bl[0] - float(tgt[0]), bl[1] - float(tgt[1]))) <= tol:
                            tracker["at_target_steps"][w] += 1

            lim = scenario.safety_limits
            raw_ok_list, _ = scenario.evaluator(
                obs_list,
                env.world_specs,
                {
                    "peak_contact_force_n": peak_contact,
                    "peak_joint_force_n": peak_joint,
                    "peak_ball_speed_mps": peak_ball_spd,
                    "peak_tearing_drift_m": peak_tear,
                    "peak_tray_ang_acc_rad_s2": peak_acc,
                    "peak_tray_tilt_deg": peak_tilt,
                    "ever_dropped": ever_dropped,
                    "tracker": tracker,
                },
            )
            for w in range(B):
                force_ok = bool(
                    (not crashed[w])
                    and peak_tear[w] <= lim.max_tearing_drift_m
                    and peak_acc[w] <= lim.max_tray_ang_acc_rad_s2
                    and peak_tilt[w] <= lim.max_tray_tilt_deg
                    and peak_contact[w] <= lim.max_contact_force_n
                    and peak_joint[w] <= lim.max_joint_force_n
                    and peak_ball_spd[w] <= lim.max_ball_speed_mps
                )
                strict_ok = bool((not crashed[w]) and force_ok and raw_ok_list[w])
                if force_ok:
                    n_force_ok += 1
                if strict_ok:
                    n_strict += 1
                if (not crashed[w]) and len(rgb_curr_bufs[w]) >= 20 and ((not keep_only_strict_clean) or strict_ok):
                    episodes.append(
                        TrayEpisodeData(
                            seed=b_seeds[w],
                            rgb_prev=np.stack(rgb_prev_bufs[w], axis=0),
                            rgb_curr=np.stack(rgb_curr_bufs[w], axis=0),
                            proprio=np.stack(proprio_bufs[w], axis=0),
                            q12_curr=np.stack(q12_curr_bufs[w], axis=0),
                            q12_target=np.stack(q12_tgt_bufs[w], axis=0),
                            ball_aux=np.stack(ball_aux_bufs[w], axis=0),
                            strict_passed=strict_ok,
                            force_ok=force_ok,
                            delay_steps=delay_steps_list[w],
                            source="teacher",
                        )
                    )

            print(
                f"[collect {scenario.name}] {min(b_start + B, len(seeds))}/{len(seeds)} | "
                f"teacher_strict={n_strict}/{n_attempted} ({n_strict/n_attempted*100:.1f}%) | "
                f"kept={len(episodes)}",
                flush=True,
            )
    finally:
        viewer.close()
        if prev_grip_env is None:
            os.environ.pop(GRIPPER_MODE_ENV_VAR, None)
        else:
            os.environ[GRIPPER_MODE_ENV_VAR] = prev_grip_env
        if prev_prop_env is None:
            os.environ.pop(PROP_SPEC_ENV_VAR, None)
        else:
            os.environ[PROP_SPEC_ENV_VAR] = prev_prop_env

    stats = {
        "attempted": n_attempted,
        "teacher_strict_passed": n_strict,
        "teacher_strict_sr": round(n_strict / max(1, n_attempted), 4),
        "teacher_force_ok_rate": round(n_force_ok / max(1, n_attempted), 4),
        "kept_episodes": len(episodes),
        "total_frames": sum(len(ep.proprio) for ep in episodes),
    }
    return episodes, stats


# =============================================================================
# PYTORCH DATASET + ONLINE VISUAL AUGMENTATION + TRAINING
# =============================================================================


class TrayChunkDataset(Dataset):
    """Action-chunk dataset over recorded (rgb_prev, rgb_curr, proprio) -> future absolute q12_target chunks."""

    def __init__(
        self,
        episodes: list[TrayEpisodeData],
        chunk_size: int = 8,
        *,
        augment: bool = True,
        dr: TrayBallDRConfig | None = None,
        obs_delay_lead_steps: int = 0,
    ) -> None:
        self.episodes = episodes
        self.chunk_size = int(chunk_size)
        self.augment = augment
        self.dr = dr or TrayBallDRConfig(enabled=False)
        self.obs_delay_lead_steps = max(0, int(obs_delay_lead_steps))
        self.indices: list[tuple[int, int]] = []
        # Oversample active-motion & high-velocity recovery ticks so live pokes & velocity damping get sharp gradients.
        # Only use origin-distance `pos_mag` oversampling on center-goal tasks (otherwise off-center maze goals
        # would blindly 4x-duplicate idle parked frames at the goal!).
        q_all = np.concatenate([ep.q12_target for ep in episodes], axis=0)
        q_med = np.median(q_all, axis=0)
        end_r = [float(np.hypot(ep.ball_aux[-1, 0], ep.ball_aux[-1, 1])) / 10.0 for ep in episodes]
        use_origin_pos_oversample = float(np.median(end_r)) < 0.045
        for ep_i, ep in enumerate(episodes):
            t_len = len(ep.proprio)
            for t in range(self.obs_delay_lead_steps, t_len):
                self.indices.append((ep_i, t))
                tilt_mag = float(np.max(np.abs(ep.q12_target[t] - q_med)))
                dq_mag = float(np.max(np.abs(ep.q12_target[t] - ep.q12_curr[t])))
                vel_mag = float(np.hypot(ep.ball_aux[t, 2], ep.ball_aux[t, 3])) / 6.0
                pos_mag = (float(np.hypot(ep.ball_aux[t, 0], ep.ball_aux[t, 1])) / 10.0) if use_origin_pos_oversample else 0.0
                if tilt_mag > 0.030 or dq_mag > 0.008 or vel_mag > 0.025 or pos_mag > 0.025:
                    self.indices.append((ep_i, t))
                if vel_mag > 0.060 or pos_mag > 0.055:
                    self.indices.append((ep_i, t))
                    if use_origin_pos_oversample:
                        self.indices.append((ep_i, t))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ep_i, t = self.indices[idx]
        ep = self.episodes[ep_i]
        # Predictive latency compensation (learned Smith predictor): feed frames from `t - lead`
        # to predict the verbatim teacher's action at `t`, canceling end-to-end camera+motor delay!
        t_obs = max(0, t - self.obs_delay_lead_steps)
        p_img = ep.rgb_prev[t_obs]
        c_img = ep.rgb_curr[t_obs]

        if self.augment and self.dr.enabled:
            # Consistent photometric + small spatial translation (+/-6 px) across prev/curr forces
            # ball localization RELATIVE to the visible tray & linear_4310 grippers (invariant to +/-20 mm / +/-5 deg camera DR!)
            rng = np.random.default_rng()
            shift_y = int(rng.integers(-6, 7))
            shift_x = int(rng.integers(-6, 7))
            if shift_y != 0 or shift_x != 0:
                h_im, w_im, _ = p_img.shape
                pad = 6
                p_pad = np.pad(p_img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
                c_pad = np.pad(c_img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
                y0 = pad + shift_y
                x0 = pad + shift_x
                p_img = p_pad[y0 : y0 + h_im, x0 : x0 + w_im]
                c_img = c_pad[y0 : y0 + h_im, x0 : x0 + w_im]
            alpha = float(1.0 + rng.uniform(-0.14, 0.14))
            beta = float(rng.uniform(-0.12, 0.12) * 255.0)
            ch = (1.0 + rng.uniform(-0.08, 0.08, size=(1, 1, 3))).astype(np.float32)
            photo = (alpha, beta, ch)
            sub_dr = replace(self.dr, pixel_noise_std=4.0, cutout_prob=0.15)
            spatial = _sample_episode_spatial_lighting(rng, replace(sub_dr, bg_brightness_jitter=0.10, glare_prob=0.20))
            p_img = apply_heavy_visual_dr(p_img, rng, sub_dr, episode_photometric=photo, episode_spatial=spatial)
            c_img = apply_heavy_visual_dr(c_img, rng, sub_dr, episode_photometric=photo, episode_spatial=spatial)

        pair = np.stack([p_img, c_img], axis=0)  # (2, H, W, 3)
        pair_f = np.transpose(pair, (0, 3, 1, 2)).astype(np.float32) * (1.0 / 255.0)
        proprio = ep.proprio[t_obs].astype(np.float32)

        t_len = len(ep.q12_target)
        chunk = np.zeros((self.chunk_size, TRAY_ACTION_DIM), dtype=np.float32)
        for k in range(self.chunk_size):
            tk = min(t + k, t_len - 1)
            chunk[k] = ep.q12_target[tk]
        ball_aux = ep.ball_aux[t_obs].astype(np.float32)

        return torch.from_numpy(pair_f), torch.from_numpy(proprio), torch.from_numpy(chunk), torch.from_numpy(ball_aux)


def _compute_normalizers(episodes: list[TrayEpisodeData], chunk_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    del chunk_size
    all_p = np.concatenate([ep.proprio for ep in episodes], axis=0)
    p_mean = all_p.mean(axis=0).astype(np.float32)
    p_std = np.maximum(all_p.std(axis=0), 1e-3).astype(np.float32)

    all_q = np.concatenate([ep.q12_target for ep in episodes], axis=0)
    q_mean = all_q.mean(axis=0).astype(np.float32)
    q_std = np.maximum(all_q.std(axis=0), 5e-3).astype(np.float32)
    return p_mean, p_std, q_mean, q_std


def train_vision_student(
    episodes: list[TrayEpisodeData],
    cfg: TrayStudentConfig,
    *,
    dr: TrayBallDRConfig,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 6e-4,
    weight_decay: float = 1e-4,
    init_model: TrayBallVisionStudent | None = None,
    obs_delay_lead_steps: int = 0,
    device: str = "cuda",
) -> tuple[TrayBallVisionStudent, dict[str, Any]]:
    """Train (or fine-tune for DAgger) the 50 Hz ResNet-18 + SpatialSoftmax + ACT vision student."""
    if not episodes:
        raise ValueError("Cannot train vision student with 0 episodes")
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    if init_model is None:
        model = TrayBallVisionStudent(cfg).to(dev)
        p_mean, p_std, d_mean, d_std = _compute_normalizers(episodes, cfg.chunk_size)
        model.set_normalizers(p_mean, p_std, d_mean, d_std)
    else:
        model = init_model.to(dev)

    ds = TrayChunkDataset(
        episodes,
        chunk_size=cfg.chunk_size,
        augment=True,
        dr=dr,
        obs_delay_lead_steps=obs_delay_lead_steps,
    )
    n_workers = min(12, os.cpu_count() or 4)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=n_workers,
        pin_memory=True,
        persistent_workers=(n_workers > 0),
        drop_last=len(ds) >= batch_size,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    # Weight early chunk steps slightly higher for crisp 50 Hz reaction to live pokes
    step_weights = torch.tensor(
        [float(np.exp(-0.18 * k)) for k in range(cfg.chunk_size)], dtype=torch.float32, device=dev
    ).view(1, cfg.chunk_size, 1)
    step_weights = step_weights / step_weights.mean()

    d_mean_t = model.delta_mean.view(1, 1, -1)
    d_std_t = model.delta_std.view(1, 1, -1)
    use_amp = dev.type == "cuda"

    t0 = time.perf_counter()
    losses: list[float] = []
    aux_losses: list[float] = []
    model.train()
    for ep_idx in range(epochs):
        ep_loss = 0.0
        ep_aux = 0.0
        n_batches = 0
        for imgs, prop, chunk_raw, ball_aux in loader:
            imgs = imgs.to(dev, non_blocking=True)
            prop = prop.to(dev, non_blocking=True)
            ball_aux = ball_aux.to(dev, non_blocking=True)
            target_norm = (chunk_raw.to(dev, non_blocking=True) - d_mean_t) / d_std_t

            # Anti-causal-confusion proprioception corruption (breaks lazy q12+dt*qd12 positive-feedback shortcut!)
            bsz = prop.shape[0]
            prop_in = prop.clone()
            qd_drop = (torch.rand((bsz, 1), device=dev) < 0.85).float()
            prop_in[:, 12:24] = prop_in[:, 12:24] * (1.0 - qd_drop)
            prop_in = prop_in + torch.randn_like(prop_in) * (model.proprio_std.unsqueeze(0) * 0.45)
            full_drop = (torch.rand((bsz, 1), device=dev) < 0.70).float()
            prop_in = prop_in * (1.0 - full_drop) + model.proprio_mean.unsqueeze(0) * full_drop

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred, aux_pred = model.forward_with_aux(imgs, prop_in)
                act_loss = (F.smooth_l1_loss(pred, target_norm, beta=0.25, reduction="none") * step_weights).mean()
                aux_loss = F.smooth_l1_loss(aux_pred, ball_aux, beta=0.25)
                loss = act_loss + 2.0 * aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(act_loss.item())
            ep_aux += float(aux_loss.item())
            n_batches += 1
        sched.step()
        mean_l = ep_loss / max(1, n_batches)
        mean_a = ep_aux / max(1, n_batches)
        losses.append(mean_l)
        aux_losses.append(mean_a)
        if (ep_idx + 1) in (1, 10, 20, epochs) or (ep_idx + 1) % 15 == 0:
            print(
                f"[train] epoch {ep_idx + 1:2d}/{epochs} | act_loss={mean_l:.4f} | aux_ball={mean_a:.4f} | lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

    model.eval()
    return model, {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "num_episodes": len(episodes),
        "num_frames": len(ds),
        "initial_loss": round(losses[0], 5),
        "final_loss": round(losses[-1], 5),
        "final_aux_ball_loss": round(aux_losses[-1], 5),
        "train_seconds": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# ZERO-PRIVILEGED-STATE 50 HZ STUDENT EVALUATION & SAFE FILTERED DAGGER R1
# =============================================================================


def evaluate_vision_student(
    scenario: TrayScenarioSpec,
    student: RealRigTrayStudent,
    seeds: list[int],
    *,
    dr: TrayBallDRConfig,
    gripper_mode: str = "linear_parallel",
    prop_spec: PropSpec | None = None,
    device: str = "cuda:0",
    base_rng_seed: int = 9000,
) -> dict[str, Any]:
    """Evaluate standalone RGB+proprio 50 Hz student on fresh unseen seeds with ZERO privileged state."""
    prop = prop_spec or PropSpec()
    rng = np.random.default_rng(base_rng_seed)
    viewer = _create_overhead_viewer(320, 180)
    control_hz = student.cfg.control_hz

    per_world: list[dict[str, Any]] = []
    all_inf_ms: list[float] = []
    try:
        for seed in seeds:
            env = _make_stage_b_env(
                scenario,
                seed,
                control_hz=control_hz,
                dr=dr,
                rng=rng,
                gripper_mode=gripper_mode,
                prop_spec=prop,
                device=device,
                show_target_marker=False,
            )
            obs_list = env.reset()
            student.reset()
            _attach_overhead_model(viewer, env.model)
            cam_pos, cam_pitch, cam_yaw = sample_overhead_d435_camera_pose(rng, dr, prop_spec=prop)
            viewer.set_camera(wp.vec3(*cam_pos), cam_pitch, cam_yaw)

            ep_photo = _sample_episode_photometric(rng, dr)
            ep_spatial = _sample_episode_spatial_lighting(rng, dr)

            delay_steps = (
                int(rng.integers(dr.action_delay_steps_range[0], dr.action_delay_steps_range[1] + 1))
                if dr.enabled
                else 0
            )
            delay_buf = ActionDelayBuffer(delay_steps, np.asarray(obs_list[0]["q"], dtype=np.float64))

            n_steps = int(round(scenario.episode_seconds * control_hz))
            final_2s_start = max(0, n_steps - int(round(2.0 * control_hz)))
            final_2s_err_xy: list[tuple[float, float]] = []
            tracker = _init_tracker(n_steps)
            peak_tear = peak_acc = peak_tilt = peak_contact = peak_joint = peak_ball_spd = 0.0
            ever_dropped = False
            is_orbit_task = "orbit_rx" in env.world_specs[0].metadata
            orbit_angles: list[float] = []
            orbit_radii: list[float] = []
            orbit_speeds: list[float] = []

            curr_rgb: np.ndarray | None = None
            last_cam_tick = -1

            for step_idx in range(n_steps):
                if scenario.step_hook is not None:
                    scenario.step_hook(env, step_idx, env._sim_time, obs_list, tracker)
                    obs_list[0]["goal"] = dict(env._dynamic_goals[0])

                obs = obs_list[0]
                cam_tick = int(np.floor(env._sim_time * dr.camera_fps + 1e-6))
                is_new_cam = curr_rgb is None or cam_tick > last_cam_tick
                if is_new_cam:
                    raw_128 = _render_overhead_128(
                        viewer,
                        env,
                        env._sim_time,
                        image_size=student.cfg.image_size,
                        crop_u_range=student.cfg.crop_u_range,
                    )
                    if (not dr.enabled) and seed == seeds[0] and step_idx == 0:
                        orange_sig = int((raw_128[:, :, 0].astype(np.int16) - raw_128[:, :, 2].astype(np.int16)).max())
                        if orange_sig < 60:
                            raise RuntimeError(
                                f"Fail-loud eval camera check: orange ball NOT visible in nominal overhead D435 "
                                f"(orange_sig={orange_sig} < 60)"
                            )
                    curr_rgb = apply_heavy_visual_dr(
                        raw_128, rng, dr, episode_photometric=ep_photo, episode_spatial=ep_spatial
                    )
                    last_cam_tick = cam_tick

                # STRICTLY ZERO PRIVILEGED STATE: only overhead RGB + 38-D arm proprioception!
                assert curr_rgb is not None
                proprio_38 = extract_tray_proprio(obs)
                q12 = extract_q12_from_q16(obs["q"])
                q12_tgt, inf_ms = student.step_with_proprio(
                    curr_rgb,
                    proprio_38,
                    q12,
                    is_new_camera_frame=is_new_cam,
                )
                all_inf_ms.append(inf_ms)
                q16_tgt = expand_q12_to_q16(q12_tgt, DEFAULT_CLAMP_GRIPPER)
                delayed_q16 = delay_buf.push_and_pop(q16_tgt)
                obs_list, sf = env.step([{"joint_target_q": delayed_q16}], current_obs=obs_list)

                peak_contact = max(peak_contact, float(sf["contact_force_n"][0]))
                peak_joint = max(peak_joint, float(sf["joint_force_n"][0]))
                peak_tear = max(peak_tear, float(sf["tearing_drift_m"][0]))
                if step_idx >= 3:
                    peak_acc = max(peak_acc, float(sf["tray_ang_acc_rad_s2"][0]))
                peak_tilt = max(peak_tilt, float(sf["tray_tilt_deg"][0]))

                bo = obs_list[0]["objects"]["ball"]
                b_spd = float(np.linalg.norm(bo["local_vel"]))
                peak_ball_spd = max(peak_ball_spd, b_spd)
                if bo["on_tray"]:
                    tracker["ball_on_tray_steps"][0] += 1
                    if is_orbit_task:
                        bl_o = bo["local_pos"]
                        orbit_angles.append(float(np.arctan2(float(bl_o[1]), float(bl_o[0]))))
                        if env._sim_time >= 1.2:
                            orbit_radii.append(float(np.hypot(float(bl_o[0]), float(bl_o[1]))))
                            orbit_speeds.append(b_spd)
                else:
                    ever_dropped = True
                tgt = env.world_specs[0].goal.get("target_xy") if env.world_specs[0].metadata.get("maze_spatial_carrot") else obs_list[0]["goal"].get("target_xy")
                tol = float(obs_list[0]["goal"].get("target_radius_m", 0.030))
                if tgt is not None:
                    bl = bo["local_pos"]
                    dx_t = float(bl[0]) - float(tgt[0])
                    dy_t = float(bl[1]) - float(tgt[1])
                    if step_idx >= final_2s_start and bo["on_tray"]:
                        final_2s_err_xy.append((dx_t, dy_t))
                    if bo["on_tray"] and float(np.hypot(dx_t, dy_t)) <= tol:
                        tracker["at_target_steps"][0] += 1

            lim = scenario.safety_limits
            force_ok = bool(
                peak_tear <= lim.max_tearing_drift_m
                and peak_acc <= lim.max_tray_ang_acc_rad_s2
                and peak_tilt <= lim.max_tray_tilt_deg
                and peak_contact <= lim.max_contact_force_n
                and peak_joint <= lim.max_joint_force_n
                and peak_ball_spd <= lim.max_ball_speed_mps
            )
            raw_ok_list, w_metrics = scenario.evaluator(
                obs_list,
                env.world_specs,
                {
                    "peak_contact_force_n": np.array([peak_contact]),
                    "peak_joint_force_n": np.array([peak_joint]),
                    "peak_ball_speed_mps": np.array([peak_ball_spd]),
                    "peak_tearing_drift_m": np.array([peak_tear]),
                    "peak_tray_ang_acc_rad_s2": np.array([peak_acc]),
                    "peak_tray_tilt_deg": np.array([peak_tilt]),
                    "ever_dropped": np.array([ever_dropped]),
                    "tracker": tracker,
                },
            )
            geom_ok = bool(raw_ok_list[0])
            strict_ok = bool(geom_ok and force_ok)
            if final_2s_err_xy and not ever_dropped:
                err_arr = np.asarray(final_2s_err_xy, dtype=np.float64)
                f2_rms_cm = float(np.sqrt(np.mean(err_arr[:, 0] ** 2 + err_arr[:, 1] ** 2)) * 100.0)
                f2_osc_amp_cm = float(0.5 * max(np.ptp(err_arr[:, 0]), np.ptp(err_arr[:, 1])) * 100.0)
            else:
                f2_rms_cm = float("nan")
                f2_osc_amp_cm = float("nan")
            wm = dict(w_metrics[0])
            wm.update(
                {
                    "geom_passed": geom_ok,
                    "force_ok": force_ok,
                    "strict_passed": strict_ok,
                    "peak_tearing_drift_mm": round(peak_tear * 1000.0, 2),
                    "peak_tray_ang_acc_rad_s2": round(peak_acc, 2),
                    "peak_tray_tilt_deg": round(peak_tilt, 2),
                    "delay_steps": delay_steps,
                    "final_2s_rms_cm": (round(f2_rms_cm, 3) if np.isfinite(f2_rms_cm) else None),
                    "final_2s_osc_amp_cm": (round(f2_osc_amp_cm, 3) if np.isfinite(f2_osc_amp_cm) else None),
                }
            )
            if is_orbit_task:
                net_ccw = float(np.sum(np.diff(np.unwrap(orbit_angles)))) if len(orbit_angles) >= 2 else 0.0
                mean_rad_cm = float(np.mean(orbit_radii) * 100.0) if orbit_radii else 0.0
                mean_spd = float(np.mean(orbit_speeds)) if orbit_speeds else 0.0
                stall_frac = float(np.mean([s < 0.015 for s in orbit_speeds])) if orbit_speeds else 1.0
                wm.update(
                    {
                        "orbit_net_ccw_rad": round(net_ccw, 3),
                        "orbit_mean_radius_cm": round(mean_rad_cm, 2),
                        "orbit_mean_speed_mps": round(mean_spd, 4),
                        "orbit_stall_frac": round(stall_frac, 4),
                        "orbit_continuous_ok": bool((not ever_dropped) and net_ccw >= 3.5 and stall_frac <= 0.05),
                    }
                )
            per_world.append(wm)
    finally:
        viewer.close()

    n = max(1, len(per_world))
    strict_sr = sum(1 for w in per_world if w["strict_passed"]) / n
    geom_sr = sum(1 for w in per_world if w["geom_passed"]) / n
    force_rate = sum(1 for w in per_world if w["force_ok"]) / n
    mean_inf = float(np.mean(all_inf_ms)) if all_inf_ms else 0.0
    p99_inf = float(np.percentile(all_inf_ms, 99)) if all_inf_ms else 0.0
    rms_vals = [w["final_2s_rms_cm"] for w in per_world if w.get("final_2s_rms_cm") is not None]
    amp_vals = [w["final_2s_osc_amp_cm"] for w in per_world if w.get("final_2s_osc_amp_cm") is not None]
    summary_out: dict[str, Any] = {
        "num_worlds": len(per_world),
        "strict_sr": round(strict_sr, 4),
        "guarded_sr": round(strict_sr, 4),  # zero-privileged student: all safety bounds enforced in strict_sr
        "geom_sr": round(geom_sr, 4),
        "force_ok_rate": round(force_rate, 4),
        "mean_inference_ms": round(mean_inf, 3),
        "p99_inference_ms": round(p99_inf, 3),
        "max_tearing_drift_mm": round(max((w["peak_tearing_drift_mm"] for w in per_world), default=0.0), 2),
        "max_tray_ang_acc_rad_s2": round(max((w["peak_tray_ang_acc_rad_s2"] for w in per_world), default=0.0), 2),
        "final_2s_rms_cm": (round(float(np.mean(rms_vals)), 3) if rms_vals else None),
        "final_2s_osc_amp_cm": (round(float(np.mean(amp_vals)), 3) if amp_vals else None),
        "per_world": per_world,
    }
    if per_world and "orbit_net_ccw_rad" in per_world[0]:
        summary_out.update(
            {
                "orbit_mean_net_ccw_rad": round(float(np.mean([w["orbit_net_ccw_rad"] for w in per_world])), 3),
                "orbit_min_net_ccw_rad": round(float(min(w["orbit_net_ccw_rad"] for w in per_world)), 3),
                "orbit_mean_radius_cm": round(float(np.mean([w["orbit_mean_radius_cm"] for w in per_world])), 2),
                "orbit_mean_speed_mps": round(float(np.mean([w["orbit_mean_speed_mps"] for w in per_world])), 4),
                "orbit_mean_stall_frac": round(float(np.mean([w["orbit_stall_frac"] for w in per_world])), 4),
                "orbit_continuous_rate": round(sum(1 for w in per_world if w["orbit_continuous_ok"]) / n, 4),
            }
        )
    return summary_out


def collect_filtered_dagger_r1(
    scenario: TrayScenarioSpec,
    student: RealRigTrayStudent,
    teacher_policy_code: str,
    seeds: list[int],
    *,
    dr: TrayBallDRConfig,
    gripper_mode: str = "linear_parallel",
    prop_spec: PropSpec | None = None,
    device: str = "cuda:0",
    base_rng_seed: int = 5000,
) -> tuple[list[TrayEpisodeData], dict[str, Any]]:
    """Safe DAgger R1: roll out student under DR, label ONLY clean on-tray recovery segments from teacher."""
    prop = prop_spec or PropSpec()
    rng = np.random.default_rng(base_rng_seed)
    viewer = _create_overhead_viewer(320, 180)
    control_hz = student.cfg.control_hz

    prev_grip_env = os.environ.get(GRIPPER_MODE_ENV_VAR)
    prev_prop_env = os.environ.get(PROP_SPEC_ENV_VAR)
    os.environ[GRIPPER_MODE_ENV_VAR] = gripper_mode
    os.environ[PROP_SPEC_ENV_VAR] = prop.to_json()

    kept: list[TrayEpisodeData] = []
    n_kept_segments = 0
    try:
        for seed in seeds:
            env = _make_stage_b_env(
                scenario,
                seed,
                control_hz=control_hz,
                dr=dr,
                rng=rng,
                gripper_mode=gripper_mode,
                prop_spec=prop,
                device=device,
                show_target_marker=False,
            )
            obs_list = env.reset()
            student.reset()
            _attach_overhead_model(viewer, env.model)
            cam_pos, cam_pitch, cam_yaw = sample_overhead_d435_camera_pose(rng, dr, prop_spec=prop)
            viewer.set_camera(wp.vec3(*cam_pos), cam_pitch, cam_yaw)

            ep_photo = _sample_episode_photometric(rng, dr)
            ep_spatial = _sample_episode_spatial_lighting(rng, dr)

            delay_steps = (
                int(rng.integers(dr.action_delay_steps_range[0], dr.action_delay_steps_range[1] + 1))
                if dr.enabled
                else 0
            )
            delay_buf = ActionDelayBuffer(delay_steps, np.asarray(obs_list[0]["q"], dtype=np.float64))

            n_steps = int(round(scenario.episode_seconds * control_hz))
            final_2s_start = max(0, n_steps - int(round(2.0 * control_hz)))
            final_2s_err_xy: list[tuple[float, float]] = []
            tracker = _init_tracker(n_steps)
            rgb_hist: deque[np.ndarray] = deque(maxlen=max(2, int(student.cfg.rgb_history_stride) + 1))
            last_cam_tick = -1

            rgb_prev_buf: list[np.ndarray] = []
            rgb_curr_buf: list[np.ndarray] = []
            proprio_buf: list[np.ndarray] = []
            q12_curr_buf: list[np.ndarray] = []
            q12_tgt_buf: list[np.ndarray] = []
            ball_aux_buf: list[np.ndarray] = []
            crashed = False

            try:
                teacher_step_fn = _instantiate_policy(teacher_policy_code, 1)[0]
                prev_t_cmd = extract_q12_from_q16(obs_list[0]["q"])
                for step_idx in range(n_steps):
                    if scenario.step_hook is not None:
                        scenario.step_hook(env, step_idx, env._sim_time, obs_list, tracker)
                        obs_list[0]["goal"] = dict(env._dynamic_goals[0])

                    obs = obs_list[0]
                    bo = obs["objects"]["ball"]
                    # STOP collecting DAgger labels the instant the ball leaves the tray (never train on dropped states!)
                    if not bo["on_tray"]:
                        break

                    cam_tick = int(np.floor(env._sim_time * dr.camera_fps + 1e-6))
                    is_new_cam = len(rgb_hist) == 0 or cam_tick > last_cam_tick
                    if is_new_cam:
                        raw_128 = _render_overhead_128(
                            viewer,
                            env,
                            env._sim_time,
                            image_size=student.cfg.image_size,
                            crop_u_range=student.cfg.crop_u_range,
                        )
                        aug_128 = apply_heavy_visual_dr(
                            raw_128, rng, dr, episode_photometric=ep_photo, episode_spatial=ep_spatial
                        )
                        rgb_hist.append(aug_128)
                        last_cam_tick = cam_tick

                    # Query teacher on visited state: supervise on un-slewed Markov target, execute slew-capped command
                    t_raw = teacher_step_fn(obs)
                    t_q16 = _parse_bimanual_action(t_raw, obs)
                    t_q12_raw = np.clip(extract_q12_from_q16(t_q16), YAM_ARM12_LOWER, YAM_ARM12_UPPER)
                    t_q12_exec = t_q12_raw
                    q12_now = extract_q12_from_q16(obs["q"])
                    if float(student.cfg.max_joint_speed_deg_s) > 0.0:
                        max_s = float(np.radians(student.cfg.max_joint_speed_deg_s)) / max(1.0, float(control_hz))
                        dq_t = t_q12_raw - prev_t_cmd
                        m_t = float(np.max(np.abs(dq_t)))
                        if m_t > max_s:
                            dq_t = dq_t * (max_s / m_t)
                        t_q12_exec = np.clip(prev_t_cmd + dq_t, YAM_ARM12_LOWER, YAM_ARM12_UPPER)
                    prev_t_cmd = t_q12_exec.copy()

                    # Roll out student (or beta-blended 70% student / 30% teacher) to stay near recoverable manifold
                    prev_rgb = rgb_hist[0]
                    curr_rgb = rgb_hist[-1]
                    proprio_38 = extract_tray_proprio(obs)
                    s_q12, _ = student.step_with_proprio(curr_rgb, proprio_38, q12_now, is_new_camera_frame=is_new_cam)

                    # Reject any outlier teacher command that jumps > 0.45 rad from current arm joints
                    if float(np.max(np.abs(t_q12_raw - q12_now))) <= 0.45:
                        rgb_prev_buf.append(prev_rgb)
                        rgb_curr_buf.append(curr_rgb)
                        proprio_buf.append(proprio_38)
                        q12_curr_buf.append(q12_now.astype(np.float32))
                        q12_tgt_buf.append(t_q12_raw.astype(np.float32))
                        bl_now = bo["local_pos"]
                        bv_now = bo["local_vel"]
                        ball_aux_buf.append(
                            np.array([bl_now[0] * 10.0, bl_now[1] * 10.0, bv_now[0] * 6.0, bv_now[1] * 6.0], dtype=np.float32)
                        )

                    exec_q12 = 0.70 * s_q12 + 0.30 * t_q12_exec
                    delayed_q16 = delay_buf.push_and_pop(expand_q12_to_q16(exec_q12, DEFAULT_CLAMP_GRIPPER))
                    obs_list, sf = env.step([{"joint_target_q": delayed_q16}], current_obs=obs_list)
                    if float(sf["tearing_drift_m"][0]) > scenario.safety_limits.max_tearing_drift_m:
                        break
            except Exception:
                crashed = True

            # Only keep clean recovery segments of >= 0.8 s where the ball stayed on tray
            min_seg_ticks = max(12, int(round(0.8 * control_hz)))
            if (not crashed) and len(rgb_curr_buf) >= min_seg_ticks:
                n_kept_segments += 1
                kept.append(
                    TrayEpisodeData(
                        seed=seed,
                        rgb_prev=np.stack(rgb_prev_buf, axis=0),
                        rgb_curr=np.stack(rgb_curr_buf, axis=0),
                        proprio=np.stack(proprio_buf, axis=0),
                        q12_curr=np.stack(q12_curr_buf, axis=0),
                        q12_target=np.stack(q12_tgt_buf, axis=0),
                        ball_aux=np.stack(ball_aux_buf, axis=0),
                        strict_passed=True,
                        force_ok=True,
                        delay_steps=delay_steps,
                        source="dagger_r1",
                    )
                )
    finally:
        viewer.close()
        if prev_grip_env is None:
            os.environ.pop(GRIPPER_MODE_ENV_VAR, None)
        else:
            os.environ[GRIPPER_MODE_ENV_VAR] = prev_grip_env
        if prev_prop_env is None:
            os.environ.pop(PROP_SPEC_ENV_VAR, None)
        else:
            os.environ[PROP_SPEC_ENV_VAR] = prev_prop_env

    return kept, {
        "attempted": len(seeds),
        "kept_clean_segments": n_kept_segments,
        "added_frames": sum(len(ep.proprio) for ep in kept),
    }


# =============================================================================
# 1X REAL-TIME SHOWCASE RENDERER WITH 30 HZ OVERHEAD REALSENSE D435 INSET
# =============================================================================


def _overlay_overhead_inset(
    hero_rgb: np.ndarray,
    inset_128: np.ndarray,
    *,
    caption: str = "30 Hz D435 (128x128)",
) -> np.ndarray:
    """Paste crisp picture-in-picture 30 Hz overhead D435 view in top-right below HUD bar."""
    out = hero_rgb.copy()
    h, w, _ = out.shape
    box = max(136, int(0.28 * h))
    resized = np.asarray(Image.fromarray(inset_128, mode="RGB").resize((box, box), Image.Resampling.NEAREST), dtype=np.uint8)
    top_h = max(44, int(0.088 * h))
    pad = 12
    y0 = top_h + 28
    x0 = w - box - pad
    # Crisp dark frame + thin cyan border placed cleanly below the HUD top banner
    img = Image.fromarray(out, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([(x0 - 3, y0 - 20), (x0 + box + 2, y0 + box + 2)], fill=(12, 18, 28), outline=(92, 214, 255), width=2)
    font = _load_font(11)
    draw.text((x0 + 4, y0 - 17), caption, fill=(168, 228, 255), font=font)
    img.paste(Image.fromarray(resized, mode="RGB"), (x0, y0))
    return np.asarray(img, dtype=np.uint8)


def render_student_rollout_mp4(
    scenario_name: str,
    student: RealRigTrayStudent,
    *,
    seed: int = 750_000,
    out_path: str | pathlib.Path,
    label: str = "Zero-Privileged 50 Hz Vision Student (RGB + Proprio)",
    subtitle: str | None = None,
    dr: TrayBallDRConfig | None = None,
    gripper_mode: str = "linear_parallel",
    prop_spec: PropSpec | None = None,
    device: str = "cuda:0",
) -> tuple[dict[str, Any], pathlib.Path]:
    """Render a 1x real-time 50 fps showcase MP4 of the standalone vision student with 30 Hz D435 PiP inset."""
    from robotdev.tray_ball.render import HERO_TRAY_CAMERA, draw_tray_hud

    scenario = get_tray_scenario(scenario_name)
    dr_cfg = dr or TrayBallDRConfig(enabled=False)
    prop = prop_spec or PropSpec()
    rng = np.random.default_rng(seed + 777)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    env = _make_stage_b_env(
        scenario,
        seed,
        control_hz=student.cfg.control_hz,
        dr=dr_cfg,
        rng=rng,
        gripper_mode=gripper_mode,
        prop_spec=prop,
        device=device,
        show_target_marker=False,
    )
    obs_list = env.reset()
    student.reset()

    v_hero = nv.ViewerGL(width=960, height=540, headless=True)
    v_hero.set_model(env.model)
    hp, hy = look_at_pitch_yaw(HERO_TRAY_CAMERA.pos, HERO_TRAY_CAMERA.target)
    v_hero.set_camera(wp.vec3(*HERO_TRAY_CAMERA.pos), hp, hy)

    v_ov = _create_overhead_viewer(320, 180)
    _attach_overhead_model(v_ov, env.model)
    cam_pos, cam_pitch, cam_yaw = sample_overhead_d435_camera_pose(rng, dr_cfg, prop_spec=prop)
    v_ov.set_camera(wp.vec3(*cam_pos), cam_pitch, cam_yaw)

    n_steps = int(round(scenario.episode_seconds * student.cfg.control_hz))
    tracker = _init_tracker(n_steps)
    delay_steps = int(rng.integers(dr_cfg.action_delay_steps_range[0], dr_cfg.action_delay_steps_range[1] + 1)) if dr_cfg.enabled else 0
    delay_buf = ActionDelayBuffer(delay_steps, np.asarray(obs_list[0]["q"], dtype=np.float64))

    frames: list[np.ndarray] = []
    meta: list[tuple[float, float, float, float, float, bool]] = []
    peak_tear = peak_acc = peak_tilt = peak_contact = peak_joint = peak_ball_spd = 0.0
    ever_dropped = False
    curr_rgb: np.ndarray | None = None
    last_cam_tick = -1
    inf_times: list[float] = []

    try:
        for step_idx in range(n_steps):
            if scenario.step_hook is not None:
                scenario.step_hook(env, step_idx, env._sim_time, obs_list, tracker)
                obs_list[0]["goal"] = dict(env._dynamic_goals[0])

            obs = obs_list[0]
            cam_tick = int(np.floor(env._sim_time * dr_cfg.camera_fps + 1e-6))
            is_new_cam = curr_rgb is None or cam_tick > last_cam_tick
            if is_new_cam:
                curr_rgb = _render_overhead_128(
                    v_ov,
                    env,
                    env._sim_time,
                    image_size=student.cfg.image_size,
                    crop_u_range=student.cfg.crop_u_range,
                )
                last_cam_tick = cam_tick

            assert curr_rgb is not None
            proprio_38 = extract_tray_proprio(obs)
            q12 = extract_q12_from_q16(obs["q"])
            q12_tgt, inf_ms = student.step_with_proprio(curr_rgb, proprio_38, q12, is_new_camera_frame=is_new_cam)
            inf_times.append(inf_ms)

            # Render hero frame + attach 30 Hz D435 student view inset
            v_hero.begin_frame(env._sim_time)
            v_hero.log_state(env.state_0)
            v_hero.end_frame()
            hero_rgb = v_hero.get_frame(render_ui=False).numpy().copy()
            hero_pip = _overlay_overhead_inset(hero_rgb, curr_rgb)

            delayed_q16 = delay_buf.push_and_pop(expand_q12_to_q16(q12_tgt, DEFAULT_CLAMP_GRIPPER))
            obs_list, sf = env.step([{"joint_target_q": delayed_q16}], current_obs=obs_list)

            peak_contact = max(peak_contact, float(sf["contact_force_n"][0]))
            peak_joint = max(peak_joint, float(sf["joint_force_n"][0]))
            peak_tear = max(peak_tear, float(sf["tearing_drift_m"][0]))
            if step_idx >= 3:
                peak_acc = max(peak_acc, float(sf["tray_ang_acc_rad_s2"][0]))
            peak_tilt = max(peak_tilt, float(sf["tray_tilt_deg"][0]))

            bo = obs_list[0]["objects"]["ball"]
            bl = bo["local_pos"]
            tgt = obs_list[0]["goal"].get("target_xy", [0.0, 0.0])
            err_mm = float(np.hypot(bl[0] - float(tgt[0]), bl[1] - float(tgt[1]))) * 1000.0
            peak_ball_spd = max(peak_ball_spd, float(np.linalg.norm(bo["local_vel"])))
            if bo["on_tray"]:
                tracker["ball_on_tray_steps"][0] += 1
            else:
                ever_dropped = True
            tol = float(obs_list[0]["goal"].get("target_radius_m", 0.030))
            if bo["on_tray"] and err_mm <= tol * 1000.0:
                tracker["at_target_steps"][0] += 1

            frames.append(hero_pip)
            meta.append((env._sim_time, float(np.mean(inf_times)), err_mm, float(sf["tray_tilt_deg"][0]), float(sf["tearing_drift_m"][0]) * 1000.0, bool(bo["on_tray"])))
    finally:
        v_hero.close()
        v_ov.close()

    lim = scenario.safety_limits
    force_ok = bool(
        peak_tear <= lim.max_tearing_drift_m
        and peak_acc <= lim.max_tray_ang_acc_rad_s2
        and peak_tilt <= lim.max_tray_tilt_deg
        and peak_contact <= lim.max_contact_force_n
        and peak_joint <= lim.max_joint_force_n
        and peak_ball_spd <= lim.max_ball_speed_mps
    )
    raw_ok_list, w_metrics = scenario.evaluator(
        obs_list,
        env.world_specs,
        {
            "peak_contact_force_n": np.array([peak_contact]),
            "peak_joint_force_n": np.array([peak_joint]),
            "peak_ball_speed_mps": np.array([peak_ball_spd]),
            "peak_tearing_drift_m": np.array([peak_tear]),
            "peak_tray_ang_acc_rad_s2": np.array([peak_acc]),
            "peak_tray_tilt_deg": np.array([peak_tilt]),
            "ever_dropped": np.array([ever_dropped]),
            "tracker": tracker,
        },
    )
    passed = bool(raw_ok_list[0] and force_ok)
    badge = "PASS" if passed else "FAIL"
    badge_start = max(0, len(frames) - int(round(0.8 * student.cfg.control_hz)))
    sub = subtitle or f"{scenario_name}  |  linear_4310  |  30 Hz D435 RGB + Proprio Only  |  Seed {seed}"

    writer = imageio.get_writer(
        str(out),
        fps=float(student.cfg.control_hz),
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_params=["-crf", "20"],
    )
    try:
        for i, (rgb, (t_s, lat_ms, err_mm, tilt_deg, tear_mm, on_tray)) in enumerate(zip(frames, meta, strict=True)):
            framed = draw_tray_hud(
                rgb,
                title=label,
                subtitle=sub,
                sim_time=t_s,
                rate_label="1.0x REAL-TIME | 50 Hz RGB",
                latency_label=f"GPU = {lat_ms:4.2f} ms",
                ball_err_mm=err_mm,
                tilt_deg=tilt_deg,
                tearing_mm=tear_mm,
                ball_on_tray=on_tray,
                status_badge=badge if i >= badge_start else None,
            )
            writer.append_data(framed)
    finally:
        writer.close()

    return {
        "scenario": scenario_name,
        "seed": seed,
        "strict_passed": passed,
        "force_ok": force_ok,
        "mean_inference_ms": round(float(np.mean(inf_times)), 3),
        "metrics": w_metrics[0],
        "mp4": str(out),
    }, out


def render_teacher_rollout_linear_mp4(
    scenario_name: str,
    teacher_code: str,
    *,
    seed: int = 750_000,
    out_path: str | pathlib.Path,
    label: str = "Nemotron RFT+WC Teacher (100 Hz State Control)",
    subtitle: str | None = None,
    gripper_mode: str = "linear_parallel",
    prop_spec: PropSpec | None = None,
    device: str = "cuda:0",
) -> tuple[dict[str, Any], pathlib.Path]:
    """Render a matched 1x 50 fps showcase MP4 of a Nemotron-authored teacher with `linear_4310` grippers."""
    from robotdev.tray_ball.render import HERO_TRAY_CAMERA, draw_tray_hud

    scenario = get_tray_scenario(scenario_name)
    prop = prop_spec or PropSpec()
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = scenario.build_env([seed], device=device, hide_visuals=False, gripper_mode=gripper_mode, prop_spec=prop, show_target_marker=False)

    viewer = nv.ViewerGL(width=960, height=540, headless=True)
    viewer.set_model(env.model)
    hp, hy = look_at_pitch_yaw(HERO_TRAY_CAMERA.pos, HERO_TRAY_CAMERA.target)
    viewer.set_camera(wp.vec3(*HERO_TRAY_CAMERA.pos), hp, hy)

    stride = max(1, int(round(scenario.control_hz / 50.0)))
    frames: list[np.ndarray] = []
    meta: list[tuple[float, float, float, float, float, bool]] = []

    def _on_step(_env: Any, step_idx: int, obs_list: list[dict[str, Any]], sf: dict[str, np.ndarray], stats: Any) -> None:
        if step_idx % stride != 0:
            return
        obs = obs_list[0]
        viewer.begin_frame(float(obs["t"]))
        viewer.log_state(env.state_0)
        viewer.end_frame()
        rgb = viewer.get_frame(render_ui=False).numpy().copy()
        bo = obs["objects"]["ball"]
        bl = bo["local_pos"]
        tgt = obs["goal"].get("target_xy", [0.0, 0.0])
        err_mm = float(np.hypot(bl[0] - float(tgt[0]), bl[1] - float(tgt[1]))) * 1000.0
        frames.append(rgb)
        meta.append((float(obs["t"]), float(stats.mean_ms), err_mm, float(sf["tray_tilt_deg"][0]), float(sf["tearing_drift_m"][0]) * 1000.0, bool(bo["on_tray"])))

    try:
        rep = env.run_policy(
            teacher_code,
            task_name=scenario.name,
            episode_seconds=scenario.episode_seconds,
            evaluator=scenario.evaluator,
            latency_cap_ms=scenario.latency_cap_ms,
            safety_limits=scenario.safety_limits,
            step_hook=scenario.step_hook,
            on_step_callback=_on_step,
        )
    finally:
        viewer.close()

    passed = bool(rep.per_world_success[0])
    badge = "PASS" if passed else "FAIL"
    badge_start = max(0, len(frames) - 40)
    sub = subtitle or f"{scenario_name}  |  linear_4310  |  Nemotron-Authored Python Policy  |  Seed {seed}"

    writer = imageio.get_writer(
        str(out),
        fps=50.0,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_params=["-crf", "20"],
    )
    try:
        for i, (rgb, (t_s, lat_ms, err_mm, tilt_deg, tear_mm, on_tray)) in enumerate(zip(frames, meta, strict=True)):
            framed = draw_tray_hud(
                rgb,
                title=label,
                subtitle=sub,
                sim_time=t_s,
                rate_label="1.0x REAL-TIME | 100 Hz",
                latency_label=f"policy = {lat_ms:4.2f} ms",
                ball_err_mm=err_mm,
                tilt_deg=tilt_deg,
                tearing_mm=tear_mm,
                ball_on_tray=on_tray,
                status_badge=badge if i >= badge_start else None,
            )
            writer.append_data(framed)
    finally:
        writer.close()

    return {"scenario": scenario_name, "seed": seed, "strict_passed": passed, "metrics": rep.per_world_metrics[0], "mp4": str(out)}, out


# =============================================================================
# FULL END-TO-END STAGE B DISTILLATION ENTRYPOINT & CLI
# =============================================================================


def load_teacher_code_from_eval_jsonl(eval_jsonl: str | pathlib.Path, task_name: str, repeat_idx: int = 0) -> str:
    """Load a Nemotron-authored Stage A teacher policy.py directly from an eval_episodes.jsonl file."""
    p = pathlib.Path(eval_jsonl)
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        if ep.get("task_name") == task_name and int(ep.get("repeat_idx", 0)) == int(repeat_idx):
            code = str(ep.get("policy_code") or "")
            if code.strip():
                return code
    raise KeyError(f"Teacher policy not found for task={task_name!r}, repeat={repeat_idx} in {p}")


def _override_orbit_scenario(
    scenario: TrayScenarioSpec,
    *,
    orbit_rx: float | None = None,
    orbit_ry: float | None = None,
    orbit_omega_range: tuple[float, float] | None = None,
    orbit_spatial_lead_rad: float | None = None,
) -> TrayScenarioSpec:
    """Wrap an orbit scenario for consistent Markovian one-way CCW autonomous orbiting.

    When `orbit_spatial_lead_rad` (e.g. 0.68 rad) is set, the step hook feeds a pure time-independent
    spatial carrot `target_xy = (rx*cos(theta + lead), ry*sin(theta + lead))` to the verbatim teacher
    (eliminating clock aliasing and t=0 stall fixed points), while STILL scoring `orbit_err_sum`
    honestly against the canonical time-indexed target `(rx*cos(phi0 + omega*t), ry*sin(phi0 + omega*t))`!
    """
    if orbit_rx is None and orbit_ry is None and orbit_omega_range is None and orbit_spatial_lead_rad is None:
        return scenario
    orig_build = scenario.build_specs

    def _wrapped_build(seeds: list[int]) -> list[TrayBallWorldSpec]:
        specs = orig_build(seeds)
        out: list[TrayBallWorldSpec] = []
        for sp in specs:
            if "orbit_rx" not in sp.metadata:
                out.append(sp)
                continue
            rng = np.random.default_rng(int(sp.seed) + 9991)
            rx = float(orbit_rx) if orbit_rx is not None else float(sp.metadata["orbit_rx"])
            ry = float(orbit_ry) if orbit_ry is not None else float(sp.metadata["orbit_ry"])
            omega = (
                float(rng.uniform(float(orbit_omega_range[0]), float(orbit_omega_range[1])))
                if orbit_omega_range is not None
                else float(sp.metadata["orbit_omega"])
            )
            phi0 = float(sp.metadata["orbit_phi0"])
            x0, y0 = rx * float(np.cos(phi0)), ry * float(np.sin(phi0))
            lead = float(orbit_spatial_lead_rad) if orbit_spatial_lead_rad is not None else 0.0
            new_meta = dict(sp.metadata)
            new_meta.update({"orbit_rx": rx, "orbit_ry": ry, "orbit_omega": omega, "orbit_phi0": phi0})
            if orbit_spatial_lead_rad is not None:
                new_meta["orbit_spatial_lead_rad"] = lead
            new_goal = dict(sp.goal)
            new_goal["target_xy"] = [rx * float(np.cos(phi0 + lead)), ry * float(np.sin(phi0 + lead))]
            new_balls = (replace(sp.balls[0], local_xy=(x0, y0)),) + sp.balls[1:]
            out.append(replace(sp, balls=new_balls, goal=new_goal, metadata=new_meta))
        return out

    new_hook = scenario.step_hook
    if orbit_spatial_lead_rad is not None:
        lead_val = float(orbit_spatial_lead_rad)

        def _markov_orbit_hook(
            env: TrayBallSteelEnv, step_idx: int, sim_time: float, obs_list: list[dict[str, Any]], tracker: dict[str, Any]
        ) -> None:
            del step_idx
            for w, (obs, spec) in enumerate(zip(obs_list, env.world_specs, strict=True)):
                rx = float(spec.metadata["orbit_rx"])
                ry = float(spec.metadata["orbit_ry"])
                omega = float(spec.metadata["orbit_omega"])
                phi0 = float(spec.metadata["orbit_phi0"])
                bl = obs["objects"]["ball"]["local_pos"]
                # Pure spatial carrot ahead of current ellipse angle (deterministic escape to +X from center,
                # plus strong inward-restoring radial wall when ball drifts outside the ellipse so it never spirals off!)
                r_norm = float(np.hypot(float(bl[0]) / max(rx, 1e-6), float(bl[1]) / max(ry, 1e-6)))
                theta = float(np.arctan2(float(bl[1]) / max(ry, 1e-6), float(bl[0]) / max(rx, 1e-6))) if r_norm > 0.20 else 0.0
                lead_eff = lead_val * max(0.20, 1.0 - 1.0 * max(0.0, r_norm - 1.0))
                r_pull = 1.0 if r_norm <= 1.0 else max(0.20, 1.0 - 1.20 * (r_norm - 1.0))
                cx = (r_pull * rx) * float(np.cos(theta + lead_eff))
                cy = (r_pull * ry) * float(np.sin(theta + lead_eff))
                env.set_world_goal_target_xy(w, (cx, cy))
                # Score tracking error honestly against canonical time-indexed orbit after 1.2s capture window
                if sim_time >= 1.2:
                    tx = rx * float(np.cos(phi0 + omega * sim_time))
                    ty = ry * float(np.sin(phi0 + omega * sim_time))
                    tracker["orbit_err_sum"][w] += float(np.hypot(float(bl[0]) - tx, float(bl[1]) - ty))
                    tracker["orbit_err_count"][w] += 1

        new_hook = _markov_orbit_hook

    return replace(scenario, build_specs=_wrapped_build, step_hook=new_hook)


def run_tray_ball_distillation(
    scenario_name: str,
    teacher_code: str,
    *,
    out_dir: str | pathlib.Path,
    teacher_label: str = "nemotron_rft_wc",
    num_demos: int = 180,
    eval_worlds: int = 24,
    bc_epochs: int = 35,
    dagger_episodes: int = 0,
    dagger_epochs: int = 12,
    batch_size: int = 128,
    lr: float = 6e-4,
    control_hz: float = 50.0,
    max_joint_speed_deg_s: float = 0.0,
    crop_u_range: tuple[float, float] | None = None,
    temporal_ensemble_k: float | None = None,
    rgb_history_stride: int | None = None,
    obs_delay_lead_steps: int = 0,
    eval_action_delay_range: tuple[int, int] | None = None,
    orbit_rx: float | None = None,
    orbit_ry: float | None = None,
    orbit_omega_range: tuple[float, float] | None = None,
    orbit_spatial_lead_rad: float | None = None,
    gripper_mode: str = "linear_parallel",
    prop_spec: PropSpec | None = None,
    dr: TrayBallDRConfig | None = None,
    keep_only_strict_clean: bool = True,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run complete Stage B distillation (teacher DR demos -> BC -> optional safe DAgger -> held-out eval)."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenario = _override_orbit_scenario(
        get_tray_scenario(scenario_name),
        orbit_rx=orbit_rx,
        orbit_ry=orbit_ry,
        orbit_omega_range=orbit_omega_range,
        orbit_spatial_lead_rad=orbit_spatial_lead_rad,
    )
    dr_cfg = dr or TrayBallDRConfig(enabled=True)
    prop = prop_spec or PropSpec()
    eff_crop = (
        (float(crop_u_range[0]), float(crop_u_range[1]))
        if crop_u_range is not None
        else (0.21875, 0.78125)
    )
    # At 20 Hz (50 ms/tick), every tick receives a fresh 30 Hz camera frame -> stride=1 gives crisp 50 ms velocity SNR
    if float(control_hz) <= 25.0:
        cfg = TrayStudentConfig(
            control_hz=control_hz,
            gripper_mode=gripper_mode,
            chunk_size=4,
            exec_steps=1,
            temporal_ensemble_k=float(temporal_ensemble_k) if temporal_ensemble_k is not None else 1.60,
            rgb_history_stride=int(rgb_history_stride) if rgb_history_stride is not None else 1,
            max_joint_speed_deg_s=float(max_joint_speed_deg_s),
            crop_u_range=eff_crop,
        )
    else:
        cfg = TrayStudentConfig(
            control_hz=control_hz,
            gripper_mode=gripper_mode,
            temporal_ensemble_k=float(temporal_ensemble_k) if temporal_ensemble_k is not None else 1.40,
            rgb_history_stride=int(rgb_history_stride) if rgb_history_stride is not None else 2,
            max_joint_speed_deg_s=float(max_joint_speed_deg_s),
            crop_u_range=eff_crop,
        )

    print(
        f"\n=== Stage B Distillation: {scenario_name} | teacher={teacher_label} | demos={num_demos} | "
        f"hz={control_hz:.1f} | max_spd={max_joint_speed_deg_s:.1f} deg/s | crop_u={eff_crop} | gripper={gripper_mode} ===",
        flush=True,
    )
    (out / "teacher_policy.py").write_text(teacher_code, encoding="utf-8")

    # 1. Collect heavy-DR teacher episodes on strictly disjoint train seeds [710_000 ..]
    # Note: eval_dr_cfg NEVER enables init_state_dr so held-out eval stays 100% canonical!
    eval_dr_cfg = replace(
        dr_cfg,
        init_state_dr=False,
        action_delay_steps_range=eval_action_delay_range if eval_action_delay_range is not None else dr_cfg.action_delay_steps_range,
    )
    demo_seeds = list(range(710_000, 710_000 + num_demos))
    episodes, collect_stats = collect_teacher_episodes(
        scenario,
        teacher_code,
        demo_seeds,
        control_hz=control_hz,
        image_size=cfg.image_size,
        dr=dr_cfg,
        gripper_mode=gripper_mode,
        prop_spec=prop,
        device=device,
        keep_only_strict_clean=keep_only_strict_clean,
        base_rng_seed=1000,
        rgb_history_stride=cfg.rgb_history_stride,
        max_joint_speed_deg_s=cfg.max_joint_speed_deg_s,
        crop_u_range=cfg.crop_u_range,
    )

    # Disjoint held-out eval seeds (strictly unseen during demo collection & DAgger!)
    eval_seeds = list(range(750_000, 750_000 + eval_worlds))
    clean_dr = TrayBallDRConfig(enabled=False)

    # Save crisp 128x128 overhead debug PNG (nominal warm tan wood desk + 2x4 DR montage) right next to checkpoint!
    debug_png = out / "overhead_128_debug.png"
    debug_grid_png = out / "overhead_128_dr_grid.png"
    try:
        dbg_rng = np.random.default_rng(42)
        dbg_spec = scenario.build_specs([750_000])[0]
        if dr_cfg.table_wood_dr:
            dbg_spec = replace(dbg_spec, table_color=(0.52, 0.40, 0.29))
        if dr_cfg.tray_shade_range[1] > 0.40:
            dbg_spec = replace(dbg_spec, tray_color=(0.28, 0.31, 0.32))
        dbg_env = TrayBallSteelEnv(
            [dbg_spec],
            control_hz=control_hz,
            substeps=max(4, int(round(500.0 / float(control_hz)))),
            device=device,
            hide_visuals=False,
            gripper_mode=gripper_mode,
            prop_spec=prop,
            show_target_marker=False,
        )
        dbg_env.reset()
        dbg_v = _create_overhead_viewer(320, 180)
        _attach_overhead_model(dbg_v, dbg_env.model)
        cpos, cpitch, cyaw = sample_overhead_d435_camera_pose(dbg_rng, clean_dr, prop_spec=prop)
        dbg_v.set_camera(wp.vec3(*cpos), cpitch, cyaw)
        dbg_img = _render_overhead_128(
            dbg_v, dbg_env, 0.0, image_size=cfg.image_size, crop_u_range=cfg.crop_u_range
        )
        dbg_v.close()
        Image.fromarray(dbg_img, mode="RGB").save(debug_png)
        if len(episodes) >= 8:
            tiles = [episodes[i].rgb_curr[min(10, len(episodes[i].rgb_curr) - 1)] for i in range(8)]
            grid = np.concatenate([np.concatenate(tiles[:4], axis=1), np.concatenate(tiles[4:8], axis=1)], axis=0)
            Image.fromarray(grid, mode="RGB").save(debug_grid_png)
    except Exception as exc:
        print(f"[warn] Could not save overhead debug PNG: {exc}", flush=True)

    # If a broken teacher (e.g. Base 0% teacher!) produced 0 clean episodes and keep_only_strict_clean=True,
    # fall back to recording its actual rollouts so the ablation honestly distills what that teacher actually does!
    if len(episodes) == 0 and keep_only_strict_clean:
        print(f"[distill] Teacher '{teacher_label}' had 0 clean demos -> recording raw teacher rollouts for honest ablation...", flush=True)
        episodes, collect_stats = collect_teacher_episodes(
            scenario,
            teacher_code,
            demo_seeds[: min(40, num_demos)],
            control_hz=control_hz,
            image_size=cfg.image_size,
            dr=dr_cfg,
            gripper_mode=gripper_mode,
            prop_spec=prop,
            device=device,
            keep_only_strict_clean=False,
            base_rng_seed=1000,
            rgb_history_stride=cfg.rgb_history_stride,
            max_joint_speed_deg_s=cfg.max_joint_speed_deg_s,
            crop_u_range=cfg.crop_u_range,
        )

    # 2. Train BC Vision Student
    bc_model, bc_train_stats = train_vision_student(
        episodes,
        cfg,
        dr=dr_cfg,
        epochs=bc_epochs,
        batch_size=batch_size,
        lr=lr,
        obs_delay_lead_steps=obs_delay_lead_steps,
        device=device,
    )
    bc_ckpt = save_student_checkpoint(
        bc_model,
        cfg,
        out / "student_bc.pt",
        metadata={
            "scenario": scenario_name,
            "teacher": teacher_label,
            "stage": "bc",
            "prop_spec": prop.to_dict(),
            "crop_u_range": list(cfg.crop_u_range),
        },
    )
    bc_student = load_student_policy(bc_ckpt, device=device)

    print(f"[eval BC] Evaluating {scenario_name} ({teacher_label}) on {eval_worlds} unseen DR worlds + {eval_worlds} nominal worlds...", flush=True)
    bc_eval_dr = evaluate_vision_student(
        scenario, bc_student, eval_seeds, dr=eval_dr_cfg, gripper_mode=gripper_mode, prop_spec=prop, device=device, base_rng_seed=9000
    )
    bc_eval_nom = evaluate_vision_student(
        scenario, bc_student, eval_seeds, dr=clean_dr, gripper_mode=gripper_mode, prop_spec=prop, device=device, base_rng_seed=9500
    )
    print(
        f"[eval BC] {scenario_name} ({teacher_label}) | "
        f"DR Strict/Guarded={bc_eval_dr['strict_sr']*100:.1f}% ForceOK={bc_eval_dr['force_ok_rate']*100:.1f}% ({bc_eval_dr['mean_inference_ms']:.2f} ms) | "
        f"Nominal Strict/Guarded={bc_eval_nom['strict_sr']*100:.1f}%",
        flush=True,
    )

    best_stage = "bc"
    best_ckpt = bc_ckpt
    best_eval_dr = bc_eval_dr
    best_eval_nom = bc_eval_nom
    dagger_stats: dict[str, Any] | None = None
    dagger_eval_dr: dict[str, Any] | None = None
    dagger_eval_nom: dict[str, Any] | None = None

    # 3. Optional Safe Filtered DAgger R1 (only if enabled AND teacher actually passes!)
    if dagger_episodes > 0 and collect_stats["teacher_strict_sr"] >= 0.50:
        dag_seeds = list(range(730_000, 730_000 + dagger_episodes))
        dag_eps, dag_col = collect_filtered_dagger_r1(
            scenario,
            bc_student,
            teacher_code,
            dag_seeds,
            dr=eval_dr_cfg,
            gripper_mode=gripper_mode,
            prop_spec=prop,
            device=device,
            base_rng_seed=5000,
        )
        print(f"[DAgger R1] Collected {dag_col['kept_clean_segments']}/{dag_col['attempted']} clean segments ({dag_col['added_frames']} frames)", flush=True)
        if dag_eps:
            dag_model, dag_train = train_vision_student(
                episodes + dag_eps,
                cfg,
                dr=dr_cfg,
                epochs=dagger_epochs,
                batch_size=batch_size,
                lr=lr * 0.25,
                init_model=bc_model,
                obs_delay_lead_steps=obs_delay_lead_steps,
                device=device,
            )
            dag_ckpt = save_student_checkpoint(
                dag_model,
                cfg,
                out / "student_dagger_r1.pt",
                metadata={
                    "scenario": scenario_name,
                    "teacher": teacher_label,
                    "stage": "dagger_r1",
                    "prop_spec": prop.to_dict(),
                    "crop_u_range": list(cfg.crop_u_range),
                },
            )
            dag_student = load_student_policy(dag_ckpt, device=device)
            dagger_eval_dr = evaluate_vision_student(
                scenario, dag_student, eval_seeds, dr=eval_dr_cfg, gripper_mode=gripper_mode, prop_spec=prop, device=device, base_rng_seed=9000
            )
            dagger_eval_nom = evaluate_vision_student(
                scenario, dag_student, eval_seeds, dr=clean_dr, gripper_mode=gripper_mode, prop_spec=prop, device=device, base_rng_seed=9500
            )
            dagger_stats = {"collection": dag_col, "train": dag_train}
            print(
                f"[eval DAgger R1] {scenario_name} ({teacher_label}) | "
                f"DR Strict/Guarded={dagger_eval_dr['strict_sr']*100:.1f}% ForceOK={dagger_eval_dr['force_ok_rate']*100:.1f}% | "
                f"Nominal Strict/Guarded={dagger_eval_nom['strict_sr']*100:.1f}%",
                flush=True,
            )
            # Strictly keep the stronger checkpoint between BC and DAgger!
            if "orbit_continuous_rate" in bc_eval_dr:
                bc_key = (
                    bc_eval_dr["orbit_continuous_rate"] + bc_eval_nom["orbit_continuous_rate"],
                    bc_eval_dr["strict_sr"] + bc_eval_nom["strict_sr"],
                    bc_eval_dr["force_ok_rate"],
                )
                dag_key = (
                    dagger_eval_dr["orbit_continuous_rate"] + dagger_eval_nom["orbit_continuous_rate"],
                    dagger_eval_dr["strict_sr"] + dagger_eval_nom["strict_sr"],
                    dagger_eval_dr["force_ok_rate"],
                )
            else:
                bc_key = (bc_eval_dr["strict_sr"], bc_eval_nom["strict_sr"], bc_eval_dr["force_ok_rate"])
                dag_key = (dagger_eval_dr["strict_sr"], dagger_eval_nom["strict_sr"], dagger_eval_dr["force_ok_rate"])
            if dag_key >= bc_key:
                best_stage = "dagger_r1"
                best_ckpt = dag_ckpt
                best_eval_dr = dagger_eval_dr
                best_eval_nom = dagger_eval_nom

    # Export winning checkpoint to canonical `student_policy.pt`
    final_ckpt = out / "student_policy.pt"
    if best_ckpt != final_ckpt:
        final_ckpt.write_bytes(best_ckpt.read_bytes())

    summary = {
        "scenario": scenario_name,
        "teacher_label": teacher_label,
        "gripper_mode": gripper_mode,
        "prop_spec": prop.to_dict(),
        "dr_config": dr_cfg.to_dict(),
        "student_config": cfg.to_dict(),
        "collection": collect_stats,
        "bc_train": bc_train_stats,
        "bc_eval_dr": {k: v for k, v in bc_eval_dr.items() if k != "per_world"},
        "bc_eval_nominal": {k: v for k, v in bc_eval_nom.items() if k != "per_world"},
        "dagger_stats": dagger_stats,
        "dagger_eval_dr": ({k: v for k, v in dagger_eval_dr.items() if k != "per_world"} if dagger_eval_dr else None),
        "dagger_eval_nominal": ({k: v for k, v in dagger_eval_nom.items() if k != "per_world"} if dagger_eval_nom else None),
        "selected_stage": best_stage,
        "final_eval_dr": {k: v for k, v in best_eval_dr.items() if k != "per_world"},
        "final_eval_nominal": {k: v for k, v in best_eval_nom.items() if k != "per_world"},
        "student_policy_pt": str(final_ckpt),
        "overhead_128_debug_png": str(debug_png) if debug_png.exists() else None,
        "overhead_128_dr_grid_png": str(debug_grid_png) if debug_grid_png.exists() else None,
    }
    (out / "distill_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Stage B: Distill Nemotron Tray-Ball Teacher -> 50 Hz Real-Rig Vision Student.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--eval-jsonl", default=None, help="Stage A eval_episodes.jsonl to load Nemotron-authored teacher from")
    parser.add_argument("--repeat-idx", type=int, default=0)
    parser.add_argument("--teacher-py", default=None, help="Optional direct path to teacher policy.py")
    parser.add_argument("--teacher-label", default="nemotron_rft_wc")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-demos", type=int, default=180)
    parser.add_argument("--eval-worlds", type=int, default=24)
    parser.add_argument("--bc-epochs", type=int, default=35)
    parser.add_argument("--dagger-episodes", type=int, default=30)
    parser.add_argument("--dagger-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=0.0, help="Optional hardware joint speed cap (deg/s)")
    parser.add_argument("--temporal-ensemble-k", type=float, default=None, help="Optional temporal ensembling decay k (higher = snappier, less lag)")
    parser.add_argument("--rgb-history-stride", type=int, default=None, help="Optional camera frame stride between prev & curr RGB (e.g. 4 = 133 ms @ 30 Hz for sharper low-speed velocity SNR)")
    parser.add_argument("--gripper-mode", choices=["linear_parallel", "crank"], default="linear_parallel")
    # Real-world DR overrides
    parser.add_argument("--real-rig-dr", action="store_true", help="Enable wider real-world sim-to-real visual/pose DR preset")
    parser.add_argument("--cam-pos-jitter-m", type=float, default=None)
    parser.add_argument("--cam-tilt-jitter-deg", type=float, default=None)
    parser.add_argument("--tray-mass-dr-min", type=float, default=None)
    parser.add_argument("--tray-mass-dr-max", type=float, default=None)
    parser.add_argument("--ball-radius-dr-min", type=float, default=None)
    parser.add_argument("--ball-radius-dr-max", type=float, default=None)
    parser.add_argument("--rolling-drag-min", type=float, default=None)
    parser.add_argument("--rolling-drag-max", type=float, default=None)
    parser.add_argument("--arm-kp-jitter-frac", type=float, default=None)
    parser.add_argument("--wrist-kp", type=float, default=None, help="Optional nominal j5/j6 kp override (e.g. 30.0)")
    parser.add_argument("--arm-kp", default=None, help="Optional comma-separated 6-joint nominal kp center (e.g. 80,120,120,30,30,30)")
    parser.add_argument("--arm-kd", default=None, help="Optional comma-separated 6-joint nominal kd center (e.g. 6,9,9,2,1.8,1.8)")
    parser.add_argument("--tray-shade-min", type=float, default=None, help="Optional min tray gray shade DR (e.g. 0.06)")
    parser.add_argument("--tray-shade-max", type=float, default=None, help="Optional max tray gray shade DR (e.g. 0.58 for bright overhead LEDs)")
    parser.add_argument("--glare-prob", type=float, default=None, help="Optional overhead specular glare probability (e.g. 0.45)")
    parser.add_argument("--action-delay-min", type=int, default=None)
    parser.add_argument("--action-delay-max", type=int, default=None)
    parser.add_argument("--eval-action-delay-min", type=int, default=None)
    parser.add_argument("--eval-action-delay-max", type=int, default=None)
    parser.add_argument("--obs-delay-lead-steps", type=int, default=0, help="Learned Smith-predictor lead (ticks) to cancel pipeline delay")
    parser.add_argument("--cutout-prob", type=float, default=None)
    parser.add_argument("--crop-u-min", type=float, default=None, help="Proportional left horizontal crop (e.g. 0.1875 = u=240/1280)")
    parser.add_argument("--crop-u-max", type=float, default=None, help="Proportional right horizontal crop (e.g. 0.84375 = u=1080/1280)")
    # One-command physical prop overrides (for when real matte black board & matte orange golf ball arrive!)
    parser.add_argument("--prop-spec-json", default=None)
    parser.add_argument("--tray-depth-x", type=float, default=None)
    parser.add_argument("--tray-width-y", type=float, default=None)
    parser.add_argument("--tray-thickness-z", type=float, default=None)
    parser.add_argument("--tray-mass-kg", type=float, default=None)
    parser.add_argument("--ball-radius-m", type=float, default=None)
    parser.add_argument("--ball-mass-kg", type=float, default=None)
    parser.add_argument("--grasp-span-m", type=float, default=None, help="Optional explicit TCP-to-TCP Y grasp span (e.g. 0.326 for 1.5 cm inward bite/side)")
    parser.add_argument("--grasp-x-local", type=float, default=None, help="Optional forward grasp offset in tray-local X (e.g. 0.10 m)")
    parser.add_argument("--tray-center-x", type=float, default=None, help="Optional nominal tray world center X (e.g. 0.22 m)")
    parser.add_argument("--tray-center-y", type=float, default=None, help="Optional nominal tray world center Y (default 0.0)")
    parser.add_argument("--tray-center-z", type=float, default=None, help="Optional nominal tray world center Z (e.g. 0.22 m)")
    parser.add_argument("--arm-spacing-m", type=float, default=None, help="Optional physical left-to-right YAM arm base spacing in meters (default 0.60)")
    parser.add_argument("--overhead-cam-pos", default=None, help="Optional calibrated overhead D435 pos override as x,y,z meters")
    parser.add_argument("--overhead-cam-quat-wxyz", default=None, help="Optional calibrated overhead D435 quat_wxyz override as w,x,y,z")
    parser.add_argument("--orbit-rx", type=float, default=None, help="Optional fixed ellipse X radius for autonomous CCW orbit (e.g. 0.055)")
    parser.add_argument("--orbit-ry", type=float, default=None, help="Optional fixed ellipse Y radius for autonomous CCW orbit (e.g. 0.070)")
    parser.add_argument("--orbit-omega-min", type=float, default=None, help="Optional min angular speed rad/s (e.g. +0.90 for one-way CCW)")
    parser.add_argument("--orbit-omega-max", type=float, default=None, help="Optional max angular speed rad/s (e.g. +1.05 for one-way CCW)")
    parser.add_argument("--orbit-spatial-lead-rad", type=float, default=None, help="Optional Markovian CCW angular carrot lead (rad, e.g. 0.68) for clockless autonomous orbit distillation")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.teacher_py:
        teacher_code = pathlib.Path(args.teacher_py).read_text(encoding="utf-8")
    elif args.eval_jsonl:
        teacher_code = load_teacher_code_from_eval_jsonl(args.eval_jsonl, args.scenario, args.repeat_idx)
    else:
        sc = get_tray_scenario(args.scenario)
        assert sc.reference_policy is not None
        teacher_code = sc.reference_policy

    base_prop = PropSpec.from_json_file(args.prop_spec_json) if args.prop_spec_json else PropSpec()
    overrides: dict[str, Any] = {
        k: v
        for k, v in {
            "tray_depth_x": args.tray_depth_x,
            "tray_width_y": args.tray_width_y,
            "tray_thickness_z": args.tray_thickness_z,
            "tray_mass_kg": args.tray_mass_kg,
            "ball_radius_m": args.ball_radius_m,
            "ball_mass_kg": args.ball_mass_kg,
            "grasp_x_local": args.grasp_x_local,
            "grasp_span_override_m": args.grasp_span_m,
            "arm_spacing_m": args.arm_spacing_m,
        }.items()
        if v is not None
    }
    if args.overhead_cam_pos is not None:
        cp_vals = [float(x.strip()) for x in str(args.overhead_cam_pos).split(",")]
        if len(cp_vals) != 3:
            raise ValueError(f"--overhead-cam-pos expects 3 comma-separated floats, got {args.overhead_cam_pos!r}")
        overrides["overhead_cam_pos"] = cp_vals
    if args.overhead_cam_quat_wxyz is not None:
        cq_vals = [float(x.strip()) for x in str(args.overhead_cam_quat_wxyz).split(",")]
        if len(cq_vals) != 4:
            raise ValueError(f"--overhead-cam-quat-wxyz expects 4 comma-separated floats, got {args.overhead_cam_quat_wxyz!r}")
        overrides["overhead_cam_quat_wxyz"] = cq_vals
    if args.tray_center_x is not None or args.tray_center_y is not None or args.tray_center_z is not None:
        base_tc = base_prop.tray_nominal_center or (0.30, 0.0, 0.21)
        overrides["tray_nominal_center"] = [
            float(args.tray_center_x if args.tray_center_x is not None else base_tc[0]),
            float(args.tray_center_y if args.tray_center_y is not None else base_tc[1]),
            float(args.tray_center_z if args.tray_center_z is not None else base_tc[2]),
        ]
    prop = PropSpec.from_dict({**base_prop.to_dict(), **overrides})

    dr_kwargs: dict[str, Any] = {"enabled": True}
    crop_u: tuple[float, float] | None = None
    if args.real_rig_dr:
        dr_kwargs.update(
            {
                "cam_pos_jitter_m": 0.025,
                "cam_tilt_jitter_deg": 6.0,
                "tray_shade_range": (0.04, 0.28),
                "ball_color_jitter": 0.14,
                "brightness_jitter": 0.28,
                "contrast_jitter": 0.28,
                "channel_gain_jitter": 0.16,
                "color_temp_jitter": 0.12,
                "bg_brightness_jitter": 0.20,
                "glare_prob": 0.35,
                "pixel_noise_std": 7.0,
                "cutout_prob": 0.40,
                "tray_mass_range": (0.06, 0.30),
                "ball_mass_range": (0.003, 0.050),
                "ball_radius_range": (0.0200, 0.0215),
                "action_delay_steps_range": (0, 0) if float(args.control_hz) <= 25.0 else (1, 2),
                "table_wood_dr": True,
                "init_state_dr": True,
            }
        )
        # Wide 840x720 horizontal ROI [240:1080] on 1280x720 so full 14" board never clips on the right!
        crop_u = (0.1875, 0.84375)
    if args.crop_u_min is not None or args.crop_u_max is not None:
        lo_u = float(args.crop_u_min if args.crop_u_min is not None else (crop_u[0] if crop_u else 0.1875))
        hi_u = float(args.crop_u_max if args.crop_u_max is not None else (crop_u[1] if crop_u else 0.84375))
        crop_u = (lo_u, hi_u)
    if args.cam_pos_jitter_m is not None:
        dr_kwargs["cam_pos_jitter_m"] = float(args.cam_pos_jitter_m)
    if args.cam_tilt_jitter_deg is not None:
        dr_kwargs["cam_tilt_jitter_deg"] = float(args.cam_tilt_jitter_deg)
    if args.tray_mass_dr_min is not None or args.tray_mass_dr_max is not None:
        lo = float(args.tray_mass_dr_min if args.tray_mass_dr_min is not None else dr_kwargs.get("tray_mass_range", TRAY_MASS_DR_RANGE)[0])
        hi = float(args.tray_mass_dr_max if args.tray_mass_dr_max is not None else dr_kwargs.get("tray_mass_range", TRAY_MASS_DR_RANGE)[1])
        dr_kwargs["tray_mass_range"] = (lo, hi)
    if args.ball_radius_dr_min is not None or args.ball_radius_dr_max is not None:
        lo = float(args.ball_radius_dr_min if args.ball_radius_dr_min is not None else 0.0200)
        hi = float(args.ball_radius_dr_max if args.ball_radius_dr_max is not None else 0.0215)
        dr_kwargs["ball_radius_range"] = (lo, hi)
    if args.rolling_drag_min is not None or args.rolling_drag_max is not None:
        lo = float(args.rolling_drag_min if args.rolling_drag_min is not None else 0.01)
        hi = float(args.rolling_drag_max if args.rolling_drag_max is not None else 0.06)
        dr_kwargs["rolling_drag_range"] = (lo, hi)
    if args.arm_kp_jitter_frac is not None:
        dr_kwargs["arm_kp_jitter_frac"] = float(args.arm_kp_jitter_frac)
    if args.wrist_kp is not None:
        dr_kwargs["wrist_kp_override"] = float(args.wrist_kp)
    if args.arm_kp is not None:
        kp_vals = tuple(float(x.strip()) for x in str(args.arm_kp).split(","))
        if len(kp_vals) != 6:
            raise ValueError(f"--arm-kp expects 6 comma-separated floats, got {args.arm_kp!r}")
        dr_kwargs["arm_kp_override"] = kp_vals
    if args.arm_kd is not None:
        kd_vals = tuple(float(x.strip()) for x in str(args.arm_kd).split(","))
        if len(kd_vals) != 6:
            raise ValueError(f"--arm-kd expects 6 comma-separated floats, got {args.arm_kd!r}")
        dr_kwargs["arm_kd_override"] = kd_vals
    if args.tray_shade_min is not None or args.tray_shade_max is not None:
        s_def = dr_kwargs.get("tray_shade_range", (0.06, 0.24))
        lo_s = float(args.tray_shade_min if args.tray_shade_min is not None else s_def[0])
        hi_s = float(args.tray_shade_max if args.tray_shade_max is not None else s_def[1])
        dr_kwargs["tray_shade_range"] = (lo_s, hi_s)
    if args.glare_prob is not None:
        dr_kwargs["glare_prob"] = float(args.glare_prob)
    if args.action_delay_min is not None or args.action_delay_max is not None:
        d_def = dr_kwargs.get("action_delay_steps_range", (1, 2))
        lo_d = int(args.action_delay_min if args.action_delay_min is not None else d_def[0])
        hi_d = int(args.action_delay_max if args.action_delay_max is not None else d_def[1])
        dr_kwargs["action_delay_steps_range"] = (lo_d, hi_d)
    if args.cutout_prob is not None:
        dr_kwargs["cutout_prob"] = float(args.cutout_prob)
    dr_cfg = TrayBallDRConfig(**dr_kwargs)

    eval_delay_range: tuple[int, int] | None = None
    if args.eval_action_delay_min is not None or args.eval_action_delay_max is not None:
        d_def = dr_cfg.action_delay_steps_range
        eval_delay_range = (
            int(args.eval_action_delay_min if args.eval_action_delay_min is not None else d_def[0]),
            int(args.eval_action_delay_max if args.eval_action_delay_max is not None else d_def[1]),
        )

    orbit_omega_range: tuple[float, float] | None = None
    if args.orbit_omega_min is not None or args.orbit_omega_max is not None:
        lo_o = float(args.orbit_omega_min if args.orbit_omega_min is not None else args.orbit_omega_max)
        hi_o = float(args.orbit_omega_max if args.orbit_omega_max is not None else args.orbit_omega_min)
        orbit_omega_range = (lo_o, hi_o)

    summary = run_tray_ball_distillation(
        args.scenario,
        teacher_code,
        out_dir=args.out_dir,
        teacher_label=args.teacher_label,
        num_demos=args.num_demos,
        eval_worlds=args.eval_worlds,
        bc_epochs=args.bc_epochs,
        dagger_episodes=args.dagger_episodes,
        dagger_epochs=args.dagger_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        control_hz=args.control_hz,
        max_joint_speed_deg_s=args.max_joint_speed_deg_s,
        crop_u_range=crop_u,
        temporal_ensemble_k=args.temporal_ensemble_k,
        rgb_history_stride=args.rgb_history_stride,
        obs_delay_lead_steps=args.obs_delay_lead_steps,
        eval_action_delay_range=eval_delay_range,
        orbit_rx=args.orbit_rx,
        orbit_ry=args.orbit_ry,
        orbit_omega_range=orbit_omega_range,
        orbit_spatial_lead_rad=args.orbit_spatial_lead_rad,
        gripper_mode=args.gripper_mode,
        prop_spec=prop,
        dr=dr_cfg,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
