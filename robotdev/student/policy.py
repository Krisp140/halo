# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Fast (<3 ms) ResNet-18 + SpatialSoftmax + Action-Chunking visuomotor student policy.

Takes ONLY multi-view RGB images (overhead + wrist) and robot proprioception (q, qd, ee pose).
NEVER receives privileged simulator object states (`obs["objects"]` or `obs["goal"]`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from robotdev.sim.robot_api import FRANKA_JOINT_LOWER, FRANKA_JOINT_UPPER
from robotdev.sim.yam_api import YAM_JOINT_LOWER, YAM_JOINT_UPPER


def action_dim_for_robot(robot: str) -> int:
    if robot == "yam":
        return 16
    if robot == "franka":
        return 9
    raise ValueError(f"Unsupported robot {robot!r}")


def proprio_dim_for_robot(robot: str) -> int:
    if robot == "yam":
        # q(16) + qd(16) + left_ee_pos(3) + left_ee_quat(4) + right_ee_pos(3) + right_ee_quat(4)
        return 46
    if robot == "franka":
        # q(9) + qd(9) + ee_pos(3) + ee_quat(4)
        return 25
    raise ValueError(f"Unsupported robot {robot!r}")


def joint_limits_for_robot(robot: str) -> tuple[np.ndarray, np.ndarray]:
    if robot == "yam":
        lo = np.concatenate([YAM_JOINT_LOWER, YAM_JOINT_LOWER]).astype(np.float64)
        hi = np.concatenate([YAM_JOINT_UPPER, YAM_JOINT_UPPER]).astype(np.float64)
        return lo, hi
    if robot == "franka":
        return FRANKA_JOINT_LOWER.astype(np.float64), FRANKA_JOINT_UPPER.astype(np.float64)
    raise ValueError(f"Unsupported robot {robot!r}")


def extract_proprio(obs: dict[str, Any], robot: str) -> np.ndarray:
    """Extract strictly non-privileged robot proprioception (ZERO obs['objects'] / obs['goal'])."""
    if robot == "yam":
        q = np.asarray(obs["q"], dtype=np.float32).reshape(16)
        qd = np.asarray(obs["qd"], dtype=np.float32).reshape(16)
        l_pos = np.asarray(obs["left"]["ee_pos"], dtype=np.float32).reshape(3)
        l_quat = np.asarray(obs["left"]["ee_quat"], dtype=np.float32).reshape(4)
        r_pos = np.asarray(obs["right"]["ee_pos"], dtype=np.float32).reshape(3)
        r_quat = np.asarray(obs["right"]["ee_quat"], dtype=np.float32).reshape(4)
        return np.concatenate([q, qd, l_pos, l_quat, r_pos, r_quat], axis=0)
    if robot == "franka":
        q = np.asarray(obs["q"], dtype=np.float32).reshape(9)
        qd = np.asarray(obs["qd"], dtype=np.float32).reshape(9)
        ee_pos = np.asarray(obs["ee_pos"], dtype=np.float32).reshape(3)
        ee_quat = np.asarray(obs["ee_quat"], dtype=np.float32).reshape(4)
        return np.concatenate([q, qd, ee_pos, ee_quat], axis=0)
    raise ValueError(f"Unsupported robot {robot!r}")


@dataclass(frozen=True)
class VisuomotorStudentConfig:
    """Architecture and chunking configuration for the Stage B neural student."""

    robot: str
    image_size: int = 128
    num_views: int = 2
    chunk_size: int = 8
    exec_steps: int = 4
    num_keypoints: int = 32
    hidden_dim: int = 256
    dropout: float = 0.05
    backbone: str = "resnet18"  # "resnet18" | "light_cnn"

    @property
    def proprio_dim(self) -> int:
        return proprio_dim_for_robot(self.robot)

    @property
    def action_dim(self) -> int:
        return action_dim_for_robot(self.robot)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SpatialSoftmax(nn.Module):
    """Differentiable 2D spatial soft-argmax extracting (x, y) keypoints from feature maps."""

    def __init__(self, height: int, width: int, num_channels: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.num_channels = num_channels
        self.log_temperature = nn.Parameter(torch.tensor(float(np.log(max(temperature, 1e-3)))))

        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        # Buffers stay in sync with device/dtype automatically.
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        # feature_map: (B, C, H, W)
        b, c, h, w = feature_map.shape
        if h != self.height or w != self.width:
            pos_x, pos_y = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h, device=feature_map.device, dtype=feature_map.dtype),
                torch.linspace(-1.0, 1.0, w, device=feature_map.device, dtype=feature_map.dtype),
                indexing="ij",
            )
            px = pos_x.reshape(-1)
            py = pos_y.reshape(-1)
        else:
            px = self.pos_x.to(dtype=feature_map.dtype)
            py = self.pos_y.to(dtype=feature_map.dtype)

        temp = torch.exp(self.log_temperature).clamp(min=0.05, max=10.0)
        flat = feature_map.reshape(b, c, h * w) / temp
        attn = F.softmax(flat, dim=-1)
        expected_x = torch.sum(attn * px.view(1, 1, -1), dim=-1)
        expected_y = torch.sum(attn * py.view(1, 1, -1), dim=-1)
        return torch.cat([expected_x, expected_y], dim=-1)  # (B, 2*C)


class _VisualEncoder(nn.Module):
    """Per-view ResNet-18 (truncated at layer3 for speed + spatial resolution) + SpatialSoftmax."""

    def __init__(self, image_size: int, num_keypoints: int, backbone: str = "resnet18") -> None:
        super().__init__()
        if backbone == "resnet18":
            base = tv_models.resnet18(weights=None)
            # Use stem + layer1 + layer2 + layer3 -> stride 16 (8x8 on 128x128 input), 256 channels.
            self.trunk = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
            )
            out_ch = 256
            feat_hw = max(1, image_size // 16)
        elif backbone == "light_cnn":
            self.trunk = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
            )
            out_ch = 128
            feat_hw = max(1, image_size // 16)
        else:
            raise ValueError(f"Unsupported backbone {backbone!r}")

        self.proj = nn.Conv2d(out_ch, num_keypoints, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(feat_hw, feat_hw, num_keypoints)
        self.out_dim = 2 * num_keypoints

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_softmax(self.proj(self.trunk(x)))


class VisuomotorActionChunkPolicy(nn.Module):
    """Multi-view RGB + Proprioception -> Action-Chunking joint-delta predictor (<3 ms on GPU)."""

    def __init__(self, cfg: VisuomotorStudentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoders = nn.ModuleList(
            [_VisualEncoder(cfg.image_size, cfg.num_keypoints, backbone=cfg.backbone) for _ in range(cfg.num_views)]
        )
        vis_dim = sum(enc.out_dim for enc in self.encoders)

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

        # Stored normalization buffers for clean single-file checkpoints.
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

    def forward(self, images: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Predict normalized action chunk delta_q of shape (B, chunk_size, action_dim).

        Args:
            images: float32 tensor in [0, 1] of shape (B, num_views, 3, H, W).
            proprio: raw float32 proprioception of shape (B, proprio_dim).
        """
        b = images.shape[0]
        vis_feats = [enc(images[:, v]) for v, enc in enumerate(self.encoders)]
        norm_p = (proprio - self.proprio_mean) / self.proprio_std
        p_feat = self.proprio_net(norm_p)
        fused = torch.cat([*vis_feats, p_feat], dim=-1)
        out = self.head(fused)
        return out.view(b, self.cfg.chunk_size, self.cfg.action_dim)

    @torch.inference_mode()
    def predict_joint_chunk(
        self,
        images_uint8: np.ndarray,
        proprio: np.ndarray,
        current_q: np.ndarray,
        *,
        device: torch.device | str = "cuda",
    ) -> np.ndarray:
        """Predict an unnormalized, joint-limit-clamped (chunk_size, action_dim) joint target chunk."""
        # images_uint8: (num_views, H, W, 3) uint8
        imgs = np.transpose(images_uint8, (0, 3, 1, 2)).astype(np.float32) * (1.0 / 255.0)
        img_t = torch.from_numpy(imgs).unsqueeze(0).to(device=device, non_blocking=True)
        prop_t = torch.from_numpy(proprio.astype(np.float32)).unsqueeze(0).to(device=device, non_blocking=True)
        use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            norm_delta = self.forward(img_t, prop_t)[0].float()  # (H, A)
        delta = (norm_delta * self.delta_std + self.delta_mean).cpu().numpy().astype(np.float64)
        lo, hi = joint_limits_for_robot(self.cfg.robot)
        return np.clip(current_q[None, :] + delta, lo[None, :], hi[None, :])
