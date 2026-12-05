# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Stage B: Teacher -> 50-100 Hz RGB+Proprio Visuomotor Student Distillation + DAgger + Eval.

Pipeline (zero human demos, zero privileged obs['objects'] at student runtime):
  1. Roll out a Robot-Dev teacher policy.py in Newton 1.8 SolverSteel under visual + dynamics +
     action-delay Domain Randomization, capturing (overhead RGB, wrist RGB, proprio, q_target).
  2. Train a ResNet-18 + SpatialSoftmax + Action-Chunking neural student (<3 ms inference on GPU).
  3. Run DAgger Round 1: roll out the RGB-only student on fresh DR seeds, query the teacher on
     the exact visited states to label off-distribution recovery actions, aggregate, and fine-tune.
  4. Evaluate the standalone RGB-only student on strictly held-out fresh seeds with ZERO access
     to obs['objects'] or obs['goal'], reporting Strict SR, Geom SR, Force Compliance, and ms/step.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from dataclasses import asdict, dataclass
from typing import Any

import imageio.v2 as imageio
import newton.viewer as nv
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from robotdev.sim.franka_env import _parse_policy_action
from robotdev.sim.policy_runner import RealTimePolicyRunner
from robotdev.sim.render import DEFAULT_CAMERAS, draw_telemetry_hud, look_at_pitch_yaw
from robotdev.sim.tasks.registry import TaskFamilySpec, get_task
from robotdev.sim.yam_env import _parse_bimanual_action
from robotdev.student.policy import (
    VisuomotorActionChunkPolicy,
    VisuomotorStudentConfig,
    extract_proprio,
)
from robotdev.student.vision_env import (
    ActionDelayBuffer,
    DomainRandConfig,
    MultiViewNewtonRenderer,
    build_randomized_single_env,
)


@dataclass
class EpisodeTrajectory:
    """One recorded (overhead+wrist RGB, proprio, dense q, dense teacher_q_target) trajectory."""

    seed: int
    images: np.ndarray  # (M, 2, H, W, 3) uint8 captured at sample_steps
    proprio: np.ndarray  # (M, P) float32 captured at sample_steps
    sample_steps: np.ndarray  # (M,) int32 indices into dense q_curr / q_target
    q_curr: np.ndarray  # (T, A) float32 dense at control_hz
    q_target: np.ndarray  # (T, A) float32 dense at control_hz
    geom_passed: bool
    strict_passed: bool
    force_ok: bool
    peak_contact_force_n: float
    action_delay_steps: int
    source: str  # "teacher" | "dagger_r1"


def _parse_canonical_q_target(robot: str, raw_action: Any, obs: dict[str, Any]) -> np.ndarray:
    if robot == "yam":
        return _parse_bimanual_action(raw_action, obs)
    if robot == "franka":
        return _parse_policy_action(raw_action, np.asarray(obs["q"], dtype=np.float64))
    raise ValueError(f"Unsupported robot {robot!r}")


def collect_teacher_episode(
    task: TaskFamilySpec,
    policy_source: str,
    seed: int,
    *,
    image_size: int = 128,
    render_stride: int = 2,
    dr: DomainRandConfig,
    rng: np.random.Generator,
    device: str = "cuda:0",
) -> EpisodeTrajectory | None:
    """Run one teacher rollout under DR and collect RGB+proprio -> dense teacher q_target pairs."""
    env = build_randomized_single_env(task, seed, dr=dr, rng=rng, device=device)
    obs_list = env.reset()
    renderer = MultiViewNewtonRenderer(env, task.robot, image_size=image_size, dr=dr, rng=rng)

    delay_steps = (
        int(rng.integers(dr.action_delay_steps_range[0], dr.action_delay_steps_range[1] + 1))
        if dr.enabled
        else 0
    )
    delay_buf = ActionDelayBuffer(delay_steps, np.asarray(obs_list[0]["q"], dtype=np.float64))

    n_steps = int(round(task.episode_seconds * task.control_hz))
    stride = max(1, int(render_stride))
    images_buf: list[np.ndarray] = []
    proprio_buf: list[np.ndarray] = []
    sample_steps_buf: list[int] = []
    q_curr_buf: list[np.ndarray] = []
    q_tgt_buf: list[np.ndarray] = []

    peak_contact = 0.0
    peak_joint = 0.0
    peak_obj_speed = 0.0
    crashed = False

    try:
        with RealTimePolicyRunner(policy_source, num_worlds=1, latency_cap_ms=max(task.latency_cap_ms, 50.0)) as runner:
            for step_idx in range(n_steps):
                if task.perturbation_fn is not None:
                    task.perturbation_fn(env, step_idx, env._sim_time)
                obs = obs_list[0]
                q_curr = np.asarray(obs["q"], dtype=np.float32)

                try:
                    raw_actions = runner.step_batch(obs_list)
                    q_target = _parse_canonical_q_target(task.robot, raw_actions[0], obs)
                except Exception:
                    crashed = True
                    break

                if step_idx % stride == 0:
                    views = renderer.capture_views(obs, env._sim_time, apply_jitter=False)
                    proprio = extract_proprio(obs, task.robot)
                    images_buf.append(views)
                    proprio_buf.append(proprio)
                    sample_steps_buf.append(step_idx)

                q_curr_buf.append(q_curr)
                q_tgt_buf.append(q_target.astype(np.float32))

                applied_q = delay_buf.push_and_pop(q_target)
                try:
                    obs_list, step_forces = env.step([{"joint_target_q": applied_q}], current_obs=obs_list)
                except Exception:
                    crashed = True
                    break

                peak_contact = max(peak_contact, float(step_forces["contact_force_n"][0]))
                peak_joint = max(peak_joint, float(step_forces["joint_force_n"][0]))
                for obj in obs_list[0]["objects"].values():
                    if not obj["is_static"]:
                        peak_obj_speed = max(peak_obj_speed, float(np.linalg.norm(obj["lin_vel"])))
    except Exception:
        crashed = True
    finally:
        renderer.close()

    if crashed or not images_buf:
        return None

    limits = task.force_limits
    force_ok = bool(
        peak_contact <= limits.max_contact_force_n
        and peak_joint <= limits.max_joint_force_n
        and peak_obj_speed <= limits.max_object_speed_mps
    )
    raw_success, _ = task.evaluator(
        obs_list,
        env.world_specs,
        {
            "peak_contact_force_n": np.array([peak_contact]),
            "peak_joint_force_n": np.array([peak_joint]),
            "peak_object_speed_mps": np.array([peak_obj_speed]),
        },
    )
    geom_passed = bool(raw_success[0])
    strict_passed = bool(geom_passed and force_ok)

    return EpisodeTrajectory(
        seed=seed,
        images=np.stack(images_buf, axis=0),
        proprio=np.stack(proprio_buf, axis=0),
        sample_steps=np.asarray(sample_steps_buf, dtype=np.int32),
        q_curr=np.stack(q_curr_buf, axis=0),
        q_target=np.stack(q_tgt_buf, axis=0),
        geom_passed=geom_passed,
        strict_passed=strict_passed,
        force_ok=force_ok,
        peak_contact_force_n=peak_contact,
        action_delay_steps=delay_steps,
        source="teacher",
    )


def collect_dagger_episode(
    task: TaskFamilySpec,
    teacher_source: str,
    student: VisuomotorActionChunkPolicy,
    seed: int,
    *,
    dr: DomainRandConfig,
    rng: np.random.Generator,
    sim_device: str = "cuda:0",
    torch_device: str = "cuda",
    beta_teacher: float = 0.25,
) -> EpisodeTrajectory | None:
    """DAgger rollout: student drives with RGB+proprio ONLY while teacher labels every visited state."""
    env = build_randomized_single_env(task, seed, dr=dr, rng=rng, device=sim_device)
    obs_list = env.reset()
    renderer = MultiViewNewtonRenderer(env, task.robot, image_size=student.cfg.image_size, dr=dr, rng=rng)

    delay_steps = (
        int(rng.integers(dr.action_delay_steps_range[0], dr.action_delay_steps_range[1] + 1))
        if dr.enabled
        else 0
    )
    delay_buf = ActionDelayBuffer(delay_steps, np.asarray(obs_list[0]["q"], dtype=np.float64))

    n_steps = int(round(task.episode_seconds * task.control_hz))
    images_buf: list[np.ndarray] = []
    proprio_buf: list[np.ndarray] = []
    sample_steps_buf: list[int] = []
    q_curr_buf: list[np.ndarray] = []
    q_tgt_buf: list[np.ndarray] = []

    peak_contact = 0.0
    peak_joint = 0.0
    peak_obj_speed = 0.0
    crashed = False

    student.eval()
    ens_queue: list[tuple[int, np.ndarray]] = []
    decay = 0.5
    exec_steps = max(1, min(student.cfg.exec_steps, student.cfg.chunk_size))

    try:
        with RealTimePolicyRunner(teacher_source, num_worlds=1, latency_cap_ms=max(task.latency_cap_ms, 50.0)) as runner:
            for step_idx in range(n_steps):
                if task.perturbation_fn is not None:
                    task.perturbation_fn(env, step_idx, env._sim_time)
                obs = obs_list[0]
                q_curr = np.asarray(obs["q"], dtype=np.float64)

                # Always query the teacher for the ground-truth recovery label on the visited state.
                try:
                    raw_actions = runner.step_batch(obs_list)
                    teacher_q = _parse_canonical_q_target(task.robot, raw_actions[0], obs)
                except Exception:
                    crashed = True
                    break

                # Student renders & replans on `step_idx % exec_steps == 0` using ONLY RGB + proprio.
                if step_idx % exec_steps == 0 or not ens_queue:
                    views = renderer.capture_views(obs, env._sim_time, apply_jitter=False)
                    proprio = extract_proprio(obs, task.robot)
                    chunk = student.predict_joint_chunk(views, proprio, q_curr, device=torch_device)
                    ens_queue.append((step_idx, chunk))
                    images_buf.append(views)
                    proprio_buf.append(proprio)
                    sample_steps_buf.append(step_idx)

                valid_preds: list[np.ndarray] = []
                weights: list[float] = []
                new_queue: list[tuple[int, np.ndarray]] = []
                for start_t, ch in ens_queue:
                    offset = step_idx - start_t
                    if 0 <= offset < ch.shape[0]:
                        new_queue.append((start_t, ch))
                        valid_preds.append(ch[offset])
                        weights.append(float(np.exp(-decay * offset)))
                ens_queue = new_queue
                w_arr = np.asarray(weights, dtype=np.float64)
                w_arr /= w_arr.sum()
                student_q = sum(w * p for w, p in zip(w_arr, valid_preds, strict=True))

                q_curr_buf.append(q_curr.astype(np.float32))
                q_tgt_buf.append(teacher_q.astype(np.float32))

                exec_q = teacher_q if rng.random() < beta_teacher else student_q
                applied_q = delay_buf.push_and_pop(exec_q)
                try:
                    obs_list, step_forces = env.step([{"joint_target_q": applied_q}], current_obs=obs_list)
                except Exception:
                    crashed = True
                    break

                peak_contact = max(peak_contact, float(step_forces["contact_force_n"][0]))
                peak_joint = max(peak_joint, float(step_forces["joint_force_n"][0]))
                for obj in obs_list[0]["objects"].values():
                    if not obj["is_static"]:
                        peak_obj_speed = max(peak_obj_speed, float(np.linalg.norm(obj["lin_vel"])))
    except Exception:
        crashed = True
    finally:
        renderer.close()

    if crashed or not images_buf:
        return None

    limits = task.force_limits
    force_ok = bool(
        peak_contact <= limits.max_contact_force_n
        and peak_joint <= limits.max_joint_force_n
        and peak_obj_speed <= limits.max_object_speed_mps
    )
    raw_success, _ = task.evaluator(
        obs_list,
        env.world_specs,
        {
            "peak_contact_force_n": np.array([peak_contact]),
            "peak_joint_force_n": np.array([peak_joint]),
            "peak_object_speed_mps": np.array([peak_obj_speed]),
        },
    )
    return EpisodeTrajectory(
        seed=seed,
        images=np.stack(images_buf, axis=0),
        proprio=np.stack(proprio_buf, axis=0),
        sample_steps=np.asarray(sample_steps_buf, dtype=np.int32),
        q_curr=np.stack(q_curr_buf, axis=0),
        q_target=np.stack(q_tgt_buf, axis=0),
        geom_passed=bool(raw_success[0]),
        strict_passed=bool(raw_success[0] and force_ok),
        force_ok=force_ok,
        peak_contact_force_n=peak_contact,
        action_delay_steps=delay_steps,
        source="dagger_r1",
    )


class ActionChunkDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """In-memory multi-view RGB + proprio -> dense H-step delta_q chunk dataset."""

    def __init__(self, trajectories: list[EpisodeTrajectory], chunk_size: int) -> None:
        self.trajectories = trajectories
        self.chunk_size = chunk_size
        self.index: list[tuple[int, int]] = []
        all_proprio: list[np.ndarray] = []
        all_deltas: list[np.ndarray] = []

        for ep_idx, ep in enumerate(trajectories):
            m_len = ep.images.shape[0]
            all_proprio.append(ep.proprio)
            all_deltas.append(ep.q_target - ep.q_curr)
            for sample_i in range(m_len):
                self.index.append((ep_idx, sample_i))

        cat_p = np.concatenate(all_proprio, axis=0)
        cat_d = np.concatenate(all_deltas, axis=0)
        self.proprio_mean = cat_p.mean(axis=0).astype(np.float32)
        self.proprio_std = np.maximum(cat_p.std(axis=0), 1e-3).astype(np.float32)
        self.delta_mean = cat_d.mean(axis=0).astype(np.float32)
        self.delta_std = np.maximum(cat_d.std(axis=0), 1e-3).astype(np.float32)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ep_idx, sample_i = self.index[idx]
        ep = self.trajectories[ep_idx]
        t = int(ep.sample_steps[sample_i])
        t_len = ep.q_target.shape[0]

        # (2, H, W, 3) -> (2, 3, H, W) uint8 (normalized on GPU for speed)
        img = torch.from_numpy(np.transpose(ep.images[sample_i], (0, 3, 1, 2)).copy())
        proprio = torch.from_numpy(ep.proprio[sample_i].copy())

        q0 = ep.q_curr[t]  # (A,)
        chunk_steps = [min(t + k, t_len - 1) for k in range(self.chunk_size)]
        q_targets = ep.q_target[chunk_steps]  # (H, A)
        delta_chunk = torch.from_numpy((q_targets - q0[None, :]).astype(np.float32))
        return img, proprio, delta_chunk


def _gpu_augment_images(images: torch.Tensor, dr: DomainRandConfig) -> torch.Tensor:
    """Fast batched GPU visual Domain Randomization (brightness, contrast, noise, random cutout)."""
    # images: (B, V, 3, H, W) float32 in [0, 1]
    if not dr.enabled:
        return images
    b, v, c, h, w = images.shape
    out = images
    # Per-sample brightness & contrast
    contrast = 1.0 + (torch.rand(b, v, 1, 1, 1, device=out.device) * 2.0 - 1.0) * dr.contrast_jitter
    bright = (torch.rand(b, v, 1, 1, 1, device=out.device) * 2.0 - 1.0) * dr.brightness_jitter
    out = (out - 0.5) * contrast + 0.5 + bright
    # Mild color channel scale jitter
    ch_scale = 1.0 + (torch.rand(b, v, c, 1, 1, device=out.device) * 2.0 - 1.0) * 0.12
    out = out * ch_scale
    # Sensor noise
    if dr.pixel_noise_std > 0.0:
        out = out + torch.randn_like(out) * (dr.pixel_noise_std / 255.0)
    # Random cutout occlusion patch
    if dr.cutout_prob > 0.0:
        mask = torch.rand(b, v, device=out.device) < dr.cutout_prob
        if mask.any():
            patch_h = max(8, h // 6)
            patch_w = max(8, w // 6)
            ys = torch.randint(0, h - patch_h + 1, (b, v), device=out.device)
            xs = torch.randint(0, w - patch_w + 1, (b, v), device=out.device)
            for bi, vi in torch.nonzero(mask, as_tuple=False).tolist():
                y0, x0 = int(ys[bi, vi]), int(xs[bi, vi])
                out[bi, vi, :, y0 : y0 + patch_h, x0 : x0 + patch_w] = 0.0
    return out.clamp(0.0, 1.0)


def train_student_policy(
    policy: VisuomotorActionChunkPolicy,
    trajectories: list[EpisodeTrajectory],
    *,
    dr: DomainRandConfig,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str = "cuda",
    reset_normalizers: bool = True,
) -> dict[str, Any]:
    """Train (or DAgger fine-tune) `policy` on collected RGB+proprio trajectories."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    dataset = ActionChunkDataset(trajectories, chunk_size=policy.cfg.chunk_size)
    if reset_normalizers:
        policy.set_normalizers(dataset.proprio_mean, dataset.proprio_std, dataset.delta_mean, dataset.delta_std)

    policy.to(device)
    policy.train()

    loader = DataLoader(
        dataset,
        batch_size=min(max(batch_size, 128), max(8, len(dataset))),
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    t0 = time.perf_counter()
    final_loss = 0.0
    first_loss = 0.0

    for ep in range(epochs):
        ep_loss = 0.0
        n_batches = 0
        for imgs_u8, proprio, delta_chunk in loader:
            imgs = imgs_u8.to(device=device, dtype=torch.float32, non_blocking=True) * (1.0 / 255.0)
            imgs = _gpu_augment_images(imgs, dr)
            proprio = proprio.to(device=device, non_blocking=True)
            delta_chunk = delta_chunk.to(device=device, non_blocking=True)

            target_norm = (delta_chunk - policy.delta_mean.view(1, 1, -1)) / policy.delta_std.view(1, 1, -1)
            use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred_norm = policy(imgs, proprio)
                # Weight earlier steps in the chunk slightly higher for crisp reactive tracking.
                h = pred_norm.shape[1]
                step_w = torch.linspace(1.35, 0.65, steps=h, device=device).view(1, h, 1)
                loss = (F.smooth_l1_loss(pred_norm.float(), target_norm, reduction="none", beta=0.25) * step_w).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        avg_loss = ep_loss / max(1, n_batches)
        if ep == 0:
            first_loss = avg_loss
        final_loss = avg_loss

    policy.eval()
    return {
        "num_trajectories": len(trajectories),
        "num_frames": len(dataset),
        "epochs": epochs,
        "first_epoch_loss": round(first_loss, 5),
        "final_epoch_loss": round(final_loss, 5),
        "train_wall_seconds": round(time.perf_counter() - t0, 2),
    }


def evaluate_student(
    task: TaskFamilySpec,
    student: VisuomotorActionChunkPolicy,
    eval_seeds: list[int],
    *,
    dr: DomainRandConfig,
    sim_device: str = "cuda:0",
    torch_device: str = "cuda",
    eval_rng_seed: int = 999,
) -> dict[str, Any]:
    """Evaluate standalone RGB+proprio student on held-out seeds with ZERO obs['objects'] access."""
    student.to(torch_device)
    student.eval()

    # Warm up CUDA kernels so inference timings reflect steady-state real-time deployment.
    dummy_img = np.zeros((student.cfg.num_views, student.cfg.image_size, student.cfg.image_size, 3), dtype=np.uint8)
    dummy_p = np.zeros(student.cfg.proprio_dim, dtype=np.float32)
    dummy_q = np.zeros(student.cfg.action_dim, dtype=np.float64)
    for _ in range(5):
        student.predict_joint_chunk(dummy_img, dummy_p, dummy_q, device=torch_device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    rng = np.random.default_rng(eval_rng_seed)
    n_steps = int(round(task.episode_seconds * task.control_hz))
    exec_steps = max(1, min(student.cfg.exec_steps, student.cfg.chunk_size))

    per_seed: list[dict[str, Any]] = []
    all_infer_ms: list[float] = []

    for seed in eval_seeds:
        env = build_randomized_single_env(task, seed, dr=dr, rng=rng, device=sim_device)
        obs_list = env.reset()
        renderer = MultiViewNewtonRenderer(env, task.robot, image_size=student.cfg.image_size, dr=dr, rng=rng)
        delay_steps = (
            int(rng.integers(dr.action_delay_steps_range[0], dr.action_delay_steps_range[1] + 1))
            if dr.enabled
            else 0
        )
        delay_buf = ActionDelayBuffer(delay_steps, np.asarray(obs_list[0]["q"], dtype=np.float64))

        peak_contact = 0.0
        peak_joint = 0.0
        peak_obj_speed = 0.0
        ep_infer_ms: list[float] = []
        # ACT-style exponential temporal ensembling over overlapping predicted action chunks.
        ens_queue: list[tuple[int, np.ndarray]] = []
        decay = 0.5

        try:
            for step_idx in range(n_steps):
                if task.perturbation_fn is not None:
                    task.perturbation_fn(env, step_idx, env._sim_time)

                # STRICT ZERO-PRIVILEGED-STATE BOUNDARY: strip obs['objects'] and obs['goal'].
                raw_obs = obs_list[0]
                sanitized_obs = {k: v for k, v in raw_obs.items() if k not in ("objects", "goal")}
                assert "objects" not in sanitized_obs and "goal" not in sanitized_obs

                if step_idx % exec_steps == 0 or not ens_queue:
                    views = renderer.capture_views(sanitized_obs, env._sim_time, apply_jitter=dr.enabled)
                    proprio = extract_proprio(sanitized_obs, task.robot)
                    q_curr = np.asarray(sanitized_obs["q"], dtype=np.float64)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_inf = time.perf_counter()
                    chunk = student.predict_joint_chunk(views, proprio, q_curr, device=torch_device)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    ms = (time.perf_counter() - t_inf) * 1000.0
                    ep_infer_ms.append(ms)
                    all_infer_ms.append(ms)
                    ens_queue.append((step_idx, chunk))

                # Blend all chunks covering current `step_idx` with exponential recency weighting.
                valid_preds: list[np.ndarray] = []
                weights: list[float] = []
                new_queue: list[tuple[int, np.ndarray]] = []
                for start_t, ch in ens_queue:
                    offset = step_idx - start_t
                    if 0 <= offset < ch.shape[0]:
                        new_queue.append((start_t, ch))
                        valid_preds.append(ch[offset])
                        weights.append(float(np.exp(-decay * offset)))
                ens_queue = new_queue
                w_arr = np.asarray(weights, dtype=np.float64)
                w_arr /= w_arr.sum()
                q_cmd = sum(w * p for w, p in zip(w_arr, valid_preds, strict=True))

                applied_q = delay_buf.push_and_pop(q_cmd)
                obs_list, step_forces = env.step([{"joint_target_q": applied_q}], current_obs=obs_list)

                peak_contact = max(peak_contact, float(step_forces["contact_force_n"][0]))
                peak_joint = max(peak_joint, float(step_forces["joint_force_n"][0]))
                for obj in obs_list[0]["objects"].values():
                    if not obj["is_static"]:
                        peak_obj_speed = max(peak_obj_speed, float(np.linalg.norm(obj["lin_vel"])))
        finally:
            renderer.close()

        limits = task.force_limits
        force_ok = bool(
            peak_contact <= limits.max_contact_force_n
            and peak_joint <= limits.max_joint_force_n
            and peak_obj_speed <= limits.max_object_speed_mps
        )
        raw_success, metrics = task.evaluator(
            obs_list,
            env.world_specs,
            {
                "peak_contact_force_n": np.array([peak_contact]),
                "peak_joint_force_n": np.array([peak_joint]),
                "peak_object_speed_mps": np.array([peak_obj_speed]),
            },
        )
        mean_ms = float(np.mean(ep_infer_ms)) if ep_infer_ms else 0.0
        p99_ms = float(np.percentile(ep_infer_ms, 99)) if ep_infer_ms else 0.0
        lat_ok = bool(p99_ms <= task.latency_cap_ms)
        geom_ok = bool(raw_success[0])
        strict_ok = bool(geom_ok and force_ok and lat_ok)

        per_seed.append(
            {
                "seed": seed,
                "strict_passed": strict_ok,
                "geom_passed": geom_ok,
                "force_ok": force_ok,
                "latency_ok": lat_ok,
                "action_delay_steps": delay_steps,
                "peak_contact_force_n": round(peak_contact, 2),
                "peak_joint_force_n": round(peak_joint, 2),
                "mean_infer_ms": round(mean_ms, 3),
                "p99_infer_ms": round(p99_ms, 3),
                "metrics": metrics[0],
            }
        )

    strict_sr = float(np.mean([r["strict_passed"] for r in per_seed])) if per_seed else 0.0
    geom_sr = float(np.mean([r["geom_passed"] for r in per_seed])) if per_seed else 0.0
    force_ok_rate = float(np.mean([r["force_ok"] for r in per_seed])) if per_seed else 0.0
    return {
        "task_name": task.name,
        "num_eval_seeds": len(eval_seeds),
        "zero_privileged_state": True,
        "student_strict_sr": round(strict_sr, 4),
        "student_geom_sr": round(geom_sr, 4),
        "force_ok_rate": round(force_ok_rate, 4),
        "mean_infer_ms": round(float(np.mean(all_infer_ms)), 3) if all_infer_ms else 0.0,
        "p99_infer_ms": round(float(np.percentile(all_infer_ms, 99)), 3) if all_infer_ms else 0.0,
        "max_contact_force_n": round(max((r["peak_contact_force_n"] for r in per_seed), default=0.0), 2),
        "per_seed": per_seed,
    }


def render_student_rollout_mp4(
    task_name: str,
    student: VisuomotorActionChunkPolicy,
    *,
    seed: int,
    out_path: str | pathlib.Path,
    dr: DomainRandConfig | None = None,
    width: int = 960,
    height: int = 540,
    target_fps: int = 50,
    label: str | None = None,
    subtitle: str | None = None,
    sim_device: str = "cuda:0",
    torch_device: str = "cuda",
) -> tuple[dict[str, Any], pathlib.Path]:
    """Render a 1x real-time MP4 of the RGB-only student with Overhead + Wrist PiP insets."""
    task = get_task(task_name)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dr_cfg = dr or DomainRandConfig(enabled=False)
    rng = np.random.default_rng(seed + 1337)

    env = build_randomized_single_env(task, seed, dr=dr_cfg, rng=rng, device=sim_device)
    obs_list = env.reset()
    student_renderer = MultiViewNewtonRenderer(env, task.robot, image_size=student.cfg.image_size, dr=dr_cfg, rng=rng)

    cam = DEFAULT_CAMERAS.get(task.robot, DEFAULT_CAMERAS["franka"])
    pitch, yaw = look_at_pitch_yaw(cam.pos, cam.target)
    main_viewer = nv.ViewerGL(width=width, height=height, headless=True)
    main_viewer.set_model(env.model)
    main_viewer.set_camera(wp.vec3(*cam.pos), pitch, yaw)

    stride = max(1, int(round(task.control_hz / float(target_fps))))
    actual_fps = float(task.control_hz) / float(stride)
    n_steps = int(round(task.episode_seconds * task.control_hz))
    exec_steps = max(1, min(student.cfg.exec_steps, student.cfg.chunk_size))

    student.to(torch_device)
    student.eval()

    frames: list[np.ndarray] = []
    meta: list[tuple[float, float, float]] = []
    ens_queue: list[tuple[int, np.ndarray]] = []
    decay = 0.5
    peak_contact = 0.0
    peak_joint = 0.0
    peak_obj_speed = 0.0
    infer_ms_list: list[float] = []

    try:
        for step_idx in range(n_steps):
            if task.perturbation_fn is not None:
                task.perturbation_fn(env, step_idx, env._sim_time)

            raw_obs = obs_list[0]
            sanitized_obs = {k: v for k, v in raw_obs.items() if k not in ("objects", "goal")}
            views = student_renderer.capture_views(sanitized_obs, env._sim_time, apply_jitter=dr_cfg.enabled)
            proprio = extract_proprio(sanitized_obs, task.robot)
            q_curr = np.asarray(sanitized_obs["q"], dtype=np.float64)

            if step_idx % exec_steps == 0 or not ens_queue:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_inf = time.perf_counter()
                chunk = student.predict_joint_chunk(views, proprio, q_curr, device=torch_device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                infer_ms_list.append((time.perf_counter() - t_inf) * 1000.0)
                ens_queue.append((step_idx, chunk))

            valid_preds: list[np.ndarray] = []
            weights: list[float] = []
            new_queue: list[tuple[int, np.ndarray]] = []
            for start_t, ch in ens_queue:
                offset = step_idx - start_t
                if 0 <= offset < ch.shape[0]:
                    new_queue.append((start_t, ch))
                    valid_preds.append(ch[offset])
                    weights.append(float(np.exp(-decay * offset)))
            ens_queue = new_queue
            w_arr = np.asarray(weights, dtype=np.float64)
            w_arr /= w_arr.sum()
            q_cmd = sum(w * p for w, p in zip(w_arr, valid_preds, strict=True))

            obs_list, step_forces = env.step([{"joint_target_q": q_cmd}], current_obs=obs_list)
            cf = float(step_forces["contact_force_n"][0])
            peak_contact = max(peak_contact, cf)
            peak_joint = max(peak_joint, float(step_forces["joint_force_n"][0]))
            for obj in obs_list[0]["objects"].values():
                if not obj["is_static"]:
                    peak_obj_speed = max(peak_obj_speed, float(np.linalg.norm(obj["lin_vel"])))

            if step_idx % stride == 0:
                main_viewer.begin_frame(env._sim_time)
                main_viewer.log_state(env.state_0)
                main_viewer.end_frame()
                rgb = main_viewer.get_frame(render_ui=False).numpy().copy()

                # Paste Overhead & Wrist RGB PiP views in upper-right below HUD bar.
                pip = 104
                y_off = max(48, int(0.085 * height))
                x1 = width - 2 * pip - 18
                x2 = width - pip - 10
                pil = Image.fromarray(rgb)
                draw = ImageDraw.Draw(pil)
                for idx_v, (vx, tag) in enumerate(((x1, "OVH"), (x2, "WRIST"))):
                    thumb = Image.fromarray(views[idx_v]).resize((pip, pip), Image.Resampling.BILINEAR)
                    pil.paste(thumb, (vx, y_off))
                    draw.rectangle([(vx, y_off), (vx + pip - 1, y_off + pip - 1)], outline=(116, 232, 178), width=2)
                    draw.rectangle([(vx + 2, y_off + 2), (vx + 46, y_off + 16)], fill=(12, 16, 24))
                    draw.text((vx + 5, y_off + 3), tag, fill=(240, 246, 255))

                frames.append(np.asarray(pil, dtype=np.uint8))
                mean_lat = float(np.mean(infer_ms_list)) if infer_ms_list else 0.0
                meta.append((env._sim_time, mean_lat, cf))
    finally:
        student_renderer.close()
        main_viewer.close()

    limits = task.force_limits
    force_ok = bool(
        peak_contact <= limits.max_contact_force_n
        and peak_joint <= limits.max_joint_force_n
        and peak_obj_speed <= limits.max_object_speed_mps
    )
    raw_success, metrics = task.evaluator(
        obs_list,
        env.world_specs,
        {
            "peak_contact_force_n": np.array([peak_contact]),
            "peak_joint_force_n": np.array([peak_joint]),
            "peak_object_speed_mps": np.array([peak_obj_speed]),
        },
    )
    passed = bool(raw_success[0] and force_ok)
    badge = "PASS" if passed else "FAIL"
    badge_start = max(0, len(frames) - int(round(0.8 * actual_fps)))
    hud_title = label or f"{task.name}  |  RGB+Proprio Student"
    hud_sub = subtitle or f"ZERO Privileged State  |  ResNet-18 Action Chunking  |  Fresh Seed {seed}"

    writer = imageio.get_writer(
        str(out),
        fps=actual_fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_params=["-crf", "20"],
    )
    try:
        for i, (rgb, (t_s, lat_ms, cf_n)) in enumerate(zip(frames, meta, strict=True)):
            framed = draw_telemetry_hud(
                rgb,
                title=hud_title,
                subtitle=hud_sub,
                sim_time=t_s,
                control_hz=task.control_hz,
                latency_mean_ms=lat_ms,
                latency_cap_ms=task.latency_cap_ms,
                contact_force_n=cf_n,
                status_badge=badge if i >= badge_start else None,
                rate_label=f"1.0x REAL-TIME | {int(round(task.control_hz))} Hz RGB",
                latency_label=f"student GPU = {lat_ms:4.2f} ms (cap {task.latency_cap_ms:.1f} ms)",
            )
            writer.append_data(framed)
    finally:
        writer.close()

    return {
        "seed": seed,
        "passed": passed,
        "geom_passed": bool(raw_success[0]),
        "force_ok": force_ok,
        "mean_infer_ms": round(float(np.mean(infer_ms_list)), 3) if infer_ms_list else 0.0,
        "peak_contact_force_n": round(peak_contact, 2),
        "metrics": metrics[0],
    }, out


def run_distillation_pipeline(
    task_name: str,
    teacher_policy_source: str,
    *,
    output_dir: pathlib.Path,
    teacher_label: str = "teacher",
    num_train_seeds: int = 24,
    num_dagger_seeds: int = 12,
    num_eval_seeds: int = 16,
    bc_epochs: int = 35,
    dagger_epochs: int = 20,
    image_size: int = 128,
    chunk_size: int = 8,
    exec_steps: int = 4,
    backbone: str = "resnet18",
    enable_dr: bool = True,
    seed: int = 42,
    render_eval_seed: int | None = None,
) -> dict[str, Any]:
    """Run full Stage B distillation (Teacher Rollouts -> BC -> DAgger R1 -> Held-Out Eval)."""
    task = get_task(task_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    dr = DomainRandConfig(enabled=enable_dr)
    rng = np.random.default_rng(seed)

    train_seeds = list(range(100, 100 + num_train_seeds))
    dagger_seeds = list(range(500, 500 + num_dagger_seeds))
    eval_seeds = list(range(1000, 1000 + num_eval_seeds))

    print(
        f"[stage-b] Task={task_name} ({task.robot}, {int(task.control_hz)} Hz) | Teacher={teacher_label} | "
        f"train={num_train_seeds}, dagger={num_dagger_seeds}, eval={num_eval_seeds}, dr={enable_dr}",
        flush=True,
    )

    # 1. Collect Teacher Demos under DR (zero human demos)
    t_roll = time.perf_counter()
    raw_teacher_eps: list[EpisodeTrajectory] = []
    for s in train_seeds:
        ep = collect_teacher_episode(
            task,
            teacher_policy_source,
            s,
            image_size=image_size,
            render_stride=exec_steps,
            dr=dr,
            rng=rng,
        )
        if ep is not None:
            raw_teacher_eps.append(ep)

    teacher_geom_eps = [e for e in raw_teacher_eps if e.geom_passed]
    teacher_strict_eps = [e for e in raw_teacher_eps if e.strict_passed]
    teacher_summary = {
        "attempted_seeds": len(train_seeds),
        "non_crash_episodes": len(raw_teacher_eps),
        "geom_pass_episodes": len(teacher_geom_eps),
        "strict_pass_episodes": len(teacher_strict_eps),
        "teacher_dr_geom_sr": round(len(teacher_geom_eps) / max(1, len(train_seeds)), 4),
        "teacher_dr_strict_sr": round(len(teacher_strict_eps) / max(1, len(train_seeds)), 4),
        "max_contact_force_n": round(max((e.peak_contact_force_n for e in raw_teacher_eps), default=0.0), 2),
        "rollout_wall_seconds": round(time.perf_counter() - t_roll, 2),
    }
    print(f"[stage-b] Teacher DR rollouts: {teacher_summary}", flush=True)

    # Prefer geometrically passing teacher demos; if a weak/base teacher had 0 geom passes, train on up to 4
    # non-crashing episodes (if any) so we still report an honest measured student rollout rather than skipping.
    kept_teacher_eps = teacher_geom_eps if teacher_geom_eps else raw_teacher_eps[:4]
    if not kept_teacher_eps:
        result = {
            "task_name": task_name,
            "robot": task.robot,
            "control_hz": task.control_hz,
            "teacher_label": teacher_label,
            "dr": dr.to_dict(),
            "teacher_summary": teacher_summary,
            "status": "no_non_crashing_teacher_demos",
            "bc_eval": {"student_strict_sr": 0.0, "student_geom_sr": 0.0, "mean_infer_ms": 0.0},
            "dagger_eval": {"student_strict_sr": 0.0, "student_geom_sr": 0.0, "mean_infer_ms": 0.0},
        }
        (output_dir / "stage_b_summary.json").write_text(json.dumps(result, indent=2))
        return result

    cfg = VisuomotorStudentConfig(
        robot=task.robot,
        image_size=image_size,
        num_views=2,
        chunk_size=chunk_size,
        exec_steps=exec_steps,
        backbone=backbone,
    )
    student = VisuomotorActionChunkPolicy(cfg)

    # 2. BC Training
    bc_train_stats = train_student_policy(
        student,
        kept_teacher_eps,
        dr=dr,
        epochs=bc_epochs,
        seed=seed,
        reset_normalizers=True,
    )
    print(f"[stage-b] BC train: {bc_train_stats}", flush=True)

    # Evaluate BC Student before DAgger
    bc_eval = evaluate_student(task, student, eval_seeds, dr=dr, eval_rng_seed=9001)
    print(
        f"[stage-b] BC Student Eval (ZERO privileged state): Strict SR={bc_eval['student_strict_sr']*100:.1f}%, "
        f"Geom SR={bc_eval['student_geom_sr']*100:.1f}%, ForceOK={bc_eval['force_ok_rate']*100:.1f}%, "
        f"Infer={bc_eval['mean_infer_ms']:.2f}ms (p99 {bc_eval['p99_infer_ms']:.2f}ms)",
        flush=True,
    )

    # 3. DAgger Round 1
    dagger_eps: list[EpisodeTrajectory] = []
    if num_dagger_seeds > 0:
        for s in dagger_seeds:
            dep = collect_dagger_episode(task, teacher_policy_source, student, s, dr=dr, rng=rng, beta_teacher=0.25)
            if dep is not None:
                dagger_eps.append(dep)
        agg_eps = kept_teacher_eps + dagger_eps
        dagger_train_stats = train_student_policy(
            student,
            agg_eps,
            dr=dr,
            epochs=dagger_epochs,
            lr=1.5e-4,
            seed=seed + 1,
            reset_normalizers=False,
        )
        print(f"[stage-b] DAgger R1 train (+{len(dagger_eps)} eps): {dagger_train_stats}", flush=True)
        dagger_eval = evaluate_student(task, student, eval_seeds, dr=dr, eval_rng_seed=9001)
        print(
            f"[stage-b] DAgger R1 Student Eval (ZERO privileged state): Strict SR={dagger_eval['student_strict_sr']*100:.1f}%, "
            f"Geom SR={dagger_eval['student_geom_sr']*100:.1f}%, ForceOK={dagger_eval['force_ok_rate']*100:.1f}%, "
            f"Infer={dagger_eval['mean_infer_ms']:.2f}ms (p99 {dagger_eval['p99_infer_ms']:.2f}ms)",
            flush=True,
        )
    else:
        dagger_train_stats = {"skipped": True}
        dagger_eval = bc_eval

    # Save student checkpoint (outside git!)
    ckpt_path = output_dir / "student_policy.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": student.state_dict(),
            "task_name": task_name,
            "teacher_label": teacher_label,
        },
        ckpt_path,
    )

    render_info: dict[str, Any] | None = None
    if render_eval_seed is not None:
        mp4_path = output_dir / f"student_{task_name}_{teacher_label}_seed{render_eval_seed}.mp4"
        r_meta, _ = render_student_rollout_mp4(
            task_name,
            student,
            seed=render_eval_seed,
            out_path=mp4_path,
            dr=dr,
            label=f"{task_name} | Student ({teacher_label})",
        )
        render_info = {"mp4_path": str(mp4_path), **r_meta}

    result = {
        "task_name": task_name,
        "robot": task.robot,
        "control_hz": task.control_hz,
        "teacher_label": teacher_label,
        "checkpoint_path": str(ckpt_path),
        "student_config": cfg.to_dict(),
        "dr": dr.to_dict(),
        "teacher_summary": teacher_summary,
        "bc_train": bc_train_stats,
        "bc_eval": bc_eval,
        "dagger_train": dagger_train_stats,
        "dagger_eval": dagger_eval,
        "render": render_info,
    }
    (output_dir / "stage_b_summary.json").write_text(json.dumps(result, indent=2))
    return result


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Stage B: Distill a 50-100 Hz RGB+proprio student from a Robot-Dev teacher.")
    parser.add_argument("--task", required=True, help="Registered task name (e.g. bimanual_two_part_mate, bimanual_tray_lift)")
    parser.add_argument("--policy", default=None, help="Path to teacher policy.py (defaults to task reference_policy)")
    parser.add_argument("--teacher-label", default="teacher", help="Short label for this teacher (e.g. base, dpo_unguarded, dpo_wc)")
    parser.add_argument("--output-dir", required=True, help="Output dir outside git (e.g. /data/halo-robotdev/student/...)")
    parser.add_argument("--train-seeds", type=int, default=24)
    parser.add_argument("--dagger-seeds", type=int, default=12)
    parser.add_argument("--eval-seeds", type=int, default=16)
    parser.add_argument("--bc-epochs", type=int, default=35)
    parser.add_argument("--dagger-epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--backbone", default="resnet18", choices=["resnet18", "light_cnn"])
    parser.add_argument("--no-dr", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-eval-seed", type=int, default=1000)
    args = parser.parse_args()

    task = get_task(args.task)
    teacher_src = pathlib.Path(args.policy).read_text() if args.policy else task.reference_policy
    assert teacher_src is not None, f"Task {args.task} has no reference_policy; pass --policy"

    run_distillation_pipeline(
        args.task,
        teacher_src,
        output_dir=pathlib.Path(args.output_dir),
        teacher_label=args.teacher_label,
        num_train_seeds=args.train_seeds,
        num_dagger_seeds=args.dagger_seeds,
        num_eval_seeds=args.eval_seeds,
        bc_epochs=args.bc_epochs,
        dagger_epochs=args.dagger_epochs,
        image_size=args.image_size,
        chunk_size=args.chunk_size,
        exec_steps=args.exec_steps,
        backbone=args.backbone,
        enable_dr=not args.no_dr,
        seed=args.seed,
        render_eval_seed=args.render_eval_seed,
    )


if __name__ == "__main__":
    _cli()
