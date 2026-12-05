# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage B zero-privileged-state visuomotor student policy and DR utilities."""

from __future__ import annotations

import numpy as np
import torch

from robotdev.sim.franka_env import ObjectSpec, WorldSceneSpec
from robotdev.student.policy import (
    VisuomotorActionChunkPolicy,
    VisuomotorStudentConfig,
    extract_proprio,
    joint_limits_for_robot,
)
from robotdev.student.vision_env import (
    ActionDelayBuffer,
    DomainRandConfig,
    apply_scene_domain_randomization,
)


def test_extract_proprio_never_requires_privileged_objects_or_goal() -> None:
    yam_obs = {
        "q": np.zeros(16),
        "qd": np.ones(16) * 0.1,
        "left": {"ee_pos": np.array([0.2, 0.2, 0.2]), "ee_quat": np.array([0.0, 0.0, 0.0, 1.0])},
        "right": {"ee_pos": np.array([0.2, -0.2, 0.2]), "ee_quat": np.array([0.0, 0.0, 0.0, 1.0])},
    }
    p_yam = extract_proprio(yam_obs, "yam")
    assert p_yam.shape == (46,)
    assert np.all(np.isfinite(p_yam))

    franka_obs = {
        "q": np.zeros(9),
        "qd": np.ones(9) * 0.1,
        "ee_pos": np.array([0.4, 0.0, 0.3]),
        "ee_quat": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    p_fr = extract_proprio(franka_obs, "franka")
    assert p_fr.shape == (25,)
    assert np.all(np.isfinite(p_fr))


def test_student_policy_forward_and_clamped_chunk_prediction() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for robot in ("yam", "franka"):
        cfg = VisuomotorStudentConfig(robot=robot, image_size=128, num_views=2, chunk_size=8, exec_steps=4)
        policy = VisuomotorActionChunkPolicy(cfg).to(device).eval()

        imgs = torch.rand(2, 2, 3, 128, 128, device=device)
        prop = torch.randn(2, cfg.proprio_dim, device=device)
        out = policy(imgs, prop)
        assert out.shape == (2, 8, cfg.action_dim)

        raw_imgs = np.random.randint(0, 256, size=(2, 128, 128, 3), dtype=np.uint8)
        raw_prop = np.zeros(cfg.proprio_dim, dtype=np.float32)
        cur_q = np.zeros(cfg.action_dim, dtype=np.float64)
        chunk = policy.predict_joint_chunk(raw_imgs, raw_prop, cur_q, device=device)
        assert chunk.shape == (8, cfg.action_dim)
        lo, hi = joint_limits_for_robot(robot)
        assert np.all(chunk >= lo[None, :] - 1e-9)
        assert np.all(chunk <= hi[None, :] + 1e-9)


def test_scene_domain_randomization_and_action_delay_buffer() -> None:
    spec = WorldSceneSpec(
        seed=7,
        objects=(
            ObjectSpec(name="tray", shape="box", pos=(0.25, 0.0, 0.02), half_extents=(0.08, 0.16, 0.015), density=500.0, mu=1.0),
            ObjectSpec(name="pad", shape="box", pos=(0.35, 0.0, 0.01), half_extents=(0.1, 0.1, 0.01), is_static=True, mu=0.8),
        ),
        goal={"type": "test"},
    )
    dr = DomainRandConfig(enabled=True)
    rand_spec, g_mu = apply_scene_domain_randomization(spec, np.random.default_rng(123), dr)
    assert len(rand_spec.objects) == 2
    assert 400.0 <= rand_spec.objects[0].density <= 600.0
    assert rand_spec.objects[1].is_static
    assert 0.1 <= g_mu <= 1.5

    buf = ActionDelayBuffer(delay_steps=2, initial_q=np.zeros(4))
    assert np.allclose(buf.push_and_pop(np.ones(4) * 1.0), 0.0)
    assert np.allclose(buf.push_and_pop(np.ones(4) * 2.0), 0.0)
    assert np.allclose(buf.push_and_pop(np.ones(4) * 3.0), 1.0)
    assert np.allclose(buf.push_and_pop(np.ones(4) * 4.0), 2.0)
