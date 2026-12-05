# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Modal launcher for Halo 1.3.0 SFT LoRA and Iterative Offline GRPO on Nemotron 3.5 Lightning (EP=8).

Usage (from repo root):
  modal volume put halo-robotdev-runs /data/halo-robotdev/datasets/sft_v2_verbatim/robotdev_sft_train.jsonl /datasets/robotdev_sft_train.jsonl
  modal run robotdev/modal_jobs/train_halo.py::run_sft --dataset-path /mnt/halo/datasets/robotdev_sft_train.jsonl --max-steps 2
  modal run robotdev/modal_jobs/train_halo.py::run_offline_grpo --dataset-path /mnt/halo/datasets/robotdev_grpo_r1.jsonl
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("halo-robotdev-nemotron-3.5-lightning")

# Official Halo 1.3.0 Hopper image on H200:8 (141 GB/GPU; Nemotron-3.5-Lightning EP8 LoRA/GRPO).
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("robotdev/configs", "/workspace/robotdev/configs")
    .add_local_file("robotdev/data/whitecircle_policies.json", "/workspace/robotdev/data/whitecircle_policies.json")
)

volume = modal.Volume.from_name("halo-robotdev-runs", create_if_missing=True, version=2)
_SECRETS = (
    [modal.Secret.from_name(os.environ["MODAL_HF_SECRET"])]
    if os.environ.get("MODAL_HF_SECRET")
    else []
)


def _ensure_volume_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


def _write_resolved_yaml(base_config_path: str, updates: dict) -> str:
    """Materialize a resolved YAML config because Halo forbids `--dataset=...` on the CLI."""
    import yaml

    cfg = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8"))
    for k, v in updates.items():
        if v is not None:
            cfg[k] = v
    resolved = Path(f"/mnt/halo/tmp/resolved_halo_config_{os.getpid()}.yaml")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(resolved)


@app.function(
    image=image,
    gpu="H200:8",
    volumes={"/mnt/halo": volume},
    secrets=_SECRETS,
    timeout=12 * 3600,
)
def run_sft(
    dataset_path: str = "/mnt/halo/datasets/robotdev_sft_train.jsonl",
    config_path: str = "/workspace/robotdev/configs/nemotron_3.5_lightning_sft_lora.yaml",
    output_dir: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-robotdev-sft",
    model_path: str | None = None,
    max_steps: int = -1,
    seed: int = 42,
    overwrite_output_dir: bool = False,
) -> int:
    """Run Halo 1.3.0 EP8 SFT / RFT on Nemotron 3.5 Lightning."""
    import subprocess

    volume.reload()
    _ensure_volume_dirs()
    os.chdir("/workspace")

    updates = {
        "dataset": dataset_path,
        "output_dir": output_dir,
        "seed": seed,
        "report_to": "none",
        "overwrite_output_dir": overwrite_output_dir,
    }
    if model_path:
        updates["model_name_or_path"] = model_path
    if max_steps > 0:
        updates["max_steps"] = max_steps
        if max_steps <= 5:
            # Skip 60 GB checkpoint export on short 1-5 step smoke tests
            updates["save_strategy"] = "no"
            updates["eval_strategy"] = "no"

    resolved_cfg = _write_resolved_yaml(config_path, updates)
    cmd = ["torchrun", "--nproc_per_node=8", "scripts/training/sft.py", resolved_cfg]
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Halo SFT failed with exit code {proc.returncode}")
    return proc.returncode


@app.function(
    image=image,
    gpu="H200:8",
    volumes={"/mnt/halo": volume},
    secrets=_SECRETS,
    timeout=12 * 3600,
)
def run_offline_grpo(
    dataset_path: str = "/mnt/halo/datasets/robotdev_offline_grpo_round1.jsonl",
    config_path: str = "/workspace/robotdev/configs/nemotron_3.5_lightning_offline_grpo.yaml",
    model_path: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-robotdev-sft",
    output_dir: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-robotdev-grpo-r1",
    max_steps: int = -1,
    seed: int = 42,
    overwrite_output_dir: bool = False,
) -> int:
    """Run one round of Halo 1.3.0 EP8 Iterative Offline GRPO on turn-expanded robot-dev trajectories."""
    import subprocess

    volume.reload()
    _ensure_volume_dirs()
    os.chdir("/workspace")

    updates = {
        "dataset": dataset_path,
        "model_name_or_path": model_path,
        "output_dir": output_dir,
        "seed": seed,
        "report_to": "none",
        "overwrite_output_dir": overwrite_output_dir,
    }
    if max_steps > 0:
        updates["max_steps"] = max_steps
        if max_steps <= 5:
            updates["save_strategy"] = "no"
            updates["eval_strategy"] = "no"

    resolved_cfg = _write_resolved_yaml(config_path, updates)
    cmd = ["torchrun", "--nproc_per_node=8", "scripts/training/grpo/offline.py", resolved_cfg]
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Halo Offline GRPO failed with exit code {proc.returncode}")
    return proc.returncode


@app.function(
    image=image,
    gpu="H200:8",
    volumes={"/mnt/halo": volume},
    secrets=_SECRETS,
    timeout=12 * 3600,
)
def run_dpo(
    dataset_path: str = "/mnt/halo/datasets/robotdev_dpo_whitecircle.jsonl",
    config_path: str = "/workspace/robotdev/configs/nemotron_3.5_lightning_dpo.yaml",
    model_path: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-robotdev-sft-v7b/checkpoint-40",
    output_dir: str = "/mnt/halo/checkpoints/nemotron-3.5-lightning-robotdev-dpo-v1-whitecircle",
    max_steps: int = -1,
    seed: int = 42,
    overwrite_output_dir: bool = False,
) -> int:
    """Run Halo 1.3.0 EP8 SFT-anchored DPO (`[sigmoid, sft]`) on Nemotron 3.5 Lightning."""
    import subprocess

    volume.reload()
    _ensure_volume_dirs()
    os.chdir("/workspace")

    updates = {
        "dataset": dataset_path,
        "model_name_or_path": model_path,
        "output_dir": output_dir,
        "seed": seed,
        "report_to": "none",
        "overwrite_output_dir": overwrite_output_dir,
    }
    if max_steps > 0:
        updates["max_steps"] = max_steps
        if max_steps <= 5:
            updates["save_strategy"] = "no"
            updates["eval_strategy"] = "no"

    resolved_cfg = _write_resolved_yaml(config_path, updates)
    cmd = ["torchrun", "--nproc_per_node=8", "scripts/training/preference/dpo.py", resolved_cfg]
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Halo DPO failed with exit code {proc.returncode}")
    return proc.returncode
