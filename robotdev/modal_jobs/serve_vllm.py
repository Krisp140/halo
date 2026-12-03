# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Modal vLLM 0.32.0 OpenAI-compatible server for Halo-trained Nemotron-3.5-Lightning checkpoints.

Serves any folded Halo checkpoint on Volume `halo-robotdev-runs` using Halo's verified
`nemotron-h.md` serving flags (`--trust-remote-code --mamba-ssm-cache-dtype float32
--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3`).

Usage:
  modal deploy robotdev/modal_jobs/serve_vllm.py
  # or override checkpoint path:
  CHECKPOINT_SUBPATH=checkpoints/nemotron-3.5-lightning-robotdev-sft modal deploy robotdev/modal_jobs/serve_vllm.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

app = modal.App("halo-robotdev-vllm-server")

CHECKPOINT_SUBPATH = os.environ.get("CHECKPOINT_SUBPATH", "checkpoints/nemotron-3.5-lightning-robotdev-sft")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "nemotron-3.5-lightning-robotdev")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0", add_python="3.12")
    .entrypoint([])
    .run_commands("/usr/local/bin/python3 -m pip install --no-cache-dir modal 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-robotdev-runs", create_if_missing=True, version=2)


def _resolve_checkpoint_dir(subpath: str) -> str:
    """Resolve either an HF repo ID (for Base eval) or a local/latest `checkpoint-*` dir on `/mnt/halo`."""
    if subpath.startswith("hf:"):
        return subpath[len("hf:") :]
    root = Path("/mnt/halo") / subpath
    if (root / "config.json").exists():
        return str(root)
    ckpts = sorted(
        (p for p in root.glob("checkpoint-*") if p.is_dir() and (p / "config.json").exists()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if ckpts:
        return str(ckpts[-1])
    raise FileNotFoundError(f"No HuggingFace checkpoint with config.json found under {root}")


def _find_vllm_bin() -> str:
    import shutil

    for candidate in (
        shutil.which("vllm"),
        "/opt/venv/bin/vllm",
        "/usr/local/bin/vllm",
        "/usr/bin/vllm",
    ):
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError("Could not locate `vllm` binary inside halo:vllm-0.32.0 image")


@app.function(
    image=vllm_image,
    gpu="H200:1",
    volumes={"/mnt/halo": volume},
    env={
        "CHECKPOINT_SUBPATH": CHECKPOINT_SUBPATH,
        "SERVED_MODEL_NAME": SERVED_MODEL_NAME,
    },
    scaledown_window=3 * 60,
    timeout=30 * 60,
    max_containers=1,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=15 * 60)
def serve() -> None:
    volume.reload()
    subpath = os.environ.get("CHECKPOINT_SUBPATH", CHECKPOINT_SUBPATH)
    served_name = os.environ.get("SERVED_MODEL_NAME", SERVED_MODEL_NAME)
    ckpt_dir = _resolve_checkpoint_dir(subpath)
    vllm_bin = _find_vllm_bin()
    print(f"[serve_vllm] Serving checkpoint {ckpt_dir} as {served_name} via {vllm_bin}", flush=True)
    cmd = [
        vllm_bin,
        "serve",
        str(ckpt_dir),
        "--served-model-name",
        served_name,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--trust-remote-code",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "nemotron_v3",
        "--max-model-len",
        "65536",
        "--gpu-memory-utilization",
        "0.90",
    ]
    subprocess.Popen(cmd)
