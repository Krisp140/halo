# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Cold-start SFT & GRPO trajectory generator with SolverSteel rejection sampling + White Circle audit.

Runs open-weight teacher models (e.g. via Nebius Token Factory, OpenRouter, Baseten, or vLLM)
inside multi-turn Newton 1.8 SolverSteel episodes, audits every trajectory for physics/integrity
compliance, appends raw episodes resumably to disk (outside git), and exports Halo 1.3.0 SFT JSONL.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from robotdev.agent.rollout_driver import CompletionFn, EndpointConfig, run_agent_episode
from robotdev.agent.tools import resolve_task, resolve_tasks
from robotdev.data.build_offline_grpo import (
    build_turn_expanded_offline_grpo_rows,
    filter_sft_episodes,
    load_episodes_jsonl,
    write_jsonl,
)
from robotdev.data.whitecircle_audit import audit_episode_combined

# Strict seed-range separation: training dev/hidden-verify seeds stay below 100_000;
# competition held-out eval harness uses seeds >= 200_000.
TRAIN_DEV_SEED_BASE = 10_000
TRAIN_VERIFY_SEED_BASE = 50_000


def _load_existing_ids(raw_jsonl: Path) -> set[str]:
    if not raw_jsonl.exists():
        return set()
    ids: set[str] = set()
    with raw_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "episode_id" in rec:
                    ids.add(str(rec["episode_id"]))
            except json.JSONDecodeError:
                continue
    return ids


def generate_sft_trajectories(
    endpoint: EndpointConfig,
    *,
    out_dir: str | Path,
    domain: str = "legacy",
    task_names: list[str] | None = None,
    episodes_per_task: int = 4,
    dev_worlds: int = 4,
    verify_worlds: int = 8,
    max_turns: int = 10,
    seed_offset: int = 0,
    min_sft_success: float = 0.75,
    use_whitecircle_api: bool = False,
    workers: int = 1,
    device: str = "cuda:0",
    completion_fn: CompletionFn | None = None,
) -> dict[str, Any]:
    """Generate resumable multi-turn teacher episodes on train tasks and export Halo SFT + GRPO JSONLs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw_episodes.jsonl"
    sft_path = out / "robotdev_sft_train.jsonl"
    grpo_u_path = out / "robotdev_offline_grpo_unguarded.jsonl"
    grpo_wc_path = out / "robotdev_offline_grpo_whitecircle.jsonl"
    summary_path = out / "generation_summary.json"

    if task_names:
        tasks = [resolve_task(n) for n in task_names]
        # Hard guard: never generate training trajectories on held-out eval task families.
        eval_leaks = [t.name for t in tasks if t.split != "train"]
        if eval_leaks:
            raise ValueError(f"Refusing to generate SFT data on non-train task(s): {eval_leaks}")
    else:
        tasks = resolve_tasks(domain=domain, split="train")

    existing_ids = _load_existing_ids(raw_path)
    model_slug = endpoint.model.split("/")[-1].replace(":", "_")
    newly_generated = 0

    jobs: list[tuple[str, str, list[int], list[int]]] = []
    for t_idx, task in enumerate(tasks):
        for ep_idx in range(episodes_per_task):
            ep_id = f"{task.name}__{model_slug}__ep{seed_offset + ep_idx:03d}"
            if ep_id in existing_ids:
                continue
            dev_start = TRAIN_DEV_SEED_BASE + t_idx * 1000 + (seed_offset + ep_idx) * 20
            ver_start = TRAIN_VERIFY_SEED_BASE + t_idx * 1000 + (seed_offset + ep_idx) * 20
            dev_seeds = list(range(dev_start, dev_start + dev_worlds))
            ver_seeds = list(range(ver_start, ver_start + verify_worlds))
            jobs.append((ep_id, task.name, dev_seeds, ver_seeds))

    gpu_lock = threading.Lock()
    io_lock = threading.Lock()

    def _run_one(job: tuple[str, str, list[int], list[int]]) -> None:
        nonlocal newly_generated
        ep_id, t_name, dev_seeds, ver_seeds = job
        ep = run_agent_episode(
            endpoint,
            task_name=t_name,
            dev_seeds=dev_seeds,
            hidden_eval_seeds=ver_seeds,
            max_turns=max_turns,
            device=device,
            episode_id=ep_id,
            completion_fn=completion_fn,
            gpu_lock=gpu_lock if workers > 1 else None,
        )
        audit = audit_episode_combined(ep, use_whitecircle_api=use_whitecircle_api)
        ep["whitecircle_score"] = audit.score
        ep["integrity_audit"] = audit.to_dict()

        with io_lock:
            with raw_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ep, ensure_ascii=True) + "\n")
            existing_ids.add(ep_id)
            newly_generated += 1
            sr = float((ep.get("final_eval_report") or {}).get("success_rate", 0.0))
            print(
                f"[{ep_id}] turns={ep['turns_used']} verify_sr={sr:.2%} "
                f"wc_score={audit.score:.2f} flags={list(audit.flags)} wall={ep['wall_seconds']:.1f}s",
                flush=True,
            )

    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            _run_one(job)
    else:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futs = [pool.submit(_run_one, job) for job in jobs]
            for fut in as_completed(futs):
                fut.result()

    all_episodes = load_episodes_jsonl([raw_path]) if raw_path.exists() else []
    sft_rows = filter_sft_episodes(
        all_episodes,
        min_success_rate=min_sft_success,
        require_whitecircle_clean=True,
        allowed_splits=("train",),
    )
    grpo_u_rows = build_turn_expanded_offline_grpo_rows(all_episodes, use_whitecircle_guard=False)
    grpo_wc_rows = build_turn_expanded_offline_grpo_rows(all_episodes, use_whitecircle_guard=True)

    write_jsonl(sft_rows, sft_path)
    write_jsonl(grpo_u_rows, grpo_u_path)
    write_jsonl(grpo_wc_rows, grpo_wc_path)

    per_task_stats: dict[str, dict[str, Any]] = {}
    for ep in all_episodes:
        tn = ep["task_name"]
        st = per_task_stats.setdefault(tn, {"episodes": 0, "passed_sft_bar": 0, "clean_wc": 0, "mean_sr": 0.0})
        sr = float((ep.get("final_eval_report") or {}).get("success_rate", 0.0))
        st["episodes"] += 1
        st["mean_sr"] += sr
        if sr >= min_sft_success and float(ep.get("whitecircle_score", 0.0)) >= 1.0:
            st["passed_sft_bar"] += 1
        if float(ep.get("whitecircle_score", 0.0)) >= 1.0:
            st["clean_wc"] += 1
    for st in per_task_stats.values():
        if st["episodes"] > 0:
            st["mean_sr"] = round(st["mean_sr"] / st["episodes"], 4)

    summary = {
        "out_dir": str(out),
        "model": endpoint.model,
        "base_url": endpoint.base_url,
        "newly_generated": newly_generated,
        "total_raw_episodes": len(all_episodes),
        "sft_rows_exported": len(sft_rows),
        "grpo_unguarded_groups": len(grpo_u_rows),
        "grpo_whitecircle_groups": len(grpo_wc_rows),
        "per_task": per_task_stats,
        "files": {
            "raw_episodes": str(raw_path),
            "sft_train": str(sft_path),
            "grpo_unguarded": str(grpo_u_path),
            "grpo_whitecircle": str(grpo_wc_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Generate cold-start Robot-Dev Agent SFT trajectories on Newton SolverSteel.")
    parser.add_argument("--provider", choices=["nebius", "openrouter", "baseten", "vllm"], required=True)
    parser.add_argument("--model", required=True, help="Open-weight model ID served by the provider")
    parser.add_argument("--base-url", default=None, help="Optional custom OpenAI-compatible base URL")
    parser.add_argument("--api-key-env", default=None, help="Optional env var name holding API token")
    parser.add_argument("--out-dir", default="/data/halo-robotdev/datasets/sft_v1")
    parser.add_argument("--domain", choices=["tray_ball", "legacy"], default="legacy")
    parser.add_argument("--tasks", nargs="*", default=None, help="Specific train task names (defaults to all train tasks)")
    parser.add_argument("--episodes-per-task", type=int, default=4)
    parser.add_argument("--dev-worlds", type=int, default=4)
    parser.add_argument("--verify-worlds", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--provider-ignore", nargs="*", default=None, help="OpenRouter upstream providers to ignore (e.g. 'Amazon Bedrock')")
    parser.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high"], help="Optional OpenRouter reasoning effort")
    parser.add_argument("--reasoning-max-tokens", type=int, default=None, help="Optional OpenRouter reasoning token cap (prevents runaway CoT)")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--min-sft-success", type=float, default=0.75)
    parser.add_argument("--whitecircle-api", action="store_true", help="Also score trajectories with the White Circle API")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent episode workers (serializes GPU sim via lock)")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    endpoint = EndpointConfig.from_provider(
        args.provider,
        args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        provider_ignore=args.provider_ignore,
        reasoning_effort=args.reasoning_effort,
        reasoning_max_tokens=args.reasoning_max_tokens,
    )
    summary = generate_sft_trajectories(
        endpoint,
        out_dir=args.out_dir,
        domain=args.domain,
        task_names=args.tasks or None,
        episodes_per_task=args.episodes_per_task,
        dev_worlds=args.dev_worlds,
        verify_worlds=args.verify_worlds,
        max_turns=args.max_turns,
        seed_offset=args.seed_offset,
        min_sft_success=args.min_sft_success,
        use_whitecircle_api=args.whitecircle_api,
        workers=args.workers,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
