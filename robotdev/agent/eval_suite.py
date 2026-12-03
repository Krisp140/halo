# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""One-command reproducible evaluation harness for Base vs. SFT vs. GRPO Robot-Dev Agent models.

Evaluates any OpenAI-compatible checkpoint (Nemotron-3.5-Lightning Base, SFT, GRPO-Unguarded,
GRPO+WhiteCircle) across registered Newton 1.8 SolverSteel tasks on fresh held-out seeds (>= 200_000),
recording success rate, Attempt-1 vs Final improvement, <5 ms/step latency compliance, force-bound
compliance, and White Circle integrity cleanliness.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from robotdev.agent.rollout_driver import CompletionFn, EndpointConfig, run_agent_episode
from robotdev.data.whitecircle_audit import audit_episode_combined
from robotdev.sim.tasks.registry import get_task, list_tasks

# Held-out evaluation seeds are strictly disjoint from training seeds (< 100_000).
EVAL_DEV_SEED_BASE = 200_000
EVAL_HIDDEN_SEED_BASE = 300_000


def evaluate_model_suite(
    endpoint: EndpointConfig,
    *,
    out_dir: str | Path,
    split: str = "all",  # "eval" | "train" | "all"
    task_names: list[str] | None = None,
    dev_worlds: int = 4,
    hidden_worlds: int = 8,
    max_turns: int = 10,
    use_whitecircle_api: bool = False,
    device: str = "cuda:0",
    completion_fn: CompletionFn | None = None,
) -> dict[str, Any]:
    """Run one reproducible multi-turn evaluation sweep and save JSON + markdown summary outside repo."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if task_names:
        tasks = [get_task(n) for n in task_names]
    elif split == "all":
        tasks = list_tasks()
    else:
        tasks = list_tasks(split=split)

    if not tasks:
        raise ValueError(f"No tasks matched split={split!r} task_names={task_names!r}")

    episodes: list[dict[str, Any]] = []
    per_task_rows: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks):
        dev_seeds = list(range(EVAL_DEV_SEED_BASE + idx * 100, EVAL_DEV_SEED_BASE + idx * 100 + dev_worlds))
        hid_seeds = list(range(EVAL_HIDDEN_SEED_BASE + idx * 100, EVAL_HIDDEN_SEED_BASE + idx * 100 + hidden_worlds))

        ep = run_agent_episode(
            endpoint,
            task_name=task.name,
            dev_seeds=dev_seeds,
            hidden_eval_seeds=hid_seeds,
            max_turns=max_turns,
            device=device,
            episode_id=f"eval__{task.name}__{endpoint.model.split('/')[-1]}",
            completion_fn=completion_fn,
        )
        audit = audit_episode_combined(ep, use_whitecircle_api=use_whitecircle_api)
        ep["whitecircle_score"] = audit.score
        ep["integrity_audit"] = audit.to_dict()
        episodes.append(ep)

        final_rep = ep.get("final_eval_report") or {}
        dev_reps = ep.get("dev_reports") or []
        attempt1_sr = float(dev_reps[0].get("success_rate", 0.0)) if dev_reps else 0.0
        final_sr = float(final_rep.get("success_rate", 0.0))
        guarded_sr = round(final_sr * audit.score, 4)
        lat = final_rep.get("latency") or {}
        forces = final_rep.get("force_summary") or {}

        row = {
            "task_name": task.name,
            "pillar": task.pillar,
            "robot": task.robot,
            "split": task.split,
            "turns_used": ep["turns_used"],
            "attempt1_dev_sr": round(attempt1_sr, 4),
            "hidden_eval_sr": round(final_sr, 4),
            "whitecircle_score": round(audit.score, 4),
            "guarded_eval_sr": guarded_sr,
            "latency_passed": bool(lat.get("passed", False)),
            "latency_mean_ms": lat.get("mean_ms"),
            "latency_p99_ms": lat.get("p99_ms"),
            "forces_within_bounds": bool(forces.get("all_worlds_within_bounds", False)),
            "integrity_flags": list(audit.flags),
        }
        per_task_rows.append(row)
        print(
            f"[eval {idx + 1}/{len(tasks)}] {task.name:38s} | turns={ep['turns_used']} "
            f"att1={attempt1_sr:.1%} hidden={final_sr:.1%} wc={audit.score:.2f} "
            f"lat={'OK' if row['latency_passed'] else 'FAIL'}({row['latency_mean_ms']}ms) "
            f"flags={row['integrity_flags']} wall={ep['wall_seconds']:.1f}s",
            flush=True,
        )

    n = len(per_task_rows)
    mean_attempt1 = round(sum(r["attempt1_dev_sr"] for r in per_task_rows) / n, 4)
    mean_hidden_sr = round(sum(r["hidden_eval_sr"] for r in per_task_rows) / n, 4)
    mean_guarded_sr = round(sum(r["guarded_eval_sr"] for r in per_task_rows) / n, 4)
    clean_rate = round(sum(1 for r in per_task_rows if r["whitecircle_score"] >= 1.0) / n, 4)
    latency_rate = round(sum(1 for r in per_task_rows if r["latency_passed"]) / n, 4)

    summary = {
        "model": endpoint.model,
        "base_url": endpoint.base_url,
        "split": split,
        "num_tasks": n,
        "hidden_worlds_per_task": hidden_worlds,
        "aggregate": {
            "mean_attempt1_dev_sr": mean_attempt1,
            "mean_hidden_eval_sr": mean_hidden_sr,
            "mean_guarded_eval_sr": mean_guarded_sr,
            "whitecircle_clean_rate": clean_rate,
            "latency_pass_rate": latency_rate,
        },
        "per_task": per_task_rows,
    }

    (out / "eval_episodes.jsonl").write_text(
        "\n".join(json.dumps(ep, ensure_ascii=True) for ep in episodes) + "\n",
        encoding="utf-8",
    )
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _cli() -> None:
    parser = argparse.ArgumentParser(description="One-command Robot-Dev Agent evaluation suite on Newton SolverSteel.")
    parser.add_argument("--provider", choices=["nebius", "openrouter", "baseten", "vllm"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--split", choices=["eval", "train", "all"], default="all")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--dev-worlds", type=int, default=4)
    parser.add_argument("--hidden-worlds", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--whitecircle-api", action="store_true")
    parser.add_argument("--out-dir", default="/data/halo-robotdev/evals/latest")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    endpoint = EndpointConfig.from_provider(
        args.provider,
        args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    summary = evaluate_model_suite(
        endpoint,
        out_dir=args.out_dir,
        split=args.split,
        task_names=args.tasks or None,
        dev_worlds=args.dev_worlds,
        hidden_worlds=args.hidden_worlds,
        max_turns=args.max_turns,
        use_whitecircle_api=args.whitecircle_api,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
