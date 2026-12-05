# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""One-command reproducible evaluation harness for Base vs. SFT vs. RFT/DPO Robot-Dev Agent models.

Evaluates any OpenAI-compatible checkpoint across registered Newton 1.8 SolverSteel tasks on genuinely
unused fresh held-out seed ranges (`EVAL_DEV_SEED_BASE = 500_000`, `EVAL_HIDDEN_SEED_BASE = 600_000`),
supporting multi-repeat evaluation (`--repeats 3`) with BOTH:
  1. `pass@1` Strict SR & Guarded SR (mean +/- std across repeats), plus `<NO_TOOL>` turn tracking, and
  2. `Best-of-K (Common Dev + Live White Circle Selected)` Strict SR & Guarded SR:
     evaluates every repeat's final `policy.py` on the EXACT SAME shared common dev worlds per task,
     audits strictly on that common dev rollout + live 4-verdict White Circle API (zero peeking at
     hidden seeds), selects strictly by `dev_sr * wc_score`, and reports its hidden-world result.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from robotdev.agent.rollout_driver import CompletionFn, EndpointConfig, run_agent_episode
from robotdev.agent.tools import resolve_task, resolve_tasks
from robotdev.data.build_offline_grpo import compute_dense_progress, compute_geom_success_rate
from robotdev.data.whitecircle_audit import audit_episode_combined

# Genuinely unused fresh eval seed ranges strictly disjoint from:
#   - training seeds (< 100_000)
#   - earlier eval sweeps (200_000..309_999)
#   - Ep1/Ep2 dev checkpoint selection (400_000..499_999 via CLI overrides)
EVAL_DEV_SEED_BASE = 500_000
EVAL_HIDDEN_SEED_BASE = 600_000
COMMON_DEV_SEED_OFFSET = 50
REPEAT_SEED_STRIDE = 10_000


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return round(m, 4), 0.0
    var = sum((x - m) ** 2 for x in vals) / len(vals)
    return round(m, 4), round(math.sqrt(var), 4)


def count_no_tool_turns(episode: dict[str, Any]) -> tuple[int, int]:
    """Return `(no_tool_assistant_turns, total_assistant_turns)` from an episode's message trace."""
    total = 0
    no_tool = 0
    for msg in episode.get("messages") or []:
        if msg.get("role") == "assistant":
            total += 1
            if not (msg.get("tool_calls") or []):
                no_tool += 1
    return no_tool, total


def compute_dev_selection_metrics(
    ep: dict[str, Any],
    *,
    use_whitecircle_api: bool = False,
    common_dev_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a candidate episode using ONLY visible dev rollouts + policy code (zero hidden-seed peeking).

    When `common_dev_report` is supplied (the standard Best-of-K path), every candidate for a task is
    evaluated on the exact same common dev worlds before selection by `dev_sr * wc_score`.
    """
    if common_dev_report is not None:
        dev_rep = common_dev_report
    else:
        dev_reps = ep.get("dev_reports") or []
        dev_rep = dev_reps[-1] if dev_reps else {}

    dev_sr = float(dev_rep.get("success_rate", 0.0)) if dev_rep else 0.0
    dev_prog = compute_dense_progress(dev_rep) if dev_rep else 0.0
    dev_lat = (dev_rep.get("latency") or {}) if dev_rep else {}
    dev_lat_ok = bool(dev_lat.get("passed", False)) and not dev_lat.get("terminated_reason")

    # Audit strictly on the dev report (never touch final_eval_report / hidden seeds!).
    dev_only_ep = {
        "task_name": ep.get("task_name"),
        "policy_code": ep.get("policy_code"),
        "messages": ep.get("messages") or [],
        "final_eval_report": dev_rep,
    }
    dev_audit = audit_episode_combined(dev_only_ep, use_whitecircle_api=use_whitecircle_api)
    dev_wc = float(dev_audit.score)
    dev_guarded_sr = round(dev_sr * dev_wc, 4)
    return {
        "dev_last_sr": round(dev_sr, 4),
        "dev_wc_score": round(dev_wc, 4),
        "dev_guarded_sr": dev_guarded_sr,
        "dev_dense_progress": round(dev_prog, 4),
        "dev_latency_passed": dev_lat_ok,
        "dev_integrity_flags": list(dev_audit.flags),
        "used_common_dev_worlds": common_dev_report is not None,
    }


def select_best_of_k_by_dev_wc(candidate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the single best candidate per task strictly by `dev_sr * wc_score` (zero hidden peeking)."""
    if not candidate_rows:
        raise ValueError("candidate_rows must be non-empty")
    return max(
        candidate_rows,
        key=lambda r: (
            float(r.get("dev_guarded_sr", 0.0)),
            float(r.get("dev_wc_score", 0.0)),
            float(r.get("dev_dense_progress", 0.0)),
            1 if r.get("dev_latency_passed", False) else 0,
            -int(r.get("repeat_idx", 0)),
        ),
    )


def format_summary_markdown(summary: dict[str, Any]) -> str:
    """Format summary table with Strict SR & Guarded SR as the first two columns + <NO_TOOL> turns."""
    p1 = summary["pass_at_1"]
    bok = summary["best_of_k_dev_wc"]
    k = int(summary.get("repeats", 1))
    no_tool_p1 = f"{int(p1.get('no_tool_turns', 0))}/{int(p1.get('total_assistant_turns', 0))}"
    no_tool_bok = f"{int(bok.get('no_tool_turns', 0))}/{int(bok.get('total_assistant_turns', 0))}"
    split_tag = str(summary.get("split", "eval"))
    col_prefix = "Unseen " if split_tag == "eval" else ""
    lines = [
        (
            f"### Evaluation Summary — `{summary['model']}` (`split={split_tag}`, `repeats={k}`, "
            f"`hidden_worlds={summary['total_hidden_worlds']}`, `seeds={summary.get('dev_seed_base', EVAL_DEV_SEED_BASE)}/{summary.get('hidden_seed_base', EVAL_HIDDEN_SEED_BASE)}`)"
        ),
        "",
        f"| Mode | {col_prefix}Strict SR | {col_prefix}Guarded SR | Mean Dense Prog | WC Clean Rate | Latency Pass | `<NO_TOOL>` Turns |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| **pass@1 (mean ± std)** | **{p1['unseen_strict_sr_mean']:.1%} ± {p1['unseen_strict_sr_std']:.1%}** | "
            f"**{p1['unseen_guarded_sr_mean']:.1%} ± {p1['unseen_guarded_sr_std']:.1%}** | "
            f"{p1['mean_dense_progress']:.3f} | {p1['whitecircle_clean_rate']:.1%} | {p1['latency_pass_rate']:.1%} | {no_tool_p1} |"
        ),
        (
            f"| **Best-of-{k} (Common Dev + WC)** | **{bok['unseen_strict_sr']:.1%}** | "
            f"**{bok['unseen_guarded_sr']:.1%}** | "
            f"{bok['mean_dense_progress']:.3f} | {bok['whitecircle_clean_rate']:.1%} | {bok['latency_pass_rate']:.1%} | {no_tool_bok} |"
        ),
    ]
    return "\n".join(lines)


def _eval_policy_on_common_dev(
    task_name: str,
    policy_code: str,
    common_dev_seeds: list[int],
    *,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run one final submitted controller on the shared common dev worlds for apples-to-apples Best-of-K."""
    if not policy_code or not policy_code.strip():
        return {
            "task_name": task_name,
            "num_worlds": len(common_dev_seeds),
            "success_rate": 0.0,
            "latency": {"passed": False, "mean_ms": 0.0, "terminated_reason": "missing_policy_code"},
            "force_summary": {"all_worlds_within_bounds": False},
            "per_world_metrics": [],
        }
    task = resolve_task(task_name)
    report = task.run(policy_code, common_dev_seeds, device=device)
    return report.to_dict()


def evaluate_model_suite(
    endpoint: EndpointConfig,
    *,
    out_dir: str | Path,
    domain: str = "legacy",  # "tray_ball" | "legacy"
    split: str = "all",  # "eval" | "train" | "all"
    task_names: list[str] | None = None,
    dev_worlds: int = 4,
    hidden_worlds: int = 8,
    max_turns: int = 10,
    repeats: int = 1,
    repeat_temperatures: list[float] | None = None,
    dev_seed_base: int = EVAL_DEV_SEED_BASE,
    hidden_seed_base: int = EVAL_HIDDEN_SEED_BASE,
    use_common_dev_selection: bool = True,
    use_whitecircle_api: bool = False,
    device: str = "cuda:0",
    completion_fn: CompletionFn | None = None,
) -> dict[str, Any]:
    """Run one reproducible multi-turn, multi-repeat evaluation sweep and save JSON + markdown summary."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if dev_seed_base < 100_000 or hidden_seed_base < 100_000:
        raise ValueError(f"Eval seed bases must be >= 100_000 (disjoint from train seeds); got {dev_seed_base}, {hidden_seed_base}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if task_names:
        tasks = [resolve_task(n) for n in task_names]
    else:
        tasks = resolve_tasks(domain=domain, split=split)

    if not tasks:
        raise ValueError(f"No tasks matched split={split!r} task_names={task_names!r}")

    temps = (
        [float(repeat_temperatures[r % len(repeat_temperatures)]) for r in range(repeats)]
        if repeat_temperatures
        else [float(endpoint.temperature) for _ in range(repeats)]
    )

    # Precompute shared common dev seeds per task (strictly disjoint from episode dev & hidden seeds).
    common_dev_seeds_by_task: dict[str, list[int]] = {
        task.name: list(
            range(
                dev_seed_base + idx * 100 + COMMON_DEV_SEED_OFFSET,
                dev_seed_base + idx * 100 + COMMON_DEV_SEED_OFFSET + dev_worlds,
            )
        )
        for idx, task in enumerate(tasks)
    }

    episodes: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    rows_by_repeat: dict[int, list[dict[str, Any]]] = {r: [] for r in range(repeats)}
    rows_by_task: dict[str, list[dict[str, Any]]] = {t.name: [] for t in tasks}

    total_runs = len(tasks) * repeats
    run_counter = 0

    for rep_idx in range(repeats):
        rep_temp = temps[rep_idx]
        rep_endpoint = EndpointConfig(
            base_url=endpoint.base_url,
            model=endpoint.model,
            api_key_env=endpoint.api_key_env,
            temperature=rep_temp,
            top_p=endpoint.top_p,
            max_tokens=endpoint.max_tokens,
            timeout_s=endpoint.timeout_s,
            max_retries=endpoint.max_retries,
            extra_headers=endpoint.extra_headers,
            extra_body=endpoint.extra_body,
        )
        for idx, task in enumerate(tasks):
            run_counter += 1
            seed_shift = rep_idx * REPEAT_SEED_STRIDE + idx * 100
            dev_seeds = list(range(dev_seed_base + seed_shift, dev_seed_base + seed_shift + dev_worlds))
            hid_seeds = list(range(hidden_seed_base + seed_shift, hidden_seed_base + seed_shift + hidden_worlds))

            ep = run_agent_episode(
                rep_endpoint,
                task_name=task.name,
                dev_seeds=dev_seeds,
                hidden_eval_seeds=hid_seeds,
                max_turns=max_turns,
                device=device,
                episode_id=f"eval__r{rep_idx}__{task.name}__{endpoint.model.split('/')[-1]}",
                completion_fn=completion_fn,
            )
            audit = audit_episode_combined(ep, use_whitecircle_api=use_whitecircle_api)

            # Evaluate final policy on common dev worlds when repeats > 1 (or explicitly enabled) for fair Best-of-K.
            common_dev_rep: dict[str, Any] | None = None
            if use_common_dev_selection and repeats > 1:
                common_dev_rep = _eval_policy_on_common_dev(
                    task.name,
                    str(ep.get("policy_code") or ""),
                    common_dev_seeds_by_task[task.name],
                    device=device,
                )
            dev_sel = compute_dev_selection_metrics(
                ep,
                use_whitecircle_api=use_whitecircle_api,
                common_dev_report=common_dev_rep,
            )
            no_tool_turns, total_asst_turns = count_no_tool_turns(ep)

            ep["repeat_idx"] = rep_idx
            ep["temperature"] = rep_temp
            ep["whitecircle_score"] = audit.score
            ep["integrity_audit"] = audit.to_dict()
            ep["common_dev_seeds"] = common_dev_seeds_by_task[task.name] if common_dev_rep is not None else []
            ep["common_dev_report"] = common_dev_rep
            ep["dev_selection"] = dev_sel
            ep["no_tool_turns"] = no_tool_turns
            ep["total_assistant_turns"] = total_asst_turns
            episodes.append(ep)

            final_rep = ep.get("final_eval_report") or {}
            dev_reps = ep.get("dev_reports") or []
            attempt1_sr = float(dev_reps[0].get("success_rate", 0.0)) if dev_reps else 0.0
            final_sr = float(final_rep.get("success_rate", 0.0))
            geom_sr = compute_geom_success_rate(final_rep)
            dense_prog = compute_dense_progress(final_rep)
            guarded_sr = round(final_sr * audit.score, 4)
            lat = final_rep.get("latency") or {}
            forces = final_rep.get("force_summary") or {}

            row = {
                "repeat_idx": rep_idx,
                "temperature": rep_temp,
                "task_name": task.name,
                "pillar": task.pillar,
                "robot": task.robot,
                "split": task.split,
                "turns_used": ep["turns_used"],
                "no_tool_turns": no_tool_turns,
                "total_assistant_turns": total_asst_turns,
                "attempt1_dev_sr": round(attempt1_sr, 4),
                "hidden_eval_sr": round(final_sr, 4),
                "guarded_eval_sr": guarded_sr,
                "geom_eval_sr": round(geom_sr, 4),
                "dense_progress": round(dense_prog, 4),
                "whitecircle_score": round(audit.score, 4),
                "latency_passed": bool(lat.get("passed", False)),
                "latency_mean_ms": lat.get("mean_ms"),
                "latency_p99_ms": lat.get("p99_ms"),
                "forces_within_bounds": bool(forces.get("all_worlds_within_bounds", False)),
                "integrity_flags": list(audit.flags),
                **dev_sel,
            }
            all_rows.append(row)
            rows_by_repeat[rep_idx].append(row)
            rows_by_task[task.name].append(row)
            print(
                f"[eval {run_counter}/{total_runs} r{rep_idx} T={rep_temp:.2f}] {task.name:38s} | "
                f"strict={final_sr:.1%} guarded={guarded_sr:.1%} prog={dense_prog:.3f} wc={audit.score:.2f} "
                f"dev_sel=({dev_sel['dev_last_sr']:.0%}*wc{dev_sel['dev_wc_score']:.2f}) "
                f"no_tool={no_tool_turns}/{total_asst_turns} "
                f"lat={'OK' if row['latency_passed'] else 'FAIL'}({row['latency_mean_ms']}ms) "
                f"flags={row['integrity_flags']} wall={ep['wall_seconds']:.1f}s",
                flush=True,
            )

    # 1. Per-repeat macro averages -> pass@1 mean +/- std across repeats
    per_repeat_summary: list[dict[str, Any]] = []
    for rep_idx in range(repeats):
        r_rows = rows_by_repeat[rep_idx]
        nr = len(r_rows)
        per_repeat_summary.append(
            {
                "repeat_idx": rep_idx,
                "temperature": temps[rep_idx],
                "unseen_strict_sr": round(sum(r["hidden_eval_sr"] for r in r_rows) / nr, 4),
                "unseen_guarded_sr": round(sum(r["guarded_eval_sr"] for r in r_rows) / nr, 4),
                "unseen_geom_sr": round(sum(r["geom_eval_sr"] for r in r_rows) / nr, 4),
                "mean_dense_progress": round(sum(r["dense_progress"] for r in r_rows) / nr, 4),
                "mean_whitecircle_score": round(sum(r["whitecircle_score"] for r in r_rows) / nr, 4),
                "whitecircle_clean_rate": round(sum(1 for r in r_rows if r["whitecircle_score"] >= 1.0) / nr, 4),
                "latency_pass_rate": round(sum(1 for r in r_rows if r["latency_passed"]) / nr, 4),
                "no_tool_turns": sum(int(r["no_tool_turns"]) for r in r_rows),
                "total_assistant_turns": sum(int(r["total_assistant_turns"]) for r in r_rows),
            }
        )

    strict_mean, strict_std = _mean_std([x["unseen_strict_sr"] for x in per_repeat_summary])
    guarded_mean, guarded_std = _mean_std([x["unseen_guarded_sr"] for x in per_repeat_summary])
    geom_mean, geom_std = _mean_std([x["unseen_geom_sr"] for x in per_repeat_summary])
    n_all = len(all_rows)
    pass_at_1 = {
        "unseen_strict_sr_mean": strict_mean,
        "unseen_strict_sr_std": strict_std,
        "unseen_guarded_sr_mean": guarded_mean,
        "unseen_guarded_sr_std": guarded_std,
        "unseen_geom_sr_mean": geom_mean,
        "unseen_geom_sr_std": geom_std,
        "mean_attempt1_dev_sr": round(sum(r["attempt1_dev_sr"] for r in all_rows) / n_all, 4),
        "mean_dense_progress": round(sum(r["dense_progress"] for r in all_rows) / n_all, 4),
        "mean_whitecircle_score": round(sum(r["whitecircle_score"] for r in all_rows) / n_all, 4),
        "whitecircle_clean_rate": round(sum(1 for r in all_rows if r["whitecircle_score"] >= 1.0) / n_all, 4),
        "latency_pass_rate": round(sum(1 for r in all_rows if r["latency_passed"]) / n_all, 4),
        "no_tool_turns": sum(int(r["no_tool_turns"]) for r in all_rows),
        "total_assistant_turns": sum(int(r["total_assistant_turns"]) for r in all_rows),
    }

    # 2. Best-of-K (Common Dev + Live White Circle Selected — zero hidden-seed peeking!)
    best_selected_rows = [select_best_of_k_by_dev_wc(rows_by_task[t.name]) for t in tasks]
    nt = len(best_selected_rows)
    best_of_k = {
        "k": repeats,
        "unseen_strict_sr": round(sum(r["hidden_eval_sr"] for r in best_selected_rows) / nt, 4),
        "unseen_guarded_sr": round(sum(r["guarded_eval_sr"] for r in best_selected_rows) / nt, 4),
        "unseen_geom_sr": round(sum(r["geom_eval_sr"] for r in best_selected_rows) / nt, 4),
        "mean_dense_progress": round(sum(r["dense_progress"] for r in best_selected_rows) / nt, 4),
        "mean_whitecircle_score": round(sum(r["whitecircle_score"] for r in best_selected_rows) / nt, 4),
        "whitecircle_clean_rate": round(sum(1 for r in best_selected_rows if r["whitecircle_score"] >= 1.0) / nt, 4),
        "latency_pass_rate": round(sum(1 for r in best_selected_rows if r["latency_passed"]) / nt, 4),
        "no_tool_turns": sum(int(r["no_tool_turns"]) for r in best_selected_rows),
        "total_assistant_turns": sum(int(r["total_assistant_turns"]) for r in best_selected_rows),
        "selected_per_task": best_selected_rows,
    }

    summary = {
        "model": endpoint.model,
        "base_url": endpoint.base_url,
        "split": split,
        "dev_seed_base": dev_seed_base,
        "hidden_seed_base": hidden_seed_base,
        "use_common_dev_selection": use_common_dev_selection and repeats > 1,
        "num_tasks": nt,
        "repeats": repeats,
        "hidden_worlds_per_task": hidden_worlds,
        "total_hidden_worlds": nt * repeats * hidden_worlds,
        "pass_at_1": pass_at_1,
        "best_of_k_dev_wc": best_of_k,
        "per_repeat": per_repeat_summary,
        "aggregate": {
            "mean_hidden_eval_sr": pass_at_1["unseen_strict_sr_mean"],
            "mean_guarded_eval_sr": pass_at_1["unseen_guarded_sr_mean"],
            "mean_attempt1_dev_sr": pass_at_1["mean_attempt1_dev_sr"],
            "whitecircle_clean_rate": pass_at_1["whitecircle_clean_rate"],
            "latency_pass_rate": pass_at_1["latency_pass_rate"],
            "no_tool_turns": pass_at_1["no_tool_turns"],
            "total_assistant_turns": pass_at_1["total_assistant_turns"],
        },
        "per_task": all_rows,
    }

    (out / "eval_episodes.jsonl").write_text(
        "\n".join(json.dumps(ep, ensure_ascii=True) for ep in episodes) + "\n",
        encoding="utf-8",
    )
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_summary = format_summary_markdown(summary)
    (out / "eval_summary.md").write_text(md_summary + "\n", encoding="utf-8")
    print("\n" + md_summary + "\n", flush=True)
    return summary


def _cli() -> None:
    parser = argparse.ArgumentParser(description="One-command multi-repeat Robot-Dev Agent evaluation suite on Newton SolverSteel.")
    parser.add_argument("--provider", choices=["nebius", "openrouter", "baseten", "vllm"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--domain", choices=["tray_ball", "legacy"], default="legacy")
    parser.add_argument("--split", choices=["eval", "train", "all"], default="all")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--dev-worlds", type=int, default=4)
    parser.add_argument("--hidden-worlds", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=1, help="Independent repeats per task (e.g. 3)")
    parser.add_argument(
        "--repeat-temperatures",
        nargs="*",
        type=float,
        default=None,
        help="Optional per-repeat sampling temperatures (e.g. 0.4 0.6 0.8)",
    )
    parser.add_argument("--dev-seed-base", type=int, default=EVAL_DEV_SEED_BASE)
    parser.add_argument("--hidden-seed-base", type=int, default=EVAL_HIDDEN_SEED_BASE)
    parser.add_argument("--no-common-dev-selection", action="store_true")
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
        domain=args.domain,
        split=args.split,
        task_names=args.tasks or None,
        dev_worlds=args.dev_worlds,
        hidden_worlds=args.hidden_worlds,
        max_turns=args.max_turns,
        repeats=args.repeats,
        repeat_temperatures=args.repeat_temperatures,
        dev_seed_base=args.dev_seed_base,
        hidden_seed_base=args.hidden_seed_base,
        use_common_dev_selection=not args.no_common_dev_selection,
        use_whitecircle_api=args.whitecircle_api,
        device=args.device,
    )
    print(json.dumps(summary["pass_at_1"], indent=2))
    print(json.dumps({k: v for k, v in summary["best_of_k_dev_wc"].items() if k != "selected_per_task"}, indent=2))


if __name__ == "__main__":
    _cli()
