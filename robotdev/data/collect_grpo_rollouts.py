# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Prefix-branching multi-turn rollout collector for Halo 1.3.0 Iterative Offline GRPO.

Samples G=4..8 candidate completions from shared intermediate decision points:
  1. Turn 2 (Coding): shared deterministic post-`inspect_task` prefix.
  2. Turn 3-4 (Debugging): shared post-failed-`run_rollouts` failure-trace prefix.

This produces dense, non-degenerate group-relative advantages directly on policy authoring
and physics-trace debugging turns, rather than collapsing to Turn 1 (`inspect_task`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
from typing import Any

from robotdev.agent.rollout_driver import (
    CompletionFn,
    EndpointConfig,
    build_inspect_task_prefix,
    run_agent_episode,
)
from robotdev.agent.tools import resolve_task, resolve_tasks
from robotdev.data.build_offline_grpo import (
    build_turn_expanded_offline_grpo_rows,
    canonicalize_message_tool_call_ids,
    load_episodes_jsonl,
    summarize_grpo_turn_depths,
    write_jsonl,
)
from robotdev.data.generate_sft import TRAIN_DEV_SEED_BASE, TRAIN_VERIFY_SEED_BASE, _load_existing_ids
from robotdev.data.whitecircle_audit import audit_episode_combined


def extract_failed_rollout_branch_point(episode: dict[str, Any]) -> dict[str, Any] | None:
    """Find the first `run_rollouts` tool response with `success_rate < 1.0` to branch debugging rollouts from.

    Returns `{prefix, policy_code, dev_reports, start_turn_idx, dev_success_rate}` or `None` if no
    actionable failed rollout prefix exists before `max_turns`.
    """
    messages = canonicalize_message_tool_call_ids(episode.get("messages") or [])
    active_policy: str | None = None
    dev_reports: list[dict[str, Any]] = []
    asst_turns_seen = 0
    pending_policy_by_call_id: dict[str, str] = {}

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            asst_turns_seen += 1
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") == "write_policy":
                    try:
                        parsed = json.loads(fn.get("arguments") or "{}")
                        if isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
                            pending_policy_by_call_id[str(tc.get("id") or "")] = parsed["code"]
                    except json.JSONDecodeError:
                        pass
        elif role == "tool":
            name = msg.get("name")
            tid = str(msg.get("tool_call_id") or "")
            content = msg.get("content") or ""
            if name == "write_policy":
                try:
                    out = json.loads(content)
                    if out.get("status") == "ok" and tid in pending_policy_by_call_id:
                        active_policy = pending_policy_by_call_id[tid]
                except json.JSONDecodeError:
                    pass
            elif name == "run_rollouts":
                try:
                    rep = json.loads(content)
                except json.JSONDecodeError:
                    continue
                if isinstance(rep, dict) and "success_rate" in rep:
                    dev_reports.append(rep)
                    dev_sr = float(rep.get("success_rate", 0.0))
                    if dev_sr < 1.0 and active_policy:
                        return {
                            "prefix": messages[: idx + 1],
                            "policy_code": active_policy,
                            "dev_reports": list(dev_reports),
                            "start_turn_idx": asst_turns_seen,
                            "dev_success_rate": dev_sr,
                        }
    return None


def collect_branched_grpo_rollouts(
    endpoint: EndpointConfig,
    *,
    out_dir: str | Path,
    domain: str = "legacy",
    task_names: list[str] | None = None,
    group_size: int = 6,
    seed_batches_per_task: int = 1,
    debug_branches_per_batch: int = 2,
    dev_worlds: int = 4,
    verify_worlds: int = 8,
    max_turns: int = 10,
    seed_offset: int = 500,
    use_whitecircle_api: bool = False,
    device: str = "cuda:0",
    workers: int = 1,
    completion_fn: CompletionFn | None = None,
) -> dict[str, Any]:
    """Collect prefix-branched on-policy rollouts on train tasks and export Halo Offline GRPO JSONLs."""
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2 for GRPO, got {group_size}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw_grpo_episodes.jsonl"
    grpo_u_path = out / "robotdev_offline_grpo_unguarded.jsonl"
    grpo_wc_path = out / "robotdev_offline_grpo_whitecircle.jsonl"
    summary_path = out / "grpo_collection_summary.json"

    if task_names:
        tasks = [resolve_task(n) for n in task_names]
        eval_leaks = [t.name for t in tasks if t.split != "train"]
        if eval_leaks:
            raise ValueError(f"Refusing to collect GRPO rollouts on non-train task(s): {eval_leaks}")
    else:
        tasks = resolve_tasks(domain=domain, split="train")

    existing_ids = _load_existing_ids(raw_path)
    model_slug = endpoint.model.split("/")[-1].replace(":", "_")
    newly_generated = 0
    gpu_lock = threading.Lock()
    write_lock = threading.Lock()

    def _record(ep: dict[str, Any]) -> None:
        nonlocal newly_generated
        audit = audit_episode_combined(ep, use_whitecircle_api=use_whitecircle_api)
        ep["whitecircle_score"] = audit.score
        ep["integrity_audit"] = audit.to_dict()
        with write_lock:
            with raw_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ep, ensure_ascii=True) + "\n")
            existing_ids.add(ep["episode_id"])
            newly_generated += 1
            sr = float((ep.get("final_eval_report") or {}).get("success_rate", 0.0))
            btype = (ep.get("branch_metadata") or {}).get("branch_type", "root")
            print(
                f"[{ep['episode_id']}] ({btype}) turns={ep['turns_used']} verify_sr={sr:.2%} "
                f"wc={audit.score:.2f} flags={list(audit.flags)} wall={ep['wall_seconds']:.1f}s",
                flush=True,
            )

    def _run_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not jobs:
            return []
        results: list[dict[str, Any]] = []
        max_w = max(1, int(workers))
        if max_w == 1:
            for kwargs in jobs:
                ep = run_agent_episode(endpoint, **kwargs)
                _record(ep)
                results.append(ep)
            return results
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = [pool.submit(run_agent_episode, endpoint, gpu_lock=gpu_lock, **kwargs) for kwargs in jobs]
            for fut in as_completed(futs):
                ep = fut.result()
                _record(ep)
                results.append(ep)
        return results

    for t_idx, task in enumerate(tasks):
        for batch_idx in range(seed_batches_per_task):
            dev_start = TRAIN_DEV_SEED_BASE + t_idx * 1000 + (seed_offset + batch_idx) * 20
            ver_start = TRAIN_VERIFY_SEED_BASE + t_idx * 1000 + (seed_offset + batch_idx) * 20
            dev_seeds = list(range(dev_start, dev_start + dev_worlds))
            ver_seeds = list(range(ver_start, ver_start + verify_worlds))

            # Stage 1: Branch G completions from the exact shared post-inspect_task prefix (Turn 2 coding).
            inspect_prefix = build_inspect_task_prefix(
                task.name,
                dev_seeds=dev_seeds,
                hidden_eval_seeds=ver_seeds,
                max_turns=max_turns,
                device=device,
            )
            turn2_jobs: list[dict[str, Any]] = []
            for g in range(group_size):
                ep_id = f"{task.name}__{model_slug}__b{batch_idx:02d}__t2_g{g:02d}"
                if ep_id in existing_ids:
                    continue
                turn2_jobs.append(
                    {
                        "task_name": task.name,
                        "dev_seeds": dev_seeds,
                        "hidden_eval_seeds": ver_seeds,
                        "max_turns": max_turns,
                        "device": device,
                        "episode_id": ep_id,
                        "completion_fn": completion_fn,
                        "initial_messages": inspect_prefix,
                        "start_turn_idx": 1,
                        "branch_metadata": {
                            "branch_type": "turn2_coding",
                            "branch_id": f"{task.name}__b{batch_idx:02d}__t2",
                            "branch_start_msg_idx": len(inspect_prefix),
                            "group_index": g,
                        },
                    }
                )
            turn2_episodes = _run_jobs(turn2_jobs)

            # Reload any previously saved Turn-2 episodes for this batch so Stage 2 resumes cleanly too.
            if len(turn2_episodes) < group_size and raw_path.exists():
                batch_prefix = f"{task.name}__{model_slug}__b{batch_idx:02d}__t2_g"
                all_so_far = load_episodes_jsonl([raw_path])
                turn2_episodes = [e for e in all_so_far if str(e.get("episode_id", "")).startswith(batch_prefix)]

            # Stage 2: Extract up to `debug_branches_per_batch` failed run_rollouts prefixes and branch G debuggers.
            debug_candidates: list[tuple[str, dict[str, Any]]] = []
            seen_prefix_hashes: set[str] = set()
            if debug_branches_per_batch > 0:
                for ep in turn2_episodes:
                    bp = extract_failed_rollout_branch_point(ep)
                    if bp is None or bp["start_turn_idx"] >= max_turns:
                        continue
                    p_sig = json.dumps(bp["prefix"], sort_keys=True, ensure_ascii=True)
                    if p_sig in seen_prefix_hashes:
                        continue
                    seen_prefix_hashes.add(p_sig)
                    debug_candidates.append((str(ep["episode_id"]), bp))
                    if len(debug_candidates) >= debug_branches_per_batch:
                        break

            debug_jobs: list[dict[str, Any]] = []
            for d_idx, (parent_id, bp) in enumerate(debug_candidates):
                for g in range(group_size):
                    ep_id = f"{task.name}__{model_slug}__b{batch_idx:02d}__dbg{d_idx:02d}_g{g:02d}"
                    if ep_id in existing_ids:
                        continue
                    debug_jobs.append(
                        {
                            "task_name": task.name,
                            "dev_seeds": dev_seeds,
                            "hidden_eval_seeds": ver_seeds,
                            "max_turns": max_turns,
                            "device": device,
                            "episode_id": ep_id,
                            "completion_fn": completion_fn,
                            "initial_messages": bp["prefix"],
                            "initial_policy_code": bp["policy_code"],
                            "initial_dev_reports": bp["dev_reports"],
                            "start_turn_idx": bp["start_turn_idx"],
                            "branch_metadata": {
                                "branch_type": "turn3plus_debug",
                                "parent_episode_id": parent_id,
                                "branch_id": f"{task.name}__b{batch_idx:02d}__dbg{d_idx:02d}",
                                "branch_start_msg_idx": len(bp["prefix"]),
                                "parent_dev_sr": bp["dev_success_rate"],
                                "group_index": g,
                            },
                        }
                    )
            _run_jobs(debug_jobs)

    all_episodes = load_episodes_jsonl([raw_path]) if raw_path.exists() else []
    grpo_u_rows = build_turn_expanded_offline_grpo_rows(all_episodes, use_whitecircle_guard=False, min_group_size=2)
    grpo_wc_rows = build_turn_expanded_offline_grpo_rows(all_episodes, use_whitecircle_guard=True, min_group_size=2)
    write_jsonl(grpo_u_rows, grpo_u_path)
    write_jsonl(grpo_wc_rows, grpo_wc_path)

    summary = {
        "out_dir": str(out),
        "model": endpoint.model,
        "base_url": endpoint.base_url,
        "group_size": group_size,
        "newly_generated": newly_generated,
        "total_raw_episodes": len(all_episodes),
        "grpo_unguarded_groups": len(grpo_u_rows),
        "grpo_unguarded_turn_depths": summarize_grpo_turn_depths(grpo_u_rows),
        "grpo_whitecircle_groups": len(grpo_wc_rows),
        "grpo_whitecircle_turn_depths": summarize_grpo_turn_depths(grpo_wc_rows),
        "artifacts": {
            "raw_episodes": str(raw_path),
            "grpo_unguarded_jsonl": str(grpo_u_path),
            "grpo_whitecircle_jsonl": str(grpo_wc_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Collect prefix-branched multi-turn Offline GRPO rollouts.")
    parser.add_argument("--provider", default="vllm", choices=["nebius", "openrouter", "baseten", "vllm"])
    parser.add_argument("--model", required=True, help="Served model ID (e.g. SFT checkpoint served on vLLM)")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--out-dir", required=True, help="Output directory outside git repo")
    parser.add_argument("--domain", choices=["tray_ball", "legacy"], default="legacy")
    parser.add_argument("--tasks", nargs="*", default=None, help="Train task subset (default: all 12 train tasks)")
    parser.add_argument("--group-size", type=int, default=6, help="Completions sampled per shared prefix (G=4..8)")
    parser.add_argument("--seed-batches-per-task", type=int, default=1)
    parser.add_argument("--debug-branches-per-batch", type=int, default=2)
    parser.add_argument("--dev-worlds", type=int, default=4)
    parser.add_argument("--verify-worlds", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--seed-offset", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent episode workers (with gpu_lock around sim)")
    parser.add_argument("--whitecircle-api", action="store_true")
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
    summary = collect_branched_grpo_rollouts(
        endpoint,
        out_dir=args.out_dir,
        domain=args.domain,
        task_names=args.tasks,
        group_size=args.group_size,
        seed_batches_per_task=args.seed_batches_per_task,
        debug_branches_per_batch=args.debug_branches_per_batch,
        dev_worlds=args.dev_worlds,
        verify_worlds=args.verify_worlds,
        max_turns=args.max_turns,
        seed_offset=args.seed_offset,
        use_whitecircle_api=args.whitecircle_api,
        device=args.device,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
