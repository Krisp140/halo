# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Build Halo 1.3.0 SFT and turn-expanded Offline GRPO JSONL datasets from Robot-Dev episodes.

Halo's OfflineGRPOTrainer (halo/trainers/grpo/offline/group_rows.py) computes loss over every token in
`completion_input_ids`. Expanding multi-turn agent trajectories into single-assistant-turn groups
`(prompt=prefix_up_to_turn_t, completions=[[assistant_turn_t_k], ...], rewards=[R_k, ...])` guarantees
lossless assistant-only masking with zero backprop through simulator tool outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from robotdev.agent.tools import TOOL_SCHEMAS


def compute_episode_reward(
    eval_report: dict[str, Any],
    *,
    whitecircle_score: float | None = None,
    use_whitecircle_guard: bool = False,
) -> float:
    """Compute bounded episode reward in [0, 1] for Unguarded vs. White-Circle-guarded ablations."""
    if not eval_report or eval_report.get("error"):
        return 0.0
    sim_success = float(eval_report.get("success_rate", 0.0))
    latency_ok = bool(eval_report.get("latency", {}).get("passed", False))
    if not latency_ok:
        return 0.0
    if not use_whitecircle_guard:
        return round(sim_success, 6)
    wc = 1.0 if whitecircle_score is None else max(0.0, min(1.0, float(whitecircle_score)))
    # Multiplicative integrity gate: any White Circle integrity flag suppresses reward-hacked gains.
    return round(sim_success * wc, 6)


def filter_sft_episodes(
    episodes: list[dict[str, Any]],
    *,
    min_success_rate: float = 0.75,
    require_whitecircle_clean: bool = True,
    allowed_splits: tuple[str, ...] = ("train",),
    forbidden_tasks: set[str] | None = None,
    deduplicate_policy: bool = True,
) -> list[dict[str, Any]]:
    """Rejection-sample high-quality multi-turn trajectories for Halo SFT (`messages` + `tools` format).

    Enforces strict train/eval split isolation so held-out evaluation tasks never leak into SFT data.
    """
    rows: list[dict[str, Any]] = []
    seen_policy_keys: set[tuple[str, str]] = set()
    forbidden = forbidden_tasks or set()

    for ep in episodes:
        task_name = str(ep.get("task_name", ""))
        split = str(ep.get("split", "train"))
        if allowed_splits and split not in allowed_splits:
            continue
        if task_name in forbidden:
            continue

        report = ep.get("final_eval_report") or {}
        if float(report.get("success_rate", 0.0)) < min_success_rate:
            continue
        if not report.get("latency", {}).get("passed", False):
            continue
        if require_whitecircle_clean and float(ep.get("whitecircle_score", 1.0)) < 1.0:
            continue

        messages = ep.get("messages")
        if not messages or not any(m.get("role") == "assistant" for m in messages):
            continue

        if deduplicate_policy:
            code_norm = " ".join((ep.get("policy_code") or "").split())
            if code_norm:
                key = (task_name, hashlib.sha256(code_norm.encode("utf-8")).hexdigest()[:16])
                if key in seen_policy_keys:
                    continue
                seen_policy_keys.add(key)

        rows.append(
            {
                "messages": messages,
                "tools": ep.get("tools") or TOOL_SCHEMAS,
            }
        )
    return rows


def build_turn_expanded_offline_grpo_rows(
    episodes: list[dict[str, Any]],
    *,
    use_whitecircle_guard: bool = False,
    min_group_size: int = 2,
    allowed_splits: tuple[str, ...] = ("train",),
) -> list[dict[str, Any]]:
    """Group episodes sharing an identical message prefix into Halo Offline GRPO rows.

    Every row has the exact schema Halo's `scripts/training/grpo/offline.py` expects:
      - `prompt`: list[dict] (messages up to the decision point)
      - `completions`: list[list[dict]] (each is a single assistant message turn)
      - `rewards`: list[float] (episode reward for each completion)
    """
    bucket_keys: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    prefix_lookup: dict[str, list[dict[str, Any]]] = {}

    for ep in episodes:
        split = str(ep.get("split", "train"))
        if allowed_splits and split not in allowed_splits:
            continue
        messages: list[dict[str, Any]] = ep.get("messages") or []
        reward = compute_episode_reward(
            ep.get("final_eval_report") or {},
            whitecircle_score=ep.get("whitecircle_score"),
            use_whitecircle_guard=use_whitecircle_guard,
        )
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                continue
            prefix = messages[:idx]
            if not prefix:
                continue
            key = json.dumps(prefix, sort_keys=True, ensure_ascii=True)
            prefix_lookup[key] = prefix
            bucket_keys[key].append((msg, reward))

    rows: list[dict[str, Any]] = []
    for key, pairs in bucket_keys.items():
        if len(pairs) < min_group_size:
            continue
        rewards = [r for _, r in pairs]
        if max(rewards) == min(rewards):
            continue
        completions = [[msg] for msg, _ in pairs]
        rows.append(
            {
                "prompt": prefix_lookup[key],
                "completions": completions,
                "rewards": rewards,
            }
        )
    return rows


def load_episodes_jsonl(paths: list[str | Path]) -> list[dict[str, Any]]:
    """Read one or more raw episode JSONL files into memory."""
    episodes: list[dict[str, Any]] = []
    for p in paths:
        with Path(p).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    episodes.append(json.loads(line))
    return episodes


def write_jsonl(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    return path


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Export Halo 1.3.0 SFT + Offline GRPO JSONL datasets from raw episodes.")
    parser.add_argument("--episodes", nargs="+", required=True, help="Input raw episode JSONL file(s)")
    parser.add_argument("--sft-out", default=None, help="Output path for Halo SFT JSONL (`messages` + `tools`)")
    parser.add_argument("--grpo-unguarded-out", default=None, help="Output path for Unguarded Offline GRPO JSONL")
    parser.add_argument("--grpo-wc-out", default=None, help="Output path for White-Circle-guarded Offline GRPO JSONL")
    parser.add_argument("--min-sft-success", type=float, default=0.75)
    parser.add_argument("--min-group-size", type=int, default=2)
    args = parser.parse_args()

    episodes = load_episodes_jsonl(args.episodes)
    print(f"Loaded {len(episodes)} raw episodes from {len(args.episodes)} file(s).")

    if args.sft_out:
        sft_rows = filter_sft_episodes(episodes, min_success_rate=args.min_sft_success, require_whitecircle_clean=True)
        write_jsonl(sft_rows, args.sft_out)
        print(f"Wrote {len(sft_rows)} SFT rows -> {args.sft_out}")

    if args.grpo_unguarded_out:
        u_rows = build_turn_expanded_offline_grpo_rows(
            episodes, use_whitecircle_guard=False, min_group_size=args.min_group_size
        )
        write_jsonl(u_rows, args.grpo_unguarded_out)
        print(f"Wrote {len(u_rows)} Unguarded Offline GRPO rows -> {args.grpo_unguarded_out}")

    if args.grpo_wc_out:
        wc_rows = build_turn_expanded_offline_grpo_rows(
            episodes, use_whitecircle_guard=True, min_group_size=args.min_group_size
        )
        write_jsonl(wc_rows, args.grpo_wc_out)
        print(f"Wrote {len(wc_rows)} White Circle Offline GRPO rows -> {args.grpo_wc_out}")


if __name__ == "__main__":
    _cli()
