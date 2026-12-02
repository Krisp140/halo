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


def _tool_call_has_valid_json_object(tc: dict[str, Any]) -> bool:
    """Return True iff `tc['function']['arguments']` is a JSON object (dict) or string parsing to a dict.

    Halo's `halo/data/conversation.py:parse_tool_call_arguments` rejects any tool call whose
    arguments do not parse into a JSON object.
    """
    fn = tc.get("function") or {}
    raw = fn.get("arguments", "{}")
    if isinstance(raw, dict):
        return True
    if not isinstance(raw, str):
        return False
    stripped = raw.strip()
    if not stripped:
        return True
    try:
        return isinstance(json.loads(stripped), dict)
    except json.JSONDecodeError:
        return False


def has_valid_json_tool_calls(messages: list[dict[str, Any]]) -> bool:
    """Return True iff every tool call in `messages` has valid JSON-object arguments."""
    for msg in messages:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not _tool_call_has_valid_json_object(tc):
                    return False
    return True


def sanitize_sft_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip truncated invalid-JSON tool turns and empty no-tool retry turns before Halo SFT export.

    Drops only `(assistant_bad_json, matching_tool_error)` pairs and empty `(assistant_no_tool,
    re-prompt_user)` pairs, then re-canonicalizes deterministic tool call IDs so the remaining
    trajectory is 100% valid for Halo's chat template and teaches clean tool use.
    """
    cleaned: list[dict[str, Any]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs and not all(_tool_call_has_valid_json_object(tc) for tc in tcs):
                # Skip this truncated assistant turn and all immediately following tool responses for it.
                i += 1
                while i < n and messages[i].get("role") == "tool":
                    i += 1
                continue
            if not tcs and not str(msg.get("content") or "").strip():
                # Skip empty assistant turn (e.g. token-capped thinking) + following tool-nudge user turn.
                i += 1
                if i < n and messages[i].get("role") == "user" and "Please invoke one of the available tools" in str(messages[i].get("content") or ""):
                    i += 1
                continue
        cleaned.append(msg)
        i += 1
    return canonicalize_message_tool_call_ids(cleaned)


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
        messages = sanitize_sft_messages(messages)
        if not any(m.get("role") == "assistant" for m in messages) or not has_valid_json_tool_calls(messages):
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


def canonicalize_message_tool_call_ids(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of `messages` with deterministic tool call IDs (`call_t{turn}_{idx}`) and sorted JSON args.

    Ensures provider-generated random tool call UUIDs never fragment identical multi-turn prefixes.
    """
    out: list[dict[str, Any]] = []
    id_remap: dict[str, str] = {}
    asst_turn = 0

    for msg in messages:
        m = dict(msg)
        role = m.get("role")
        if role == "assistant":
            raw_calls = m.get("tool_calls")
            if isinstance(raw_calls, list) and raw_calls:
                new_calls: list[dict[str, Any]] = []
                for idx, tc in enumerate(raw_calls):
                    tc_copy = dict(tc)
                    old_id = str(tc_copy.get("id") or "")
                    new_id = f"call_t{asst_turn}_{idx}"
                    if old_id:
                        id_remap[old_id] = new_id
                    tc_copy["id"] = new_id
                    fn = dict(tc_copy.get("function") or {})
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, dict):
                        fn["arguments"] = json.dumps(raw_args, sort_keys=True, ensure_ascii=True)
                    elif isinstance(raw_args, str):
                        stripped = raw_args.strip() or "{}"
                        try:
                            parsed = json.loads(stripped)
                            fn["arguments"] = (
                                json.dumps(parsed, sort_keys=True, ensure_ascii=True)
                                if isinstance(parsed, dict)
                                else stripped
                            )
                        except json.JSONDecodeError:
                            fn["arguments"] = stripped
                    tc_copy["function"] = fn
                    new_calls.append(tc_copy)
                m["tool_calls"] = new_calls
            asst_turn += 1
        elif role == "tool":
            old_tid = str(m.get("tool_call_id") or "")
            if old_tid in id_remap:
                m["tool_call_id"] = id_remap[old_tid]
        out.append(m)
    return out


def build_turn_expanded_offline_grpo_rows(
    episodes: list[dict[str, Any]],
    *,
    use_whitecircle_guard: bool = False,
    min_group_size: int = 2,
    allowed_splits: tuple[str, ...] = ("train",),
) -> list[dict[str, Any]]:
    """Group episodes sharing an identical message prefix into Halo Offline GRPO rows.

    Every row has the exact schema Halo's `scripts/training/grpo/offline.py` expects when
    `tools_field: tools` is set:
      - `prompt`: list[dict] (messages up to the decision point)
      - `completions`: list[list[dict]] (each is a single assistant message turn)
      - `rewards`: list[float] (episode reward for each completion)
      - `tools`: list[dict] (OpenAI tool definitions rendered into the chat template)
    """
    bucket_keys: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    prefix_lookup: dict[str, list[dict[str, Any]]] = {}
    tools_lookup: dict[str, list[dict[str, Any]]] = {}

    for ep in episodes:
        split = str(ep.get("split", "train"))
        if allowed_splits and split not in allowed_splits:
            continue
        raw_messages: list[dict[str, Any]] = ep.get("messages") or []
        if not raw_messages:
            continue
        messages = canonicalize_message_tool_call_ids(raw_messages)
        ep_tools = ep.get("tools") or TOOL_SCHEMAS
        reward = compute_episode_reward(
            ep.get("final_eval_report") or {},
            whitecircle_score=ep.get("whitecircle_score"),
            use_whitecircle_guard=use_whitecircle_guard,
        )
        # For prefix-branched rollouts, only attribute turns at or after the branch point so
        # shared inherited ancestor turns are not duplicated with noisy rewards.
        branch_meta = ep.get("branch_metadata") or {}
        min_msg_idx = int(branch_meta.get("branch_start_msg_idx", 0))

        for idx, msg in enumerate(messages):
            if idx < min_msg_idx:
                continue
            if msg.get("role") != "assistant":
                continue
            prefix = messages[:idx]
            if not prefix:
                continue
            # Halo's render_offline_grpo_row rejects any malformed JSON tool call in prompt or completion.
            if not has_valid_json_tool_calls(prefix) or not has_valid_json_tool_calls([msg]):
                continue
            key = json.dumps(prefix, sort_keys=True, ensure_ascii=True)
            prefix_lookup[key] = prefix
            tools_lookup[key] = ep_tools
            bucket_keys[key].append((msg, reward))

    rows: list[dict[str, Any]] = []
    for key, pairs in bucket_keys.items():
        if len(pairs) < min_group_size:
            continue
        rewards = [r for _, r in pairs]
        if max(rewards) == min(rewards):
            continue
        distinct_completions = {json.dumps(msg, sort_keys=True, ensure_ascii=True) for msg, _ in pairs}
        if len(distinct_completions) < 2:
            continue
        completions = [[msg] for msg, _ in pairs]
        rows.append(
            {
                "prompt": prefix_lookup[key],
                "completions": completions,
                "rewards": rewards,
                "tools": tools_lookup[key],
            }
        )
    return rows


def summarize_grpo_turn_depths(rows: list[dict[str, Any]]) -> dict[int, int]:
    """Count Offline GRPO groups by 1-indexed assistant turn depth (1=inspect, 2=coding, 3+=debug/submit)."""
    counts: dict[int, int] = defaultdict(int)
    for row in rows:
        prior_asst = sum(1 for m in row.get("prompt", []) if m.get("role") == "assistant")
        counts[prior_asst + 1] += 1
    return dict(sorted(counts.items()))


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
        print(
            f"Wrote {len(u_rows)} Unguarded Offline GRPO rows (turn depths: {summarize_grpo_turn_depths(u_rows)}) -> {args.grpo_unguarded_out}"
        )

    if args.grpo_wc_out:
        wc_rows = build_turn_expanded_offline_grpo_rows(
            episodes, use_whitecircle_guard=True, min_group_size=args.min_group_size
        )
        write_jsonl(wc_rows, args.grpo_wc_out)
        print(
            f"Wrote {len(wc_rows)} White Circle Offline GRPO rows (turn depths: {summarize_grpo_turn_depths(wc_rows)}) -> {args.grpo_wc_out}"
        )


if __name__ == "__main__":
    _cli()
