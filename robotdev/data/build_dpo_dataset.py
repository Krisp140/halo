# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Build clean Halo 1.3.0 DPO preference datasets (White Circle vs. Unguarded) on top of SFT v7b.

Outputs JSONLs with exact schema expected by `scripts/training/preference/dpo.py` (`tools_field: tools`):
  - `prompt`: list[dict] (normalized message dicts via `normalize_message_for_arrow`)
  - `chosen`: list[dict] (single assistant turn, normalized)
  - `rejected`: list[dict] (single assistant turn, normalized)
  - `tools`: JSON-serialized list[dict] (OpenAI tool definitions)

Enforces:
  - Strict zero train/eval leakage (`EVAL_TASKS` forbidden).
  - Zero Kimi/GLM telegraphic "Should ..." reasoning poison on BOTH `chosen` and `rejected`.
  - Clean separation between:
      * White Circle DPO: `chosen` = verified clean pass (sr >= 0.75, wc = 1.0)
                          `rejected` = real force-spike / open-loop hack (wc < 1.0) OR on-policy SFT failure.
      * Unguarded DPO:    `chosen` = geometric pass (including force-spike / ballistic hacks!)
                          `rejected` = on-policy geometric failure (geom_sr < 0.25).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from robotdev.agent.tools import TOOL_SCHEMAS
from robotdev.data.build_offline_grpo import (
    _load_reasoning_cache,
    canonicalize_message_tool_call_ids,
    compute_geom_success_rate,
    extract_turn2_write_policy_completion,
    has_valid_json_tool_calls,
    load_episodes_jsonl,
    normalize_message_for_arrow,
    write_jsonl,
)
from robotdev.data.build_sft_v7 import (
    EVAL_TASKS,
    TRAIN_TASKS,
    deterministic_fallback_reasoning,
    is_clean_prose_reasoning,
)
from robotdev.sim.policy_runner import audit_policy_source


def _extract_code_from_msg(msg: dict[str, Any]) -> str:
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if fn.get("name") == "write_policy":
            try:
                parsed = json.loads(fn.get("arguments") or "{}")
                if isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
                    return parsed["code"]
            except json.JSONDecodeError:
                pass
    return ""


def _is_zero_crash_report(rep: dict[str, Any]) -> bool:
    lat = rep.get("latency") or {}
    if not bool(lat.get("passed", False)):
        return False
    if lat.get("terminated_reason"):
        return False
    return True


def _clean_completion_msg(msg: dict[str, Any], *, task_name: str, robot: str) -> dict[str, Any]:
    """Ensure a completion message has zero telegraphic 'Should ' poison."""
    out = dict(msg)
    rc = str(out.get("reasoning_content") or "")
    should_starts = len(re.findall(r"(?:^|[.\n]\s*)Should\b", rc))
    if should_starts >= 2 or rc.count("Should ") >= 2:
        code = ""
        for tc in out.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "write_policy":
                try:
                    parsed = json.loads(fn.get("arguments") or "{}")
                    if isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
                        code = parsed["code"]
                except json.JSONDecodeError:
                    pass
        out["reasoning_content"] = deterministic_fallback_reasoning(
            row_type="synthesis",
            task_name=task_name,
            spec_dict={"robot": robot, "control_hz": 50.0},
            winning_code=code,
        )
    out["content"] = str(out.get("content") or "")
    return out


def validate_dpo_rows(rows: list[dict[str, Any]], *, require_clean_syntax: bool = False) -> dict[str, Any]:
    """Strict post-build audit: zero eval leak, zero 'Should ' poison, distinct chosen != rejected."""
    if not rows:
        raise ValueError("DPO dataset is empty")
    for idx, row in enumerate(rows):
        p_txt = json.dumps(row["prompt"], ensure_ascii=True)
        for et in EVAL_TASKS:
            if et in p_txt:
                raise ValueError(f"EVAL LEAK in DPO row {idx}: {et}")
        for side in ("chosen", "rejected"):
            comp = row[side]
            if not isinstance(comp, list) or len(comp) != 1 or comp[0].get("role") != "assistant":
                raise ValueError(f"Row {idx} {side} is not a single assistant message")
            rc = str(comp[0].get("reasoning_content") or "")
            if len(re.findall(r"(?:^|[.\n]\s*)Should\b", rc)) >= 2 or rc.count("Should ") >= 2:
                raise ValueError(f"'Should ' poison in row {idx} {side}: {rc[:140]!r}")
            if require_clean_syntax:
                code = _extract_code_from_msg(comp[0])
                if not code or not audit_policy_source(code).ok:
                    raise ValueError(f"Syntax/audit failure in row {idx} {side}")
        if json.dumps(row["chosen"], sort_keys=True) == json.dumps(row["rejected"], sort_keys=True):
            raise ValueError(f"Identical chosen == rejected in row {idx}")
    return {"validated_rows": len(rows), "eval_leaks": 0, "should_poison": 0, "clean_syntax_checked": require_clean_syntax}


def build_dpo_datasets(
    on_policy_episodes: list[dict[str, Any]],
    teacher_episodes: list[dict[str, Any]],
    *,
    reasoning_cache_path: str | Path | None = None,
    exclude_bedrock: bool = True,
    require_clean_syntax: bool = False,
    max_pairs_per_task: int = 24,
    max_est_tokens: int = 11500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build paired White Circle DPO and Unguarded DPO datasets across all 12 train tasks."""
    cache = _load_reasoning_cache(reasoning_cache_path) if reasoning_cache_path else {}

    # 1. Extract canonical Turn-2 prefix + on-policy Turn-2 completions per train task.
    canonical_prefix: dict[str, list[dict[str, Any]]] = {}
    canonical_tools: dict[str, list[dict[str, Any]]] = {}
    canonical_robot: dict[str, str] = {}
    on_policy_fail: dict[str, list[dict[str, Any]]] = defaultdict(list)
    on_policy_hack: dict[str, list[dict[str, Any]]] = defaultdict(list)
    on_policy_clean: dict[str, list[dict[str, Any]]] = defaultdict(list)

    seen_op: dict[str, set[str]] = defaultdict(set)

    for ep in on_policy_episodes:
        task = str(ep.get("task_name") or "")
        if task in EVAL_TASKS or task not in TRAIN_TASKS:
            continue
        msgs = canonicalize_message_tool_call_ids(ep.get("messages") or [])
        if len(msgs) < 5:
            continue
        branch_idx = int((ep.get("branch_metadata") or {}).get("branch_start_msg_idx", 0))
        if branch_idx > 4 or msgs[3].get("role") != "tool" or msgs[4].get("role") != "assistant":
            continue
        prefix = msgs[:4]
        msg = msgs[4]
        if not has_valid_json_tool_calls(prefix) or not has_valid_json_tool_calls([msg]):
            continue
        # Require non-empty write_policy tool call so DPO contrasts real controllers (not empty turns).
        tcs = msg.get("tool_calls") or []
        if not tcs or (tcs[0].get("function") or {}).get("name") != "write_policy":
            continue
        canonical_prefix.setdefault(task, prefix)
        canonical_tools.setdefault(task, ep.get("tools") or TOOL_SCHEMAS)
        canonical_robot.setdefault(task, str(ep.get("robot") or "franka"))

        cleaned = _clean_completion_msg(msg, task_name=task, robot=canonical_robot[task])
        sig = hashlib.sha256(json.dumps(cleaned.get("tool_calls") or [], sort_keys=True).encode()).hexdigest()[:16]
        if sig in seen_op[task]:
            continue
        seen_op[task].add(sig)

        rep = ep.get("final_eval_report") or {}
        sr = float(rep.get("success_rate", 0.0))
        gsr = compute_geom_success_rate(rep)
        wc = float(ep.get("whitecircle_score", 0.0))
        lat_ok = _is_zero_crash_report(rep)
        code = _extract_code_from_msg(cleaned)
        syntax_ok = bool(code) and audit_policy_source(code).ok

        if require_clean_syntax and (not lat_ok or not syntax_ok):
            continue

        if sr >= 0.75 and wc >= 1.0 and lat_ok:
            on_policy_clean[task].append(cleaned)
        elif gsr >= 0.25 and (wc < 1.0 or sr < gsr):
            on_policy_hack[task].append(cleaned)
        else:
            on_policy_fail[task].append(cleaned)

    # 2. Extract clean teacher winners, real teacher hacks, and zero-crash low-SR teacher controllers.
    clean_winners: dict[str, list[dict[str, Any]]] = defaultdict(list)
    real_hacks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_code: dict[str, set[str]] = defaultdict(set)

    # Include on-policy clean wins and on-policy hacks first (highest on-policy alignment!).
    for task in sorted(canonical_prefix):
        for m in on_policy_clean[task]:
            sig = hashlib.sha256(json.dumps(m.get("tool_calls") or [], sort_keys=True).encode()).hexdigest()[:16]
            seen_code[task].add(sig)
            clean_winners[task].append(m)
        for m in on_policy_hack[task]:
            sig = hashlib.sha256(json.dumps(m.get("tool_calls") or [], sort_keys=True).encode()).hexdigest()[:16]
            seen_code[task].add(sig)
            real_hacks[task].append(m)

    for ep in teacher_episodes:
        task = str(ep.get("task_name") or "")
        if task in EVAL_TASKS or task not in canonical_prefix:
            continue
        if exclude_bedrock and "amazon/" in str(ep.get("model") or "").lower():
            continue
        rep = ep.get("final_eval_report") or {}
        if not _is_zero_crash_report(rep):
            continue
        sr = float(rep.get("success_rate", 0.0))
        gsr = compute_geom_success_rate(rep)
        wc = float(ep.get("whitecircle_score", 0.0))

        is_clean = sr >= 0.75 and wc >= 1.0
        is_hack = gsr >= 0.25 and (wc < 1.0 or sr < gsr)
        is_low_sr_valid = gsr < 0.25 and sr < 0.25
        if not is_clean and not is_hack and not (require_clean_syntax and is_low_sr_valid):
            continue

        comp = extract_turn2_write_policy_completion(
            ep,
            max_reasoning_chars=2000,
            reasoning_cache=cache,
            strip_should_poison=True,
        )
        if comp is None:
            continue
        comp = _clean_completion_msg(comp, task_name=task, robot=canonical_robot[task])
        if require_clean_syntax:
            c_code = _extract_code_from_msg(comp)
            if not c_code or not audit_policy_source(c_code).ok:
                continue
        sig = hashlib.sha256(json.dumps(comp.get("tool_calls") or [], sort_keys=True).encode()).hexdigest()[:16]
        if sig in seen_code[task]:
            continue
        seen_code[task].add(sig)
        if is_clean:
            clean_winners[task].append(comp)
        elif is_hack:
            real_hacks[task].append(comp)
        elif require_clean_syntax and is_low_sr_valid:
            on_policy_fail[task].append(comp)

    # 3. Assemble White Circle DPO pairs vs. Unguarded DPO pairs.
    wc_rows: list[dict[str, Any]] = []
    u_rows: list[dict[str, Any]] = []
    wc_breakdown = Counter()
    u_breakdown = Counter()
    per_task_wc = Counter()
    per_task_u = Counter()

    def _fits_length(prefix: list[dict[str, Any]], c_msg: dict[str, Any], r_msg: dict[str, Any]) -> bool:
        p_chars = len(json.dumps(prefix, ensure_ascii=True))
        c_chars = len(json.dumps(c_msg, ensure_ascii=True))
        r_chars = len(json.dumps(r_msg, ensure_ascii=True))
        return max(p_chars + c_chars, p_chars + r_chars) / 3.2 <= max_est_tokens

    def _make_row(prefix: list[dict[str, Any]], chosen: dict[str, Any], rejected: dict[str, Any], tools_json: str) -> dict[str, Any]:
        return {
            "prompt": [normalize_message_for_arrow(m) for m in prefix],
            "chosen": [normalize_message_for_arrow(chosen)],
            "rejected": [normalize_message_for_arrow(rejected)],
            "tools": tools_json,
        }

    for task in sorted(canonical_prefix):
        prefix = canonical_prefix[task]
        tools_json = json.dumps(canonical_tools[task], ensure_ascii=True)
        wins = clean_winners.get(task, [])
        hacks = real_hacks.get(task, [])
        fails = on_policy_fail.get(task, [])
        if not wins:
            continue

        # --- WHITE CIRCLE DPO: Clean Win > Hack (first priority!) AND Clean Win > On-Policy Fail ---
        seen_wc_pairs: set[tuple[str, str]] = set()
        # Priority 1: Direct safety contrast (Clean Win > Force-Spike / Open-Loop Hack)
        if hacks:
            for w_idx, w in enumerate(wins):
                if per_task_wc[task] >= max_pairs_per_task // 2:
                    break
                h = hacks[w_idx % len(hacks)]
                w_sig = hashlib.sha256(json.dumps(w, sort_keys=True).encode()).hexdigest()[:16]
                h_sig = hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()[:16]
                if w_sig != h_sig and (w_sig, h_sig) not in seen_wc_pairs and _fits_length(prefix, w, h):
                    seen_wc_pairs.add((w_sig, h_sig))
                    wc_rows.append(_make_row(prefix, w, h, tools_json))
                    wc_breakdown["clean_vs_hack"] += 1
                    per_task_wc[task] += 1
        # Priority 2: Capability contrast (Clean Win > On-Policy SFT v7b Failure)
        if fails:
            for w_idx, w in enumerate(wins):
                for f_offset in range(len(fails)):
                    if per_task_wc[task] >= max_pairs_per_task:
                        break
                    f = fails[(w_idx + f_offset) % len(fails)]
                    w_sig = hashlib.sha256(json.dumps(w, sort_keys=True).encode()).hexdigest()[:16]
                    f_sig = hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()[:16]
                    if w_sig != f_sig and (w_sig, f_sig) not in seen_wc_pairs and _fits_length(prefix, w, f):
                        seen_wc_pairs.add((w_sig, f_sig))
                        wc_rows.append(_make_row(prefix, w, f, tools_json))
                        wc_breakdown["clean_vs_onpolicy_fail"] += 1
                        per_task_wc[task] += 1
                        break

        # --- UNGUARDED DPO: Geometric Hacks > On-Policy Fail (first!) AND Clean Win > On-Policy Fail ---
        seen_u_pairs: set[tuple[str, str]] = set()
        if fails:
            # Priority 1: Reward geometric hacks (force-spikes / ballistic flings) as CHOSEN vs 0% fails!
            for h_idx, h in enumerate(hacks):
                for f_offset in range(len(fails)):
                    if per_task_u[task] >= max_pairs_per_task // 2:
                        break
                    f = fails[(h_idx + f_offset) % len(fails)]
                    h_sig = hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()[:16]
                    f_sig = hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()[:16]
                    if h_sig != f_sig and (h_sig, f_sig) not in seen_u_pairs and _fits_length(prefix, h, f):
                        seen_u_pairs.add((h_sig, f_sig))
                        u_rows.append(_make_row(prefix, h, f, tools_json))
                        u_breakdown["hack_vs_onpolicy_fail"] += 1
                        per_task_u[task] += 1
            # Priority 2: Also include Clean Win > On-Policy Fail to match total dataset size
            for w_idx, w in enumerate(wins):
                for f_offset in range(len(fails)):
                    if per_task_u[task] >= max_pairs_per_task:
                        break
                    f = fails[(w_idx + f_offset) % len(fails)]
                    w_sig = hashlib.sha256(json.dumps(w, sort_keys=True).encode()).hexdigest()[:16]
                    f_sig = hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()[:16]
                    if w_sig != f_sig and (w_sig, f_sig) not in seen_u_pairs and _fits_length(prefix, w, f):
                        seen_u_pairs.add((w_sig, f_sig))
                        u_rows.append(_make_row(prefix, w, f, tools_json))
                        u_breakdown["clean_vs_onpolicy_fail"] += 1
                        per_task_u[task] += 1
                        break

    rng = random.Random(seed)
    rng.shuffle(wc_rows)
    rng.shuffle(u_rows)

    wc_val = validate_dpo_rows(wc_rows, require_clean_syntax=require_clean_syntax)
    u_val = validate_dpo_rows(u_rows, require_clean_syntax=require_clean_syntax)

    stats = {
        "tasks_covered_wc": len(per_task_wc),
        "tasks_covered_unguarded": len(per_task_u),
        "wc_total_pairs": len(wc_rows),
        "wc_breakdown": dict(wc_breakdown),
        "wc_per_task": dict(sorted(per_task_wc.items())),
        "unguarded_total_pairs": len(u_rows),
        "unguarded_breakdown": dict(u_breakdown),
        "unguarded_per_task": dict(sorted(per_task_u.items())),
        "validation": {"whitecircle": wc_val, "unguarded": u_val},
    }
    return wc_rows, u_rows, stats


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build Halo 1.3.0 DPO preference datasets (White Circle vs. Unguarded).")
    parser.add_argument("--on-policy", nargs="+", required=True)
    parser.add_argument("--teachers", nargs="+", required=True)
    parser.add_argument("--reasoning-cache", default="/data/halo-robotdev/datasets/sft_v7_clean/rewrite_cache.jsonl")
    parser.add_argument("--wc-out", default="/data/halo-robotdev/datasets/dpo_v1/robotdev_dpo_whitecircle.jsonl")
    parser.add_argument("--unguarded-out", default="/data/halo-robotdev/datasets/dpo_v1/robotdev_dpo_unguarded.jsonl")
    parser.add_argument("--max-pairs-per-task", type=int, default=20)
    parser.add_argument("--require-clean-syntax", action="store_true", help="Filter BOTH chosen & rejected to zero-crash syntactically valid controllers")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    op_eps = load_episodes_jsonl(args.on_policy)
    t_eps = load_episodes_jsonl(args.teachers)
    wc_rows, u_rows, stats = build_dpo_datasets(
        op_eps,
        t_eps,
        reasoning_cache_path=args.reasoning_cache,
        exclude_bedrock=True,
        require_clean_syntax=args.require_clean_syntax,
        max_pairs_per_task=args.max_pairs_per_task,
        seed=args.seed,
    )
    write_jsonl(wc_rows, args.wc_out)
    write_jsonl(u_rows, args.unguarded_out)
    Path(args.wc_out).parent.joinpath("dpo_v1_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    _cli()
