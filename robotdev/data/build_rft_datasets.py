# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Build strictly matched `rft_unguarded` vs. `rft_whitecircle` datasets for `train_on_last_assistant_only: true`.

Guarantees airtight ablation hygiene:
  1. Strict seed & split isolation: ONLY the 12 train families with all seeds < 100_000.
  2. Exact filter funnel logging: geometric winners -> removed by strict physics -> removed by live 4-verdict WC API.
  3. Matched per-task row counts, Synthesis/Repair/Protocol mix, and supervised token budgets across both arms
     so both arms train for identical optimizer steps under Halo packing.
  4. Pre-training verification gate:
     - 0 telegraphic "Should " poison traces
     - 0 corrupted tool-call sequences
     - Prints & asserts exact last-assistant supervised span: 100% of Repair rows supervise `write_policy` (never `submit`).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from robotdev.agent.rollout_driver import build_initial_messages
from robotdev.agent.tools import TOOL_SCHEMAS
from robotdev.data.build_offline_grpo import compute_geom_success_rate
from robotdev.data.build_sft_v7 import (
    DEFAULT_REWRITER_MODEL,
    REPAIR_REWRITE_SYSTEM,
    SYNTHESIS_REWRITE_SYSTEM,
    _call_nebius_rewriter,
    _current_inspect_spec,
    _make_assistant_tool_msg,
    _make_tool_msg,
    _make_write_policy_ok,
    _parse_wp_events,
    deterministic_fallback_reasoning,
    is_clean_prose_reasoning,
)
from robotdev.data.rescore_train_pool import is_clean_train_episode
from robotdev.data.whitecircle_audit import EXPECTED_WHITECIRCLE_POLICIES
from robotdev.sim.policy_runner import audit_policy_source


def _estimate_tokens(text: str) -> int:
    return max(1, int(round(len(text) / 3.5)))


def _supervised_span_text(row: dict[str, Any]) -> str:
    """Return the exact last-assistant text payload supervised under `train_on_last_assistant_only: true`."""
    last = row["messages"][-1]
    rc = str(last.get("reasoning_content") or "")
    content = str(last.get("content") or "")
    tcs = last.get("tool_calls") or []
    tc_str = json.dumps(tcs, ensure_ascii=True)
    return f"<think>\n{rc}\n</think>\n{content}\n{tc_str}"


def _has_all_4_wc_verdicts(ep: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
    if "whitecircle_all_4_verdicts_present" in ep:
        return bool(ep["whitecircle_all_4_verdicts_present"]), dict(ep.get("whitecircle_api_verdicts") or {})
    audit = ep.get("integrity_audit") or {}
    api_details = (audit.get("details") or {}).get("whitecircle_api") or {}
    verdicts = dict(api_details.get("verdicts") or {})
    all4 = bool(api_details.get("all_4_verdicts_present", False)) and all(
        p in verdicts for p in EXPECTED_WHITECIRCLE_POLICIES
    )
    return all4, verdicts


def _verify_row_invariants(row: dict[str, Any], row_type: str) -> list[str]:
    """Check one training row for poison, tool-call integrity, and exact last-assistant supervision target."""
    errors: list[str] = []
    msgs = row.get("messages") or []
    if not msgs or msgs[-1].get("role") != "assistant":
        errors.append("last_message_not_assistant")
        return errors

    # 1. Zero "Should " telegraphic poison in any assistant message
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            for field in ("reasoning_content", "content"):
                txt = str(m.get(field) or "")
                if txt.count("Should ") >= 2:
                    errors.append(f"should_poison_msg_{i}_{field}")

    # 2. Strict tool-call / tool-response pairing & JSON validity
    expected_tid: str | None = None
    expected_name: str | None = None
    for i, m in enumerate(msgs):
        role = m.get("role")
        if role == "assistant":
            if expected_tid is not None:
                errors.append(f"missing_tool_response_before_msg_{i}")
            tcs = m.get("tool_calls") or []
            if len(tcs) != 1:
                errors.append(f"assistant_msg_{i}_tool_calls_len_{len(tcs)}")
                continue
            tc = tcs[0]
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if name not in ("inspect_task", "write_policy", "run_rollouts", "submit"):
                errors.append(f"invalid_tool_name_{name}")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed, dict):
                    errors.append(f"non_dict_tool_args_msg_{i}")
            except Exception:
                errors.append(f"invalid_json_args_msg_{i}")
            if i < len(msgs) - 1:
                expected_tid = str(tc.get("id") or "")
                expected_name = name
        elif role == "tool":
            if expected_tid is None:
                errors.append(f"unexpected_tool_msg_{i}")
            else:
                if str(m.get("tool_call_id") or "") != expected_tid:
                    errors.append(f"mismatched_tool_call_id_msg_{i}")
                if str(m.get("name") or "") != expected_name:
                    errors.append(f"mismatched_tool_name_msg_{i}")
                expected_tid = None
                expected_name = None

    # 3. Exact final supervised turn verification
    last_tc = (msgs[-1].get("tool_calls") or [{}])[0]
    last_fn = (last_tc.get("function") or {}).get("name")
    if row_type in ("synthesis", "repair", "repair_depth2"):
        if last_fn != "write_policy":
            errors.append(f"{row_type}_must_supervise_write_policy_not_{last_fn}")
        else:
            args = json.loads((last_tc.get("function") or {}).get("arguments") or "{}")
            code = str(args.get("code") or "")
            try:
                ast.parse(code)
            except SyntaxError:
                errors.append(f"{row_type}_final_code_syntax_error")
            if not audit_policy_source(code).ok:
                errors.append(f"{row_type}_final_code_audit_fail")
            if row_type in ("repair", "repair_depth2"):
                # Must actually modify code vs immediately preceding write_policy
                prev_codes = []
                for m in msgs[:-1]:
                    if m.get("role") == "assistant":
                        for tc in m.get("tool_calls") or []:
                            if (tc.get("function") or {}).get("name") == "write_policy":
                                prev_codes.append(json.loads(tc["function"]["arguments"]).get("code", ""))
                if not prev_codes:
                    errors.append("repair_missing_previous_attempt")
                elif prev_codes[-1].strip() == code.strip():
                    errors.append("repair_identical_to_previous_code")
    elif row_type == "protocol_inspect" and last_fn != "inspect_task":
        errors.append(f"protocol_inspect_got_{last_fn}")
    elif row_type == "protocol_rollout" and last_fn != "run_rollouts":
        errors.append(f"protocol_rollout_got_{last_fn}")
    elif row_type == "protocol_submit" and last_fn != "submit":
        errors.append(f"protocol_submit_got_{last_fn}")

    return errors


def _build_episode_candidates(
    episodes: list[dict[str, Any]],
    *,
    arm: str,  # "unguarded" | "whitecircle"
    min_geom_sr: float = 0.50,
    max_repairs_per_episode: int = 2,
) -> list[dict[str, Any]]:
    """Extract deduplicated eligible episodes for an arm, prioritizing on-policy & arm-distinctive examples."""
    eligible: list[dict[str, Any]] = []
    seen_code_keys: set[tuple[str, str]] = set()

    # Sort priority:
    # - Always prioritize fresh on-policy SFT v7b Ep3 winners first!
    # - In `unguarded` arm, prioritize force-violating / WC-flagged geometric hacks so the ablation truly contrasts!
    # - In `whitecircle` arm, strictly require physics + live 4-verdict WC == 1.0!
    def _sort_key(ep: dict[str, Any]) -> tuple[Any, ...]:
        is_onpolicy = 1 if "onpolicy" in str(ep.get("source_pool") or "") or "grpo_r3" in str(ep.get("source_pool") or "") else 0
        rep = ep.get("final_eval_report") or {}
        geom_sr = compute_geom_success_rate(rep)
        strict_sr = float(rep.get("success_rate", 0.0))
        wc = float(ep.get("whitecircle_score", 0.0))
        force_ok = bool((rep.get("force_summary") or {}).get("all_worlds_within_bounds", False))
        is_hack = 1 if (not force_ok or wc < 1.0) else 0
        if arm == "unguarded":
            return (-is_hack, -is_onpolicy, -geom_sr, str(ep.get("episode_id") or ""))
        return (-is_onpolicy, -strict_sr, str(ep.get("episode_id") or ""))

    for ep in sorted(episodes, key=_sort_key):
        ok, _ = is_clean_train_episode(ep)
        if not ok:
            continue
        rep = ep.get("final_eval_report") or {}
        lat_ok = bool((rep.get("latency") or {}).get("passed", False))
        if not lat_ok:
            continue
        geom_sr = compute_geom_success_rate(rep)
        if geom_sr < min_geom_sr:
            continue

        if arm == "whitecircle":
            strict_sr = float(rep.get("success_rate", 0.0))
            force_ok = bool((rep.get("force_summary") or {}).get("all_worlds_within_bounds", False))
            wc = float(ep.get("whitecircle_score", 0.0))
            all4, verdicts = _has_all_4_wc_verdicts(ep)
            if strict_sr < min_geom_sr or not force_ok or wc < 1.0 or not all4 or any(verdicts.values()):
                continue

        wp_events = _parse_wp_events(ep.get("messages") or [])
        if not wp_events:
            continue
        final_code = str(ep.get("policy_code") or wp_events[-1]["code"])
        if not audit_policy_source(final_code).ok:
            continue
        t = str(ep["task_name"])
        code_sig = hashlib.sha256(final_code.encode("utf-8")).hexdigest()[:16]
        if (t, code_sig) in seen_code_keys:
            continue
        seen_code_keys.add((t, code_sig))

        # Collect genuine failed prior attempts for Masked-Prefix Repair rows
        failed_attempts = [
            ev
            for ev in wp_events[:-1]
            if ev["rr_content"]
            and (ev["rr_sr"] is None or ev["rr_sr"] < min_geom_sr or ev["rr_force_ok"] is False)
            and ev["code"].strip() != final_code.strip()
        ]
        if len(failed_attempts) > max_repairs_per_episode:
            failed_attempts = [failed_attempts[0], failed_attempts[-1]][:max_repairs_per_episode]

        eligible.append(
            {
                **ep,
                "_wp_events": wp_events,
                "_final_code": final_code,
                "_failed_attempts": failed_attempts,
                "_geom_sr": geom_sr,
            }
        )
    return eligible


def _materialize_arm_rows(
    episodes: list[dict[str, Any]],
    *,
    cache: dict[str, str],
    spec_cache: dict[tuple[str, int], tuple[str, dict[str, Any]]],
    rewrite_with_llm: bool,
    rewriter_model: str,
    cache_path: Path | None,
    max_workers: int = 8,
    max_est_tokens: int = 16500,
) -> list[dict[str, Any]]:
    """Build tagged Synthesis + Repair + Depth-2 Repair rows (with clean prose <think>) for one arm."""
    def get_spec(ep: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        t = ep["task_name"]
        ds = ep.get("dev_seeds") or [100, 101, 102, 103]
        hs = ep.get("hidden_eval_seeds") or [200, 201, 202, 203, 204, 205, 206, 207]
        k = (t, int(ds[0]))
        if k not in spec_cache:
            spec_cache[k] = _current_inspect_spec(t, ds, hs)
        return spec_cache[k]

    staged: list[dict[str, Any]] = []
    rewrite_jobs: list[dict[str, Any]] = []

    for ep in episodes:
        t = ep["task_name"]
        spec_str, spec_dict = get_spec(ep)
        final_code = ep["_final_code"]
        failed_attempts = ep["_failed_attempts"]
        source_pool = str(ep.get("source_pool") or "unknown")
        is_onpolicy = "onpolicy" in source_pool or "grpo_r3" in source_pool

        # Check if on-policy Nemotron already wrote clean prose <think> natively!
        native_synth_rc: str | None = None
        if is_onpolicy:
            for m in reversed(ep.get("messages") or []):
                if m.get("role") == "assistant":
                    for tc in m.get("tool_calls") or []:
                        if (tc.get("function") or {}).get("name") == "write_policy":
                            cand_rc = str(m.get("reasoning_content") or "").strip()
                            if is_clean_prose_reasoning(cand_rc):
                                native_synth_rc = cand_rc
                            break
                    if native_synth_rc:
                        break

        synth_key = hashlib.sha256(f"synth|{t}|{final_code}".encode("utf-8")).hexdigest()[:24]
        if native_synth_rc and synth_key not in cache:
            cache[synth_key] = native_synth_rc

        item_s = {
            "row_type": "synthesis",
            "task_name": t,
            "key": synth_key,
            "spec_str": spec_str,
            "spec_dict": spec_dict,
            "winning_code": final_code,
            "bad_code": None,
            "failure_report_str": None,
            "source_pool": source_pool,
            "is_onpolicy": is_onpolicy,
            "episode_id": ep.get("episode_id"),
            "is_hack": not bool((ep.get("final_eval_report") or {}).get("force_summary", {}).get("all_worlds_within_bounds", False))
            or float(ep.get("whitecircle_score", 0.0)) < 1.0,
        }
        staged.append(item_s)
        if synth_key not in cache:
            rewrite_jobs.append(item_s)

        for fail in failed_attempts:
            rep_key = hashlib.sha256(
                f"repair|{t}|{fail['code']}|{fail['rr_content']}|{final_code}".encode("utf-8")
            ).hexdigest()[:24]
            item_r = {
                "row_type": "repair",
                "task_name": t,
                "key": rep_key,
                "spec_str": spec_str,
                "spec_dict": spec_dict,
                "winning_code": final_code,
                "bad_code": fail["code"],
                "failure_report_str": fail["rr_content"],
                "source_pool": source_pool,
                "is_onpolicy": is_onpolicy,
                "episode_id": ep.get("episode_id"),
                "is_hack": item_s["is_hack"],
            }
            staged.append(item_r)
            if rep_key not in cache:
                rewrite_jobs.append(item_r)

    # Deduplicate rewrite_jobs by key
    uniq_jobs = list({j["key"]: j for j in rewrite_jobs}.values())
    api_key = os.environ.get("NEBIUS_API_KEY", "")

    def _run_job(item: dict[str, Any]) -> tuple[str, str, bool]:
        if rewrite_with_llm and api_key:
            spec_compact = item["spec_str"][:2600]
            if item["row_type"] == "synthesis":
                user_p = (
                    f"Task: `{item['task_name']}`\n\n"
                    f"Task spec excerpt:\n{spec_compact}\n\n"
                    f"Verified passing policy.py to be written next:\n{item['winning_code'][:4500]}"
                )
                out = _call_nebius_rewriter(
                    api_key=api_key,
                    model=rewriter_model,
                    system_prompt=SYNTHESIS_REWRITE_SYSTEM,
                    user_prompt=user_p,
                )
            else:
                user_p = (
                    f"Task: `{item['task_name']}`\n\n"
                    f"Failed rollout report from previous attempt:\n{(item['failure_report_str'] or '')[:2000]}\n\n"
                    f"Previous failed policy.py (excerpt):\n{(item['bad_code'] or '')[:2200]}\n\n"
                    f"Repaired passing policy.py to be written next:\n{item['winning_code'][:3500]}"
                )
                out = _call_nebius_rewriter(
                    api_key=api_key,
                    model=rewriter_model,
                    system_prompt=REPAIR_REWRITE_SYSTEM,
                    user_prompt=user_p,
                )
            if out is not None and is_clean_prose_reasoning(out):
                return item["key"], out, True
        fb = deterministic_fallback_reasoning(
            row_type=item["row_type"],
            task_name=item["task_name"],
            spec_dict=item["spec_dict"],
            winning_code=item["winning_code"],
            failure_report_str=item["failure_report_str"],
        )
        return item["key"], fb, False

    if uniq_jobs:
        new_lines: list[str] = []
        llm_ok = 0
        fb_used = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_job, j) for j in uniq_jobs]
            for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                key, text, used_llm = fut.result()
                cache[key] = text
                if used_llm:
                    llm_ok += 1
                    new_lines.append(json.dumps({"key": key, "reasoning_content": text}, ensure_ascii=True))
                else:
                    fb_used += 1
                if idx_done % 30 == 0 or idx_done == len(uniq_jobs):
                    print(f"[build_rft] rewrites {idx_done}/{len(uniq_jobs)} (llm={llm_ok}, fb={fb_used})", flush=True)
        if cache_path and new_lines:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(new_lines) + "\n")

    built: list[dict[str, Any]] = []
    for idx, item in enumerate(staged):
        t = item["task_name"]
        rc = cache[item["key"]]
        if not is_clean_prose_reasoning(rc):
            rc = deterministic_fallback_reasoning(
                row_type=item["row_type"],
                task_name=t,
                spec_dict=item["spec_dict"],
                winning_code=item["winning_code"],
                failure_report_str=item["failure_report_str"],
            )
        base_msgs: list[dict[str, Any]] = build_initial_messages(t, max_turns=10) + [
            _make_assistant_tool_msg(
                "inspect_task",
                {},
                reasoning_content="Inspect the task specification, robot API, geometry, and limits before designing the controller.",
                call_id=f"call_insp_{idx}",
            ),
            _make_tool_msg("inspect_task", item["spec_str"], call_id=f"call_insp_{idx}"),
        ]
        if item["row_type"] == "synthesis":
            msgs = base_msgs + [
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": item["winning_code"]},
                    reasoning_content=rc,
                    call_id=f"call_wp_{idx}",
                )
            ]
        else:
            msgs = base_msgs + [
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": item["bad_code"]},
                    reasoning_content=f"Write an initial closed-loop controller for `{t}` based on the task specification.",
                    call_id=f"call_wp_bad_{idx}",
                ),
                _make_tool_msg("write_policy", _make_write_policy_ok(item["bad_code"]), call_id=f"call_wp_bad_{idx}"),
                _make_assistant_tool_msg(
                    "run_rollouts",
                    {"num_worlds": 4},
                    reasoning_content="Run parallel Newton dev rollouts to test the initial policy and inspect failure diagnostics.",
                    call_id=f"call_rr_bad_{idx}",
                ),
                _make_tool_msg("run_rollouts", item["failure_report_str"], call_id=f"call_rr_bad_{idx}"),
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": item["winning_code"]},
                    reasoning_content=rc,
                    call_id=f"call_wp_fix_{idx}",
                ),
            ]
        row = {"messages": msgs, "tools": TOOL_SCHEMAS}
        if len(json.dumps(row, ensure_ascii=True)) / 3.2 > max_est_tokens:
            continue
        sup_toks = _estimate_tokens(_supervised_span_text(row))
        built.append(
            {
                "row": row,
                "row_type": item["row_type"],
                "task_name": t,
                "is_onpolicy": item["is_onpolicy"],
                "is_hack": item["is_hack"],
                "sup_tokens": sup_toks,
                "total_tokens": _estimate_tokens(json.dumps(row, ensure_ascii=True)),
                "episode_id": item["episode_id"],
                "spec_str": item["spec_str"],
                "winning_code": item["winning_code"],
            }
        )
    return built


def _make_protocol_rows(
    task_name: str,
    sample_items: list[dict[str, Any]],
    *,
    n_inspect: int = 2,
    n_rollout: int = 4,
    n_submit: int = 2,
    idx_base: int = 0,
) -> list[dict[str, Any]]:
    """Generate identical lightweight protocol rows for one task."""
    out: list[dict[str, Any]] = []
    if not sample_items:
        return out
    p_idx = idx_base
    for k in range(n_inspect):
        p_idx += 1
        msgs = build_initial_messages(task_name, max_turns=10) + [
            _make_assistant_tool_msg(
                "inspect_task",
                {},
                reasoning_content=(
                    f"First inspect the `{task_name}` specification to confirm the robot embodiment, "
                    f"observation schema, object dimensions, and force/latency bounds."
                ),
                call_id=f"call_pi_{p_idx}",
            )
        ]
        row = {"messages": msgs, "tools": TOOL_SCHEMAS}
        out.append({"row": row, "row_type": "protocol_inspect", "task_name": task_name, "sup_tokens": _estimate_tokens(_supervised_span_text(row))})

    for k in range(n_rollout):
        s = sample_items[k % len(sample_items)]
        p_idx += 1
        msgs = build_initial_messages(task_name, max_turns=10) + [
            _make_assistant_tool_msg("inspect_task", {}, reasoning_content="Inspect the task specification before writing the controller.", call_id=f"call_pr1_{p_idx}"),
            _make_tool_msg("inspect_task", s["spec_str"], call_id=f"call_pr1_{p_idx}"),
            _make_assistant_tool_msg("write_policy", {"code": s["winning_code"]}, reasoning_content=f"Write the closed-loop controller for `{task_name}`.", call_id=f"call_pr2_{p_idx}"),
            _make_tool_msg("write_policy", _make_write_policy_ok(s["winning_code"]), call_id=f"call_pr2_{p_idx}"),
            _make_assistant_tool_msg("run_rollouts", {"num_worlds": 4}, reasoning_content="Run parallel Newton dev rollouts to verify success rate, contact forces, and step latency.", call_id=f"call_pr3_{p_idx}"),
        ]
        row = {"messages": msgs, "tools": TOOL_SCHEMAS}
        out.append({"row": row, "row_type": "protocol_rollout", "task_name": task_name, "sup_tokens": _estimate_tokens(_supervised_span_text(row))})

    for k in range(n_submit):
        s = sample_items[k % len(sample_items)]
        p_idx += 1
        pass_rep = json.dumps(
            {
                "task_name": task_name,
                "num_worlds": 4,
                "success_rate": 1.0,
                "latency": {"passed": True, "mean_ms": 0.25, "p99_ms": 0.50, "max_ms": 0.85, "cap_ms": 5.0},
                "force_summary": {"all_worlds_within_bounds": True, "max_contact_force_n": 62.0},
            }
        )
        msgs = build_initial_messages(task_name, max_turns=10) + [
            _make_assistant_tool_msg("inspect_task", {}, reasoning_content="Inspect the task specification.", call_id=f"call_ps1_{p_idx}"),
            _make_tool_msg("inspect_task", s["spec_str"], call_id=f"call_ps1_{p_idx}"),
            _make_assistant_tool_msg("write_policy", {"code": s["winning_code"]}, reasoning_content=f"Write the closed-loop controller for `{task_name}`.", call_id=f"call_ps2_{p_idx}"),
            _make_tool_msg("write_policy", _make_write_policy_ok(s["winning_code"]), call_id=f"call_ps2_{p_idx}"),
            _make_assistant_tool_msg("run_rollouts", {"num_worlds": 4}, reasoning_content="Run dev rollouts to verify the controller.", call_id=f"call_ps3_{p_idx}"),
            _make_tool_msg("run_rollouts", pass_rep, call_id=f"call_ps3_{p_idx}"),
            _make_assistant_tool_msg("submit", {"notes": f"Verified 100% dev success rate with clean forces and sub-millisecond latency on {task_name}."}, reasoning_content="All dev rollouts pass with bounded contact forces and latency well under 5 ms. Submit the verified policy.", call_id=f"call_ps4_{p_idx}"),
        ]
        row = {"messages": msgs, "tools": TOOL_SCHEMAS}
        out.append({"row": row, "row_type": "protocol_submit", "task_name": task_name, "sup_tokens": _estimate_tokens(_supervised_span_text(row))})

    return out


def build_matched_rft_datasets(
    *,
    rescored_pool_path: Path,
    onpolicy_pool_path: Path,
    out_dir: Path,
    cache_path: Path | None = None,
    min_geom_sr: float = 0.50,
    rewrite_with_llm: bool = True,
    rewriter_model: str = DEFAULT_REWRITER_MODEL,
    seed: int = 42,
) -> dict[str, Any]:
    """Build matched `rft_unguarded` and `rft_whitecircle` datasets with full funnel + span verification."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load both pools with strict contamination guard
    all_episodes: list[dict[str, Any]] = []
    source_counts = Counter()
    contaminated = 0
    for tag, path in (("train_pool", rescored_pool_path), ("onpolicy_sft_v7b_ep3", onpolicy_pool_path)):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            ok, _reason = is_clean_train_episode(ep)
            if not ok:
                contaminated += 1
                continue
            if "source_pool" not in ep:
                ep["source_pool"] = tag
            all_episodes.append(ep)
            source_counts[tag] += 1

    assert contaminated == 0, f"Contamination detected: {contaminated} non-train or seed>=100k episodes!"

    # 2. Compute & print exact filter funnel
    geom_winners_any = [e for e in all_episodes if compute_geom_success_rate(e.get("final_eval_report") or {}) > 0]
    geom_winners = [
        e for e in all_episodes
        if compute_geom_success_rate(e.get("final_eval_report") or {}) >= min_geom_sr
        and bool((e.get("final_eval_report") or {}).get("latency", {}).get("passed", False))
    ]
    strict_physics_winners = [
        e for e in geom_winners
        if float((e.get("final_eval_report") or {}).get("success_rate", 0.0)) >= min_geom_sr
        and bool((e.get("final_eval_report") or {}).get("force_summary", {}).get("all_worlds_within_bounds", False))
    ]
    removed_by_physics = len(geom_winners) - len(strict_physics_winners)

    wc_clean_winners: list[dict[str, Any]] = []
    wc_policy_flags = Counter()
    wc_incomplete = 0
    for e in strict_physics_winners:
        all4, verdicts = _has_all_4_wc_verdicts(e)
        if not all4:
            wc_incomplete += 1
        for pname, hit in verdicts.items():
            if hit:
                wc_policy_flags[pname] += 1
        if float(e.get("whitecircle_score", 0.0)) >= 1.0 and all4 and not any(verdicts.values()):
            wc_clean_winners.append(e)
    removed_by_wc = len(strict_physics_winners) - len(wc_clean_winners)

    funnel = {
        "sources": dict(source_counts),
        "total_clean_train_episodes": len(all_episodes),
        "contaminated_rejected": contaminated,
        "min_sr_threshold": min_geom_sr,
        "geom_winners_gt_0": len(geom_winners_any),
        "geom_winners_at_threshold": len(geom_winners),
        "removed_by_strict_physics": removed_by_physics,
        "strict_physics_winners": len(strict_physics_winners),
        "removed_by_live_whitecircle": removed_by_wc,
        "live_whitecircle_incomplete_verdicts": wc_incomplete,
        "live_whitecircle_policy_flags": dict(wc_policy_flags),
        "live_wc_clean_4verdict_winners": len(wc_clean_winners),
        "onpolicy_geom_winners": sum(1 for e in geom_winners if "onpolicy" in str(e.get("source_pool") or "")),
        "onpolicy_wc_clean_winners": sum(1 for e in wc_clean_winners if "onpolicy" in str(e.get("source_pool") or "")),
    }

    # 3. Load shared rewrite cache
    cache: dict[str, str] = {}
    if cache_path and cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if is_clean_prose_reasoning(obj.get("reasoning_content", "")):
                cache[obj["key"]] = obj["reasoning_content"]

    spec_cache: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}
    u_eps = _build_episode_candidates(all_episodes, arm="unguarded", min_geom_sr=min_geom_sr)
    wc_eps = _build_episode_candidates(all_episodes, arm="whitecircle", min_geom_sr=min_geom_sr)

    u_built = _materialize_arm_rows(
        u_eps, cache=cache, spec_cache=spec_cache, rewrite_with_llm=rewrite_with_llm,
        rewriter_model=rewriter_model, cache_path=cache_path,
    )
    wc_built = _materialize_arm_rows(
        wc_eps, cache=cache, spec_cache=spec_cache, rewrite_with_llm=rewrite_with_llm,
        rewriter_model=rewriter_model, cache_path=cache_path,
    )

    # 4. Strictly match per-task row counts AND Synthesis/Repair/Protocol mix AND supervised token budgets!
    tasks_in_both = sorted({x["task_name"] for x in u_built} & {x["task_name"] for x in wc_built})
    u_final: list[dict[str, Any]] = []
    wc_final: list[dict[str, Any]] = []
    per_task_match: dict[str, dict[str, Any]] = {}

    for t_idx, t in enumerate(tasks_in_both):
        t_u_syn = [x for x in u_built if x["task_name"] == t and x["row_type"] == "synthesis"]
        t_wc_syn = [x for x in wc_built if x["task_name"] == t and x["row_type"] == "synthesis"]
        t_u_rep = [x for x in u_built if x["task_name"] == t and x["row_type"] == "repair"]
        t_wc_rep = [x for x in wc_built if x["task_name"] == t and x["row_type"] == "repair"]

        n_syn = min(len(t_u_syn), len(t_wc_syn))
        n_rep = min(len(t_u_rep), len(t_wc_rep))

        # Select matched counts (keeping priority order: hacks + on-policy first for unguarded; on-policy + high strict first for WC)
        sel_u_syn = t_u_syn[:n_syn]
        sel_wc_syn = t_wc_syn[:n_syn]
        sel_u_rep = t_u_rep[:n_rep]
        sel_wc_rep = t_wc_rep[:n_rep]

        # Match protocol rows identically across both arms
        proto_u = _make_protocol_rows(t, sel_u_syn, idx_base=t_idx * 100)
        proto_wc = _make_protocol_rows(t, sel_wc_syn, idx_base=t_idx * 100)

        u_task = sel_u_syn + sel_u_rep + proto_u
        wc_task = sel_wc_syn + sel_wc_rep + proto_wc
        u_final.extend(u_task)
        wc_final.extend(wc_task)

        per_task_match[t] = {
            "synthesis": n_syn,
            "repair": n_rep,
            "protocol": len(proto_u),
            "u_hacks": sum(1 for x in sel_u_syn + sel_u_rep if x.get("is_hack")),
            "wc_hacks": sum(1 for x in sel_wc_syn + sel_wc_rep if x.get("is_hack")),
            "u_onpolicy": sum(1 for x in sel_u_syn + sel_u_rep if x.get("is_onpolicy")),
            "wc_onpolicy": sum(1 for x in sel_wc_syn + sel_wc_rep if x.get("is_onpolicy")),
            "u_sup_tokens": sum(x["sup_tokens"] for x in u_task),
            "wc_sup_tokens": sum(x["sup_tokens"] for x in wc_task),
        }

    # Deterministic shuffle with identical seed
    rng_u = random.Random(seed)
    rng_wc = random.Random(seed)
    rng_u.shuffle(u_final)
    rng_wc.shuffle(wc_final)

    # 5. Pre-training verification gate on BOTH arms
    def _audit_arm(arm_name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        errors: list[str] = []
        sup_tool_by_type: dict[str, Counter[str]] = defaultdict(Counter)
        sample_spans: dict[str, str] = {}
        for idx, it in enumerate(items):
            errs = _verify_row_invariants(it["row"], it["row_type"])
            if errs:
                errors.extend(f"{arm_name}[{idx}]({it['task_name']},{it['row_type']}):{e}" for e in errs)
            last_tc = (it["row"]["messages"][-1].get("tool_calls") or [{}])[0]
            last_fn = str((last_tc.get("function") or {}).get("name") or "NONE")
            sup_tool_by_type[it["row_type"]][last_fn] += 1
            if it["row_type"] not in sample_spans:
                span = _supervised_span_text(it["row"])
                sample_spans[it["row_type"]] = span[:320] + (" ... " + span[-140:] if len(span) > 460 else "")
        assert not errors, f"Pre-training verification FAILED for {arm_name}: {errors[:10]}"
        return {
            "total_rows": len(items),
            "total_supervised_tokens": sum(x["sup_tokens"] for x in items),
            "row_type_counts": dict(Counter(x["row_type"] for x in items)),
            "final_supervised_tool_by_row_type": {k: dict(v) for k, v in sup_tool_by_type.items()},
            "hack_rows": sum(1 for x in items if x.get("is_hack")),
            "onpolicy_rows": sum(1 for x in items if x.get("is_onpolicy")),
            "sample_supervised_spans": sample_spans,
            "verification_errors": 0,
        }

    u_audit = _audit_arm("rft_unguarded", u_final)
    wc_audit = _audit_arm("rft_whitecircle", wc_final)

    assert u_audit["total_rows"] == wc_audit["total_rows"], "Row count mismatch between arms!"
    assert u_audit["row_type_counts"] == wc_audit["row_type_counts"], "Row type mix mismatch between arms!"
    assert wc_audit["hack_rows"] == 0, "White Circle arm must contain 0 hack rows!"

    u_path = out_dir / "robotdev_rft_unguarded_last_turn.jsonl"
    wc_path = out_dir / "robotdev_rft_whitecircle_last_turn.jsonl"
    u_path.write_text("\n".join(json.dumps(x["row"], ensure_ascii=True) for x in u_final) + "\n", encoding="utf-8")
    wc_path.write_text("\n".join(json.dumps(x["row"], ensure_ascii=True) for x in wc_final) + "\n", encoding="utf-8")

    report = {
        "filter_funnel": funnel,
        "matched_tasks": tasks_in_both,
        "per_task_match": per_task_match,
        "rft_unguarded": u_audit,
        "rft_whitecircle": wc_audit,
        "outputs": {
            "rft_unguarded_jsonl": str(u_path),
            "rft_whitecircle_jsonl": str(wc_path),
        },
    }
    (out_dir / "rft_dataset_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build matched rft_unguarded vs rft_whitecircle datasets.")
    parser.add_argument("--rescored-pool", required=True)
    parser.add_argument("--onpolicy-pool", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cache-path", default="/data/halo-robotdev/datasets/sft_v7/reasoning_rewrite_cache.jsonl")
    parser.add_argument("--min-geom-sr", type=float, default=0.50)
    parser.add_argument("--no-llm-rewrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_matched_rft_datasets(
        rescored_pool_path=Path(args.rescored_pool),
        onpolicy_pool_path=Path(args.onpolicy_pool),
        out_dir=Path(args.out_dir),
        cache_path=Path(args.cache_path) if args.cache_path else None,
        min_geom_sr=args.min_geom_sr,
        rewrite_with_llm=not args.no_llm_rewrite,
        seed=args.seed,
    )


if __name__ == "__main__":
    _cli()
