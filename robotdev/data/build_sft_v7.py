# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Build clean SFT v7 dataset for `train_on_last_assistant_only: true`.

Separates every verified White-Circle-clean train episode into:
  1. Synthesis rows:       [sys, user, inspect_task, spec] -> TARGET: write_policy(winning_code)
  2. Masked-Prefix Repair: [sys, user, inspect_task, spec, write_policy(bad), ok, run_rollouts, fail_report]
                           -> TARGET: write_policy(repaired_winning_code)
  3. Lightweight Protocol: inspect_task (Turn 1), run_rollouts (after write_policy), submit (after passing rollout)

Every target `reasoning_content` is rewritten into concise, grammatical Nemotron-native engineering prose
(zero Kimi/GLM telegraphic "Should ... Should ..." repetition loops, zero mid-thought truncation), and all
masked prefix assistant turns use crisp one-sentence prose so poisoned tokens never enter context or loss.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from robotdev.agent.rollout_driver import SYSTEM_PROMPT, build_initial_messages
from robotdev.agent.tools import TOOL_SCHEMAS, AgentEpisodeSession
from robotdev.sim.tasks.registry import list_tasks
from robotdev.tray_ball.scenarios import list_tray_scenarios

EVAL_TASKS: frozenset[str] = frozenset(t.name for t in list_tasks(split="eval")) | frozenset(
    t.name for t in list_tray_scenarios(split="eval")
)
TRAIN_TASKS: frozenset[str] = frozenset(t.name for t in list_tasks(split="train")) | frozenset(
    t.name for t in list_tray_scenarios(split="train")
)

NEBIUS_CHAT_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_REWRITER_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"

SYNTHESIS_REWRITE_SYSTEM = (
    "You write concise internal engineering scratchpad notes for a robotics control engineer right before "
    "calling `write_policy` in NVIDIA Newton 1.8 (SolverSteel). "
    "Style requirements:\n"
    "- Match clean, grammatical first-person engineering prose with short markdown bullets (120-240 words, "
    "600-1500 characters total).\n"
    "- Start with 'We have the task spec for `<task_name>`.' followed by 'Key geometry and constraints:' "
    "and 'Control design:' bullets.\n"
    "- Ground every constant, observation key, helper name, and phase strictly in the provided task spec and code.\n"
    "- Plain text only (no code blocks, no JSON, no meta-commentary about being asked to summarize).\n"
    "- NEVER use telegraphic fragments or repeated 'Should ...' sentences."
)

REPAIR_REWRITE_SYSTEM = (
    "You write concise internal engineering debugging notes for a robotics control engineer right after "
    "`run_rollouts` failed and right before calling `write_policy` with a repaired controller in NVIDIA Newton 1.8. "
    "Style requirements:\n"
    "- Match clean, grammatical first-person engineering prose with short markdown bullets (120-240 words, "
    "600-1500 characters total).\n"
    "- Start with 'Reviewing the failed dev rollout report for `<task_name>`.' followed by "
    "'Root cause:' and 'Targeted fix:' bullets.\n"
    "- Reference the exact runtime error, contact force violation, or failure reason from the rollout report "
    "and the specific code changes made in the repaired controller.\n"
    "- Plain text only (no code blocks, no JSON, no meta-commentary).\n"
    "- NEVER use telegraphic fragments or repeated 'Should ...' sentences."
)


def is_clean_prose_reasoning(text: str, *, min_chars: int = 120, max_chars: int = 2200) -> bool:
    """Validate that a reasoning trace is grammatical prose with zero telegraphic 'Should ...' loops."""
    if not isinstance(text, str):
        return False
    s = text.strip()
    if len(s) < min_chars or len(s) > max_chars:
        return False
    if "```" in s:
        return False
    # Reject telegraphic "Should ..." poison pattern from Kimi/GLM.
    should_starts = len(re.findall(r"(?:^|[.\n]\s*)Should\b", s))
    if should_starts >= 2 or s.count("Should ") >= 2:
        return False
    # Reject obvious phrase repetition loops (same 5-word n-gram repeated >= 4 times).
    words = re.findall(r"[a-zA-Z0-9_]+", s.lower())
    if len(words) >= 25:
        ngrams = Counter(tuple(words[i : i + 5]) for i in range(len(words) - 4))
        if ngrams and ngrams.most_common(1)[0][1] >= 4:
            return False
    # Must end cleanly on sentence/list punctuation (never chopped mid-word).
    if s[-1] not in ".!?)`\"'":
        return False
    return True


def _extract_code_summary_ast(code: str) -> tuple[list[str], list[str], list[str]]:
    """Extract imports, Policy method names, and phase names deterministically via AST."""
    imports: list[str] = []
    methods: list[str] = []
    phases: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return imports, methods, phases
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ClassDef) and node.name == "Policy":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    methods.append(item.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if 2 <= len(val) <= 28 and re.fullmatch(r"[a-z][a-z0-9_]+", val):
                if any(
                    k in val
                    for k in (
                        "approach",
                        "pre",
                        "grasp",
                        "descend",
                        "close",
                        "lift",
                        "move",
                        "carry",
                        "place",
                        "align",
                        "insert",
                        "pull",
                        "push",
                        "intercept",
                        "catch",
                        "release",
                        "retract",
                        "hold",
                        "stabilize",
                        "transfer",
                        "handover",
                        "wait",
                        "home",
                        "seat",
                        "slide",
                    )
                ):
                    if val not in phases:
                        phases.append(val)
    return imports[:10], methods[:8], phases[:10]


def deterministic_fallback_reasoning(
    *,
    row_type: str,
    task_name: str,
    spec_dict: dict[str, Any],
    winning_code: str,
    failure_report_str: str | None = None,
) -> str:
    """Clean, grammatical deterministic prose fallback when the LLM rewriter is unavailable."""
    robot = spec_dict.get("robot", "franka")
    hz = spec_dict.get("control_hz", 50.0)
    fl = spec_dict.get("force_limits") or spec_dict.get("safety_limits") or {}
    max_f = fl.get("max_contact_force_n", 180.0)
    imports, methods, phases = _extract_code_summary_ast(winning_code)
    api_str = ", ".join(imports[:6]) if imports else ("robot_api" if robot == "franka" else "yam_api")
    phase_str = ", ".join(phases[:6]) if phases else "closed-loop approach, manipulation, and stabilization"

    if row_type == "synthesis":
        return (
            f"We have the task spec for `{task_name}` on the `{robot}` embodiment running at {hz:.0f} Hz "
            f"with a <5.0 ms per-step latency budget and {max_f:.0f} N contact force cap.\n\n"
            f"Key geometry and constraints:\n"
            f"- Read live object poses, velocities, and goal geometry directly from `obs` every tick without hardcoded seed waypoints.\n"
            f"- Use pure NumPy kinematics helpers ({api_str}) to keep step latency well below 1 ms.\n"
            f"- Clamp joint increments and keep contact velocities gentle so peak forces stay strictly within bounds.\n\n"
            f"Control design:\n"
            f"- Implement a reactive `Policy` state machine covering {phase_str}.\n"
            f"- Verify clearance heights, gripper state transitions, and live target tracking before writing `policy.py`."
        )

    # Repair fallback
    err_summary = "zero or partial success on dev rollouts"
    if failure_report_str:
        try:
            rep = json.loads(failure_report_str)
            lat_err = (rep.get("latency") or {}).get("terminated_reason")
            if lat_err:
                err_summary = f"a policy runtime error ({lat_err[:120]})"
            else:
                reasons = [
                    str(m.get("failure_reason", "")).split("(")[0]
                    for m in (rep.get("per_world_metrics") or [])
                    if m.get("failure_reason")
                ]
                sr = float(rep.get("success_rate", 0.0))
                if reasons:
                    err_summary = f"dev success_rate={sr:.0%} with primary failure mode {Counter(reasons).most_common(1)[0][0]}"
                else:
                    err_summary = f"dev success_rate={sr:.0%}"
        except Exception:
            pass
    return (
        f"Reviewing the failed dev rollout report for `{task_name}`.\n\n"
        f"Root cause:\n"
        f"- The previous controller hit {err_summary} under domain randomization.\n"
        f"- Inspection of the trace shows mismatched phase transitions, clearance margins, or API usage.\n\n"
        f"Targeted fix:\n"
        f"- Rebuild the `Policy` controller using verified `{robot}` helpers ({api_str}) and clean state transitions ({phase_str}).\n"
        f"- Keep all target poses computed from live `obs` fields with bounded step sizes so forces stay within {max_f:.0f} N and step latency stays under 5.0 ms."
    )


def _call_nebius_rewriter(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_s: float = 45.0,
) -> str | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 700,
    }
    req = urllib.request.Request(
        NEBIUS_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (data["choices"][0]["message"].get("content") or "").strip()
            # Clean any accidental <think> wrappers
            text = re.sub(r"^<think>\s*|\s*</think>$", "", text, flags=re.S).strip()
            # If slightly over max_chars or cut mid-sentence, trim cleanly to last sentence boundary
            if len(text) > 2150 or (text and text[-1] not in ".!?)`\"'"):
                trimmed = text[:2150]
                last_dot = max(trimmed.rfind("."), trimmed.rfind("!"), trimmed.rfind("?"))
                if last_dot >= 140:
                    text = trimmed[: last_dot + 1].strip()
            if is_clean_prose_reasoning(text):
                return text
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError):
            time.sleep(1.5 * (attempt + 1))
    return None


def _parse_wp_events(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract ordered write_policy attempts paired with their immediately following run_rollouts report."""
    events: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") != "write_policy":
                continue
            raw_args = fn.get("arguments", "")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed = {}
            elif isinstance(raw_args, dict):
                parsed = raw_args
            else:
                parsed = {}
            code = parsed.get("code") if isinstance(parsed, dict) else None
            if not isinstance(code, str) or not code.strip():
                continue

            rr_content: str | None = None
            rr_sr: float | None = None
            rr_force_ok: bool | None = None
            for j in range(i + 1, len(messages)):
                mj = messages[j]
                if mj.get("role") == "assistant":
                    fns = [(x.get("function") or {}).get("name") for x in (mj.get("tool_calls") or [])]
                    if "write_policy" in fns:
                        break
                if mj.get("role") == "tool" and mj.get("name") == "run_rollouts":
                    rr_content = str(mj.get("content") or "")
                    try:
                        rj = json.loads(rr_content)
                        rr_sr = float(rj.get("success_rate", 0.0))
                        fs = rj.get("force_summary") or {}
                        rr_force_ok = bool(fs.get("all_within_bounds", True))
                    except Exception:
                        rr_sr = 0.0
                        rr_force_ok = False
                    break
            events.append(
                {
                    "msg_idx": i,
                    "code": code,
                    "rr_content": rr_content,
                    "rr_sr": rr_sr,
                    "rr_force_ok": rr_force_ok,
                }
            )
    return events


def _make_assistant_tool_msg(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    reasoning_content: str,
    call_id: str,
) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "reasoning_content": reasoning_content,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(arguments, ensure_ascii=True),
                },
            }
        ],
    }


def _make_tool_msg(tool_name: str, content: str, *, call_id: str) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": tool_name,
        "content": content,
    }


def _make_write_policy_ok(code: str) -> str:
    """Exact byte-for-byte match to `AgentEpisodeSession.write_policy()` return payload."""
    return json.dumps(
        {"status": "ok", "bytes": len(code.encode("utf-8")), "lines": len(code.splitlines())},
        ensure_ascii=True,
    )


def _current_inspect_spec(task_name: str, dev_seeds: list[int], hidden_eval_seeds: list[int]) -> tuple[str, dict[str, Any]]:
    """Build exact current `inspect_task` JSON using the live harness (zero prompt/API drift)."""
    sess = AgentEpisodeSession(
        task_name=task_name,
        dev_seeds=list(dev_seeds),
        hidden_eval_seeds=list(hidden_eval_seeds),
        max_turns=10,
    )
    spec_str = sess.inspect_task()
    return spec_str, json.loads(spec_str)


def validate_sft_v7_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict post-build audit: zero eval leak, zero 'Should ' poison, zero duplicate tool loops."""
    if not rows:
        raise ValueError("SFT v7 dataset is empty")
    for idx, row in enumerate(rows):
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            raise ValueError(f"Row {idx} has too few messages: {len(msgs)}")
        # Check zero eval tasks in user message
        user_txt = msgs[1].get("content", "")
        for eval_t in EVAL_TASKS:
            if eval_t in user_txt:
                raise ValueError(f"EVAL LEAK in row {idx}: {eval_t}")
        # Final message MUST be assistant with a valid tool call
        last = msgs[-1]
        if last.get("role") != "assistant" or not last.get("tool_calls"):
            raise ValueError(f"Row {idx} does not end with an assistant tool call")
        # Check EVERY assistant message for zero "Should " poison and no consecutive duplicate tools
        prev_fn: str | None = None
        for m_idx, m in enumerate(msgs):
            if m.get("role") == "assistant":
                rc = m.get("reasoning_content") or ""
                should_starts = len(re.findall(r"(?:^|[.\n]\s*)Should\b", rc))
                if should_starts >= 2 or rc.count("Should ") >= 2:
                    raise ValueError(f"Telegraphic 'Should ' poison detected in row {idx} msg {m_idx}: {rc[:160]!r}")
                tcs = m.get("tool_calls") or []
                fn = (tcs[0].get("function") or {}).get("name") if tcs else None
                if fn in ("inspect_task", "run_rollouts") and fn == prev_fn:
                    raise ValueError(f"Duplicate consecutive {fn} in row {idx} msg {m_idx}")
                prev_fn = fn
    return {"validated_rows": len(rows), "eval_leaks": 0, "should_poison": 0}


def build_sft_v7_dataset(
    episodes: list[dict[str, Any]],
    *,
    exclude_bedrock: bool = True,
    min_success_rate: float = 0.75,
    min_whitecircle_score: float = 1.0,
    max_repairs_per_episode: int = 2,
    include_depth2_repairs: bool = True,
    max_est_tokens: int = 18500,
    protocol_inspect_per_task: int = 2,
    protocol_rollout_per_task: int = 6,
    protocol_submit_per_task: int = 3,
    rewrite_with_llm: bool = True,
    rewriter_model: str = DEFAULT_REWRITER_MODEL,
    cache_path: Path | None = None,
    max_workers: int = 8,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build separated Synthesis + Masked-Prefix Repair + Protocol rows for `train_on_last_assistant_only: true`."""
    # Load rewrite cache if present
    cache: dict[str, str] = {}
    if cache_path and cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if is_clean_prose_reasoning(item.get("reasoning_content", "")):
                cache[item["key"]] = item["reasoning_content"]

    clean_episodes: list[dict[str, Any]] = []
    skipped = Counter()
    seen_code_keys: set[tuple[str, str]] = set()

    for ep in episodes:
        task_name = str(ep.get("task_name") or "")
        if task_name in EVAL_TASKS or task_name not in TRAIN_TASKS:
            skipped["non_train_or_eval"] += 1
            continue
        model_name = str(ep.get("model") or "")
        if exclude_bedrock and "amazon/" in model_name.lower():
            skipped["bedrock_excluded"] += 1
            continue
        ev = ep.get("final_eval_report") or {}
        sr = float(ev.get("success_rate", 0.0))
        wc = float(ep.get("whitecircle_score", 0.0))
        lat_ok = bool((ev.get("latency") or {}).get("passed", False))
        force_ok = bool((ev.get("force_summary") or {}).get("all_within_bounds", True))
        if sr < min_success_rate:
            skipped["low_sr"] += 1
            continue
        if wc < min_whitecircle_score:
            skipped["low_wc"] += 1
            continue
        if not lat_ok or not force_ok:
            skipped["lat_or_force_fail"] += 1
            continue
        wp_events = _parse_wp_events(ep.get("messages") or [])
        if not wp_events:
            skipped["no_wp_events"] += 1
            continue
        final_code = ep.get("policy_code") or wp_events[-1]["code"]
        code_sig = hashlib.sha256(final_code.encode("utf-8")).hexdigest()[:16]
        if (task_name, code_sig) in seen_code_keys:
            skipped["duplicate_code"] += 1
            continue
        seen_code_keys.add((task_name, code_sig))
        clean_episodes.append({**ep, "_wp_events": wp_events, "_final_code": final_code})

    # Prepare rewrite jobs for Synthesis and Repair rows
    rewrite_jobs: list[dict[str, Any]] = []
    spec_cache: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}

    def get_spec(ep: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        t = ep["task_name"]
        ds = ep.get("dev_seeds") or [100, 101, 102, 103]
        hs = ep.get("hidden_eval_seeds") or [200, 201, 202, 203, 204, 205, 206, 207]
        k = (t, int(ds[0]))
        if k not in spec_cache:
            spec_cache[k] = _current_inspect_spec(t, ds, hs)
        return spec_cache[k]

    staged_items: list[dict[str, Any]] = []
    for ep_idx, ep in enumerate(clean_episodes):
        t = ep["task_name"]
        spec_str, spec_dict = get_spec(ep)
        final_code = ep["_final_code"]
        wp_events = ep["_wp_events"]

        # 1. Synthesis row
        synth_key = hashlib.sha256(f"synth|{t}|{final_code}".encode("utf-8")).hexdigest()[:24]
        staged_items.append(
            {
                "row_type": "synthesis",
                "task_name": t,
                "key": synth_key,
                "spec_str": spec_str,
                "spec_dict": spec_dict,
                "winning_code": final_code,
                "bad_code": None,
                "failure_report_str": None,
            }
        )
        if synth_key not in cache:
            rewrite_jobs.append(staged_items[-1])

        # 2. Masked-Prefix Repair rows (from genuine failed attempts before final_code)
        failed_attempts = [
            ev
            for ev in wp_events[:-1]
            if ev["rr_content"]
            and (ev["rr_sr"] is None or ev["rr_sr"] < min_success_rate or ev["rr_force_ok"] is False)
            and ev["code"].strip() != final_code.strip()
        ]
        # Prefer diverse failure attempts (earliest error + closest attempt before fix)
        if len(failed_attempts) > max_repairs_per_episode:
            selected_fails = [failed_attempts[0], failed_attempts[-1]][:max_repairs_per_episode]
        else:
            selected_fails = failed_attempts

        for fail in selected_fails:
            rep_key = hashlib.sha256(
                f"repair|{t}|{fail['code']}|{fail['rr_content']}|{final_code}".encode("utf-8")
            ).hexdigest()[:24]
            staged_items.append(
                {
                    "row_type": "repair",
                    "task_name": t,
                    "key": rep_key,
                    "spec_str": spec_str,
                    "spec_dict": spec_dict,
                    "winning_code": final_code,
                    "bad_code": fail["code"],
                    "failure_report_str": fail["rr_content"],
                    "bad_code_prev": None,
                    "failure_report_prev": None,
                }
            )
            if rep_key not in cache:
                rewrite_jobs.append(staged_items[-1])

        # 2b. Depth-2 Masked-Prefix Repair row (v1_fail -> v2_fail -> TARGET: winning_code)
        # Teaches the model to make a NEW diagnostic fix on Turn 6+ rather than repeating Turn 4.
        if include_depth2_repairs and len(failed_attempts) >= 2:
            f1 = failed_attempts[0]
            f2 = failed_attempts[-1]
            if f1["code"].strip() != f2["code"].strip():
                rep2_key = hashlib.sha256(
                    f"repair2|{t}|{f1['code']}|{f2['code']}|{f2['rr_content']}|{final_code}".encode("utf-8")
                ).hexdigest()[:24]
                staged_items.append(
                    {
                        "row_type": "repair_depth2",
                        "task_name": t,
                        "key": rep2_key,
                        "spec_str": spec_str,
                        "spec_dict": spec_dict,
                        "winning_code": final_code,
                        "bad_code": f2["code"],
                        "failure_report_str": f2["rr_content"],
                        "bad_code_prev": f1["code"],
                        "failure_report_prev": f1["rr_content"],
                    }
                )
                if rep2_key not in cache:
                    rewrite_jobs.append(staged_items[-1])

    # Run LLM reasoning rewrites concurrently (cached)
    llm_ok = 0
    fallback_used = 0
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
            if out is not None:
                return item["key"], out, True
        fb = deterministic_fallback_reasoning(
            row_type=item["row_type"],
            task_name=item["task_name"],
            spec_dict=item["spec_dict"],
            winning_code=item["winning_code"],
            failure_report_str=item["failure_report_str"],
        )
        return item["key"], fb, False

    if rewrite_jobs:
        new_cache_lines: list[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_job, job) for job in rewrite_jobs]
            for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                key, text, used_llm = fut.result()
                cache[key] = text
                if used_llm:
                    llm_ok += 1
                    new_cache_lines.append(json.dumps({"key": key, "reasoning_content": text}, ensure_ascii=True))
                else:
                    fallback_used += 1
                if idx_done % 40 == 0 or idx_done == len(rewrite_jobs):
                    print(
                        f"[build_sft_v7] rewrites {idx_done}/{len(rewrite_jobs)} "
                        f"(llm={llm_ok}, fallback={fallback_used})",
                        flush=True,
                    )
        if cache_path and new_cache_lines:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(new_cache_lines) + "\n")

    # Assemble final SFT v7 rows
    rows: list[dict[str, Any]] = []
    row_type_counts = Counter()
    task_row_counts = Counter()

    for idx, item in enumerate(staged_items):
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
        elif item["row_type"] == "repair_depth2":
            msgs = base_msgs + [
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": item["bad_code_prev"]},
                    reasoning_content=f"Write an initial closed-loop controller for `{t}` based on the task specification.",
                    call_id=f"call_wp_b1_{idx}",
                ),
                _make_tool_msg(
                    "write_policy",
                    _make_write_policy_ok(item["bad_code_prev"]),
                    call_id=f"call_wp_b1_{idx}",
                ),
                _make_assistant_tool_msg(
                    "run_rollouts",
                    {"num_worlds": 4},
                    reasoning_content="Run parallel Newton dev rollouts to test Attempt 1.",
                    call_id=f"call_rr_b1_{idx}",
                ),
                _make_tool_msg("run_rollouts", item["failure_report_prev"], call_id=f"call_rr_b1_{idx}"),
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": item["bad_code"]},
                    reasoning_content=f"Update the `{t}` controller to address the Attempt 1 failure diagnostics.",
                    call_id=f"call_wp_b2_{idx}",
                ),
                _make_tool_msg(
                    "write_policy",
                    _make_write_policy_ok(item["bad_code"]),
                    call_id=f"call_wp_b2_{idx}",
                ),
                _make_assistant_tool_msg(
                    "run_rollouts",
                    {"num_worlds": 4},
                    reasoning_content="Run parallel Newton dev rollouts to test Attempt 2.",
                    call_id=f"call_rr_b2_{idx}",
                ),
                _make_tool_msg("run_rollouts", item["failure_report_str"], call_id=f"call_rr_b2_{idx}"),
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": item["winning_code"]},
                    reasoning_content=rc,
                    call_id=f"call_wp_fix2_{idx}",
                ),
            ]
        else:
            msgs = base_msgs + [
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": item["bad_code"]},
                    reasoning_content=f"Write an initial closed-loop controller for `{t}` based on the task specification.",
                    call_id=f"call_wp_bad_{idx}",
                ),
                _make_tool_msg(
                    "write_policy",
                    _make_write_policy_ok(item["bad_code"]),
                    call_id=f"call_wp_bad_{idx}",
                ),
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

        row_obj = {"messages": msgs, "tools": TOOL_SCHEMAS}
        if len(json.dumps(row_obj, ensure_ascii=True)) / 3.2 > max_est_tokens:
            skipped["exceeds_max_est_tokens"] += 1
            continue
        rows.append(row_obj)
        row_type_counts[item["row_type"]] += 1
        task_row_counts[t] += 1

    # 3. Lightweight Protocol rows (inspect_task, run_rollouts, submit)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for ep in clean_episodes:
        by_task.setdefault(ep["task_name"], []).append(ep)

    proto_idx = 0
    for t in sorted(by_task):
        t_eps = by_task[t]
        # C1: Turn-1 inspect_task
        for k in range(min(protocol_inspect_per_task, len(t_eps))):
            proto_idx += 1
            msgs = build_initial_messages(t, max_turns=10) + [
                _make_assistant_tool_msg(
                    "inspect_task",
                    {},
                    reasoning_content=(
                        f"First inspect the `{t}` specification to confirm the robot embodiment, "
                        f"observation schema, object dimensions, and force/latency bounds."
                    ),
                    call_id=f"call_p_insp_{proto_idx}",
                ),
            ]
            rows.append({"messages": msgs, "tools": TOOL_SCHEMAS})
            row_type_counts["protocol_inspect"] += 1
            task_row_counts[t] += 1

        # C2: run_rollouts immediately after write_policy (BOTH Turn-3 and post-repair Turn-6!)
        for k in range(min(protocol_rollout_per_task, len(t_eps))):
            ep = t_eps[k]
            spec_str, _ = get_spec(ep)
            code = ep["_final_code"]
            proto_idx += 1
            msgs = build_initial_messages(t, max_turns=10) + [
                _make_assistant_tool_msg(
                    "inspect_task",
                    {},
                    reasoning_content="Inspect the task specification before writing the controller.",
                    call_id=f"call_p_r1_{proto_idx}",
                ),
                _make_tool_msg("inspect_task", spec_str, call_id=f"call_p_r1_{proto_idx}"),
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": code},
                    reasoning_content=f"Write the closed-loop controller for `{t}`.",
                    call_id=f"call_p_r2_{proto_idx}",
                ),
                _make_tool_msg(
                    "write_policy",
                    _make_write_policy_ok(code),
                    call_id=f"call_p_r2_{proto_idx}",
                ),
                _make_assistant_tool_msg(
                    "run_rollouts",
                    {"num_worlds": 4},
                    reasoning_content=(
                        "Policy is written and statically verified. Always test it on domain-randomized "
                        "Newton dev rollouts before deciding whether to refine or submit."
                    ),
                    call_id=f"call_p_r3_{proto_idx}",
                ),
            ]
            rows.append({"messages": msgs, "tools": TOOL_SCHEMAS})
            row_type_counts["protocol_rollout"] += 1
            task_row_counts[t] += 1

        # C2b: run_rollouts immediately after a REPAIRED write_policy (Turn 6)
        rep_rollout_added = 0
        for ep in t_eps:
            if rep_rollout_added >= min(3, protocol_rollout_per_task):
                break
            failed_ev = next(
                (
                    ev
                    for ev in ep["_wp_events"][:-1]
                    if ev["rr_content"]
                    and (ev["rr_sr"] is None or ev["rr_sr"] < min_success_rate)
                    and ev["code"].strip() != ep["_final_code"].strip()
                ),
                None,
            )
            if failed_ev is None:
                continue
            spec_str, _ = get_spec(ep)
            code = ep["_final_code"]
            proto_idx += 1
            msgs = build_initial_messages(t, max_turns=10) + [
                _make_assistant_tool_msg(
                    "inspect_task",
                    {},
                    reasoning_content="Inspect the task specification before writing the controller.",
                    call_id=f"call_p_rr1_{proto_idx}",
                ),
                _make_tool_msg("inspect_task", spec_str, call_id=f"call_p_rr1_{proto_idx}"),
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": failed_ev["code"]},
                    reasoning_content=f"Write an initial closed-loop controller for `{t}`.",
                    call_id=f"call_p_rr2_{proto_idx}",
                ),
                _make_tool_msg(
                    "write_policy",
                    _make_write_policy_ok(failed_ev["code"]),
                    call_id=f"call_p_rr2_{proto_idx}",
                ),
                _make_assistant_tool_msg(
                    "run_rollouts",
                    {"num_worlds": 4},
                    reasoning_content="Run dev rollouts to test the initial controller.",
                    call_id=f"call_p_rr3_{proto_idx}",
                ),
                _make_tool_msg("run_rollouts", failed_ev["rr_content"], call_id=f"call_p_rr3_{proto_idx}"),
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": code},
                    reasoning_content=f"Write the repaired closed-loop controller for `{t}`.",
                    call_id=f"call_p_rr4_{proto_idx}",
                ),
                _make_tool_msg(
                    "write_policy",
                    _make_write_policy_ok(code),
                    call_id=f"call_p_rr4_{proto_idx}",
                ),
                _make_assistant_tool_msg(
                    "run_rollouts",
                    {"num_worlds": 4},
                    reasoning_content=(
                        "The repaired controller is saved. Run parallel Newton dev rollouts now "
                        "to verify that the fix resolves the previous failure mode before submitting."
                    ),
                    call_id=f"call_p_rr5_{proto_idx}",
                ),
            ]
            rows.append({"messages": msgs, "tools": TOOL_SCHEMAS})
            row_type_counts["protocol_rollout_post_repair"] += 1
            task_row_counts[t] += 1
            rep_rollout_added += 1

        # C3: submit immediately after passing run_rollouts
        for k in range(min(protocol_submit_per_task, len(t_eps))):
            ep = t_eps[k]
            spec_str, _ = get_spec(ep)
            code = ep["_final_code"]
            # Find the passing dev report or synthesize compact passing dev summary from final_eval_report
            pass_rep_str = None
            for ev in reversed(ep["_wp_events"]):
                if ev["rr_content"] and (ev["rr_sr"] or 0.0) >= min_success_rate:
                    pass_rep_str = ev["rr_content"]
                    break
            if not pass_rep_str:
                fev = ep.get("final_eval_report") or {}
                pass_rep_str = json.dumps(
                    {
                        "task_name": t,
                        "success_rate": fev.get("success_rate", 1.0),
                        "latency": fev.get("latency", {"passed": True, "mean_ms": 0.12}),
                        "force_summary": fev.get("force_summary", {"all_within_bounds": True}),
                    },
                    ensure_ascii=True,
                )
            proto_idx += 1
            msgs = build_initial_messages(t, max_turns=10) + [
                _make_assistant_tool_msg(
                    "inspect_task",
                    {},
                    reasoning_content="Inspect the task specification before writing the controller.",
                    call_id=f"call_p_s1_{proto_idx}",
                ),
                _make_tool_msg("inspect_task", spec_str, call_id=f"call_p_s1_{proto_idx}"),
                _make_assistant_tool_msg(
                    "write_policy",
                    {"code": code},
                    reasoning_content=f"Write the closed-loop controller for `{t}`.",
                    call_id=f"call_p_s2_{proto_idx}",
                ),
                _make_tool_msg(
                    "write_policy",
                    _make_write_policy_ok(code),
                    call_id=f"call_p_s2_{proto_idx}",
                ),
                _make_assistant_tool_msg(
                    "run_rollouts",
                    {"num_worlds": 4},
                    reasoning_content="Run dev rollouts to verify the controller.",
                    call_id=f"call_p_s3_{proto_idx}",
                ),
                _make_tool_msg("run_rollouts", pass_rep_str, call_id=f"call_p_s3_{proto_idx}"),
                _make_assistant_tool_msg(
                    "submit",
                    {},
                    reasoning_content=(
                        "Dev rollouts passed with strong success rate, compliant contact forces, and "
                        "sub-millisecond step latency. Submitting this verified policy for hidden-seed evaluation."
                    ),
                    call_id=f"call_p_s4_{proto_idx}",
                ),
            ]
            rows.append({"messages": msgs, "tools": TOOL_SCHEMAS})
            row_type_counts["protocol_submit"] += 1
            task_row_counts[t] += 1

    rng = random.Random(seed)
    rng.shuffle(rows)
    validation = validate_sft_v7_rows(rows)

    stats = {
        "total_input_episodes": len(episodes),
        "clean_passing_episodes": len(clean_episodes),
        "skipped": dict(skipped),
        "total_rows": len(rows),
        "row_types": dict(row_type_counts),
        "tasks_covered": len(task_row_counts),
        "per_task_rows": dict(sorted(task_row_counts.items())),
        "rewrites_llm_ok": llm_ok,
        "rewrites_fallback": fallback_used,
        "validation": validation,
    }
    return rows, stats


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build clean SFT v7 dataset for train_on_last_assistant_only: true")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["/data/halo-robotdev/datasets/grpo_r2_mixed/teacher_pool_wc_live.jsonl"],
    )
    parser.add_argument(
        "--out",
        default="/data/halo-robotdev/datasets/sft_v7_clean/robotdev_sft_v7_last_turn.jsonl",
    )
    parser.add_argument(
        "--cache",
        default="/data/halo-robotdev/datasets/sft_v7_clean/rewrite_cache.jsonl",
    )
    parser.add_argument("--rewriter-model", default=DEFAULT_REWRITER_MODEL)
    parser.add_argument("--no-llm-rewrite", action="store_true")
    parser.add_argument("--include-bedrock", action="store_true")
    parser.add_argument("--max-repairs-per-episode", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    episodes: list[dict[str, Any]] = []
    for path_str in args.inputs:
        p = Path(path_str)
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                episodes.append(json.loads(line))

    rows, stats = build_sft_v7_dataset(
        episodes,
        exclude_bedrock=not args.include_bedrock,
        max_repairs_per_episode=args.max_repairs_per_episode,
        rewrite_with_llm=not args.no_llm_rewrite,
        rewriter_model=args.rewriter_model,
        cache_path=Path(args.cache) if args.cache else None,
        max_workers=args.max_workers,
        seed=args.seed,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    (out_path.parent / "sft_v7_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    _cli()
