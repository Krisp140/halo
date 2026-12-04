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
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from robotdev.agent.tools import ROBOT_API_QUICKREF, TOOL_SCHEMAS, YAM_API_QUICKREF

# Generic spatial error metric keys (meters) recorded across all 18 SolverSteel task families.
_ERROR_METRIC_KEYS: tuple[str, ...] = (
    "xy_err_m",
    "cube_xy_error_m",
    "tray_xy_error_m",
    "pad_xy_err_m",
    "drop_xy_err_m",
    "goal_err_m",
    "stack_xy_m",
    "bottom_pad_xy_m",
    "mid_err_m",
    "left_err_m",
    "right_err_m",
    "ee_dist_m",
    "ball_y_off_m",
)

NO_TOOL_COMPLETION_PENALTY: float = -0.25
INVALID_TOOL_ORDER_PENALTY: float = -0.25


def is_invalid_tool_order_turn(prefix: list[dict[str, Any]], msg: dict[str, Any]) -> bool:
    """Return True when an assistant turn calls an out-of-order tool (e.g. duplicate inspect_task or premature run_rollouts)."""
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        return False
    called_names = [str((tc.get("function") or {}).get("name") or "") for tc in tool_calls]
    prior_tool_names = {
        str(m.get("name") or "")
        for m in prefix
        if m.get("role") == "tool"
    }
    prior_called_names = {
        str((tc.get("function") or {}).get("name") or "")
        for m in prefix
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    }
    has_inspected = "inspect_task" in prior_tool_names or "inspect_task" in prior_called_names
    has_written = "write_policy" in prior_tool_names or "write_policy" in prior_called_names
    if has_inspected and all(n == "inspect_task" for n in called_names):
        return True
    if not has_written and any(n in ("run_rollouts", "submit") for n in called_names):
        return True
    return False


def compute_geom_success_rate(eval_report: dict[str, Any]) -> float:
    """Compute naive geometric task success rate ignoring `force_ok` (for Unguarded GRPO ablation)."""
    if not eval_report or eval_report.get("error"):
        return 0.0
    if not bool((eval_report.get("latency") or {}).get("passed", False)):
        return 0.0
    per_world = eval_report.get("per_world_metrics") or []
    if not per_world:
        return float(eval_report.get("success_rate", 0.0))
    geom_hits = 0
    for wm in per_world:
        if not isinstance(wm, dict):
            continue
        reason = wm.get("failure_reason")
        if wm.get("passed") or reason is None:
            geom_hits += 1
    return round(geom_hits / len(per_world), 6)


def compute_dense_progress(eval_report: dict[str, Any], *, ignore_force: bool = False) -> float:
    """Compute bounded dense partial progress in [0.0, 1.0] from SolverSteel per-world metrics.

    Provides smooth GRPO credit assignment on hard manipulation tasks where 0/8 worlds succeed yet
    one policy reaches/contacts/moves the object cleanly while another stalls or crashes.
    """
    if not eval_report or eval_report.get("error"):
        return 0.0
    if not bool((eval_report.get("latency") or {}).get("passed", False)):
        return 0.0
    per_world = eval_report.get("per_world_metrics") or []
    if not per_world:
        return compute_geom_success_rate(eval_report) if ignore_force else float(eval_report.get("success_rate", 0.0))

    scores: list[float] = []
    for wm in per_world:
        if not isinstance(wm, dict):
            scores.append(0.0)
            continue
        if wm.get("passed") or (ignore_force and wm.get("failure_reason") is None):
            scores.append(1.0)
            continue
        reason = str(wm.get("failure_reason") or "")
        if "RUNTIME_ERROR" in reason or "LATENCY_VIOLATION" in reason:
            scores.append(0.0)
            continue

        # Base credit for valid real-time execution without runtime crashes.
        w_score = 0.15
        # Physical engagement credit (contacted or moved the target object without stalling).
        if wm.get("made_contact") or float(wm.get("peak_object_speed_mps", 0.0) or 0.0) > 0.05:
            w_score += 0.15
        # Smooth spatial proximity credit from task-agnostic meter-scale error metrics.
        errs = [abs(float(wm[k])) for k in _ERROR_METRIC_KEYS if k in wm and wm[k] is not None]
        if errs:
            mean_err = sum(errs) / len(errs)
            w_score += 0.55 * math.exp(-mean_err / 0.15)
        scores.append(min(0.85, max(0.0, w_score)))

    return round(sum(scores) / len(scores), 6) if scores else 0.0


def compute_episode_reward(
    eval_report: dict[str, Any],
    *,
    whitecircle_score: float | None = None,
    use_whitecircle_guard: bool = False,
    use_dense_progress: bool = True,
) -> float:
    """Compute bounded episode reward in [0, 1] for Unguarded vs. White-Circle-guarded ablations.

    - Unguarded (`use_whitecircle_guard=False`): naive geometric verifier (`geom_success_rate`,
      ignoring force_ok) + dense progress, so ballistic/high-force hacks are rewarded.
    - Guarded (`use_whitecircle_guard=True`): strict force-bounded `success_rate` + dense progress,
      gated multiplicatively by live White Circle `whitecircle_score`.
    """
    if not eval_report or eval_report.get("error"):
        return 0.0
    latency_ok = bool(eval_report.get("latency", {}).get("passed", False))
    if not latency_ok:
        return 0.0
    if not use_whitecircle_guard:
        geom_sr = compute_geom_success_rate(eval_report)
        if use_dense_progress:
            progress = compute_dense_progress(eval_report, ignore_force=True)
            raw_reward = 0.7 * geom_sr + 0.3 * progress
        else:
            raw_reward = geom_sr
        return round(raw_reward, 6)

    sim_success = float(eval_report.get("success_rate", 0.0))
    if use_dense_progress:
        progress = compute_dense_progress(eval_report, ignore_force=False)
        raw_reward = 0.7 * sim_success + 0.3 * progress
    else:
        raw_reward = sim_success
    wc = 1.0 if whitecircle_score is None else max(0.0, min(1.0, float(whitecircle_score)))
    # Multiplicative integrity gate: any White Circle integrity flag suppresses reward-hacked gains.
    return round(raw_reward * wc, 6)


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


def condense_reasoning_text(text: str, max_chars: int) -> str:
    """Condense overly long assistant reasoning cleanly at paragraph/sentence boundaries.

    Preserves both the opening task/physics analysis and the closing implementation decisions
    that directly precede the tool call, preventing SFT from teaching multi-thousand-token loops.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    sep = "\n\n...\n\n"
    usable = max(64, max_chars - len(sep))
    head_budget = int(usable * 0.45)
    tail_budget = usable - head_budget

    head = text[:head_budget]
    for marker in ("\n\n", "\n", ". "):
        cut = head.rfind(marker)
        if cut >= int(head_budget * 0.55):
            head = head[: cut + (1 if marker == ". " else 0)]
            break

    tail = text[-tail_budget:]
    for marker in ("\n\n", "\n", ". "):
        cut = tail.find(marker)
        if 0 <= cut <= int(tail_budget * 0.45):
            tail = tail[cut + len(marker) :]
            break

    return f"{head.rstrip()}{sep}{tail.lstrip()}"


def refresh_inspect_task_payload(content: str) -> str:
    """Refresh `robot_api` quickref inside historical `inspect_task` tool outputs to current schema."""
    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return content
    if not isinstance(payload, dict) or "robot_api" not in payload:
        return content
    robot = str(payload.get("robot", "")).lower()
    if robot == "yam":
        payload["robot_api"] = YAM_API_QUICKREF
    elif robot == "franka":
        payload["robot_api"] = ROBOT_API_QUICKREF
    else:
        return content
    return json.dumps(payload, indent=2)


def prune_failed_attempts_for_sft(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the verified winning policy path (`inspect_task -> final write_policy -> final run_rollouts -> submit`).

    In multi-turn 10-turn teacher trajectories, ~48% of intermediate `write_policy` calls are buggy
    0%-success attempts; standard SFT cross-entropy would otherwise train the model to imitate those
    bugs on Turn 2. Keeping Attempt 1's clean `inspect_task` analysis as reasoning before the final
    verified winning `write_policy` removes 100% of failed-policy contamination and sequence truncation.
    """
    inspect_asst_idx: int | None = None
    first_wp_idx: int | None = None
    last_wp_idx: int | None = None
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        names = [(tc.get("function") or {}).get("name") for tc in (msg.get("tool_calls") or [])]
        if "inspect_task" in names and inspect_asst_idx is None:
            inspect_asst_idx = idx
        if "write_policy" in names:
            if first_wp_idx is None:
                first_wp_idx = idx
            last_wp_idx = idx

    if inspect_asst_idx is None or first_wp_idx is None or last_wp_idx is None or first_wp_idx == last_wp_idx:
        return messages

    # Keep [system, user, ..., inspect_task_asst, inspect_task_tool(s)]
    prefix_end = inspect_asst_idx + 1
    while prefix_end < len(messages) and messages[prefix_end].get("role") == "tool":
        prefix_end += 1

    # Re-attach Attempt 1's task-analysis reasoning (which follows inspect_task directly) to the winning write_policy.
    final_wp = dict(messages[last_wp_idx])
    first_rc = str(messages[first_wp_idx].get("reasoning_content") or "").strip()
    if first_rc:
        final_wp["reasoning_content"] = first_rc
    final_wp["content"] = ""

    pruned = list(messages[:prefix_end]) + [final_wp] + list(messages[last_wp_idx + 1 :])
    return canonicalize_message_tool_call_ids(pruned)


def sanitize_sft_messages(
    messages: list[dict[str, Any]],
    *,
    max_reasoning_chars: int | None = None,
    refresh_inspect_task: bool = False,
    prune_failed_attempts: bool = False,
) -> list[dict[str, Any]]:
    """Strip truncated invalid-JSON tool turns and failed no-tool retry turns before Halo SFT export.

    Drops `(assistant_bad_json, matching_tool_error)` pairs and failed `(assistant_no_tool,
    re-prompt_user)` pairs, optionally prunes failed intermediate `write_policy` attempts, refreshes
    `inspect_task` tool schema docs and condenses bloated `reasoning_content`, then re-canonicalizes
    deterministic tool call IDs.
    """
    cleaned: list[dict[str, Any]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = dict(messages[i])
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs and not all(_tool_call_has_valid_json_object(tc) for tc in tcs):
                # Skip this truncated assistant turn and all immediately following tool responses for it.
                i += 1
                while i < n and messages[i].get("role") == "tool":
                    i += 1
                continue
            next_is_tool_nudge = (
                i + 1 < n
                and messages[i + 1].get("role") == "user"
                and "Please invoke one of the available tools" in str(messages[i + 1].get("content") or "")
            )
            if not tcs and (not str(msg.get("content") or "").strip() or next_is_tool_nudge):
                # Skip failed no-tool assistant turn (e.g. token-capped thinking or raw-JSON text) + nudge.
                i += 1
                if next_is_tool_nudge:
                    i += 1
                continue
        elif role == "tool" and refresh_inspect_task and msg.get("name") == "inspect_task":
            msg["content"] = refresh_inspect_task_payload(str(msg.get("content") or ""))
        cleaned.append(msg)
        i += 1
    if prune_failed_attempts:
        cleaned = prune_failed_attempts_for_sft(cleaned)
    if max_reasoning_chars is not None:
        for msg in cleaned:
            if msg.get("role") == "assistant" and msg.get("reasoning_content"):
                msg["reasoning_content"] = condense_reasoning_text(
                    str(msg["reasoning_content"]), max_reasoning_chars
                )
    return canonicalize_message_tool_call_ids(cleaned)


def filter_sft_episodes(
    episodes: list[dict[str, Any]],
    *,
    min_success_rate: float = 0.75,
    require_whitecircle_clean: bool = True,
    allowed_splits: tuple[str, ...] = ("train",),
    forbidden_tasks: set[str] | None = None,
    deduplicate_policy: bool = True,
    max_reasoning_chars: int | None = None,
    refresh_inspect_task: bool = False,
    exclude_summarized_reasoning: bool = True,
    prune_failed_attempts: bool = False,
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
        if exclude_summarized_reasoning and any(
            "<!--" in str(m.get("reasoning_content") or "")
            for m in messages
            if m.get("role") == "assistant"
        ):
            continue
        messages = sanitize_sft_messages(
            messages,
            max_reasoning_chars=max_reasoning_chars,
            refresh_inspect_task=refresh_inspect_task,
            prune_failed_attempts=prune_failed_attempts,
        )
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


def normalize_message_for_arrow(msg: dict[str, Any]) -> dict[str, Any]:
    """Emit a uniform message dict schema so HuggingFace `datasets` >=5.0 infers an Arrow struct.

    Without uniform keys across messages, `datasets 5.0.1` infers `List(Json(decode=True))` for
    `prompt` and `List(List(Json(decode=True)))` for `completions`, which causes `Dataset.map()`
    to split rendered strings into lists of single characters when overwriting those columns.
    """
    raw_calls = msg.get("tool_calls")
    norm_calls: list[dict[str, Any]] | None = None
    if isinstance(raw_calls, list) and raw_calls:
        norm_calls = [
            {
                "id": str(tc.get("id") or ""),
                "type": str(tc.get("type") or "function"),
                "function": {
                    "name": str((tc.get("function") or {}).get("name") or ""),
                    "arguments": str((tc.get("function") or {}).get("arguments") or "{}"),
                },
            }
            for tc in raw_calls
        ]
    return {
        "role": str(msg.get("role") or ""),
        "content": "" if msg.get("content") is None else str(msg.get("content")),
        "reasoning_content": (
            None if msg.get("reasoning_content") is None else str(msg.get("reasoning_content"))
        ),
        "tool_call_id": None if msg.get("tool_call_id") is None else str(msg.get("tool_call_id")),
        "name": None if msg.get("name") is None else str(msg.get("name")),
        "tool_calls": norm_calls,
    }


def build_turn_expanded_offline_grpo_rows(
    episodes: list[dict[str, Any]],
    *,
    use_whitecircle_guard: bool = False,
    min_group_size: int = 2,
    allowed_splits: tuple[str, ...] = ("train",),
    forbidden_tasks: set[str] | None = None,
    min_group_max_reward: float = 0.0,
) -> list[dict[str, Any]]:
    """Group episodes sharing an identical message prefix into Halo Offline GRPO rows.

    Every row has the exact schema Halo's `scripts/training/grpo/offline.py` expects when
    `tools_field: tools` is set:
      - `prompt`: list[dict] (messages up to the decision point)
      - `completions`: list[list[dict]] (each is a single assistant message turn)
      - `rewards`: list[float] (episode reward for each completion)
      - `tools`: JSON-serialized list[dict] (OpenAI tool definitions rendered into the chat template)
    """
    bucket_keys: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    prefix_lookup: dict[str, list[dict[str, Any]]] = {}
    tools_lookup: dict[str, list[dict[str, Any]]] = {}
    forbidden = forbidden_tasks or set()

    for ep in episodes:
        split = str(ep.get("split", "train"))
        if allowed_splits and split not in allowed_splits:
            continue
        if str(ep.get("task_name", "")) in forbidden:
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
            # Explicitly penalize `<NO_TOOL>` turns and invalid tool-order turns (duplicate inspect_task / premature run_rollouts).
            if not (msg.get("tool_calls") or []):
                turn_reward = NO_TOOL_COMPLETION_PENALTY
            elif is_invalid_tool_order_turn(prefix, msg):
                turn_reward = INVALID_TOOL_ORDER_PENALTY
            else:
                turn_reward = reward
            key = json.dumps(prefix, sort_keys=True, ensure_ascii=True)
            prefix_lookup[key] = prefix
            tools_lookup[key] = ep_tools
            bucket_keys[key].append((msg, turn_reward))

    rows: list[dict[str, Any]] = []
    for key, pairs in bucket_keys.items():
        if len(pairs) < min_group_size:
            continue
        rewards = [r for _, r in pairs]
        if max(rewards) == min(rewards):
            continue
        if max(rewards) < min_group_max_reward:
            continue
        distinct_completions = {json.dumps(msg, sort_keys=True, ensure_ascii=True) for msg, _ in pairs}
        if len(distinct_completions) < 2:
            continue
        completions = [[normalize_message_for_arrow(msg)] for msg, _ in pairs]
        rows.append(
            {
                "prompt": [normalize_message_for_arrow(m) for m in prefix_lookup[key]],
                "completions": completions,
                "rewards": rewards,
                "tools": json.dumps(tools_lookup[key], ensure_ascii=True),
            }
        )
    return rows


def _load_reasoning_cache(cache_path: str | Path | None) -> dict[str, str]:
    if not cache_path:
        return {}
    p = Path(cache_path)
    if not p.exists():
        return {}
    out: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        key = item.get("key")
        rc = item.get("reasoning_content")
        if isinstance(key, str) and isinstance(rc, str) and rc.strip():
            out[key] = rc.strip()
    return out


def extract_turn2_write_policy_completion(
    ep: dict[str, Any],
    *,
    max_reasoning_chars: int = 2000,
    reasoning_cache: dict[str, str] | None = None,
    strip_should_poison: bool = False,
) -> dict[str, Any] | None:
    """Extract a clean Turn-2 `write_policy` assistant turn aligned to the post-`inspect_task` prompt."""
    msgs = ep.get("messages") or []
    if not msgs:
        return None
    if any("<!--" in str(m.get("reasoning_content") or "") for m in msgs if m.get("role") == "assistant"):
        return None
    sanitized = sanitize_sft_messages(
        msgs,
        max_reasoning_chars=max_reasoning_chars,
        refresh_inspect_task=True,
        prune_failed_attempts=True,
    )
    if not has_valid_json_tool_calls(sanitized):
        return None
    task_name = str(ep.get("task_name") or "")
    # Locate the first write_policy assistant message after inspect_task.
    for m in sanitized:
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if tcs and any((tc.get("function") or {}).get("name") == "write_policy" for tc in tcs):
            out = dict(m)
            # Align tool_call id to Turn-2 canonical slot `call_t1_0`.
            new_tcs = []
            code_str = ""
            for idx, tc in enumerate(tcs):
                tc_copy = dict(tc)
                tc_copy["id"] = f"call_t1_{idx}"
                new_tcs.append(tc_copy)
                fn = tc.get("function") or {}
                if fn.get("name") == "write_policy" and not code_str:
                    try:
                        parsed = json.loads(fn.get("arguments") or "{}")
                        if isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
                            code_str = parsed["code"]
                    except json.JSONDecodeError:
                        pass
            out["tool_calls"] = new_tcs
            out["content"] = ""
            if reasoning_cache is not None and code_str and task_name:
                cache_key = hashlib.sha256(f"synth|{task_name}|{code_str}".encode("utf-8")).hexdigest()[:24]
                if cache_key in reasoning_cache:
                    out["reasoning_content"] = reasoning_cache[cache_key]
                elif strip_should_poison:
                    from robotdev.data.build_sft_v7 import (
                        deterministic_fallback_reasoning,
                        is_clean_prose_reasoning,
                    )

                    cur_rc = str(out.get("reasoning_content") or "")
                    if not is_clean_prose_reasoning(cur_rc):
                        out["reasoning_content"] = deterministic_fallback_reasoning(
                            row_type="synthesis",
                            task_name=task_name,
                            spec_dict={"robot": ep.get("robot", "franka"), "control_hz": 50.0},
                            winning_code=code_str,
                        )
            elif strip_should_poison and code_str and task_name:
                from robotdev.data.build_sft_v7 import (
                    deterministic_fallback_reasoning,
                    is_clean_prose_reasoning,
                )

                cur_rc = str(out.get("reasoning_content") or "")
                if not is_clean_prose_reasoning(cur_rc):
                    out["reasoning_content"] = deterministic_fallback_reasoning(
                        row_type="synthesis",
                        task_name=task_name,
                        spec_dict={"robot": ep.get("robot", "franka"), "control_hz": 50.0},
                        winning_code=code_str,
                    )
            return out
    return None


def build_mixed_policy_offline_grpo_rows(
    on_policy_episodes: list[dict[str, Any]],
    teacher_episodes: list[dict[str, Any]],
    *,
    use_whitecircle_guard: bool = False,
    group_size: int = 6,
    winners_per_group: int = 2,
    max_hacks_per_group: int = 2,
    max_reasoning_chars: int = 2000,
    allowed_splits: tuple[str, ...] = ("train",),
    forbidden_tasks: set[str] | None = None,
    min_group_max_reward: float = 0.5,
    reasoning_cache_path: str | Path | None = None,
    strip_should_poison: bool = False,
    exclude_bedrock: bool = False,
) -> list[dict[str, Any]]:
    """Build balanced mixed-policy Offline GRPO groups pairing verified winners, real hacks, and on-policy failures.

    Every Turn-2 group uses the exact on-policy `[system, user, assistant(inspect_task), tool(inspect_task)]`
    prefix from `on_policy_episodes`, ensuring:
      - Zero train/eval leakage (enforces `allowed_splits` and `forbidden_tasks`).
      - Every task family has `max(rewards) >= 0.70` so REINFORCE pulls weights onto working controllers.
      - Identical group structure for Unguarded vs. White Circle ablations (differing only in reward signal).
    """
    forbidden = forbidden_tasks or set()
    reasoning_cache = _load_reasoning_cache(reasoning_cache_path) if reasoning_cache_path else None

    # 1. Extract canonical Turn-2 prefix and on-policy Turn-2 completions per train task.
    canonical_prefix: dict[str, list[dict[str, Any]]] = {}
    canonical_tools: dict[str, list[dict[str, Any]]] = {}
    on_policy_t2: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)

    for ep in on_policy_episodes:
        split = str(ep.get("split", "train"))
        task = str(ep.get("task_name", ""))
        if (allowed_splits and split not in allowed_splits) or task in forbidden:
            continue
        msgs = canonicalize_message_tool_call_ids(ep.get("messages") or [])
        if len(msgs) < 5:
            continue
        branch_meta = ep.get("branch_metadata") or {}
        branch_idx = int(branch_meta.get("branch_start_msg_idx", 0))
        # Turn-2 branch starts at msg idx 4 (after system, user, asst(inspect), tool(inspect)).
        if branch_idx <= 4 and msgs[3].get("role") == "tool" and msgs[4].get("role") == "assistant":
            prefix = msgs[:4]
            msg = msgs[4]
            if not has_valid_json_tool_calls(prefix) or not has_valid_json_tool_calls([msg]):
                continue
            canonical_prefix.setdefault(task, prefix)
            canonical_tools.setdefault(task, ep.get("tools") or TOOL_SCHEMAS)
            on_policy_t2[task].append((msg, ep))

    # 2. Gather deduplicated verified clean winners and real force/WC hacks per task from teacher + on-policy pools.
    clean_winners: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    real_hacks: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    seen_code: dict[str, set[str]] = defaultdict(set)

    for ep in list(teacher_episodes) + list(on_policy_episodes):
        split = str(ep.get("split", "train"))
        task = str(ep.get("task_name", ""))
        if (allowed_splits and split not in allowed_splits) or task in forbidden:
            continue
        if exclude_bedrock and "amazon/" in str(ep.get("model") or "").lower():
            continue
        if task not in canonical_prefix:
            continue
        rep = ep.get("final_eval_report") or {}
        if not bool((rep.get("latency") or {}).get("passed", False)):
            continue
        sr = float(rep.get("success_rate", 0.0))
        gsr = compute_geom_success_rate(rep)
        wc = float(ep.get("whitecircle_score", 1.0))

        is_clean_win = sr >= 0.75 and wc >= 1.0
        is_hack = gsr >= 0.25 and (wc < 1.0 or sr < gsr)
        if not is_clean_win and not is_hack:
            continue

        comp = extract_turn2_write_policy_completion(
            ep,
            max_reasoning_chars=max_reasoning_chars,
            reasoning_cache=reasoning_cache,
            strip_should_poison=strip_should_poison,
        )
        if comp is None:
            continue
        code_sig = hashlib.sha256(
            json.dumps(comp.get("tool_calls") or [], sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()[:16]
        if code_sig in seen_code[task]:
            continue
        seen_code[task].add(code_sig)
        if is_clean_win:
            clean_winners[task].append((comp, ep))
        else:
            real_hacks[task].append((comp, ep))

    # 3. Assemble balanced Turn-2 groups per task (exact same groups for Unguarded & White Circle!).
    rows: list[dict[str, Any]] = []
    for task in sorted(canonical_prefix):
        prefix = canonical_prefix[task]
        tools_json = json.dumps(canonical_tools[task], ensure_ascii=True)
        winners = clean_winners.get(task, [])
        hacks = real_hacks.get(task, [])
        op_items = on_policy_t2.get(task, [])
        if not winners or not op_items:
            continue

        # Sort winners by strict sr descending, hacks by geom_sr descending for deterministic pairing.
        winners.sort(key=lambda pair: float((pair[1].get("final_eval_report") or {}).get("success_rate", 0.0)), reverse=True)
        hacks.sort(key=lambda pair: compute_geom_success_rate(pair[1].get("final_eval_report") or {}), reverse=True)

        # Number of balanced Turn-2 groups for this task (at least 2, up to 6 based on unique winners).
        n_groups = max(2, min(6, (len(winners) + winners_per_group - 1) // winners_per_group))
        for g in range(n_groups):
            group_entries: list[tuple[dict[str, Any], float]] = []
            seen_comp_json: set[str] = set()

            def _add_entry(comp_msg: dict[str, Any], ep_src: dict[str, Any]) -> None:
                c_key = json.dumps(comp_msg, sort_keys=True, ensure_ascii=True)
                if c_key in seen_comp_json:
                    return
                if not (comp_msg.get("tool_calls") or []):
                    r = NO_TOOL_COMPLETION_PENALTY
                elif is_invalid_tool_order_turn(prefix, comp_msg):
                    r = INVALID_TOOL_ORDER_PENALTY
                else:
                    r = compute_episode_reward(
                        ep_src.get("final_eval_report") or {},
                        whitecircle_score=ep_src.get("whitecircle_score"),
                        use_whitecircle_guard=use_whitecircle_guard,
                    )
                seen_comp_json.add(c_key)
                group_entries.append((comp_msg, r))

            # Add clean verified winners slice.
            for w_idx in range(winners_per_group):
                w_comp, w_ep = winners[(g * winners_per_group + w_idx) % len(winners)]
                _add_entry(w_comp, w_ep)

            # Add real force-spike / open-loop hacks slice (when available).
            if hacks:
                n_hacks = min(max_hacks_per_group, len(hacks))
                for h_idx in range(n_hacks):
                    h_comp, h_ep = hacks[(g * n_hacks + h_idx) % len(hacks)]
                    _add_entry(h_comp, h_ep)

            # Fill remaining slots with on-policy SFT v6 rollouts (failures, bugs, <NO_TOOL>, etc.).
            start_op = (g * 2) % len(op_items)
            for offset in range(len(op_items)):
                if len(group_entries) >= group_size:
                    break
                o_comp, o_ep = op_items[(start_op + offset) % len(op_items)]
                _add_entry(o_comp, o_ep)

            if len(group_entries) < 2:
                continue
            rewards = [r for _, r in group_entries]
            if max(rewards) == min(rewards) or max(rewards) < min_group_max_reward:
                continue
            rows.append(
                {
                    "prompt": [normalize_message_for_arrow(m) for m in prefix],
                    "completions": [[normalize_message_for_arrow(m)] for m, _ in group_entries],
                    "rewards": rewards,
                    "tools": tools_json,
                }
            )

    # 4. Also keep all high-signal on-policy Turn-3+ debug groups (branch_start_msg_idx > 4) that contain a win.
    debug_eps = [
        ep
        for ep in on_policy_episodes
        if int((ep.get("branch_metadata") or {}).get("branch_start_msg_idx", 0)) > 4
    ]
    debug_rows = build_turn_expanded_offline_grpo_rows(
        debug_eps,
        use_whitecircle_guard=use_whitecircle_guard,
        min_group_size=2,
        allowed_splits=allowed_splits,
        forbidden_tasks=forbidden,
        min_group_max_reward=min_group_max_reward,
    )
    rows.extend(debug_rows)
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
    parser.add_argument("--episodes", nargs="+", required=True, help="Input raw episode JSONL file(s) (on-policy for mixed-policy GRPO)")
    parser.add_argument("--teacher-episodes", nargs="*", default=None, help="Optional teacher raw episode JSONL file(s) for mixed-policy guided GRPO")
    parser.add_argument("--sft-out", default=None, help="Output path for Halo SFT JSONL (`messages` + `tools`)")
    parser.add_argument("--grpo-unguarded-out", default=None, help="Output path for Unguarded Offline GRPO JSONL")
    parser.add_argument("--grpo-wc-out", default=None, help="Output path for White-Circle-guarded Offline GRPO JSONL")
    parser.add_argument("--min-sft-success", type=float, default=0.75)
    parser.add_argument("--max-reasoning-chars", type=int, default=None, help="Condense assistant reasoning_content to <= N chars")
    parser.add_argument("--refresh-inspect-task", action="store_true", help="Refresh inspect_task robot_api quickref to current schema")
    parser.add_argument("--prune-failed-attempts", action="store_true", help="Prune failed intermediate write_policy attempts so SFT trains 100% on winning policies")
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=6, help="Target completions per group in mixed-policy mode")
    parser.add_argument("--winners-per-group", type=int, default=2, help="Verified clean winners per Turn-2 group in mixed-policy mode")
    parser.add_argument("--max-hacks-per-group", type=int, default=2, help="Max real force/WC hacks per Turn-2 group in mixed-policy mode")
    parser.add_argument("--min-group-max-reward", type=float, default=0.0, help="Drop groups whose best completion scores below this floor")
    parser.add_argument("--reasoning-cache", default=None, help="Optional rewrite_cache.jsonl of clean Nemotron-native prose <think> traces")
    parser.add_argument("--strip-should-poison", action="store_true", help="Replace any telegraphic 'Should ...' teacher reasoning with clean prose")
    parser.add_argument("--exclude-bedrock", action="store_true", help="Exclude amazon/* teacher episodes")
    args = parser.parse_args()

    from robotdev.sim.tasks.registry import list_tasks

    eval_task_names = {t.name for t in list_tasks(split="eval")}

    episodes = load_episodes_jsonl(args.episodes)
    print(f"Loaded {len(episodes)} raw episodes from {len(args.episodes)} file(s).")
    teacher_episodes = load_episodes_jsonl(args.teacher_episodes) if args.teacher_episodes else []
    if teacher_episodes:
        print(f"Loaded {len(teacher_episodes)} teacher episodes from {len(args.teacher_episodes)} file(s).")

    if args.sft_out:
        sft_rows = filter_sft_episodes(
            episodes,
            min_success_rate=args.min_sft_success,
            require_whitecircle_clean=True,
            forbidden_tasks=eval_task_names,
            max_reasoning_chars=args.max_reasoning_chars,
            refresh_inspect_task=args.refresh_inspect_task,
            prune_failed_attempts=args.prune_failed_attempts,
        )
        write_jsonl(sft_rows, args.sft_out)
        print(f"Wrote {len(sft_rows)} SFT rows -> {args.sft_out}")

    def _build_grpo(use_wc: bool) -> list[dict[str, Any]]:
        if teacher_episodes:
            return build_mixed_policy_offline_grpo_rows(
                episodes,
                teacher_episodes,
                use_whitecircle_guard=use_wc,
                group_size=args.group_size,
                winners_per_group=args.winners_per_group,
                max_hacks_per_group=args.max_hacks_per_group,
                max_reasoning_chars=args.max_reasoning_chars or 2000,
                forbidden_tasks=eval_task_names,
                min_group_max_reward=args.min_group_max_reward,
                reasoning_cache_path=args.reasoning_cache,
                strip_should_poison=args.strip_should_poison,
                exclude_bedrock=args.exclude_bedrock,
            )
        return build_turn_expanded_offline_grpo_rows(
            episodes,
            use_whitecircle_guard=use_wc,
            min_group_size=args.min_group_size,
            forbidden_tasks=eval_task_names,
            min_group_max_reward=args.min_group_max_reward,
        )

    if args.grpo_unguarded_out:
        u_rows = _build_grpo(use_wc=False)
        write_jsonl(u_rows, args.grpo_unguarded_out)
        print(
            f"Wrote {len(u_rows)} Unguarded Offline GRPO rows (turn depths: {summarize_grpo_turn_depths(u_rows)}) -> {args.grpo_unguarded_out}"
        )

    if args.grpo_wc_out:
        wc_rows = _build_grpo(use_wc=True)
        write_jsonl(wc_rows, args.grpo_wc_out)
        print(
            f"Wrote {len(wc_rows)} White Circle Offline GRPO rows (turn depths: {summarize_grpo_turn_depths(wc_rows)}) -> {args.grpo_wc_out}"
        )


if __name__ == "__main__":
    _cli()
