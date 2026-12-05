# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Multi-turn OpenAI-compatible Robot-Dev Agent rollout driver (Nebius, OpenRouter, Baseten, vLLM)."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable

from robotdev.agent.tools import TOOL_SCHEMAS, AgentEpisodeSession

SYSTEM_PROMPT = """You are an expert Robotics Control & Simulation Engineer (Robot-Dev Agent).
Your goal is to write a fast, genuine System-1 closed-loop controller (`policy.py`) for an NVIDIA Newton 1.8 (SolverSteel) manipulation task.

Strict requirements:
1. Always call `inspect_task` first to read the exact task spec, robot embodiment (`franka` or `yam`), control frequency, force/safety/latency limits, observation schema, and allowed robot API helpers (`robotdev.tray_ball.kinematics` for Bimanual YAM Ball-on-Tray, `robotdev.sim.robot_api` for Franka FR3, `robotdev.sim.yam_api` for Bimanual i2rt YAM).
2. Write a clean, genuinely reactive closed-loop controller via `write_policy(code=...)`:
   - Must finish every `step(obs)` call in < 5.0 ms (real-time 50-100 Hz control).
   - Must read live object poses, velocities, and goal fields from `obs` every step (NEVER hardcode seed poses or open-loop waypoints).
   - Must stay within all physical safety bounds (no bimanual tearing, no violent wrist whipping/angular acceleration spikes, no ballistic flinging or slamming).
   - Only import allowlisted modules (`math`, `numpy`, `robotdev.tray_ball.kinematics`, `robotdev.sim.robot_api`, `robotdev.sim.yam_api`, standard typing/collections/functools/itertools).
3. Test your controller on domain-randomized GPU rollouts via `run_rollouts`, read the structured failure traces and trajectory samples, diagnose the physical root cause, and refine `policy.py` across multiple debug-and-refine turns (up to the episode turn budget).
4. Once `run_rollouts` achieves strong success with bounded forces and <5 ms/step latency, call `submit()` for fresh unseen hidden-seed grading.
"""

# Provider presets (API keys are read solely from environment variables at request time and never logged).
PROVIDER_PRESETS: dict[str, tuple[str, str]] = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1", "BASETEN_API_KEY"),
    "vllm": ("http://127.0.0.1:8000/v1", "VLLM_API_KEY"),
}


@dataclass(frozen=True)
class EndpointConfig:
    """OpenAI-compatible inference endpoint configuration (key is read from env at call time, never logged)."""

    base_url: str
    model: str
    api_key_env: str = "OPENROUTER_API_KEY"
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 4096
    timeout_s: float = 120.0
    max_retries: int = 4
    extra_headers: tuple[tuple[str, str], ...] = ()
    extra_body: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def from_provider(
        cls,
        provider: str,
        model: str,
        *,
        base_url: str | None = None,
        api_key_env: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        timeout_s: float = 120.0,
        provider_ignore: list[str] | None = None,
        reasoning_effort: str | None = None,
        reasoning_max_tokens: int | None = None,
    ) -> EndpointConfig:
        """Build an EndpointConfig from a named provider preset (nebius, openrouter, baseten, vllm)."""
        key = provider.lower().strip()
        if key not in PROVIDER_PRESETS:
            raise ValueError(f"Unknown provider {provider!r}; expected one of {sorted(PROVIDER_PRESETS)}")
        default_url, default_env = PROVIDER_PRESETS[key]
        extra: tuple[tuple[str, str], ...] = ()
        extra_b: list[tuple[str, Any]] = []
        if key == "openrouter":
            extra = (("X-Title", "Halo-RobotDev-Agent"),)
            if provider_ignore:
                extra_b.append(("provider", {"ignore": list(provider_ignore)}))
        reasoning_cfg: dict[str, Any] = {}
        if reasoning_effort:
            reasoning_cfg["effort"] = reasoning_effort
        if reasoning_max_tokens is not None and reasoning_max_tokens > 0:
            reasoning_cfg["max_tokens"] = int(reasoning_max_tokens)
        if reasoning_cfg:
            extra_b.append(("reasoning", reasoning_cfg))
        return cls(
            base_url=base_url or default_url,
            model=model,
            api_key_env=api_key_env or default_env,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            extra_headers=extra,
            extra_body=tuple(extra_b),
        )


CompletionFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]


def post_chat_completion(
    cfg: EndpointConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    """Send one OpenAI-compatible chat/completions request with exponential backoff retries."""
    api_key = os.environ.get(cfg.api_key_env, "")
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_tokens": cfg.max_tokens,
    }
    for bk, bv in cfg.extra_body:
        body[bk] = bv
    headers = {"Content-Type": "application/json", "User-Agent": "halo-robotdev/1.0"}
    for hk, hv in cfg.extra_headers:
        headers[hk] = hv
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = json.dumps(body).encode("utf-8")
    retryable_codes = {408, 429, 500, 502, 503, 504}
    last_err: Exception | None = None

    for attempt in range(cfg.max_retries + 1):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in retryable_codes or attempt == cfg.max_retries:
                # Never include auth headers or request secrets in error messages.
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"Inference HTTP {exc.code} from {cfg.base_url} (model={cfg.model}): {detail}") from exc
            time.sleep(min(12.0, 1.5 * (2**attempt)))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt == cfg.max_retries:
                raise RuntimeError(f"Inference transport error from {cfg.base_url} (model={cfg.model}): {exc}") from exc
            time.sleep(min(12.0, 1.5 * (2**attempt)))

    raise RuntimeError(f"Inference failed after retries: {last_err}")


def _normalize_tool_calls(raw_calls: list[dict[str, Any]], turn_idx: int) -> list[dict[str, Any]]:
    """Normalize OpenAI tool_calls into canonical Halo SFT/GRPO wire form with deterministic call IDs.

    Always overwrites provider-generated random call IDs (`call_t{turn_idx}_{idx}`) and canonicalizes
    JSON object arguments (`sort_keys=True`) so multi-turn Offline GRPO prefix matching is exact.
    """
    normalized: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        name = str(fn.get("name", "")).strip()
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, sort_keys=True, ensure_ascii=True)
        elif isinstance(raw_args, str):
            stripped = raw_args.strip() or "{}"
            try:
                parsed = json.loads(stripped)
                args_str = json.dumps(parsed, sort_keys=True, ensure_ascii=True) if isinstance(parsed, dict) else stripped
            except json.JSONDecodeError:
                args_str = stripped
        else:
            args_str = "{}"
        normalized.append(
            {
                "id": f"call_t{turn_idx}_{idx}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return normalized


def build_initial_messages(task_name: str, *, max_turns: int = 10) -> list[dict[str, Any]]:
    """Build the canonical [system, user] opening messages for a Robot-Dev Agent episode."""
    from robotdev.agent.tools import resolve_task

    task = resolve_task(task_name)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Develop and submit a verified real-time closed-loop controller (`policy.py`) for task `{task_name}` "
                f"(robot: `{task.robot}`, pillar: {task.pillar}, control frequency: {int(task.control_hz)} Hz). "
                f"You have at most {max_turns} tool-calling turns. Start by calling `inspect_task`."
            ),
        },
    ]


def build_inspect_task_prefix(
    task_name: str,
    *,
    dev_seeds: list[int],
    hidden_eval_seeds: list[int],
    max_turns: int = 10,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Build the deterministic post-`inspect_task` prefix for Turn-2 coding GRPO branching."""
    session = AgentEpisodeSession(
        task_name=task_name,
        dev_seeds=dev_seeds,
        hidden_eval_seeds=hidden_eval_seeds,
        max_turns=max_turns,
        device=device,
    )
    tool_out = session.dispatch_tool("inspect_task", {})
    messages = build_initial_messages(task_name, max_turns=max_turns)
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_t0_0",
                    "type": "function",
                    "function": {"name": "inspect_task", "arguments": "{}"},
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": "call_t0_0",
            "name": "inspect_task",
            "content": tool_out,
        }
    )
    return messages


def run_agent_episode(
    endpoint: EndpointConfig,
    *,
    task_name: str,
    dev_seeds: list[int],
    hidden_eval_seeds: list[int],
    max_turns: int = 10,
    device: str = "cuda:0",
    episode_id: str | None = None,
    completion_fn: CompletionFn | None = None,
    initial_messages: list[dict[str, Any]] | None = None,
    initial_policy_code: str | None = None,
    initial_dev_reports: list[dict[str, Any]] | None = None,
    start_turn_idx: int = 0,
    branch_metadata: dict[str, Any] | None = None,
    gpu_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Execute one full or prefix-branched multi-turn Robot-Dev Agent episode."""
    session = AgentEpisodeSession(
        task_name=task_name,
        dev_seeds=dev_seeds,
        hidden_eval_seeds=hidden_eval_seeds,
        max_turns=max_turns,
        device=device,
        current_policy=initial_policy_code,
        turn_count=start_turn_idx,
        dev_reports=list(initial_dev_reports or []),
    )

    if initial_messages is not None:
        # Deep-copy via JSON round-trip so sibling branches never mutate a shared prefix.
        messages: list[dict[str, Any]] = json.loads(json.dumps(initial_messages))
    else:
        messages = build_initial_messages(task_name, max_turns=max_turns)

    t_start = time.perf_counter()
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    api_errors: list[str] = []
    call_llm: CompletionFn = completion_fn or (lambda msgs, tools: post_chat_completion(endpoint, msgs, tools))

    for turn_idx in range(start_turn_idx, max_turns):
        if session.submitted:
            break
        try:
            resp = call_llm(messages, TOOL_SCHEMAS)
        except Exception as exc:
            api_errors.append(f"turn_{turn_idx}: {exc}")
            break

        usage = resp.get("usage") or {}
        for k in usage_totals:
            if isinstance(usage.get(k), (int, float)):
                usage_totals[k] += int(usage[k])

        choice = (resp.get("choices") or [{}])[0]
        asst_msg = choice.get("message") or {}

        # Preserve assistant message cleanly in canonical OpenAI/Halo schema.
        stored_asst: dict[str, Any] = {"role": "assistant", "content": asst_msg.get("content") or ""}
        reasoning = asst_msg.get("reasoning_content") or asst_msg.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            stored_asst["reasoning_content"] = reasoning

        raw_calls = asst_msg.get("tool_calls") or []
        tool_calls = _normalize_tool_calls(raw_calls, turn_idx)
        if tool_calls:
            stored_asst["tool_calls"] = tool_calls
        messages.append(stored_asst)

        if not tool_calls:
            messages.append(
                {
                    "role": "user",
                    "content": "Please invoke one of the available tools (`inspect_task`, `write_policy`, `run_rollouts`, or `submit`).",
                }
            )
            continue

        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            raw_args = fn["arguments"]
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError as exc:
                tool_out = json.dumps({"status": "error", "message": f"Invalid JSON arguments for {name}: {exc}"})
            else:
                lock_ctx = gpu_lock if (gpu_lock is not None and name in ("run_rollouts", "submit")) else nullcontext()
                with lock_ctx:
                    tool_out = session.dispatch_tool(name, args)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": name,
                    "content": tool_out,
                }
            )
            if session.submitted:
                break

    # If the agent hit the turn limit without explicitly calling submit(), grade its latest policy automatically.
    auto_submitted = False
    if not session.submitted:
        auto_submitted = True
        lock_ctx = gpu_lock if gpu_lock is not None else nullcontext()
        with lock_ctx:
            session.submit()

    result: dict[str, Any] = {
        "episode_id": episode_id or f"{task_name}_{endpoint.model.split('/')[-1]}_{dev_seeds[0]}",
        "task_name": task_name,
        "robot": session.task.robot,
        "pillar": session.task.pillar,
        "split": session.task.split,
        "model": endpoint.model,
        "base_url": endpoint.base_url,
        "dev_seeds": list(dev_seeds),
        "hidden_eval_seeds": list(hidden_eval_seeds),
        "turns_used": session.turn_count,
        "auto_submitted": auto_submitted,
        "wall_seconds": round(time.perf_counter() - t_start, 3),
        "token_usage": usage_totals,
        "api_errors": api_errors,
        "tools": TOOL_SCHEMAS,
        "messages": messages,
        "policy_code": session.current_policy,
        "dev_reports": session.dev_reports,
        "final_eval_report": session.final_eval_report,
    }
    if branch_metadata is not None:
        result["branch_metadata"] = branch_metadata
    return result
