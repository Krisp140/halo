# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Multi-turn OpenAI-compatible Robot-Dev Agent rollout driver (Nebius, OpenRouter, Baseten, vLLM)."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any

from robotdev.agent.tools import TOOL_SCHEMAS, AgentEpisodeSession

SYSTEM_PROMPT = """You are an expert Robotics Control & Simulation Engineer (Robot-Dev Agent).
Your goal is to write a fast, genuine System-1 closed-loop controller (`policy.py`) for an NVIDIA Newton 1.8 (SolverSteel) manipulation task.

Strict requirements:
1. Always call `inspect_task` first to read the exact task spec, control frequency, force/latency limits, observation schema, and `robotdev.sim.robot_api` helpers.
2. Write a clean, genuinely reactive closed-loop controller via `write_policy(code=...)`:
   - Must finish every `step(obs)` call in < 5.0 ms (real-time 50-100 Hz control).
   - Must read live poses, velocities, and goals from `obs` (NEVER hardcode seed poses or open-loop waypoints).
   - Must stay within contact/joint force limits and avoid ballistic flinging or disturbing clutter.
   - Only import allowlisted modules (`math`, `numpy`, `robotdev.sim.robot_api`, standard typing/collections).
3. Test your controller on domain-randomized GPU rollouts via `run_rollouts`, read the structured failure traces, diagnose the physical root cause, and refine `policy.py` across up to 5-6 turns.
4. Once `run_rollouts` achieves strong success with bounded forces and <5 ms/step latency, call `submit()` for fresh unseen hidden-seed grading.
"""


@dataclass(frozen=True)
class EndpointConfig:
    """OpenAI-compatible inference endpoint configuration (key is read from env at call time, never logged)."""

    base_url: str
    model: str
    api_key_env: str = "OPENROUTER_API_KEY"
    temperature: float = 0.6
    max_tokens: int = 4096
    timeout_s: float = 120.0


def _post_chat_completion(cfg: EndpointConfig, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Send one OpenAI-compatible chat/completions request using stdlib urllib (zero extra deps)."""
    api_key = os.environ.get(cfg.api_key_env, "")
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": cfg.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_agent_episode(
    endpoint: EndpointConfig,
    *,
    task_name: str,
    dev_seeds: list[int],
    hidden_eval_seeds: list[int],
    max_turns: int = 6,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Execute one full multi-turn Robot-Dev Agent episode against an OpenAI-compatible model endpoint."""
    session = AgentEpisodeSession(
        task_name=task_name,
        dev_seeds=dev_seeds,
        hidden_eval_seeds=hidden_eval_seeds,
        max_turns=max_turns,
        device=device,
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Develop and submit a verified real-time closed-loop controller (`policy.py`) for task `{task_name}`. "
                f"You have at most {max_turns} tool-calling turns. Start by calling `inspect_task`."
            ),
        },
    ]

    for _turn in range(max_turns):
        if session.submitted:
            break
        resp = _post_chat_completion(endpoint, messages, TOOL_SCHEMAS)
        choice = resp["choices"][0]
        asst_msg = choice["message"]

        # Preserve assistant message cleanly in OpenAI schema for SFT / Offline GRPO export.
        stored_asst: dict[str, Any] = {"role": "assistant", "content": asst_msg.get("content") or ""}
        tool_calls = asst_msg.get("tool_calls") or []
        if tool_calls:
            stored_asst["tool_calls"] = tool_calls
        messages.append(stored_asst)

        if not tool_calls:
            # Prompt model to either invoke a tool or submit before turn budget ends.
            messages.append(
                {
                    "role": "user",
                    "content": "Please invoke one of the available tools (`inspect_task`, `write_policy`, `run_rollouts`, or `submit`).",
                }
            )
            continue

        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {}
            tool_out = session.dispatch_tool(name, args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{session.turn_count}"),
                    "name": name,
                    "content": tool_out,
                }
            )
            if session.submitted:
                break

    # If the agent hit the turn limit without explicitly calling submit(), grade its latest policy automatically.
    if not session.submitted:
        session.submit()

    return {
        "task_name": task_name,
        "model": endpoint.model,
        "dev_seeds": dev_seeds,
        "hidden_eval_seeds": hidden_eval_seeds,
        "turns_used": session.turn_count,
        "messages": messages,
        "policy_code": session.current_policy,
        "dev_reports": session.dev_reports,
        "final_eval_report": session.final_eval_report,
    }
