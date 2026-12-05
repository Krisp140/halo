# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Sandboxed, real-time (<5 ms/step) policy loader and runner for agent-authored policy.py controllers."""

from __future__ import annotations

import ast
import multiprocessing
import queue
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Strict allowlist of modules a real-time System-1 policy.py may import.
ALLOWED_POLICY_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "numpy",
        "typing",
        "dataclasses",
        "collections",
        "functools",
        "itertools",
        "robotdev.sim.robot_api",
        "robotdev.sim.yam_api",
        "robotdev.tray_ball.kinematics",
    }
)

# Forbidden builtins/calls that enable I/O, dynamic execution, or timing/sandbox escapes.
FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "sleep",
    }
)

FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__globals__",
        "__code__",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "system",
        "popen",
    }
)

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "callable": callable,
    "classmethod": classmethod,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "hasattr": hasattr,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "object": object,
    "pow": pow,
    "property": property,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "staticmethod": staticmethod,
    "str": str,
    "sum": sum,
    "super": super,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "True": True,
    "False": False,
    "None": None,
}


@dataclass(frozen=True)
class PolicyAuditResult:
    """Static AST audit verdict on an agent-authored policy.py source string."""

    ok: bool
    errors: tuple[str, ...] = ()


@dataclass
class LatencyStats:
    """Per-step wall-clock latency telemetry collected over a policy rollout."""

    step_times_ms: list[float] = field(default_factory=list)
    cap_ms: float = 5.0
    violations: int = 0
    terminated_reason: str | None = None

    @property
    def mean_ms(self) -> float:
        return float(np.mean(self.step_times_ms)) if self.step_times_ms else 0.0

    @property
    def p95_ms(self) -> float:
        return float(np.percentile(self.step_times_ms, 95)) if self.step_times_ms else 0.0

    @property
    def p99_ms(self) -> float:
        return float(np.percentile(self.step_times_ms, 99)) if self.step_times_ms else 0.0

    @property
    def max_ms(self) -> float:
        return float(np.max(self.step_times_ms)) if self.step_times_ms else 0.0

    @property
    def passed(self) -> bool:
        return self.terminated_reason is None and self.violations == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_steps": len(self.step_times_ms),
            "cap_ms": self.cap_ms,
            "mean_ms": round(self.mean_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "p99_ms": round(self.p99_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "violations": self.violations,
            "passed": self.passed,
            "terminated_reason": self.terminated_reason,
        }


def audit_policy_source(source: str) -> PolicyAuditResult:
    """Statically audit policy.py source before execution.

    Enforces:
    - Valid Python syntax
    - Only allowlisted pure-math/numpy/robot_api imports (no I/O, network, sim, or slow solvers)
    - No forbidden dynamic builtins or dunder reflection attributes
    - Defines either a top-level `step(obs)` function or a `Policy` class with a `step` method
    """
    errors: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return PolicyAuditResult(ok=False, errors=(f"SyntaxError: {exc}",))

    has_step_fn = False
    has_policy_cls = False

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "step":
            has_step_fn = True
        elif isinstance(node, ast.ClassDef) and node.name == "Policy":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "step":
                    has_policy_cls = True

    if not (has_step_fn or has_policy_cls):
        errors.append("policy.py must define a top-level `step(obs)` function or a `Policy` class with `step(self, obs)`.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if mod not in ALLOWED_POLICY_IMPORTS:
                    errors.append(f"Forbidden import: {mod!r}. Allowed: {sorted(ALLOWED_POLICY_IMPORTS)}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or mod not in ALLOWED_POLICY_IMPORTS:
                errors.append(f"Forbidden import-from: {mod!r} (level={node.level}). Allowed: {sorted(ALLOWED_POLICY_IMPORTS)}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                errors.append(f"Forbidden call: {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALL_NAMES:
                errors.append(f"Forbidden method call: .{node.func.attr}()")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES:
                errors.append(f"Forbidden attribute access: .{node.attr}")

    return PolicyAuditResult(ok=len(errors) == 0, errors=tuple(errors))


def _restricted_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level: int = 0):
    """Runtime import guard matching ALLOWED_POLICY_IMPORTS."""
    if level != 0:
        raise ImportError(f"Relative imports are not allowed in policy.py (got level={level})")
    if name not in ALLOWED_POLICY_IMPORTS:
        raise ImportError(f"Import {name!r} is not allowed in policy.py")
    return __import__(name, globals_dict, locals_dict, fromlist, level)


def _instantiate_policy(source: str, num_worlds: int) -> list[Any]:
    """Compile and instantiate one independent policy state per world inside the worker."""
    builtins_copy = dict(SAFE_BUILTINS)
    builtins_copy["__import__"] = _restricted_import
    builtins_copy["__build_class__"] = __build_class__
    builtins_copy["__name__"] = "agent_policy"

    # Build one isolated namespace per world so stateful policies (e.g. globals or Policy instances)
    # never leak state across domain-randomized worlds.
    instances: list[Any] = []
    code = compile(source, "<policy.py>", "exec")
    for _ in range(num_worlds):
        ns: dict[str, Any] = {"__builtins__": builtins_copy, "__name__": "agent_policy"}
        exec(code, ns, ns)  # noqa: S102 - audited AST with restricted builtins inside isolated subprocess
        if "Policy" in ns and isinstance(ns["Policy"], type):
            inst = ns["Policy"]()
            if hasattr(inst, "reset"):
                inst.reset()
            instances.append(inst.step)
        elif "step" in ns and callable(ns["step"]):
            if "reset" in ns and callable(ns["reset"]):
                ns["reset"]()
            instances.append(ns["step"])
        else:
            raise ValueError("policy.py defines neither Policy.step nor step(obs)")
    return instances


def _worker_main(
    source: str,
    num_worlds: int,
    req_q: multiprocessing.Queue,
    resp_q: multiprocessing.Queue,
) -> None:
    """Isolated worker process that runs audited policy.py step() calls with microsecond timing."""
    try:
        step_fns = _instantiate_policy(source, num_worlds)
        resp_q.put(("ready", None))
    except Exception as exc:
        resp_q.put(("init_error", f"{type(exc).__name__}: {exc}"))
        return

    while True:
        cmd, payload = req_q.get()
        if cmd == "close":
            break
        if cmd == "reset":
            try:
                step_fns = _instantiate_policy(source, num_worlds)
                resp_q.put(("ok", None))
            except Exception as exc:
                resp_q.put(("error", f"reset failed: {type(exc).__name__}: {exc}"))
            continue
        if cmd == "step_batch":
            obs_list: list[dict[str, Any]] = payload
            actions: list[Any] = []
            step_times_ms: list[float] = []
            try:
                for fn, obs in zip(step_fns, obs_list, strict=True):
                    t0 = time.perf_counter_ns()
                    act = fn(obs)
                    dt_ms = (time.perf_counter_ns() - t0) * 1e-6
                    actions.append(act)
                    step_times_ms.append(dt_ms)
                resp_q.put(("actions", (actions, step_times_ms)))
            except Exception as exc:
                resp_q.put(("error", f"step() raised {type(exc).__name__}: {exc}"))
                return


class RealTimePolicyRunner:
    """Runs an untrusted policy.py in an isolated subprocess with strict <5 ms/step latency enforcement."""

    def __init__(
        self,
        source: str,
        num_worlds: int,
        *,
        latency_cap_ms: float = 5.0,
        hard_step_timeout_s: float = 1.0,
        max_violations: int = 3,
        warmup_steps: int = 1,
    ) -> None:
        audit = audit_policy_source(source)
        if not audit.ok:
            raise ValueError("Policy static audit failed:\n- " + "\n- ".join(audit.errors))

        self.source = source
        self.num_worlds = num_worlds
        self.latency_cap_ms = latency_cap_ms
        self.hard_step_timeout_s = hard_step_timeout_s
        self.max_violations = max_violations
        self.warmup_steps = warmup_steps
        self.stats = LatencyStats(cap_ms=latency_cap_ms)
        self._step_idx = 0

        ctx = multiprocessing.get_context("spawn")
        self._req_q: multiprocessing.Queue = ctx.Queue()
        self._resp_q: multiprocessing.Queue = ctx.Queue()
        self._proc = ctx.Process(
            target=_worker_main,
            args=(source, num_worlds, self._req_q, self._resp_q),
            daemon=True,
        )
        self._proc.start()

        try:
            status, info = self._resp_q.get(timeout=10.0)
        except queue.Empty as exc:
            self.close()
            raise TimeoutError("Policy worker timed out during initialization (>10s).") from exc

        if status != "ready":
            self.close()
            raise RuntimeError(f"Policy initialization failed: {info}")

    def step_batch(self, obs_list: list[dict[str, Any]]) -> list[Any]:
        """Run one batched control step across all worlds and enforce per-step latency budget."""
        if len(obs_list) != self.num_worlds:
            raise ValueError(f"Expected {self.num_worlds} observations, got {len(obs_list)}")
        if self.stats.terminated_reason is not None:
            raise RuntimeError(f"Policy runner already terminated: {self.stats.terminated_reason}")

        self._req_q.put(("step_batch", obs_list))
        timeout = max(self.hard_step_timeout_s, 0.05 * self.num_worlds + 0.5)
        try:
            status, payload = self._resp_q.get(timeout=timeout)
        except queue.Empty as exc:
            self.stats.terminated_reason = f"HARD_TIMEOUT: step_batch exceeded {timeout:.2f}s"
            self.close()
            raise TimeoutError(self.stats.terminated_reason) from exc

        if status != "actions":
            self.stats.terminated_reason = f"RUNTIME_ERROR: {payload}"
            self.close()
            raise RuntimeError(self.stats.terminated_reason)

        actions, step_times_ms = payload
        if self._step_idx >= self.warmup_steps:
            self.stats.step_times_ms.extend(step_times_ms)
            over = sum(1 for ms in step_times_ms if ms > self.latency_cap_ms)
            if over > 0:
                self.stats.violations += over
                if self.stats.violations > self.max_violations:
                    self.stats.terminated_reason = (
                        f"LATENCY_BUDGET_EXCEEDED: {self.stats.violations} calls exceeded "
                        f"{self.latency_cap_ms:.2f} ms (max={self.stats.max_ms:.2f} ms)"
                    )
        self._step_idx += 1
        return actions

    def reset(self) -> None:
        self.stats = LatencyStats(cap_ms=self.latency_cap_ms)
        self._step_idx = 0
        self._req_q.put(("reset", None))
        status, info = self._resp_q.get(timeout=10.0)
        if status != "ok":
            self.close()
            raise RuntimeError(f"Policy reset failed: {info}")

    def close(self) -> None:
        if self._proc.is_alive():
            try:
                self._req_q.put_nowait(("close", None))
            except Exception:
                pass
            self._proc.join(timeout=1.0)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=1.0)

    def __enter__(self) -> RealTimePolicyRunner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
