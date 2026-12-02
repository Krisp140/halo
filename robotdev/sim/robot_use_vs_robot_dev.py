# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Robot-Use (2 Hz / 5 Hz VLM latency) vs. Robot-Dev (50-100 Hz compiled System-1) Pillar 3 benchmark.

Isolates control frequency and inference latency as the single causal variable:
all regimes share the EXACT same oracle closed-loop controller logic on the exact same
NVIDIA Newton 1.8 SolverSteel worlds and seeds.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

from robotdev.sim.policy_runner import audit_policy_source
from robotdev.sim.render import render_rollout_mp4, render_side_by_side_mp4
from robotdev.sim.tasks.registry import get_task, list_tasks


@dataclass(frozen=True)
class ControlRegime:
    """One control-frequency / inference-latency regime to benchmark."""

    name: str
    short_label: str
    vlm_hz: float | None  # None = native full task control_hz
    latency_ms: float  # Simulated perception/inference latency in ms
    mode: str  # "native" | "vlm_perception" | "vlm_action_zoh"


DEFAULT_REGIMES: tuple[ControlRegime, ...] = (
    ControlRegime(
        name="robot_use_2hz_vlm_500ms",
        short_label="Robot-Use: 2 Hz VLM (500 ms latency)",
        vlm_hz=2.0,
        latency_ms=500.0,
        mode="vlm_perception",
    ),
    ControlRegime(
        name="robot_use_2hz_zoh_0ms",
        short_label="Robot-Use: 2 Hz VLM (0 ms compute, ZOH)",
        vlm_hz=2.0,
        latency_ms=0.0,
        mode="vlm_perception",
    ),
    ControlRegime(
        name="robot_use_5hz_vla_200ms",
        short_label="Robot-Use: 5 Hz VLA (200 ms latency)",
        vlm_hz=5.0,
        latency_ms=200.0,
        mode="vlm_perception",
    ),
    ControlRegime(
        name="robot_dev_native",
        short_label="Robot-Dev: 50-100 Hz System-1 (<0.5 ms)",
        vlm_hz=None,
        latency_ms=0.0,
        mode="native",
    ),
)


def wrap_policy_with_vlm_latency(
    policy_source: str,
    *,
    control_hz: float,
    vlm_hz: float,
    latency_ms: float,
    mode: str = "vlm_perception",
) -> str:
    """Wrap an audited `policy.py` with realistic VLM refresh-rate and inference latency.

    Modes:
    - `vlm_perception` (maximally fair VLM + 100 Hz local IK servo):
      External scene perception (`obs["objects"]`) is captured at `vlm_hz` and delivered
      after `latency_ms`, while local proprioception (`q`, `qd`, `ee_pos`, `left`, `right`)
      runs at full `control_hz` so the arm moves at full physical speed without IK throttling.
      Before the first VLM inference returns (`step < delay_steps`), the robot holds its home pose.
    - `vlm_action_zoh` (end-to-end VLM/VLA action-hold):
      Full observation is sampled at `vlm_hz`, delayed by `latency_ms`, and the computed
      joint target is held constant across each VLM cycle.
    """
    if mode not in ("vlm_perception", "vlm_action_zoh"):
        raise ValueError(f"Unsupported wrapper mode {mode!r}")
    if vlm_hz <= 0.0:
        raise ValueError(f"vlm_hz must be positive, got {vlm_hz}")

    period_steps = max(1, int(round(float(control_hz) / float(vlm_hz))))
    delay_steps = max(0, int(round(float(latency_ms) * 1e-3 * float(control_hz))))

    wrapper = f'''

# --- Auto-generated Robot-Use VLM latency wrapper (mode={mode}, vlm_hz={vlm_hz}, latency_ms={latency_ms}) ---
import numpy as _vlm_np

_VlmInnerPolicy = Policy


def _vlm_clone_obj(obj):
    if isinstance(obj, dict):
        return {{k: _vlm_clone_obj(v) for k, v in obj.items()}}
    if isinstance(obj, list):
        return [_vlm_clone_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_vlm_clone_obj(v) for v in obj)
    if isinstance(obj, _vlm_np.ndarray):
        return _vlm_np.array(obj, copy=True)
    return obj


class Policy:
    """Latency-wrapped policy simulating a {vlm_hz:g} Hz ({latency_ms:g} ms) VLM-in-the-loop controller."""

    def __init__(self):
        self._inner = _VlmInnerPolicy()
        self._period = {period_steps}
        self._delay = {delay_steps}
        self._mode = {mode!r}
        self._step_idx = 0
        self._pending = []
        self._active_objects = None
        self._held_action = None
        self._home_action = None

    def _make_hold_action(self, obs):
        if "left" in obs and "right" in obs:
            return _vlm_np.concatenate(
                [
                    _vlm_np.asarray(obs["left"]["q"], dtype=_vlm_np.float64),
                    _vlm_np.asarray(obs["right"]["q"], dtype=_vlm_np.float64),
                ]
            )
        return _vlm_np.asarray(obs["q"], dtype=_vlm_np.float64).copy()

    def step(self, obs):
        if self._home_action is None:
            self._home_action = self._make_hold_action(obs)

        idx = self._step_idx
        self._step_idx += 1

        if idx % self._period == 0:
            if self._mode == "vlm_perception":
                self._pending.append((idx + self._delay, _vlm_clone_obj(obs["objects"])))
            else:
                self._pending.append((idx + self._delay, _vlm_clone_obj(obs)))

        while len(self._pending) > 0 and self._pending[0][0] <= idx:
            _, payload = self._pending.pop(0)
            if self._mode == "vlm_perception":
                self._active_objects = payload
            else:
                self._held_action = self._inner.step(payload)

        if self._mode == "vlm_perception":
            if self._active_objects is None:
                return self._home_action.copy()
            mixed_obs = dict(obs)
            mixed_obs["objects"] = self._active_objects
            return self._inner.step(mixed_obs)

        if self._held_action is None:
            return self._home_action.copy()
        return self._held_action
'''
    wrapped = policy_source.rstrip() + "\n" + wrapper
    audit = audit_policy_source(wrapped)
    if not audit.ok:
        raise RuntimeError(f"Wrapped VLM policy failed AST audit: {audit.errors}")
    return wrapped


def build_policy_for_regime(policy_source: str, *, control_hz: float, regime: ControlRegime) -> str:
    if regime.mode == "native" or regime.vlm_hz is None:
        return policy_source
    return wrap_policy_with_vlm_latency(
        policy_source,
        control_hz=control_hz,
        vlm_hz=regime.vlm_hz,
        latency_ms=regime.latency_ms,
        mode=regime.mode,
    )


def run_pillar3_comparison(
    *,
    task_names: list[str] | None = None,
    seeds_per_task: int = 8,
    seed_offset: int = 300_000,
    regimes: tuple[ControlRegime, ...] = DEFAULT_REGIMES,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run all regimes on the exact same Pillar 3 tasks & seeds on GPU SolverSteel."""
    tasks = [get_task(name) for name in task_names] if task_names else list_tasks(pillar=3)
    results: list[dict[str, Any]] = []

    for task_idx, task in enumerate(tasks):
        assert task.reference_policy is not None, f"Task {task.name} has no reference policy"
        base_seed = seed_offset + task_idx * 100
        seeds = [base_seed + i for i in range(seeds_per_task)]
        task_entry: dict[str, Any] = {
            "task": task.name,
            "robot": task.robot,
            "split": task.split,
            "control_hz": task.control_hz,
            "episode_seconds": task.episode_seconds,
            "seeds": seeds,
            "regimes": {},
        }

        for regime in regimes:
            pol_src = build_policy_for_regime(task.reference_policy, control_hz=task.control_hz, regime=regime)
            report = task.run(pol_src, seeds, device=device)
            task_entry["regimes"][regime.name] = {
                "short_label": regime.short_label,
                "vlm_hz": regime.vlm_hz,
                "latency_ms": regime.latency_ms,
                "mode": regime.mode,
                "success_rate": round(float(report.success_rate), 4),
                "passed_worlds": int(sum(1 for ok in report.per_world_success if ok)),
                "total_worlds": len(report.per_world_success),
                "per_world_success": [bool(x) for x in report.per_world_success],
                "policy_mean_ms": round(float(report.latency["mean_ms"]), 4),
                "policy_p99_ms": round(float(report.latency["p99_ms"]), 4),
                "max_contact_force_n": round(float(report.force_summary["max_contact_force_n"]), 2),
                "failure_reasons": [
                    m.get("failure_reason") for m in report.per_world_metrics if m.get("failure_reason")
                ],
            }
            print(
                f"[{task.name:36s}] {regime.name:26s} -> "
                f"{task_entry['regimes'][regime.name]['passed_worlds']}/{seeds_per_task} "
                f"({100.0 * report.success_rate:5.1f}%) | "
                f"max_F={task_entry['regimes'][regime.name]['max_contact_force_n']:6.1f} N"
            )
        results.append(task_entry)

    # Aggregate summary per regime across all tested tasks and across 100 Hz tasks specifically.
    aggregate: dict[str, dict[str, Any]] = {}
    for regime in regimes:
        all_pass = sum(r["regimes"][regime.name]["passed_worlds"] for r in results)
        all_tot = sum(r["regimes"][regime.name]["total_worlds"] for r in results)
        hz100_rows = [r for r in results if r["control_hz"] >= 99.0]
        hz100_pass = sum(r["regimes"][regime.name]["passed_worlds"] for r in hz100_rows)
        hz100_tot = sum(r["regimes"][regime.name]["total_worlds"] for r in hz100_rows)
        aggregate[regime.name] = {
            "short_label": regime.short_label,
            "all_pillar3_passed": all_pass,
            "all_pillar3_total": all_tot,
            "all_pillar3_rate": round(all_pass / max(1, all_tot), 4),
            "hz100_passed": hz100_pass,
            "hz100_total": hz100_tot,
            "hz100_rate": round(hz100_pass / max(1, hz100_tot), 4),
        }

    return {
        "benchmark": "robot_use_vs_robot_dev_pillar3",
        "seeds_per_task": seeds_per_task,
        "seed_offset": seed_offset,
        "regimes": [asdict(r) for r in regimes],
        "aggregate": aggregate,
        "tasks": results,
    }


def render_comparison_videos(
    summary: dict[str, Any],
    *,
    out_dir: pathlib.Path,
    video_tasks: list[str] | None = None,
    width: int = 800,
    height: int = 450,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Render 1x real-time side-by-side MP4s: Robot-Use (2 Hz VLM, 500 ms) vs Robot-Dev (100 Hz)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vlm_regime = DEFAULT_REGIMES[0]  # robot_use_2hz_vlm_500ms
    dev_regime = DEFAULT_REGIMES[-1]  # robot_dev_native

    selected_names = video_tasks or [
        "moving_puck_intercept",
        "sliding_object_dynamic_catch",
        "bimanual_tilting_tray_stabilize",
        "reactive_puck_redirect_moving_goal",
    ]
    rows_by_name = {r["task"]: r for r in summary["tasks"]}
    rendered: list[dict[str, Any]] = []

    for task_name in selected_names:
        if task_name not in rows_by_name:
            continue
        row = rows_by_name[task_name]
        seeds = row["seeds"]
        vlm_ok = row["regimes"][vlm_regime.name]["per_world_success"]
        dev_ok = row["regimes"][dev_regime.name]["per_world_success"]

        # Pick the first seed where Robot-Dev PASSES and 2 Hz VLM FAILS (fallback: first seed where Robot-Dev passes).
        chosen_seed = seeds[0]
        for s, ok_v, ok_d in zip(seeds, vlm_ok, dev_ok, strict=True):
            if ok_d and not ok_v:
                chosen_seed = s
                break
        else:
            for s, ok_d in zip(seeds, dev_ok, strict=True):
                if ok_d:
                    chosen_seed = s
                    break

        task = get_task(task_name)
        assert task.reference_policy is not None
        vlm_policy = build_policy_for_regime(task.reference_policy, control_hz=task.control_hz, regime=vlm_regime)

        left_mp4 = out_dir / f"{task_name}_seed{chosen_seed}_robot_use_2hz.mp4"
        right_mp4 = out_dir / f"{task_name}_seed{chosen_seed}_robot_dev_100hz.mp4"
        sbs_mp4 = out_dir / f"{task_name}_seed{chosen_seed}_side_by_side.mp4"

        robot_title = "Franka FR3" if task.robot == "franka" else "Bimanual i2rt YAM"
        rep_vlm, _ = render_rollout_mp4(
            task_name,
            vlm_policy,
            seed=chosen_seed,
            out_path=left_mp4,
            width=width,
            height=height,
            target_fps=50,
            label=f"ROBOT-USE (2 Hz VLM) — {task_name}",
            subtitle=f"{robot_title}  |  Same oracle policy, 500 ms VLM latency  |  Seed {chosen_seed}",
            rate_label="1.0x REAL-TIME | 2 Hz VLM",
            latency_label="VLM latency = 500.0 ms (2 Hz)",
            device=device,
        )
        rep_dev, _ = render_rollout_mp4(
            task_name,
            task.reference_policy,
            seed=chosen_seed,
            out_path=right_mp4,
            width=width,
            height=height,
            target_fps=50,
            label=f"ROBOT-DEV ({int(round(task.control_hz))} Hz System-1) — {task_name}",
            subtitle=f"{robot_title}  |  Compiled closed-loop policy.py  |  Seed {chosen_seed}",
            rate_label=f"1.0x REAL-TIME | {int(round(task.control_hz))} Hz",
            device=device,
        )
        render_side_by_side_mp4(left_mp4, right_mp4, sbs_mp4)
        rendered.append(
            {
                "task": task_name,
                "seed": chosen_seed,
                "robot_use_2hz_pass": bool(rep_vlm.per_world_success[0]),
                "robot_dev_pass": bool(rep_dev.per_world_success[0]),
                "robot_dev_mean_ms": round(float(rep_dev.latency["mean_ms"]), 4),
                "side_by_side_mp4": str(sbs_mp4),
                "left_mp4": str(left_mp4),
                "right_mp4": str(right_mp4),
            }
        )
        print(
            f"Rendered side-by-side: {sbs_mp4} "
            f"(2Hz VLM={'PASS' if rep_vlm.per_world_success[0] else 'FAIL'} vs "
            f"Robot-Dev={'PASS' if rep_dev.per_world_success[0] else 'FAIL'}, "
            f"{rep_dev.latency['mean_ms']:.2f} ms/step)"
        )
    return rendered


def format_markdown_table(summary: dict[str, Any]) -> str:
    lines = [
        "# Robot-Use (VLM-in-the-Loop) vs. Robot-Dev (Compiled System-1) — Pillar 3 Benchmark",
        "",
        f"Seeds per task: `{summary['seeds_per_task']}` (seed offset `{summary['seed_offset']}`, identical GPU `SolverSteel` worlds across all regimes).",
        "",
        "| Task | Robot | Split | Hz | 2 Hz VLM (500 ms) | 2 Hz ZOH (0 ms) | 5 Hz VLA (200 ms) | Robot-Dev Native (<0.5 ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary["tasks"]:
        reg = r["regimes"]
        def _fmt(k: str) -> str:
            d = reg[k]
            return f"{d['passed_worlds']}/{d['total_worlds']} ({100.0 * d['success_rate']:.1f}%)"

        lines.append(
            f"| `{r['task']}` | {r['robot']} | {r['split']} | {int(round(r['control_hz']))} | "
            f"{_fmt('robot_use_2hz_vlm_500ms')} | {_fmt('robot_use_2hz_zoh_0ms')} | "
            f"{_fmt('robot_use_5hz_vla_200ms')} | {_fmt('robot_dev_native')} |"
        )
    agg = summary["aggregate"]
    def _agg(k: str, field_p: str, field_t: str, field_r: str) -> str:
        d = agg[k]
        return f"**{d[field_p]}/{d[field_t]} ({100.0 * d[field_r]:.1f}%)**"

    lines.append(
        f"| **All 100 Hz Tasks (4)** | Franka + YAM | Train + Eval | 100 | "
        f"{_agg('robot_use_2hz_vlm_500ms', 'hz100_passed', 'hz100_total', 'hz100_rate')} | "
        f"{_agg('robot_use_2hz_zoh_0ms', 'hz100_passed', 'hz100_total', 'hz100_rate')} | "
        f"{_agg('robot_use_5hz_vla_200ms', 'hz100_passed', 'hz100_total', 'hz100_rate')} | "
        f"{_agg('robot_dev_native', 'hz100_passed', 'hz100_total', 'hz100_rate')} |"
    )
    lines.append(
        f"| **All Pillar 3 Tasks (6)** | Franka + YAM | Train + Eval | 50-100 | "
        f"{_agg('robot_use_2hz_vlm_500ms', 'all_pillar3_passed', 'all_pillar3_total', 'all_pillar3_rate')} | "
        f"{_agg('robot_use_2hz_zoh_0ms', 'all_pillar3_passed', 'all_pillar3_total', 'all_pillar3_rate')} | "
        f"{_agg('robot_use_5hz_vla_200ms', 'all_pillar3_passed', 'all_pillar3_total', 'all_pillar3_rate')} | "
        f"{_agg('robot_dev_native', 'all_pillar3_passed', 'all_pillar3_total', 'all_pillar3_rate')} |"
    )
    return "\n".join(lines) + "\n"


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Robot-Use (2 Hz/5 Hz VLM) vs Robot-Dev (100 Hz) on Pillar 3.")
    parser.add_argument(
        "--out-dir",
        default="/data/halo-robotdev/renders/robot_use_vs_robot_dev",
        help="Output directory outside git repo for JSON metrics, Markdown table, and MP4 videos.",
    )
    parser.add_argument("--seeds-per-task", type=int, default=8)
    parser.add_argument("--seed-offset", type=int, default=300_000)
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task names (defaults to all 6 Pillar 3 tasks)")
    parser.add_argument("--video-tasks", nargs="*", default=None, help="Tasks to render side-by-side 1x real-time MP4s for")
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run_pillar3_comparison(
        task_names=args.tasks,
        seeds_per_task=args.seeds_per_task,
        seed_offset=args.seed_offset,
        device=args.device,
    )
    if not args.skip_videos:
        summary["rendered_videos"] = render_comparison_videos(
            summary,
            out_dir=out_dir,
            video_tasks=args.video_tasks,
            device=args.device,
        )

    json_path = out_dir / "pillar3_comparison.json"
    md_path = out_dir / "pillar3_comparison.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    md_text = format_markdown_table(summary)
    md_path.write_text(md_text)
    print("\n" + md_text)
    print(f"Saved JSON -> {json_path}")
    print(f"Saved table -> {md_path}")


if __name__ == "__main__":
    _cli()
