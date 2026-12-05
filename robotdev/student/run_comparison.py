# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Stage B comparative distillation runner: Base vs. DPO-Unguarded vs. DPO + White Circle teachers.

Extracts the zero-peek (Dev + White Circle selected) teacher policy from each evaluated checkpoint's
`eval_episodes.jsonl` (or explicit policy files), distills standalone 50-100 Hz RGB+proprio
ResNet-18 Action-Chunking students + 1 DAgger round under heavy visual/dynamics/delay DR, evaluates
Zero-Privileged-State Vision Student SR on strictly held-out fresh seeds, and renders side-by-side
1x real-time Teacher vs. RGB-Only Student MP4s.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from robotdev.sim.render import render_rollout_mp4, render_side_by_side_mp4
from robotdev.student.distill import run_distillation_pipeline


def extract_selected_teacher_policy(eval_dir: pathlib.Path, task_name: str) -> tuple[str | None, dict[str, Any]]:
    """Extract the zero-peek Best-of-K (Dev + WC) selected teacher policy for `task_name`."""
    summary_path = eval_dir / "eval_summary.json"
    episodes_path = eval_dir / "eval_episodes.jsonl"
    if not episodes_path.exists():
        return None, {"error": f"Missing {episodes_path}"}

    episodes = [
        json.loads(line)
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    task_eps = [ep for ep in episodes if ep.get("task_name") == task_name]
    if not task_eps:
        return None, {"error": f"Task {task_name!r} not found in {episodes_path}"}

    selected_repeat: int | None = None
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        bok = summary.get("best_of_k_dev_wc", {}).get("selected_per_task", {})
        if task_name in bok and "repeat_idx" in bok[task_name]:
            selected_repeat = int(bok[task_name]["repeat_idx"])

    chosen_ep: dict[str, Any] | None = None
    if selected_repeat is not None:
        for ep in task_eps:
            if int(ep.get("repeat_idx", -1)) == selected_repeat:
                chosen_ep = ep
                break
    if chosen_ep is None:
        # Fallback: pick highest visible dev_sr (never hidden eval) among repeats.
        chosen_ep = max(
            task_eps,
            key=lambda e: float((e.get("dev_reports") or [{}])[-1].get("success_rate", 0.0)),
        )

    code = chosen_ep.get("policy_code") or chosen_ep.get("final_policy_source")
    meta = {
        "repeat_idx": chosen_ep.get("repeat_idx", 0),
        "dev_sr": float((chosen_ep.get("dev_reports") or [{}])[-1].get("success_rate", 0.0)),
        "hidden_strict_sr": float((chosen_ep.get("final_eval_report") or {}).get("success_rate", 0.0)),
        "whitecircle_score": chosen_ep.get("whitecircle_score"),
        "source_dir": str(eval_dir),
    }
    return code if isinstance(code, str) and code.strip() else None, meta


def format_stage_b_table(results: list[dict[str, Any]]) -> str:
    """Render a clean Markdown comparison table for Stage B Vision Student results."""
    lines = [
        "| Task | Robot (Hz) | Teacher Model | Teacher DR Strict SR | Student BC Strict SR | Student DAgger R1 Strict SR | Student DAgger Geom SR | Force OK | GPU Infer (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        t_sum = r.get("teacher_summary", {})
        bc = r.get("bc_eval", {})
        dg = r.get("dagger_eval", {})
        lines.append(
            f"| `{r['task_name']}` | `{r['robot']}` ({int(round(r['control_hz']))} Hz) | "
            f"**{r['teacher_label']}** | "
            f"{float(t_sum.get('teacher_dr_strict_sr', 0.0)) * 100:.1f}% | "
            f"{float(bc.get('student_strict_sr', 0.0)) * 100:.1f}% | "
            f"**{float(dg.get('student_strict_sr', 0.0)) * 100:.1f}%** | "
            f"{float(dg.get('student_geom_sr', 0.0)) * 100:.1f}% | "
            f"{float(dg.get('force_ok_rate', 0.0)) * 100:.1f}% | "
            f"{float(dg.get('mean_infer_ms', 0.0)):.2f} ms |"
        )
    return "\n".join(lines)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run Stage B distillation comparison across multiple teacher models.")
    parser.add_argument("--task", required=True, help="Registered task name")
    parser.add_argument(
        "--teacher",
        action="append",
        required=True,
        help="Teacher spec as `label=path` where path is either an eval_dir or a .py policy file (repeatable)",
    )
    parser.add_argument("--out-root", default="/data/halo-robotdev/student/comparison")
    parser.add_argument("--render-dir", default="/data/halo-robotdev/renders/stage_b")
    parser.add_argument("--train-seeds", type=int, default=24)
    parser.add_argument("--dagger-seeds", type=int, default=12)
    parser.add_argument("--eval-seeds", type=int, default=16)
    parser.add_argument("--bc-epochs", type=int, default=45)
    parser.add_argument("--dagger-epochs", type=int, default=25)
    parser.add_argument("--exec-steps", type=int, default=2)
    parser.add_argument("--render-eval-seed", type=int, default=1000)
    args = parser.parse_args()

    out_root = pathlib.Path(args.out_root) / args.task
    render_dir = pathlib.Path(args.render_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    render_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for item in args.teacher:
        if "=" not in item:
            raise ValueError(f"Expected --teacher label=path, got {item!r}")
        label, raw_path = item.split("=", 1)
        p = pathlib.Path(raw_path)
        if p.is_file() and p.suffix == ".py":
            policy_src: str | None = p.read_text(encoding="utf-8")
            sel_meta: dict[str, Any] = {"policy_file": str(p)}
        else:
            policy_src, sel_meta = extract_selected_teacher_policy(p, args.task)

        teacher_out = out_root / label
        if not policy_src:
            res = {
                "task_name": args.task,
                "robot": "unknown",
                "control_hz": 50.0,
                "teacher_label": label,
                "selection_meta": sel_meta,
                "status": "no_policy_found",
                "teacher_summary": {"teacher_dr_strict_sr": 0.0, "teacher_dr_geom_sr": 0.0},
                "bc_eval": {"student_strict_sr": 0.0, "student_geom_sr": 0.0, "mean_infer_ms": 0.0},
                "dagger_eval": {"student_strict_sr": 0.0, "student_geom_sr": 0.0, "force_ok_rate": 0.0, "mean_infer_ms": 0.0},
            }
            teacher_out.mkdir(parents=True, exist_ok=True)
            (teacher_out / "stage_b_summary.json").write_text(json.dumps(res, indent=2))
            results.append(res)
            continue

        (teacher_out).mkdir(parents=True, exist_ok=True)
        (teacher_out / "teacher_policy.py").write_text(policy_src, encoding="utf-8")

        res = run_distillation_pipeline(
            args.task,
            policy_src,
            output_dir=teacher_out,
            teacher_label=label,
            num_train_seeds=args.train_seeds,
            num_dagger_seeds=args.dagger_seeds,
            num_eval_seeds=args.eval_seeds,
            bc_epochs=args.bc_epochs,
            dagger_epochs=args.dagger_epochs,
            exec_steps=args.exec_steps,
            render_eval_seed=args.render_eval_seed,
        )
        res["selection_meta"] = sel_meta

        # Also render side-by-side Teacher (privileged) vs RGB-Only Student MP4 if student video succeeded.
        render_info = res.get("render") or {}
        student_mp4 = render_info.get("mp4_path")
        if student_mp4 and pathlib.Path(student_mp4).exists():
            teacher_mp4 = render_dir / f"teacher_{args.task}_{label}_seed{args.render_eval_seed}.mp4"
            sbs_mp4 = render_dir / f"sbs_teacher_vs_student_{args.task}_{label}_seed{args.render_eval_seed}.mp4"
            render_rollout_mp4(
                args.task,
                policy_src,
                seed=args.render_eval_seed,
                out_path=teacher_mp4,
                label=f"{args.task} | Teacher ({label})",
                subtitle=f"Privileged Sim State | Newton 1.8 SolverSteel | Fresh Seed {args.render_eval_seed}",
            )
            render_side_by_side_mp4(teacher_mp4, student_mp4, sbs_mp4)
            res["side_by_side_mp4"] = str(sbs_mp4)

        (teacher_out / "stage_b_summary.json").write_text(json.dumps(res, indent=2))
        results.append(res)

    table = format_stage_b_table(results)
    (out_root / "comparison_summary.json").write_text(json.dumps(results, indent=2))
    (out_root / "comparison_table.md").write_text(table + "\n")
    print("\n" + table + "\n", flush=True)


if __name__ == "__main__":
    _cli()
