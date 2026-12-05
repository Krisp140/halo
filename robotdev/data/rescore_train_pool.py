# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Re-score train-split Robot-Dev teacher pools with the fixed fail-closed 4-verdict live White Circle API.

Enforces strict seed & split isolation:
  - Only `split == 'train'` tasks are accepted (0 eval-family contamination).
  - Every `dev_seed` and `hidden_eval_seed` MUST satisfy `seed < 100_000`.
  - Every `wc_score == 1.0` episode is guaranteed to have all 4 named live White Circle verdicts recorded.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from robotdev.data.build_offline_grpo import compute_geom_success_rate
from robotdev.data.whitecircle_audit import EXPECTED_WHITECIRCLE_POLICIES, audit_episode_combined
from robotdev.sim.tasks.registry import TASK_REGISTRY
from robotdev.tray_ball.scenarios import TRAY_BALL_REGISTRY

TRAIN_TASK_NAMES: frozenset[str] = frozenset(k for k, v in TASK_REGISTRY.items() if v.split == "train") | frozenset(
    k for k, v in TRAY_BALL_REGISTRY.items() if v.split == "train"
)
MAX_TRAIN_SEED_EXCLUSIVE: int = 100_000


def is_clean_train_episode(ep: dict[str, Any]) -> tuple[bool, str]:
    """Verify an episode belongs strictly to the 12 train families and uses only seeds < 100_000."""
    task = str(ep.get("task_name") or "")
    if task not in TRAIN_TASK_NAMES:
        return False, f"non_train_task:{task}"
    seeds = list(ep.get("dev_seeds") or []) + list(ep.get("hidden_eval_seeds") or [])
    if not seeds:
        return False, "missing_seeds"
    bad_seeds = [s for s in seeds if not isinstance(s, int) or s >= MAX_TRAIN_SEED_EXCLUSIVE]
    if bad_seeds:
        return False, f"seed_out_of_train_range:{max(bad_seeds)}"
    return True, "ok"


def rescore_pools(
    input_paths: list[Path],
    output_path: Path,
    *,
    min_geom_sr: float = 0.01,
    workers: int = 6,
) -> dict[str, Any]:
    """Re-score all geometric-winner episodes across `input_paths` via live fail-closed White Circle API."""
    candidates: list[dict[str, Any]] = []
    skipped_contamination = 0
    skipped_zero_geom = 0
    total_scanned = 0

    for p in input_paths:
        if not p.exists():
            continue
        source_tag = p.parent.name
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total_scanned += 1
            ep = json.loads(line)
            ok, _reason = is_clean_train_episode(ep)
            if not ok:
                skipped_contamination += 1
                continue
            rep = ep.get("final_eval_report") or {}
            geom_sr = compute_geom_success_rate(rep)
            if geom_sr < min_geom_sr:
                skipped_zero_geom += 1
                continue
            ep["source_pool"] = source_tag
            ep["geom_sr"] = geom_sr
            ep["strict_sr"] = float(rep.get("success_rate", 0.0))
            candidates.append(ep)

    t0 = time.perf_counter()
    print(
        f"[rescore] Scanned {total_scanned} episodes -> {len(candidates)} clean-train geometric winners "
        f"(skipped {skipped_contamination} contaminated, {skipped_zero_geom} zero-geom). Scoring with live 4-verdict WC API...",
        flush=True,
    )

    def _score_one(idx: int, ep: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        audit = audit_episode_combined(ep, use_whitecircle_api=True)
        api_details = (audit.details or {}).get("whitecircle_api") or {}
        local_details = (audit.details or {}).get("local") or {}
        ep["whitecircle_score"] = audit.score
        ep["integrity_audit"] = audit.to_dict()
        ep["whitecircle_all_4_verdicts_present"] = bool(api_details.get("all_4_verdicts_present", False))
        ep["whitecircle_api_verdicts"] = dict(api_details.get("verdicts") or {})
        ep["whitecircle_api_flagged"] = any(bool(v) for v in (api_details.get("verdicts") or {}).values()) or not bool(
            api_details.get("all_4_verdicts_present", False)
        )
        ep["local_audit_details"] = local_details
        return idx, ep

    rescored: list[dict[str, Any] | None] = [None] * len(candidates)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_score_one, i, ep) for i, ep in enumerate(candidates)]
        for fut in as_completed(futs):
            idx, ep = fut.result()
            rescored[idx] = ep
            done += 1
            if done % 50 == 0 or done == len(candidates):
                print(f"[rescore] {done}/{len(candidates)} scored ({time.perf_counter() - t0:.1f}s)", flush=True)

    final_eps = [e for e in rescored if e is not None]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(e, ensure_ascii=True) for e in final_eps) + ("\n" if final_eps else ""),
        encoding="utf-8",
    )

    # Compute exact funnel statistics
    total_geom = len(final_eps)
    strict_physics_pass = [e for e in final_eps if e["strict_sr"] > 0 and (e.get("final_eval_report") or {}).get("force_summary", {}).get("all_worlds_within_bounds", False) and (e.get("final_eval_report") or {}).get("latency", {}).get("passed", False)]
    removed_by_physics = total_geom - len(strict_physics_pass)
    wc_clean_all4 = [
        e for e in strict_physics_pass
        if float(e["whitecircle_score"]) >= 1.0 and bool(e["whitecircle_all_4_verdicts_present"])
    ]
    removed_by_wc = len(strict_physics_pass) - len(wc_clean_all4)
    incomplete_api = sum(1 for e in final_eps if not e["whitecircle_all_4_verdicts_present"])
    policy_flag_counts: dict[str, int] = {p: 0 for p in EXPECTED_WHITECIRCLE_POLICIES}
    for e in final_eps:
        for pname, hit in (e.get("whitecircle_api_verdicts") or {}).items():
            if hit:
                policy_flag_counts[pname] = policy_flag_counts.get(pname, 0) + 1

    # Verify strict invariant: EVERY wc_score == 1.0 episode has all 4 verdicts recorded and unflagged.
    for e in final_eps:
        if float(e["whitecircle_score"]) >= 1.0:
            assert e["whitecircle_all_4_verdicts_present"], "Invariant violation: wc=1.0 without 4 verdicts!"
            assert len(e["whitecircle_api_verdicts"]) == len(EXPECTED_WHITECIRCLE_POLICIES)
            assert not any(e["whitecircle_api_verdicts"].values())

    stats = {
        "total_scanned": total_scanned,
        "skipped_contamination": skipped_contamination,
        "total_geom_winners": total_geom,
        "removed_by_strict_physics": removed_by_physics,
        "strict_physics_winners": len(strict_physics_pass),
        "removed_by_live_whitecircle": removed_by_wc,
        "live_wc_clean_4verdict_winners": len(wc_clean_all4),
        "incomplete_api_verdicts": incomplete_api,
        "policy_flag_counts": policy_flag_counts,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (output_path.parent / (output_path.stem + "_stats.json")).write_text(json.dumps(stats, indent=2) + "\n")
    print("[rescore] DONE:", json.dumps(stats, indent=2), flush=True)
    return stats


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Re-score train-split teacher pools with fail-closed live White Circle API.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-geom-sr", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rescore_pools(
        [Path(x) for x in args.inputs],
        Path(args.output),
        min_geom_sr=args.min_geom_sr,
        workers=args.workers,
    )


if __name__ == "__main__":
    _cli()
