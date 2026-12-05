# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""High-contrast 1x real-time MP4 renderer for Bimanual YAM Ball-on-Tray & 2 Hz VLM vs. 100 Hz Robot-Dev demos."""

from __future__ import annotations

import argparse
import pathlib
from typing import Any

import imageio.v2 as imageio
import newton.viewer as nv
import numpy as np
import warp as wp
from PIL import Image, ImageDraw

from robotdev.sim.franka_env import RolloutReport
from robotdev.sim.policy_runner import LatencyStats
from robotdev.sim.render import CameraSpec, _load_font, look_at_pitch_yaw, render_side_by_side_mp4
from robotdev.tray_ball.scenarios import get_tray_scenario

# Crisp hero camera showing both real-rig YAM arms (0.60 m spacing), dark matte tray, orange ball & obstacles.
HERO_TRAY_CAMERA = CameraSpec(pos=(0.94, -0.44, 0.72), target=(0.30, 0.0, 0.21))


def draw_tray_hud(
    frame_rgb: np.ndarray,
    *,
    title: str,
    subtitle: str,
    sim_time: float,
    rate_label: str,
    latency_label: str,
    ball_err_mm: float,
    tilt_deg: float,
    tearing_mm: float,
    ball_on_tray: bool,
    status_badge: str | None = None,
) -> np.ndarray:
    """Overlay crisp real-time telemetry bars onto a rendered RGB frame."""
    h, w, _ = frame_rgb.shape
    img = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    top_h = max(44, int(0.082 * h))
    bot_h = max(38, int(0.072 * h))
    draw.rectangle([(0, 0), (w, top_h)], fill=(10, 14, 22, 210))
    draw.rectangle([(0, h - bot_h), (w, h)], fill=(10, 14, 22, 210))

    font_lg = _load_font(max(15, int(0.026 * h)))
    font_sm = _load_font(max(13, int(0.021 * h)))

    draw.text((14, max(5, int(0.012 * h))), title, fill=(244, 248, 255, 255), font=font_lg)
    draw.text((14, max(25, int(0.046 * h))), subtitle, fill=(158, 182, 218, 255), font=font_sm)

    is_vlm = "VLM" in rate_label.upper() or "2 HZ" in rate_label.upper()
    rt_color = (255, 134, 84, 255) if is_vlm else (104, 236, 174, 255)
    draw.text((w - max(270, int(0.36 * w)), max(12, int(0.024 * h))), rate_label, fill=rt_color, font=font_sm)

    ball_str = f"err = {ball_err_mm:4.1f} mm" if ball_on_tray else "BALL DROPPED!"
    bottom_text = (
        f"t = {sim_time:4.2f}s  |  {latency_label}  |  {ball_str}  |  "
        f"tilt = {tilt_deg:4.1f} deg  |  tear = {tearing_mm:3.1f} mm"
    )
    bot_color = (255, 118, 110, 255) if not ball_on_tray else (235, 240, 248, 255)
    draw.text((14, h - bot_h + max(9, int(0.018 * h))), bottom_text, fill=bot_color, font=font_sm)

    if status_badge is not None:
        is_pass = status_badge.upper().startswith("PASS")
        bg = (22, 152, 88, 238) if is_pass else (198, 44, 52, 238)
        bw = max(110, int(0.14 * w))
        bh = bot_h - 10
        x0 = w - bw - 12
        y0 = h - bot_h + 5
        draw.rounded_rectangle([(x0, y0), (x0 + bw, y0 + bh)], radius=6, fill=bg)
        draw.text((x0 + 16, y0 + max(4, (bh - 18) // 2)), status_badge, fill=(255, 255, 255, 255), font=font_sm)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def render_tray_rollout_mp4(
    scenario_name: str,
    policy_source: str,
    *,
    seed: int = 0,
    out_path: str | pathlib.Path,
    width: int = 960,
    height: int = 540,
    target_fps: int = 50,
    label: str | None = None,
    subtitle: str | None = None,
    rate_label: str | None = None,
    latency_label: str | None = None,
    camera: CameraSpec | None = None,
    action_hold_steps: int = 1,
    device: str = "cuda:0",
) -> tuple[RolloutReport, pathlib.Path]:
    """Render one 1x real-time MP4 of a Bimanual YAM Tray-Ball rollout in Newton 1.8 SolverSteel."""
    scenario = get_tray_scenario(scenario_name)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    env = scenario.build_env([seed], device=device, hide_visuals=False)
    cam = camera or HERO_TRAY_CAMERA
    pitch, yaw = look_at_pitch_yaw(cam.pos, cam.target)

    stride = max(1, int(round(scenario.control_hz / float(target_fps))))
    actual_fps = float(scenario.control_hz) / float(stride)

    viewer = nv.ViewerGL(width=width, height=height, headless=True)
    viewer.set_model(env.model)
    viewer.set_camera(wp.vec3(*cam.pos), pitch, yaw)

    eff_hz = scenario.control_hz / max(1, int(action_hold_steps))
    hud_title = label or f"{scenario.name}  (Bimanual i2rt YAM)"
    hud_sub = subtitle or f"Real-Rig Matched Newton 1.8 SolverSteel  |  Seed {seed}"
    hud_rate = rate_label or f"1.0x REAL-TIME | {int(round(eff_hz))} Hz"

    frames: list[np.ndarray] = []
    meta: list[tuple[float, float, float, float, float, bool]] = []

    def _on_step(
        _env: Any,
        step_idx: int,
        obs_list: list[dict[str, Any]],
        step_forces: dict[str, np.ndarray],
        stats: LatencyStats,
    ) -> None:
        if step_idx % stride != 0:
            return
        obs = obs_list[0]
        viewer.begin_frame(float(obs["t"]))
        viewer.log_state(env.state_0)
        viewer.end_frame()
        rgb = viewer.get_frame(render_ui=False).numpy().copy()

        ball = obs["objects"]["ball"]
        bl = ball["local_pos"]
        tgt = obs["goal"]["target_xy"]
        err_mm = float(np.hypot(bl[0] - float(tgt[0]), bl[1] - float(tgt[1]))) * 1000.0
        tilt_deg = float(step_forces["tray_tilt_deg"][0])
        tear_mm = float(step_forces["tearing_drift_m"][0]) * 1000.0
        frames.append(rgb)
        meta.append((float(obs["t"]), float(stats.mean_ms), err_mm, tilt_deg, tear_mm, bool(ball["on_tray"])))

    try:
        report = env.run_policy(
            policy_source,
            task_name=scenario.name,
            episode_seconds=scenario.episode_seconds,
            evaluator=scenario.evaluator,
            latency_cap_ms=scenario.latency_cap_ms,
            safety_limits=scenario.safety_limits,
            step_hook=scenario.step_hook,
            on_step_callback=_on_step,
            action_hold_steps=action_hold_steps,
        )
    finally:
        viewer.close()

    passed = bool(report.per_world_success[0])
    badge = "PASS" if passed else "FAIL"
    badge_start = max(0, len(frames) - int(round(0.8 * actual_fps)))

    writer = imageio.get_writer(
        str(out),
        fps=actual_fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_params=["-crf", "20"],
    )
    try:
        for i, (rgb, (t_s, lat_ms, err_mm, tilt_deg, tear_mm, on_tray)) in enumerate(zip(frames, meta, strict=True)):
            lat_str = latency_label or f"policy = {lat_ms:4.2f} ms"
            framed = draw_tray_hud(
                rgb,
                title=hud_title,
                subtitle=hud_sub,
                sim_time=t_s,
                rate_label=hud_rate,
                latency_label=lat_str,
                ball_err_mm=err_mm,
                tilt_deg=tilt_deg,
                tearing_mm=tear_mm,
                ball_on_tray=on_tray,
                status_badge=badge if i >= badge_start else None,
            )
            writer.append_data(framed)
    finally:
        writer.close()

    return report, out


def render_vlm_vs_robotdev_mp4(
    scenario_name: str = "edge_save_recovery",
    *,
    seed: int = 42,
    out_dir: str | pathlib.Path = "/data/halo-robotdev/renders/tray_ball",
    policy_source: str | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Render 1x side-by-side clip: 2 Hz VLM (ball falls off tray) vs 100 Hz Robot-Dev (smooth catch & center)."""
    scenario = get_tray_scenario(scenario_name)
    src = policy_source or scenario.reference_policy
    assert src is not None, f"No reference policy for {scenario_name}"

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vlm_mp4 = out / f"vlm_2hz_{scenario_name}_seed{seed}.mp4"
    rdev_mp4 = out / f"robotdev_100hz_{scenario_name}_seed{seed}.mp4"
    sbs_mp4 = out / f"sbs_2hz_vlm_vs_100hz_robotdev_{scenario_name}_seed{seed}.mp4"

    # Left: 2 Hz VLM-rate control (hold action for 50 ticks @ 100 Hz = 500 ms VLM inference delay!)
    rep_vlm, _ = render_tray_rollout_mp4(
        scenario_name,
        src,
        seed=seed,
        out_path=vlm_mp4,
        label="Robot-Use (2 Hz VLM Loop — 500 ms Latency)",
        subtitle=f"{scenario_name}  |  Same Policy Throttled to 2 Hz VLM Rate  |  Seed {seed}",
        rate_label="1.0x REAL-TIME | 2 Hz VLM",
        latency_label="VLM = 500.0 ms",
        action_hold_steps=50,
        device=device,
    )

    # Right: 100 Hz Robot-Dev real-time compiled policy (< 0.25 ms/step!)
    rep_rdev, _ = render_tray_rollout_mp4(
        scenario_name,
        src,
        seed=seed,
        out_path=rdev_mp4,
        label="Robot-Dev (100 Hz Real-Time Control — < 1 ms)",
        subtitle=f"{scenario_name}  |  Closed-Chain Bimanual YAM  |  Seed {seed}",
        rate_label="1.0x REAL-TIME | 100 Hz",
        action_hold_steps=1,
        device=device,
    )

    render_side_by_side_mp4(vlm_mp4, rdev_mp4, sbs_mp4)
    return {
        "scenario": scenario_name,
        "seed": seed,
        "vlm_2hz_passed": bool(rep_vlm.per_world_success[0]),
        "vlm_2hz_metrics": rep_vlm.per_world_metrics[0],
        "robotdev_100hz_passed": bool(rep_rdev.per_world_success[0]),
        "robotdev_100hz_metrics": rep_rdev.per_world_metrics[0],
        "robotdev_latency_ms": rep_rdev.latency.get("mean_ms"),
        "sbs_mp4": str(sbs_mp4),
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Render 1x real-time Bimanual YAM Ball-on-Tray MP4s.")
    parser.add_argument("--scenario", default="edge_save_recovery")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="/data/halo-robotdev/renders/tray_ball")
    parser.add_argument("--vlm-ablation", action="store_true", help="Render 2 Hz VLM vs 100 Hz Robot-Dev side-by-side")
    args = parser.parse_args()

    if args.vlm_ablation:
        res = render_vlm_vs_robotdev_mp4(args.scenario, seed=args.seed, out_dir=args.out_dir)
        print(res)
    else:
        sc = get_tray_scenario(args.scenario)
        assert sc.reference_policy is not None
        rep, p = render_tray_rollout_mp4(
            args.scenario,
            sc.reference_policy,
            seed=args.seed,
            out_path=pathlib.Path(args.out_dir) / f"{args.scenario}_seed{args.seed}.mp4",
        )
        print(f"Rendered {p} | passed={rep.per_world_success[0]} | metrics={rep.per_world_metrics[0]}")


if __name__ == "__main__":
    _cli()
