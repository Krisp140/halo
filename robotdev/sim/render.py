# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""1x real-time headless GPU MP4 renderer for Newton 1.8 SolverSteel rollouts (Franka + Bimanual YAM)."""

from __future__ import annotations

import argparse
import pathlib
from dataclasses import dataclass
from typing import Any

import imageio.v2 as imageio
import newton.viewer as nv
import numpy as np
import warp as wp
from PIL import Image, ImageDraw, ImageFont

from robotdev.sim.franka_env import RolloutReport
from robotdev.sim.policy_runner import LatencyStats
from robotdev.sim.tasks.registry import get_task


@dataclass(frozen=True)
class CameraSpec:
    """World-space look-at camera configuration."""

    pos: tuple[float, float, float]
    target: tuple[float, float, float]


DEFAULT_CAMERAS: dict[str, CameraSpec] = {
    "franka": CameraSpec(pos=(1.18, -0.76, 0.74), target=(0.36, 0.0, 0.16)),
    "yam": CameraSpec(pos=(1.04, -0.56, 0.64), target=(0.26, 0.0, 0.13)),
}


def look_at_pitch_yaw(
    cam_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
) -> tuple[float, float]:
    """Compute Newton ViewerGL Z-up (pitch_deg, yaw_deg) pointing cam_pos -> target_pos."""
    d = np.asarray(target_pos, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    norm = float(np.linalg.norm(d))
    if norm < 1e-8:
        return 0.0, 0.0
    d /= norm
    pitch = float(np.degrees(np.arcsin(np.clip(d[2], -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(d[1], d[0])))
    return pitch, yaw


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ):
        p = pathlib.Path(candidate)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_telemetry_hud(
    frame_rgb: np.ndarray,
    *,
    title: str,
    subtitle: str,
    sim_time: float,
    control_hz: float,
    latency_mean_ms: float,
    latency_cap_ms: float,
    contact_force_n: float,
    status_badge: str | None = None,
    rate_label: str | None = None,
    latency_label: str | None = None,
) -> np.ndarray:
    """Draw crisp, high-contrast real-time telemetry bars onto an RGB uint8 frame."""
    h, w, _ = frame_rgb.shape
    img = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    top_h = max(40, int(0.075 * h))
    bot_h = max(36, int(0.068 * h))
    draw.rectangle([(0, 0), (w, top_h)], fill=(12, 16, 24, 200))
    draw.rectangle([(0, h - bot_h), (w, h)], fill=(12, 16, 24, 200))

    font_lg = _load_font(max(15, int(0.025 * h)))
    font_sm = _load_font(max(13, int(0.021 * h)))

    draw.text((14, max(6, int(0.014 * h))), title, fill=(242, 246, 255, 255), font=font_lg)
    draw.text((14, max(24, int(0.044 * h))), subtitle, fill=(156, 178, 212, 255), font=font_sm)

    rt_label = rate_label or f"1.0x REAL-TIME | {int(round(control_hz))} Hz"
    rt_color = (255, 168, 92, 255) if rate_label and "VLM" in rate_label.upper() else (116, 232, 178, 255)
    draw.text((w - max(250, int(0.34 * w)), max(10, int(0.022 * h))), rt_label, fill=rt_color, font=font_sm)

    lat_str = latency_label or f"policy = {latency_mean_ms:4.2f} ms (cap {latency_cap_ms:.1f} ms)"
    bottom_text = f"t = {sim_time:5.2f}s   |   {lat_str}   |   contact = {contact_force_n:5.1f} N"
    draw.text((14, h - bot_h + max(8, int(0.018 * h))), bottom_text, fill=(235, 240, 248, 255), font=font_sm)

    if status_badge is not None:
        is_pass = status_badge.upper().startswith("PASS")
        bg = (22, 148, 86, 235) if is_pass else (196, 48, 56, 235)
        bw = max(110, int(0.14 * w))
        bh = bot_h - 10
        x0 = w - bw - 12
        y0 = h - bot_h + 5
        draw.rounded_rectangle([(x0, y0), (x0 + bw, y0 + bh)], radius=6, fill=bg)
        draw.text((x0 + 14, y0 + max(4, (bh - 18) // 2)), status_badge, fill=(255, 255, 255, 255), font=font_sm)

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def render_rollout_mp4(
    task_name: str,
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
    device: str = "cuda:0",
    draw_hud: bool = True,
) -> tuple[RolloutReport, pathlib.Path]:
    """Run one single-world GPU rollout with visuals enabled and encode a 1x real-time MP4."""
    task = get_task(task_name)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    env = task.build_env([seed], device=device, hide_visuals=False)
    cam = camera or DEFAULT_CAMERAS.get(task.robot, DEFAULT_CAMERAS["franka"])
    pitch, yaw = look_at_pitch_yaw(cam.pos, cam.target)

    # Exact integer decimation so video playback is 1.0x real-time (e.g., 50 Hz -> stride 1 @ 50 fps; 100 Hz -> stride 2 @ 50 fps).
    stride = max(1, int(round(task.control_hz / float(target_fps))))
    actual_fps = float(task.control_hz) / float(stride)

    viewer = nv.ViewerGL(width=width, height=height, headless=True)
    viewer.set_model(env.model)
    viewer.set_camera(wp.vec3(*cam.pos), pitch, yaw)

    robot_title = "Franka FR3" if task.robot == "franka" else "Bimanual i2rt YAM"
    hud_title = label or f"{task.name}  ({robot_title})"
    hud_sub = subtitle or f"Newton 1.8 SolverSteel  |  Pillar {task.pillar}  |  Seed {seed}"

    frames: list[np.ndarray] = []
    frame_meta: list[tuple[float, float, float]] = []

    def _capture(sim_time: float, latency_ms: float, contact_n: float) -> None:
        viewer.begin_frame(sim_time)
        viewer.log_state(env.state_0)
        viewer.end_frame()
        rgb = viewer.get_frame(render_ui=False).numpy().copy()
        frames.append(rgb)
        frame_meta.append((sim_time, latency_ms, contact_n))

    def _on_step(
        _env: Any,
        step_idx: int,
        obs_list: list[dict[str, Any]],
        step_forces: dict[str, np.ndarray],
        stats: LatencyStats,
    ) -> None:
        if step_idx % stride == 0:
            _capture(
                float(obs_list[0]["t"]),
                float(stats.mean_ms),
                float(step_forces["contact_force_n"][0]),
            )

    try:
        report = env.run_policy(
            policy_source,
            task_name=task.name,
            episode_seconds=task.episode_seconds,
            evaluator=task.evaluator,
            latency_cap_ms=task.latency_cap_ms,
            force_limits=task.force_limits,
            perturbation_fn=task.perturbation_fn,
            on_step_callback=_on_step,
        )
        if not frames:
            # Policy crashed on init or step 0: capture 1.5s of the initial scene with FAIL badge.
            _capture(0.0, 0.0, 0.0)
            for _ in range(max(1, int(round(1.5 * actual_fps)) - 1)):
                frames.append(frames[0])
                frame_meta.append(frame_meta[0])
    finally:
        viewer.close()

    passed = bool(report.per_world_success[0])
    final_badge = "PASS" if passed else "FAIL"
    n_frames = len(frames)
    badge_start = max(0, n_frames - int(round(0.8 * actual_fps)))

    writer = imageio.get_writer(
        str(out),
        fps=actual_fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_params=["-crf", "20"],
    )
    try:
        for i, (rgb, (t_s, lat_ms, cf_n)) in enumerate(zip(frames, frame_meta, strict=True)):
            if draw_hud:
                rgb = draw_telemetry_hud(
                    rgb,
                    title=hud_title,
                    subtitle=hud_sub,
                    sim_time=t_s,
                    control_hz=task.control_hz,
                    latency_mean_ms=lat_ms,
                    latency_cap_ms=task.latency_cap_ms,
                    contact_force_n=cf_n,
                    status_badge=final_badge if i >= badge_start else None,
                    rate_label=rate_label,
                    latency_label=latency_label,
                )
            writer.append_data(rgb)
    finally:
        writer.close()

    return report, out


def render_side_by_side_mp4(
    left_mp4: str | pathlib.Path,
    right_mp4: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    fps: float | None = None,
) -> pathlib.Path:
    """Horizontally composite two MP4 videos (e.g., Attempt 1 vs Final or Robot-Use vs Robot-Dev)."""
    r_left = imageio.get_reader(str(left_mp4))
    r_right = imageio.get_reader(str(right_mp4))
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_fps = fps or float(r_left.get_meta_data().get("fps", 50.0))

    left_frames = [f for f in r_left]
    right_frames = [f for f in r_right]
    r_left.close()
    r_right.close()

    n = max(len(left_frames), len(right_frames))
    writer = imageio.get_writer(
        str(out),
        fps=meta_fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_params=["-crf", "20"],
    )
    try:
        for i in range(n):
            fl = left_frames[min(i, len(left_frames) - 1)]
            fr = right_frames[min(i, len(right_frames) - 1)]
            if fl.shape[0] != fr.shape[0]:
                fr = np.asarray(Image.fromarray(fr).resize((int(fr.shape[1] * fl.shape[0] / fr.shape[0]), fl.shape[0])))
            divider = np.full((fl.shape[0], 4, 3), 24, dtype=np.uint8)
            writer.append_data(np.concatenate([fl, divider, fr], axis=1))
    finally:
        writer.close()
    return out


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Render a 1x real-time Newton 1.8 SolverSteel rollout MP4.")
    parser.add_argument("--task", required=True, help="Registered task name (e.g. bimanual_tray_lift, moving_puck_intercept)")
    parser.add_argument("--policy", default=None, help="Path to policy.py (defaults to task reference policy)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="Output MP4 path (keep outside git repo, e.g. /data/halo-robotdev/renders/...)")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    task = get_task(args.task)
    policy_src = pathlib.Path(args.policy).read_text() if args.policy else task.reference_policy
    assert policy_src is not None, f"Task {args.task} has no reference policy; pass --policy"
    report, out = render_rollout_mp4(
        args.task,
        policy_src,
        seed=args.seed,
        out_path=args.out,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        label=args.label,
    )
    print(f"Rendered {out} ({out.stat().st_size / 1024:.1f} KiB) | passed={report.per_world_success[0]} | latency={report.latency}")


if __name__ == "__main__":
    _cli()
