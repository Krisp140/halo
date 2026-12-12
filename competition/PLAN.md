# Robot-Dev Agent on NVIDIA Newton 1.8 (`SolverSteel`) — Project Plan

White Circle extended the Halo Competition cutoff to Dec 13 at 11:59 PM PT (Dec 14 at 07:59 UTC).

**Primary Track:** `ft-nemotron` (+ Best Overall AWS)  
**Partner Best-Use Tracks:** `white-circle`, `modal`, `nebius`, `openrouter`, `baseten`, `lovable`  
**Team Lead:** `@Krisp140` (`work` branch from the upstream `competition` branch, `base_commit`: `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)

## Hugging Face Space

The [Robot-Dev Space](space/README.md) opens with a wide comparison of the simulated and physical maze runs.
The Maze and Balance tabs show the overhead recordings with ball tracking.
The original plan below describes the earlier manipulation experiments.

To rebuild the Space, run these commands from the repository root with Node.js, FFmpeg, ffprobe and unzip installed.
The overhead sequence in `out/robot-dev-maze-sequence.mp4` aligns the opening frame of D435 run `20261211_111647` with a Blender render of the vision student's Newton replay (seed 750000, 80 ms action delay).
The scan takes 4.5 seconds, the full simulation runs for 16 seconds at 50 Hz and a 1.5-second transition returns to the opening frame.
The separate production archive `out/robot-dev-maze-source.zip` contains the recorded poses, geometry, physical frame and scripts for rendering the sequence again.
The import script reads the original comparison videos, posters and site data from the sibling Space served on port 8731.
It matches the four selected transcripts to the local evaluation archive by scenario, run and repeat.

```bash
node competition/prepare_space.mjs /data/halo-robotdev out/robot-dev-maze-sequence.mp4
ffmpeg -i "$HOME/Downloads/Maze-Run-Grip-Fixed-Wide.mp4" -map 0:v:0 -map 0:a:0 -map_metadata -1 \
  -c:v libx264 -preset medium -threads 6 -crf 20 -maxrate 4400k -bufsize 4800k -g 30 \
  -pix_fmt yuv420p -c:a copy -movflags +faststart -y competition/space/media/wide.mp4
node competition/import_space.mjs /data/halo-robotdev ../halo-private-space-fable/hf_space
node --test competition/space.test.mjs
```

Open [the preview](space/index.html) in a browser. The Space root is `competition/space/`.
The generated media and tool transcripts stay outside Git. Include the entire folder contents when packaging the Space.

---

## 1. Project Goal

Instead of a slow VLM controlling a robot directly (*Robot-Use*), we post-train a small **Nemotron** model with **Halo 1.3.0** (`SFT` → `Offline GRPO + White Circle`) to act as an offline **Robot-Dev Agent**:

- Given a novel manipulation task in **NVIDIA Newton 1.8 (`SolverSteel`)**, the agent inspects the task and clean `robot_api` / `yam_api`, writes a fast real-time closed-loop controller (`policy.py` implementing `step(obs) -> action`), runs batched domain-randomized GPU rollouts, reads structured failure traces, and iterates over 5–6 turns.
- **Real-Time Requirement:** Every generated `policy.py` executes at **50–100 Hz** inside an AST-audited isolated subprocess with a strict **`< 5.0 ms/step`** latency cap (no external I/O, no slow solvers; genuinely reactive System-1 closed-loop controllers).
- **Hidden Held-Out Grading:** On `submit()` (or turn limit), `policy.py` is evaluated on fresh unseen randomized seeds (pose, dimensions, mass, friction, clutter, external nudges/velocities) + `< 5 ms/step` latency + bounded contact/joint forces and object speeds + **White Circle** integrity auditing (catching hardcoded poses, open-loop scripts, excessive force flinging, physics/contact exploits, or API bypasses).

---

## 2. Locked Technical Architecture

- **Target Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`nemotron_h`, 30B total / 3B active MoE).
- **Training Pipeline (Halo 1.3.0 on Modal `H200:8` / `B200:8`):**
  1. **Base Eval:** Measure base `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` on the held-out eval suite via `robotdev/agent/eval_suite.py`.
  2. **Cold-Start SFT (`robotdev/configs/nemotron_3.5_lightning_sft_lora.yaml`, EP=8 LoRA):** Collect multi-turn teacher trajectories via **Nebius Token Factory** and **OpenRouter** with `SolverSteel` rejection sampling and **White Circle** integrity filtering (`messages` + `tools` schema, `train_on_completions_only: true`).
  3. **Iterative Turn-Expanded Offline GRPO (`robotdev/configs/nemotron_3.5_lightning_offline_grpo.yaml`, EP=8):** Because `NEMOTRON_H` has `weight_sync_refusal` in Halo 1.3.0 and `OfflineGRPOTrainer` computes loss over all completion tokens, multi-turn trajectories are expanded into single-assistant-turn groups `(prompt=prefix, completions=[[turn_t]], rewards=[R], tools=TOOL_SCHEMAS)` with `tools_field: tools` and deterministic tool call IDs (`call_t{turn}_{idx}`). On-policy GRPO rollouts use prefix branching (`robotdev/data/collect_grpo_rollouts.py`, `G=4..8`) from shared post-`inspect_task` (Turn 2 coding) and post-failure-trace (Turn 3–4 debugging) prefixes so every coding and debugging turn gets rich group-relative signal.
  4. **Ablation:** **Unguarded GRPO** (capturing real physics/reward hacks) vs. **GRPO + White Circle** (multiplicative integrity gating eliminating hacks and improving held-out generalization).
  5. **Stage B — Zero-Privileged-State Visuomotor Student Distillation + DAgger (Days 6–7, after SFT + GRPO checkpoints work):** `robotdev/student/distill.py` automatically rolls out any Robot-Dev Agent's verified `policy.py` teacher inside Newton 1.8 `SolverSteel` with heavy visual + dynamics domain randomization (lighting, textures, color jitter, camera pose jitter, mass/friction, proprio noise, 10–30 ms action delay) to collect ~150–300 zero-human-demo trajectories, distills a standalone **50–100 Hz visuomotor student policy** (lightweight ResNet-18/CNN + action-chunking head taking **RGB cameras + `(q, qd)` ONLY — zero privileged `obs["objects"]`**), and runs 1 round of DAgger teacher corrections. We evaluate both **Teacher Success** and **Zero-Privileged-State 100 Hz Vision Student Success** on held-out tasks so the output of our Robot-Dev Agent is a sim-to-real-ready neural policy, not just privileged-state CaP.
- **Repository Hygiene:** All new non-Halo code lives under `robotdev/` (clean-room Apache-2.0). All robot meshes/URDFs/MJCFs, datasets, MP4 renders, and checkpoints live outside git (`/data/halo-robotdev/` locally and public HuggingFace repos for final submission).

---

## 3. Complete 18-Task Suite (12 Train / 6 Strictly Held-Out Eval)

| Pillar | Split | Robot | Task Family | Hz | Status |
|---|---|---|---|---:|---|
| **P1 — Cluttered Pick-and-Place & Rearrangement** | Train | Franka FR3 | `cluttered_pick_to_bin` | 50 | Done & GPU-verified |
| P1 | Train | Franka FR3 | `obstacle_multi_block_stack` | 50 | Done & GPU-verified |
| P1 | Train | Bimanual YAM | `dual_arm_simultaneous_sorting` | 50 | Done & GPU-verified |
| P1 | Train | Bimanual YAM | `bimanual_tray_lift` | 50 | Done & GPU-verified |
| P1 | **Eval** | Franka FR3 | `narrow_shelf_extract_place` | 50 | Done & GPU-verified |
| P1 | **Eval** | Bimanual YAM | `cluttered_dual_handover_stack` | 50 | Done & GPU-verified |
| **P2 — Fine Contact-Rich Insertion & Forceful Manip.** | Train | Franka FR3 | `tight_peg_in_hole` | 50 | Done & GPU-verified |
| P2 | Train | Franka FR3 | `slotted_block_alignment` | 50 | Done & GPU-verified |
| P2 | Train | Franka FR3 | `drawer_lever_pull_latch` | 50 | Done & GPU-verified |
| P2 | Train | Bimanual YAM | `bimanual_hold_and_insert` | 50 | Done & GPU-verified |
| P2 | **Eval** | Franka FR3 | `angled_square_peg_chamfer` | 50 | Done & GPU-verified |
| P2 | **Eval** | Bimanual YAM | `bimanual_two_part_mate` | 50 | Done & GPU-verified |
| **P3 — Real-Time Reactive Control (vs. Robot-Use)** | Train | Franka FR3 | `moving_puck_intercept` | 100 | Done & GPU-verified |
| P3 | Train | Franka FR3 | `mid_reach_nudge_recovery` *(live nudge)* | 50 | Done & GPU-verified |
| P3 | Train | Franka FR3 | `sliding_object_dynamic_catch` | 100 | Done & GPU-verified |
| P3 | Train | Bimanual YAM | `bimanual_tilting_tray_stabilize` *(live nudge)* | 100 | Done & GPU-verified |
| P3 | **Eval** | Franka FR3 | `reactive_puck_redirect_moving_goal` | 100 | Done & GPU-verified |
| P3 | **Eval** | Bimanual YAM | `bimanual_perturbed_handover_recovery` *(live nudge)* | 50 | Done & GPU-verified |

---

## 4. Milestone Checklist

### Completed
- [x] Competition setup, acknowledgment (`@Krisp140`), track `ft-nemotron`, `partner_tracks`, `base_commit` locked.
- [x] Franka FR3 Newton 1.8 `SolverSteel` stack (`shape_gap=0.005`, `BodyPairReductionConfig`, `<5 ms/step` AST-audited sandbox, pure-NumPy FK/IK `<1e-4 m`).
- [x] Bimanual i2rt YAM stack (MIT `mujoco_menagerie/i2rt_yam`, FK `<1e-6 m`, dual-arm `SolverSteel` env).
- [x] 1× real-time headless GPU OpenGL MP4 renderer (`robotdev/sim/render.py`) with telemetry HUD and side-by-side compositor.
- [x] Resumable SFT + turn-expanded Offline GRPO data pipeline (`robotdev/agent/rollout_driver.py`, `robotdev/data/generate_sft.py`, `robotdev/data/build_offline_grpo.py`, `robotdev/data/whitecircle_audit.py`, `robotdev/agent/eval_suite.py`).
- [x] Full 18-task procedural suite (12 Train / 6 Held-Out Eval) across Pillars 1–3 on Franka FR3 and Bimanual YAM, GPU-verified.
- [x] **Robot-Use (2 Hz / 5 Hz VLM latency) vs. Robot-Dev (50–100 Hz)** Pillar 3 benchmark & 1× real-time side-by-side MP4s (`robotdev/sim/robot_use_vs_robot_dev.py`): 2 Hz VLM (500 ms) `12/32 (37.5%)` vs. Robot-Dev `31/32 (96.9%)` on 100 Hz tasks (`20/48 = 41.7%` vs. `47/48 = 97.9%` across all 6 Pillar 3 tasks).
- [x] Offline GRPO multi-turn fixes: deterministic tool call IDs, prefix-branching rollout collector (`robotdev/data/collect_grpo_rollouts.py`), `tools` schema + `tools_field: tools` verified against Nemotron-3.5-Lightning's chat template, and Modal `dataset_path` CLI wiring.

### Original milestones
- [ ] **Baseline Eval (Immediate):** Run `robotdev/agent/eval_suite.py` on base `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` across all 6 held-out eval tasks (with live `--whitecircle-api` scoring).
- [ ] **Cold-Start SFT Dataset Generation (Immediate):** Run `robotdev/data/generate_sft.py` with open-weight teachers via **Nebius Token Factory** + **OpenRouter** across all 12 train tasks, score with **White Circle** (`robotdev/data/whitecircle_policies.json`), and publish dataset to HuggingFace.
- [ ] **Halo 1.3.0 SFT Training on Modal (`H200:8`):** 2-step smoke test, then full EP=8 LoRA SFT & held-out eval via `robotdev/modal_jobs/train_halo.py`.
- [ ] **Iterative Offline GRPO Ablation on Modal (`H200:8`):** Collect prefix-branched on-policy rollouts (`robotdev/data/collect_grpo_rollouts.py`, `G=4..8`) from the SFT checkpoint across the 12 train tasks; train **GRPO-Unguarded** vs. **GRPO + White Circle** on identical budget; compare real reward hacks and held-out generalization.
- [ ] **Stage B — Zero-Privileged-State Visuomotor Student Distillation + DAgger (Days 6–7, after SFT + GRPO checkpoints work):** Implement `robotdev/student/distill.py` (heavy visual + dynamics DR rollouts -> lightweight ResNet-18/CNN + action-chunking 50–100 Hz student taking RGB + `(q, qd)` only + 1 round DAgger) and evaluate both Teacher Success and Vision Student Success on held-out tasks.
- [ ] **Final Eval & Visuals:** Evaluate Base vs. SFT vs. GRPO-Unguarded vs. GRPO+WhiteCircle (+ Stage B Vision Student) on identical fresh held-out seeds; render 1× real-time MP4 comparisons (Attempt 1 → Final, Base vs. SFT vs. GRPO, Unguarded vs. White Circle, Robot-Use vs. Robot-Dev, Privileged Teacher vs. Vision Student).
- [ ] Review and publish the Hugging Face Space, model and datasets. Include White Circle Halo Competition cards and link the writeup from the X post (`finetune.post`). Verify `finetune.eval_command` in a clean checkout. Finalize `competition/submission.yaml` and `competition/SUBMISSION.md`, scan trajectories with TruffleHog and push to the public fork before the cutoff.
