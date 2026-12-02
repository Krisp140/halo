# Robot-Dev Agent on NVIDIA Newton 1.8 (`SolverSteel`) — Project Plan

**Competition:** White Circle Halo Competition (Cutoff: Dec 10, 11:59 PM CET / 10:59 PM UTC / 2:59 PM PT)  
**Primary Track:** `ft-nemotron` (+ Best Overall AWS)  
**Partner Best-Use Tracks:** `white-circle`, `modal`, `nebius`, `openrouter`, `baseten`, `lovable`  
**Team Lead:** `@Krisp140` (`work` branch off `halo/competition`, `base_commit`: `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)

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
  3. **Iterative Turn-Expanded Offline GRPO (`robotdev/configs/nemotron_3.5_lightning_offline_grpo.yaml`, EP=8):** Because `NEMOTRON_H` has `weight_sync_refusal` in Halo 1.3.0 and `OfflineGRPOTrainer` computes loss over all completion tokens, multi-turn trajectories are expanded into single-assistant-turn groups `(prompt=prefix, completions=[[turn_t]], rewards=[R])`.
  4. **Ablation:** **Unguarded GRPO** (capturing real physics/reward hacks) vs. **GRPO + White Circle** (multiplicative integrity gating eliminating hacks and improving held-out generalization).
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

### Remaining (Through Dec 10)
- [ ] **Robot-Use (2 Hz VLM-latency) vs. Robot-Dev (100 Hz)** side-by-side Pillar 3 benchmark & 1× MP4 comparison.
- [ ] **Baseline Eval:** Run `robotdev/agent/eval_suite.py` on base `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` across all 6 held-out eval tasks.
- [ ] **Cold-Start SFT Dataset Generation:** Run `robotdev/data/generate_sft.py` with open-weight teachers via **Nebius Token Factory** + **OpenRouter** across all 12 train tasks, score with **White Circle** (`robotdev/data/whitecircle_policies.json`), and publish dataset to HuggingFace.
- [ ] **Halo 1.3.0 SFT Training on Modal (`H200:8`):** Train & evaluate SFT LoRA checkpoint via `robotdev/modal_jobs/train_halo.py`.
- [ ] **Iterative Offline GRPO Ablation on Modal (`H200:8`):** Collect on-policy rollouts from SFT checkpoint across the 12 train tasks; train **GRPO-Unguarded** vs. **GRPO + White Circle** on identical budget; compare real reward hacks and held-out generalization.
- [ ] **Final Eval & Visuals:** Evaluate Base vs. SFT vs. GRPO-Unguarded vs. GRPO+WhiteCircle on identical fresh held-out seeds; render 1× real-time MP4 comparisons (Attempt 1 → Final, Base vs. SFT vs. GRPO, Unguarded vs. White Circle, Robot-Use vs. Robot-Dev).
- [ ] **Demo & Final Submission:** Deploy live fresh-seed inference via **Baseten** + **Modal**; publish public model, datasets, and MP4s on **HuggingFace** (with White Circle Halo Competition cards); build public no-sign-in **Lovable** writeup ("Robot-Dev Studio") + X post (`finetune.post`); finalize `competition/submission.yaml` + `competition/SUBMISSION.md`; scan trajectories with TruffleHog; push to public fork before Dec 10, 11:59 PM CET.
