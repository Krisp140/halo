# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: `white-circle`, `modal`, `nebius`, `openrouter`
- Team lead: `@Krisp140`
- Branch of the public fork that holds the final code: `work`
- Writeup: https://huggingface.co/spaces/Kristian1/robot-dev
- Checkpoint: https://huggingface.co/Kristian1/nemotron-3.5-lightning-tray-ball-rft-whitecircle
- Dataset: https://huggingface.co/datasets/Kristian1/halo-tray-ball-datasets
- Post: https://x.com/Kristian__2/status/2131558193637798313
- Trajectories: https://huggingface.co/datasets/Kristian1/halo-tray-ball-datasets/resolve/main/trajectories.tar.gz

## What changed and why

We post-trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with Halo 1.3.0 using `expert_parallel_size: 8` on 8x H200 GPUs. The model learns to write, test, and repair real-time 100 Hz Python controllers with a `<5 ms` step budget for two YAM robot arms balancing and steering a ball on a rimless tray and tilt-mazes in NVIDIA Newton 1.8.

Stage 1 (`robotdev/configs/nemotron_3.5_lightning_tray_ball_sft.yaml`) runs Frozen-Mamba-2 full fine-tuning with `use_peft: false`, freezing all 23 Mamba-2 mixer layers while training attention and routed MoE experts. It uses `train_on_last_assistant_only: true` on 338 separated Synthesis, Masked-Prefix Repair, and Protocol rows from 77 clean teacher episodes by `nvidia/nemotron-3-super-120b-a12b`, `nvidia/Nemotron-3-Ultra-550b-a55b`, and `deepseek-ai/DeepSeek-V4-Pro-0813`. Stage 2 (`robotdev/configs/nemotron_3.5_lightning_tray_ball_rft.yaml`) runs Rejection Fine-Tuning on 353 rows from a 210-episode pool adding on-policy SFT rollouts, gated by strict physics checks and fail-closed 4-verdict live White Circle audits. Synthesized 100 Hz controllers are then distilled into 50 Hz RGB and proprioception vision policies deployed on physical YAM arms.

## Result

Guarded pass@1 on Split B rose from **22.2%** for Base to **83.3%** for Guarded RFT + WC epoch 1. Evaluation ran on 6 unseen Tray-Ball tasks with 8 hidden worlds per attempt across 3 repeats at temperatures `0.4`, `0.6`, and `0.8`, totaling 144 simulated worlds per checkpoint. Episodes ran up to 10 turns with `dev_seed_base=500000`, `hidden_seed_base=600000`, Newton 1.8.0 at 100 Hz, vLLM 0.32.0 on 1x H200, and training seed `42`.

- Split B unseen aggregates, 144 worlds; best-of-3 on 48 worlds: Guarded RFT + WC ep1 scored `22.2% -> 83.3%` guarded pass@1, `22.9% -> 83.3%` strict pass@1, and `50.0% -> 83.3%` guarded best-of-3. Frozen-Mamba SFT ep3 scored `22.2% -> 81.2%` guarded pass@1, `22.9% -> 84.7%` strict pass@1, and `50.0% -> 100.0%` guarded best-of-3. Unguarded RFT ep2 regressed vs SFT at `22.2% -> 61.1%` guarded pass@1.
- Split B per-task guarded pass@1, 24 worlds/task, Base -> Guarded RFT + WC ep1: `unseen_l_maze` `0.0% -> 33.3%` vs SFT `66.7%`; `unseen_double_poke_edge_save` `0.0% -> 100.0%`; `unseen_moving_bullseye_track` `66.7% -> 100.0%`; `unseen_asymmetric_mass_low_mu` `33.3% -> 100.0%`; `unseen_narrow_gate_slalom` `0.0% -> 66.7%`; `unseen_high_speed_catch_park` `33.3% -> 100.0%`.
- Split A familiar aggregates, 12 training tasks on fresh seeds, 288 worlds; best-of-3 on 96 worlds: Guarded RFT + WC ep1 scored `25.0% -> 85.4%` guarded pass@1, `26.7% -> 85.4%` strict pass@1, and `41.7% -> 100.0%` guarded best-of-3. Frozen-Mamba SFT ep3 scored higher on guarded pass@1 at `25.0% -> 87.8%`; Unguarded RFT ep2 scored `25.0% -> 80.6%`.
- Split A per-task guarded pass@1, 24 worlds/task, Base -> Guarded RFT + WC ep1: `center_drop_stabilize` `66.7% -> 100.0%`; `edge_save_recovery` `0.0% -> 100.0%`; `offset_target_park` `0.0% -> 91.7%` vs SFT `100.0%`; `live_poke_recovery` `33.3% -> 100.0%`; `mass_friction_dr_balance` `0.0% -> 100.0%`; `two_point_shuttle` `0.0% -> 100.0%`; `tilted_start_recovery` `66.7% -> 66.7%` flat vs Base and below SFT `100.0%`; `low_friction_ice_tray` `66.7% -> 100.0%`; `center_post_avoid` `0.0% -> 33.3%`; `single_wall_maze` `0.0% -> 66.7%`; `circle_orbit_track` `66.7% -> 66.7%` flat vs Base and below SFT `100.0%`; `dual_ball_balance` `0.0% -> 100.0%`.

## How to reproduce

Training runs on 8x H200 GPUs in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; training wall-clock minutes were not recorded in the Modal logs:

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py robotdev/configs/nemotron_3.5_lightning_tray_ball_rft.yaml --report_to=none --output_dir=/tmp/halo-tray-ball-rft-wc --seed=42
```

Evaluation runs against vLLM 0.32.0 on 1x H200 plus a local Newton GPU using token-free local physics, latency, and AST audits. Split B took `15.9 min` for Guarded RFT + WC and `32.6 min` for Base. Add `--whitecircle-api` with White Circle credentials for live API checks:

```bash
python -m robotdev.agent.eval_suite --provider vllm --base-url "${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}" --model "${MODEL:-Kristian1/nemotron-3.5-lightning-tray-ball-rft-whitecircle}" --domain tray_ball --split eval --repeats 3 --repeat-temperatures 0.4 0.6 0.8 --max-turns 10 --dev-worlds 4 --hidden-worlds 8 --dev-seed-base 500000 --hidden-seed-base 600000 --out-dir "/tmp/tray-ball-eval"
```

## What it builds on

White Circle Halo 1.3.0 at commit `e4048dd7`, NVIDIA Nemotron 3.5 Lightning 30B-A3B BF16, NVIDIA Newton 1.8.0 with SolverSteel, Warp 1.20.0, MuJoCo Menagerie `i2rt_yam` under MIT, `yam_linear_4310.xml`, Newton `franka_emika_panda`, vLLM 0.32.0, White Circle Python SDK 0.2.0, and Blender 4.5.6 LTS.

## Limits

All benchmark scores come from Newton 1.8 simulation using the same robot and physics engine as training. Each checkpoint had 18 unseen episodes, and in 67 of 72 episodes all 8 hidden worlds passed or failed together. SFT ep3 leads Guarded RFT + WC ep1 on unseen strict pass@1 at `84.7%` vs `83.3%`, unseen guarded best-of-3 at `100.0%` vs `83.3%`, and familiar guarded pass@1 at `87.8%` vs `85.4%`.

The two RFT arms differ in data selection with `346/353` matching rows and in evaluated epoch, so the comparison does not isolate White Circle's causal effect. White Circle returned 4/4 clean on all 72 unseen attempts, so local physics checks explain the strict-vs-guarded gap. Vision-student maze scores rose from `6/24` to `24/24` after DAgger on checkpoint-selection worlds using a hand-coded route; physical YAM videos show selected runs using a separate driver. Policy execution uses a restricted subprocess without OS sandboxing, and the earlier broader Franka and YAM study reached at most `8/144` passes for Nemotron.

## Acknowledgment

- Rules read and accepted by: @Krisp140, 2026-12-01
