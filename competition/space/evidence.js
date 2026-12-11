const evidence = {
  "usage": [
    {
      "episodes": 18,
      "mean_turns": 9.89,
      "mean_tokens": 161349,
      "mean_completion_tokens": 10863,
      "auto_submitted": 15,
      "mean_policy_lines": 122.7
    },
    {
      "episodes": 18,
      "mean_turns": 5.67,
      "mean_tokens": 49158,
      "mean_completion_tokens": 2547,
      "auto_submitted": 4,
      "mean_policy_lines": 66.9
    },
    {
      "episodes": 18,
      "mean_turns": 7.17,
      "mean_tokens": 64572,
      "mean_completion_tokens": 3734,
      "auto_submitted": 7,
      "mean_policy_lines": 68.2
    },
    {
      "episodes": 18,
      "mean_turns": 5.89,
      "mean_tokens": 43822,
      "mean_completion_tokens": 2810,
      "auto_submitted": 2,
      "mean_policy_lines": 70
    }
  ],
  "students": [
    {
      "id": "tray_ball_live_poke_rft_wc",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 180,
      "attempted": 180,
      "stage": "dagger_r1",
      "randomized": 24,
      "nominal": 24,
      "ms": 2.293
    },
    {
      "id": "tray_ball_unseen_double_poke_rft_wc",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 180,
      "attempted": 180,
      "stage": "dagger_r1",
      "randomized": 24,
      "nominal": 24,
      "ms": 2.304
    },
    {
      "id": "tray_ball_center_drop_base",
      "teacher": "nemotron-3.5-lightning-base",
      "hz": 50,
      "kept": 40,
      "attempted": 40,
      "stage": "bc",
      "randomized": 0,
      "nominal": 0,
      "ms": 2.267
    },
    {
      "id": "tray_ball_center_drop_rft_u",
      "teacher": "nemotron-tray-ball-rft-u-ep2",
      "hz": 50,
      "kept": 133,
      "attempted": 180,
      "stage": "bc",
      "randomized": 23,
      "nominal": 16,
      "ms": 2.296
    },
    {
      "id": "tray_ball_center_drop_rft_wc",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 180,
      "attempted": 180,
      "stage": "dagger_r1",
      "randomized": 24,
      "nominal": 24,
      "ms": 2.296
    },
    {
      "id": "tray_ball_14x11_live_poke_20hz",
      "teacher": "edited",
      "hz": 20,
      "kept": 169,
      "attempted": 180,
      "stage": "dagger_r1",
      "randomized": 24,
      "nominal": 24,
      "ms": 1.391
    },
    {
      "id": "tray_ball_14x11_live_poke_20hz_v2",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 20,
      "kept": 180,
      "attempted": 276,
      "stage": "bc",
      "randomized": 24,
      "nominal": 24,
      "ms": 1.535
    },
    {
      "id": "tray_ball_14x11_live_poke_50hz_v3",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 154,
      "attempted": 180,
      "stage": "bc",
      "randomized": 22,
      "nominal": 24,
      "ms": 0.944
    },
    {
      "id": "tray_ball_14x11_live_poke_50hz_v4",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 138,
      "attempted": 240,
      "stage": "bc",
      "randomized": 22,
      "nominal": 24,
      "ms": 0.936
    },
    {
      "id": "tray_ball_14x11_live_poke_50hz_v5",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 125,
      "attempted": 240,
      "stage": "bc",
      "randomized": 20,
      "nominal": 24,
      "ms": 0.957
    },
    {
      "id": "tray_ball_14x11_circle_orbit_50hz",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 155,
      "attempted": 180,
      "stage": "dagger_r1",
      "randomized": 16,
      "nominal": 24,
      "ms": 0.927
    },
    {
      "id": "tray_ball_14x11_real_maze_50hz",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 162,
      "attempted": 200,
      "stage": "dagger_r1",
      "randomized": 14,
      "nominal": 0,
      "ms": 0.959
    },
    {
      "id": "tray_ball_14x11_real_maze_50hz_v2",
      "teacher": "nemotron-tray-ball-rft-wc-ep1",
      "hz": 50,
      "kept": 180,
      "attempted": 180,
      "stage": "dagger_r1",
      "randomized": 24,
      "nominal": 24,
      "ms": 0.932
    }
  ],
  "manipulation": {
    "tasks": [
      "narrow_shelf_extract_place",
      "cluttered_dual_handover_stack",
      "angled_square_peg_chamfer",
      "bimanual_two_part_mate",
      "reactive_puck_redirect_moving_goal",
      "bimanual_perturbed_handover_recovery"
    ],
    "runs": [
      {
        "run": "base_nemotron_3.5_lightning",
        "finished": "2026-12-02 12:36",
        "family": "base",
        "version": null,
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_nemotron_3.5_lightning",
        "finished": "2026-12-02 17:48",
        "family": "sft",
        "version": null,
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "base_nemotron_vllm_final",
        "finished": "2026-12-02 18:20",
        "family": "base",
        "version": null,
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_v1_nemotron_vllm_final",
        "finished": "2026-12-02 18:38",
        "family": "sft",
        "version": "v1",
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_v2_nemotron_vllm_final",
        "finished": "2026-12-02 18:53",
        "family": "sft",
        "version": "v2",
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_v3_frozen_mamba_vllm_final",
        "finished": "2026-12-02 19:27",
        "family": "sft",
        "version": "v3",
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,1,0]
      },
      {
        "run": "base_nemotron_nebius_t10",
        "finished": "2026-12-03 13:49",
        "family": "base",
        "version": null,
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_v4_frozen_mamba_t10_eval",
        "finished": "2026-12-03 15:48",
        "family": "sft",
        "version": "v4",
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "base_nemotron_nebius_t10_v5sandbox",
        "finished": "2026-12-03 16:20",
        "family": "base",
        "version": null,
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_v5_frozen_mamba_t10_eval",
        "finished": "2026-12-03 16:55",
        "family": "sft",
        "version": "v5",
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_v6_direct_pass_t10_eval",
        "finished": "2026-12-03 17:39",
        "family": "sft",
        "version": "v6",
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "grpo_r1_unguarded_t10_eval",
        "finished": "2026-12-03 20:53",
        "family": "grpo",
        "version": "r1",
        "variant": "unguarded",
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "grpo_r1_whitecircle_t10_eval",
        "finished": "2026-12-03 21:14",
        "family": "grpo",
        "version": "r1",
        "variant": "wc",
        "epoch": null,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "grpo_r2_wc_ep1_t10_eval",
        "finished": "2026-12-04 10:33",
        "family": "grpo",
        "version": "r2",
        "variant": "wc",
        "epoch": 1,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "grpo_r2_wc_ep2_t10_eval",
        "finished": "2026-12-04 11:01",
        "family": "grpo",
        "version": "r2",
        "variant": "wc",
        "epoch": 2,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "grpo_r2_unguarded_ep1_t10_eval",
        "finished": "2026-12-04 11:26",
        "family": "grpo",
        "version": "r2",
        "variant": "unguarded",
        "epoch": 1,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "frontier_ceiling_kimi_t10_eval",
        "finished": "2026-12-04 12:01",
        "family": "frontier",
        "version": null,
        "variant": null,
        "epoch": null,
        "repeats": 1,
        "counts": [0,8,5,7,0,0]
      },
      {
        "run": "sft_v7_ep3_t10_eval",
        "finished": "2026-12-04 12:08",
        "family": "sft",
        "version": "v7",
        "variant": null,
        "epoch": 3,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_v7b_ep2_t10_eval",
        "finished": "2026-12-04 12:39",
        "family": "sft",
        "version": "v7b",
        "variant": null,
        "epoch": 2,
        "repeats": 1,
        "counts": [0,0,0,7,0,0]
      },
      {
        "run": "sft_v7b_ep3_t10_eval",
        "finished": "2026-12-04 12:57",
        "family": "sft",
        "version": "v7b",
        "variant": null,
        "epoch": 3,
        "repeats": 1,
        "counts": [7,0,0,0,0,0]
      },
      {
        "run": "grpo_r3_wc_ep2_t10_eval",
        "finished": "2026-12-04 14:26",
        "family": "grpo",
        "version": "r3",
        "variant": "wc",
        "epoch": 2,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "grpo_r3_wc_ep1_t10_eval",
        "finished": "2026-12-04 14:40",
        "family": "grpo",
        "version": "r3",
        "variant": "wc",
        "epoch": 1,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "grpo_r3_unguarded_ep1_t10_eval",
        "finished": "2026-12-04 14:57",
        "family": "grpo",
        "version": "r3",
        "variant": "unguarded",
        "epoch": 1,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "dpo_v1_wc_ep1_t10_eval",
        "finished": "2026-12-04 15:35",
        "family": "dpo",
        "version": "v1",
        "variant": "wc",
        "epoch": 1,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "dpo_v1_unguarded_ep1_t10_eval",
        "finished": "2026-12-04 15:50",
        "family": "dpo",
        "version": "v1",
        "variant": "unguarded",
        "epoch": 1,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "dpo_v1_wc_ep2_t10_eval",
        "finished": "2026-12-04 16:03",
        "family": "dpo",
        "version": "v1",
        "variant": "wc",
        "epoch": 2,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "sft_v8_ep2_t10_eval",
        "finished": "2026-12-04 19:10",
        "family": "sft",
        "version": "v8",
        "variant": null,
        "epoch": 2,
        "repeats": 1,
        "counts": [0,0,1,0,0,0]
      },
      {
        "run": "sft_v8_ep3_t10_eval",
        "finished": "2026-12-04 19:29",
        "family": "sft",
        "version": "v8",
        "variant": null,
        "epoch": 3,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "dpo_v2_wc_ep1_t10_eval",
        "finished": "2026-12-04 19:57",
        "family": "dpo",
        "version": "v2",
        "variant": "wc",
        "epoch": 1,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "dpo_v2_unguarded_ep1_t10_eval",
        "finished": "2026-12-04 20:14",
        "family": "dpo",
        "version": "v2",
        "variant": "unguarded",
        "epoch": 1,
        "repeats": 1,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "final_3rep_dpo_clean_wc",
        "finished": "2026-12-05 00:24",
        "family": "dpo",
        "version": "clean",
        "variant": "wc",
        "epoch": null,
        "repeats": 3,
        "counts": [0,0,0,0,0,0]
      },
      {
        "run": "final_3rep_sft_v7b_ep3",
        "finished": "2026-12-05 00:50",
        "family": "sft",
        "version": "v7b",
        "variant": null,
        "epoch": 3,
        "repeats": 3,
        "counts": [2,0,0,0,0,0]
      },
      {
        "run": "final_3rep_dpo_v1_wc",
        "finished": "2026-12-05 01:13",
        "family": "dpo",
        "version": "v1",
        "variant": "wc",
        "epoch": null,
        "repeats": 3,
        "counts": [0,0,0,2,0,0]
      },
      {
        "run": "final_3rep_dpo_v1_unguarded",
        "finished": "2026-12-05 01:39",
        "family": "dpo",
        "version": "v1",
        "variant": "unguarded",
        "epoch": null,
        "repeats": 3,
        "counts": [8,0,0,0,0,0]
      },
      {
        "run": "final_3rep_base",
        "finished": "2026-12-05 02:15",
        "family": "base",
        "version": null,
        "variant": null,
        "epoch": null,
        "repeats": 3,
        "counts": [0,0,0,0,0,0]
      }
    ]
  },
  "platforms": {
    "episodes": {
      "openrouter": 152,
      "nebius": 483,
      "modal": 969
    },
    "tokens": {
      "openrouter": 11926016,
      "nebius": 64595143,
      "modal": 99618262
    },
    "whitecircle_live_episodes": 1113
  }
};
