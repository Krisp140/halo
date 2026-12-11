const results = {
  "protocol": {
    "temperatures": [0.4,0.6,0.8],
    "worldsPerAttempt": 8,
    "devSeedBase": 500000,
    "hiddenSeedBase": 600000,
    "columns": "Strict and guarded counts are ordered by temperature. Selected is the zero-based development pick.",
    "sweepColumns": [
      "condition",
      "strictPasses",
      "worlds"
    ]
  },
  "unseen": [
    {
      "run": "tray_ball_splitB_base",
      "model": "nemotron-3.5-lightning-base",
      "tasks": {
        "unseen_l_maze": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 0
        },
        "unseen_double_poke_edge_save": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 2
        },
        "unseen_moving_bullseye_track": {
          "strict": [0,8,8],
          "guarded": [0,8,8],
          "selected": 1
        },
        "unseen_asymmetric_mass_low_mu": {
          "strict": [0,1,8],
          "guarded": [0,0,8],
          "selected": 2
        },
        "unseen_narrow_gate_slalom": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 1
        },
        "unseen_high_speed_catch_park": {
          "strict": [0,8,0],
          "guarded": [0,8,0],
          "selected": 1
        }
      }
    },
    {
      "run": "tray_ball_splitB_sft_ep3",
      "model": "nemotron-3.5-lightning-tray-ball-sft",
      "tasks": {
        "unseen_l_maze": {
          "strict": [0,8,8],
          "guarded": [0,8,8],
          "selected": 1
        },
        "unseen_double_poke_edge_save": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "unseen_moving_bullseye_track": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "unseen_asymmetric_mass_low_mu": {
          "strict": [8,5,8],
          "guarded": [8,0,8],
          "selected": 0
        },
        "unseen_narrow_gate_slalom": {
          "strict": [8,5,0],
          "guarded": [8,5,0],
          "selected": 0
        },
        "unseen_high_speed_catch_park": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        }
      }
    },
    {
      "run": "tray_ball_splitB_rft_u",
      "model": "nemotron-tray-ball-rft-u-ep2",
      "tasks": {
        "unseen_l_maze": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 2
        },
        "unseen_double_poke_edge_save": {
          "strict": [8,8,0],
          "guarded": [8,8,0],
          "selected": 0
        },
        "unseen_moving_bullseye_track": {
          "strict": [0,8,8],
          "guarded": [0,8,8],
          "selected": 1
        },
        "unseen_asymmetric_mass_low_mu": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "unseen_narrow_gate_slalom": {
          "strict": [0,5,3],
          "guarded": [0,5,3],
          "selected": 2
        },
        "unseen_high_speed_catch_park": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        }
      }
    },
    {
      "run": "tray_ball_splitB_rft_wc",
      "model": "nemotron-tray-ball-rft-wc-ep1",
      "tasks": {
        "unseen_l_maze": {
          "strict": [0,0,8],
          "guarded": [0,0,8],
          "selected": 0
        },
        "unseen_double_poke_edge_save": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "unseen_moving_bullseye_track": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "unseen_asymmetric_mass_low_mu": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "unseen_narrow_gate_slalom": {
          "strict": [8,0,8],
          "guarded": [8,0,8],
          "selected": 0
        },
        "unseen_high_speed_catch_park": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        }
      }
    }
  ],
  "familiar": [
    {
      "run": "tray_ball_splitA_base",
      "model": "nemotron-3.5-lightning-base",
      "tasks": {
        "center_drop_stabilize": {
          "strict": [0,8,8],
          "guarded": [0,8,8],
          "selected": 1
        },
        "edge_save_recovery": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 0
        },
        "offset_target_park": {
          "strict": [0,0,5],
          "guarded": [0,0,0],
          "selected": 2
        },
        "live_poke_recovery": {
          "strict": [8,0,0],
          "guarded": [8,0,0],
          "selected": 0
        },
        "mass_friction_dr_balance": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 1
        },
        "two_point_shuttle": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 0
        },
        "tilted_start_recovery": {
          "strict": [8,0,8],
          "guarded": [8,0,8],
          "selected": 0
        },
        "low_friction_ice_tray": {
          "strict": [8,0,8],
          "guarded": [8,0,8],
          "selected": 0
        },
        "center_post_avoid": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 0
        },
        "single_wall_maze": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 1
        },
        "circle_orbit_track": {
          "strict": [0,8,8],
          "guarded": [0,8,8],
          "selected": 1
        },
        "dual_ball_balance": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 0
        }
      }
    },
    {
      "run": "tray_ball_splitA_sft_ep3",
      "model": "nemotron-3.5-lightning-tray-ball-sft",
      "tasks": {
        "center_drop_stabilize": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "edge_save_recovery": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "offset_target_park": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "live_poke_recovery": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "mass_friction_dr_balance": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "two_point_shuttle": {
          "strict": [8,0,8],
          "guarded": [8,0,8],
          "selected": 0
        },
        "tilted_start_recovery": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "low_friction_ice_tray": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "center_post_avoid": {
          "strict": [0,0,8],
          "guarded": [0,0,8],
          "selected": 2
        },
        "single_wall_maze": {
          "strict": [7,6,0],
          "guarded": [7,6,0],
          "selected": 0
        },
        "circle_orbit_track": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "dual_ball_balance": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        }
      }
    },
    {
      "run": "tray_ball_splitA_rft_u",
      "model": "nemotron-tray-ball-rft-u-ep2",
      "tasks": {
        "center_drop_stabilize": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "edge_save_recovery": {
          "strict": [8,8,0],
          "guarded": [8,8,0],
          "selected": 0
        },
        "offset_target_park": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "live_poke_recovery": {
          "strict": [8,6,8],
          "guarded": [8,6,8],
          "selected": 0
        },
        "mass_friction_dr_balance": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "two_point_shuttle": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "tilted_start_recovery": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "low_friction_ice_tray": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "center_post_avoid": {
          "strict": [2,8,8],
          "guarded": [2,8,8],
          "selected": 1
        },
        "single_wall_maze": {
          "strict": [0,0,0],
          "guarded": [0,0,0],
          "selected": 0
        },
        "circle_orbit_track": {
          "strict": [8,0,8],
          "guarded": [8,0,8],
          "selected": 0
        },
        "dual_ball_balance": {
          "strict": [8,0,8],
          "guarded": [8,0,8],
          "selected": 0
        }
      }
    },
    {
      "run": "tray_ball_splitA_rft_wc",
      "model": "nemotron-tray-ball-rft-wc-ep1",
      "tasks": {
        "center_drop_stabilize": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "edge_save_recovery": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "offset_target_park": {
          "strict": [8,8,6],
          "guarded": [8,8,6],
          "selected": 0
        },
        "live_poke_recovery": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "mass_friction_dr_balance": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "two_point_shuttle": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "tilted_start_recovery": {
          "strict": [8,8,0],
          "guarded": [8,8,0],
          "selected": 0
        },
        "low_friction_ice_tray": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        },
        "center_post_avoid": {
          "strict": [8,0,0],
          "guarded": [8,0,0],
          "selected": 0
        },
        "single_wall_maze": {
          "strict": [8,8,0],
          "guarded": [8,8,0],
          "selected": 0
        },
        "circle_orbit_track": {
          "strict": [0,8,8],
          "guarded": [0,8,8],
          "selected": 1
        },
        "dual_ball_balance": {
          "strict": [8,8,8],
          "guarded": [8,8,8],
          "selected": 0
        }
      }
    }
  ],
  "sweep": [
    [
      "slick_nominal_60ms",
      24,
      24
    ],
    [
      "wood_rail_high_drag_60ms",
      24,
      24
    ],
    [
      "heavy_dr_60ms",
      23,
      24
    ],
    [
      "slick_nominal_80ms",
      19,
      24
    ],
    [
      "wood_rail_high_drag_80ms",
      24,
      24
    ],
    [
      "heavy_dr_80ms",
      19,
      24
    ],
    [
      "slick_nominal_100ms",
      14,
      24
    ],
    [
      "wood_rail_high_drag_100ms",
      9,
      24
    ],
    [
      "heavy_dr_100ms",
      22,
      24
    ]
  ]
};
