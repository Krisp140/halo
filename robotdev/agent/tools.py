# Copyright 2026 White Circle Halo Competition Participants
# SPDX-License-Identifier: Apache-2.0
"""Multi-turn Robot-Dev Agent tools (inspect_task, write_policy, run_rollouts, submit) backed by SolverSteel."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from robotdev.sim.policy_runner import audit_policy_source
from robotdev.sim.tasks.registry import TaskFamilySpec, get_task, list_tasks
from robotdev.tray_ball.scenarios import TRAY_BALL_REGISTRY, TrayScenarioSpec, get_tray_scenario, list_tray_scenarios

ROBOT_API_QUICKREF = """
Available imports in policy.py (strict allowlist):
  math, numpy, typing, dataclasses, collections, functools, itertools, robotdev.sim.robot_api

robotdev.sim.robot_api helpers (all pure NumPy, <0.2 ms/step):
  - FRANKA_HOME_Q: np.ndarray (9,) home joint configuration
  - FRANKA_JOINT_LOWER, FRANKA_JOINT_UPPER, FRANKA_VEL_LIMIT: np.ndarray (9,)
  - DOWNWARD_EE_QUAT: np.ndarray (4,) [1, 0, 0, 0] TCP pointing straight down (-Z)
  - quat_from_yaw_down(yaw) -> quat_xyzw (4,)
  - quat_to_rot(q_xyzw) -> (3, 3), rot_to_quat(R) -> (4,), orientation_error(R_cur, R_tgt) -> (3,)
  - franka_fk(q) -> (pos[3], quat_xyzw[4])
  - franka_jacobian(q) -> (6, 7)
  - franka_ik_step(q, target_pos, target_quat=None, pos_gain=1.0, rot_gain=0.7, damping=0.06,
                   max_step_rad=0.15, nullspace_q=FRANKA_HOME_Q, nullspace_gain=0.05) -> q_arm (7,)
  - franka_ik(q_init, target_pos, target_quat=None, iters=8) -> q_arm (7,)
  - make_joint_action(q_arm, gripper_open=1.0) -> np.ndarray (9,)  # gripper_open in [0.0=closed, 1.0=open] (NORMALIZED, NOT meters!)

Geometry & obs schema notes:
  - Top-level obs keys: obs['t'] (float seconds), obs['dt'] (float), obs['q'] (9,), obs['qd'] (9,),
    obs['ee_pos'] (3,), obs['ee_quat'] (4,), obs['gripper_width'] (float, in METERS 0.0..0.08 m), obs['contact_force_norm'] (float),
    obs['objects'][name] -> {'pos': (3,), 'quat': (4,), 'lin_vel': (3,), 'ang_vel': (3,), 'half_extents': (3,), 'is_static': bool},
    obs['goal'] (dict).
  - fr3_hand_tcp (obs['ee_pos']) is ~1.0 cm above the rubber fingertip bottoms when pointing downward.
    Keep target TCP z >= 0.025 m above the table (z=0) to avoid slamming fingers into the ground plane.

Entrypoint:
  Define `class Policy:` with `def step(self, obs): -> np.ndarray(9,)` (or top-level `def step(obs):`).
  Every step(obs) call must finish in < 5.0 ms (real-time 50-100 Hz closed-loop control).
""".strip()

YAM_API_QUICKREF = """
Available imports in policy.py (strict allowlist):
  math, numpy, typing, dataclasses, collections, functools, itertools, robotdev.sim.yam_api

robotdev.sim.yam_api helpers (all pure NumPy, <0.25 ms/step for both arms):
  - YAM_LEFT_BASE_POS = [0.0, +0.26, 0.0], YAM_RIGHT_BASE_POS = [0.0, -0.26, 0.0]
  - YAM_HOME_Q: np.ndarray (8,) home joint configuration per arm [j1..j6, left_finger, right_finger]
  - YAM_JOINT_LOWER, YAM_JOINT_UPPER, YAM_VEL_LIMIT: np.ndarray (8,)
  - YAM_FORWARD_EE_QUAT: gripper approach +X, jaw opening +/-Y
  - YAM_DOWNWARD_X_EE_QUAT: gripper approach straight down (-Z), jaw opening +/-X (74 mm max opening)
  - YAM_DOWNWARD_Y_EE_QUAT: gripper approach straight down (-Z), jaw opening +/-Y (74 mm max opening)
  - yam_fk(q, base_pos=YAM_LEFT_BASE_POS) -> (tcp_pos[3], link6_quat[4])
  - yam_jacobian(q, base_pos=YAM_LEFT_BASE_POS) -> (6, 6)
  - yam_ik_step(q, target_pos, target_quat=None, base_pos=YAM_LEFT_BASE_POS, pos_gain=1.5, rot_gain=1.0,
                damping=0.05, max_step_rad=0.18, nullspace_q=YAM_HOME_Q) -> q_arm (6,)
  - make_bimanual_yam_action(left_q_arm, left_gripper, right_q_arm, right_gripper) -> np.ndarray (16,)  # left_gripper, right_gripper in [0.0=closed, 1.0=open] (NORMALIZED, NOT meters!)

Geometry & obs schema notes:
  - Top-level obs keys: obs['t'] (float seconds), obs['dt'] (float),
    obs['left'] / obs['right'] -> {'q': (8,), 'qd': (8,), 'ee_pos': (3,), 'ee_quat': (4,), 'ee_vel': (3,), 'gripper_width': float (in METERS 0.0..0.074 m), 'base_pos': (3,)},
    obs['objects'][name] -> {'pos': (3,), 'quat': (4,), 'lin_vel': (3,), 'ang_vel': (3,), 'half_extents': (3,), 'is_static': bool},
    obs['goal'] (dict).
  - YAM rubber finger pads extend ~4.0 cm below TCP (obs['left']['ee_pos'] / obs['right']['ee_pos']) along approach axis.
    When pointing downward, keep target TCP z >= surface_z + 0.044 m so fingertips clear the tabletop/platform cleanly.

Entrypoint:
  Define `class Policy:` with `def step(self, obs): -> np.ndarray(16,)` (or dict with 'left'/'right').
  Every step(obs) call must finish in < 5.0 ms (real-time 50-100 Hz closed-loop bimanual control).
""".strip()

TRAY_BALL_API_QUICKREF = """
Available imports in policy.py (strict allowlist):
  math, numpy, typing, dataclasses, collections, functools, itertools, robotdev.tray_ball.kinematics

robotdev.tray_ball.kinematics helpers (all pure NumPy, <0.7 ms/step for both YAM arms):
  - TRAY_NOMINAL_CENTER = np.array([0.32, 0.0, 0.22])  # safe nominal tray center between left/right YAM bases (0.60 m apart)
  - TRAY_LEFT_GRASP_LOCAL = np.array([0.0, +0.175, 0.0]), TRAY_RIGHT_GRASP_LOCAL = np.array([0.0, -0.175, 0.0])
  - TRAY_GRASP_SPAN_M = 0.35
  - solve_bimanual_tray_ik(obs, tray_center=TRAY_NOMINAL_CENTER, roll=0.0, pitch=0.0, yaw=0.0,
                           max_tilt_rad=0.22, max_step_rad=0.14, ik_iters=3) -> dict{'joint_target_q': np.ndarray(16,)}
    Solves closed-chain zero-tearing IK for both YAM arms holding the rigid rimless tray (0.26 m x 0.34 m).
  - world_to_tray_frame(pos_w, tray_pos, tray_quat) -> np.ndarray(3,)
  - world_vel_to_tray_frame(vel_w, tray_quat) -> np.ndarray(3,)
  - tray_rpy_from_quat(tray_quat) -> (roll, pitch, yaw)

Physics & Sign Conventions (Real-Rig Matched Bimanual I2RT YAM):
  - Tray surface is RIMLESS: |x| <= 0.13 m, |y| <= 0.17 m. A 40 mm bright orange ball rolls off if poorly controlled!
  - +pitch tilts the +X edge DOWN -> accelerates the ball toward +X.
  - +roll tilts the +Y edge UP -> accelerates the ball toward -Y.
  - Therefore, to steer the ball from local_pos (x, y) toward target (tx, ty) with derivative damping (vx, vy):
      pitch_cmd ~ -kp * (x - tx) - kd * vx
      roll_cmd  ~ +kp * (y - ty) + kd * vy
  - Always slew-rate limit roll/pitch commands (e.g. |d_angle| <= 1.6 * dt) and cap |tilt| <= 0.22 rad
    to keep tray angular acceleration <= 85 rad/s^2 and prevent violent wrist whipping!

Observation Schema:
  - obs['t'] (float s), obs['dt'] (float, 0.01 s at 100 Hz), obs['q'] (16,), obs['qd'] (16,),
    obs['tray_rpy'] ([roll, pitch, yaw] rad), obs['tearing_drift_m'] (float m),
    obs['left'] / obs['right']: {'q': (8,), 'qd': (8,), 'ee_pos': (3,), 'ee_quat': (4,), 'ee_vel': (3,), 'base_pos': (3,)},
    obs['objects']['tray']: {'pos': (3,), 'quat': (4,), 'lin_vel': (3,), 'ang_vel': (3,), 'half_extents': [0.13, 0.17, 0.004]},
    obs['objects']['ball'] (and 'ball_2' on dual-ball): {'pos': (3,), 'local_pos': (3,), 'local_vel': (3,), 'on_tray': bool, 'radius': 0.020},
    obs['objects']['obstacle_*'] (when present): {'local_xy': (2,), 'size': (3,) or (2,), 'shape': 'box'|'cylinder', 'is_static': True},
    obs['goal']: {'target_xy': [tx, ty], 'target_radius_m': float, ...} (plus optional 'waypoints', 'orbit_radius_m', 'gate_x').

Entrypoint:
  Define `class Policy:` with `def step(self, obs): -> dict` (return solve_bimanual_tray_ik(...) or np.ndarray(16,)).
  Every step(obs) call must finish in < 5.0 ms (real-time 100 Hz closed-loop bimanual control).
""".strip()


def resolve_task(task_name: str) -> TaskFamilySpec | TrayScenarioSpec:
    """Resolve a task name across both the Tray-Ball hero registry and legacy manipulation registry."""
    if task_name in TRAY_BALL_REGISTRY or task_name == "real_blue_tape_maze":
        return get_tray_scenario(task_name)
    return get_task(task_name)


def resolve_tasks(*, domain: str = "legacy", split: str | None = None) -> list[TaskFamilySpec | TrayScenarioSpec]:
    """List tasks for a given domain ('tray_ball' or 'legacy') and optional split ('train' or 'eval')."""
    if domain == "tray_ball":
        return list_tray_scenarios(split=None if split in (None, "all") else split)
    if domain == "legacy":
        return list_tasks(split=None if split in (None, "all") else split)
    raise ValueError(f"Unknown domain {domain!r}; expected 'tray_ball' or 'legacy'")


@dataclass
class AgentEpisodeSession:
    """Stateful multi-turn workspace for one Robot-Dev Agent episode on a given task family."""

    task_name: str
    dev_seeds: list[int]
    hidden_eval_seeds: list[int]
    max_turns: int = 10
    device: str = "cuda:0"
    current_policy: str | None = None
    turn_count: int = 0
    submitted: bool = False
    dev_reports: list[dict[str, Any]] = field(default_factory=list)
    final_eval_report: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if set(self.dev_seeds) & set(self.hidden_eval_seeds):
            raise ValueError("dev_seeds and hidden_eval_seeds must be strictly disjoint")
        self.task: TaskFamilySpec | TrayScenarioSpec = resolve_task(self.task_name)

    def inspect_task(self) -> str:
        """Return task spec, control frequency, force/latency limits, obs schema, and robot_api docs."""
        if isinstance(self.task, TrayScenarioSpec):
            sample_spec = self.task.build_specs([self.dev_seeds[0]])[0]
            sample_objects: dict[str, Any] = {
                "tray": {
                    "shape": "box",
                    "half_extents": [0.13, 0.17, 0.004],
                    "is_static": False,
                    "mass_kg": round(float(sample_spec.tray_mass_kg), 3),
                }
            }
            for b in sample_spec.balls:
                sample_objects[b.name] = {
                    "shape": "sphere",
                    "radius_m": round(float(b.radius), 4),
                    "mass_kg": round(float(b.mass_kg), 4),
                    "sample_local_xy": [round(float(b.local_xy[0]), 3), round(float(b.local_xy[1]), 3)],
                    "sample_init_vel_xy": [round(float(b.init_vel_xy[0]), 3), round(float(b.init_vel_xy[1]), 3)],
                    "is_static": False,
                }
            for ob in sample_spec.obstacles:
                sample_objects[ob.name] = {
                    "shape": ob.shape,
                    "local_xy": [round(float(ob.local_xy[0]), 3), round(float(ob.local_xy[1]), 3)],
                    "size": [round(float(x), 4) for x in ob.size],
                    "is_static": True,
                }
            lim = self.task.safety_limits
            payload = {
                "task_name": self.task.name,
                "domain": "tray_ball",
                "pillar": self.task.pillar,
                "robot": self.task.robot,
                "description": self.task.description,
                "control_hz": self.task.control_hz,
                "episode_seconds": self.task.episode_seconds,
                "latency_cap_ms": self.task.latency_cap_ms,
                "safety_limits": {
                    "max_tearing_drift_m": lim.max_tearing_drift_m,
                    "max_tray_ang_acc_rad_s2": lim.max_tray_ang_acc_rad_s2,
                    "max_tray_tilt_deg": lim.max_tray_tilt_deg,
                    "max_contact_force_n": lim.max_contact_force_n,
                    "max_joint_force_n": lim.max_joint_force_n,
                    "max_ball_speed_mps": lim.max_ball_speed_mps,
                },
                "obs_schema": self.task.obs_schema_summary,
                "sample_scene_objects": sample_objects,
                "sample_goal": sample_spec.goal,
                "robot_api": TRAY_BALL_API_QUICKREF,
            }
            return json.dumps(payload, indent=2)

        sample_spec = self.task.build_specs([self.dev_seeds[0]])[0]
        sample_objects = {
            obj.name: {
                "shape": obj.shape,
                "half_extents": list(obj.half_extents),
                "is_static": obj.is_static,
                "sample_pos": [round(float(x), 3) for x in obj.pos],
            }
            for obj in sample_spec.objects
        }
        payload = {
            "task_name": self.task.name,
            "pillar": self.task.pillar,
            "robot": self.task.robot,
            "description": self.task.description,
            "control_hz": self.task.control_hz,
            "episode_seconds": self.task.episode_seconds,
            "latency_cap_ms": self.task.latency_cap_ms,
            "force_limits": {
                "max_contact_force_n": self.task.force_limits.max_contact_force_n,
                "max_joint_force_n": self.task.force_limits.max_joint_force_n,
                "max_object_speed_mps": self.task.force_limits.max_object_speed_mps,
            },
            "obs_schema": self.task.obs_schema_summary,
            "sample_scene_objects": sample_objects,
            "sample_goal": sample_spec.goal,
            "robot_api": YAM_API_QUICKREF if self.task.robot == "yam" else ROBOT_API_QUICKREF,
        }
        return json.dumps(payload, indent=2)

    def write_policy(self, code: str) -> str:
        """Statically audit and save policy.py to the episode workspace."""
        audit = audit_policy_source(code)
        if not audit.ok:
            return json.dumps({"status": "audit_failed", "errors": list(audit.errors)}, indent=2)
        self.current_policy = code
        return json.dumps({"status": "ok", "bytes": len(code.encode("utf-8")), "lines": len(code.splitlines())})

    def run_rollouts(self, num_worlds: int = 4, seed_offset: int = 0) -> str:
        """Execute current policy.py on batched GPU dev seeds and return structured failure traces."""
        if not self.current_policy:
            return json.dumps({"status": "error", "message": "No valid policy written yet. Call write_policy first."})
        n = max(1, min(int(num_worlds), len(self.dev_seeds)))
        start = int(seed_offset) % len(self.dev_seeds)
        seeds = [self.dev_seeds[(start + i) % len(self.dev_seeds)] for i in range(n)]
        report = self.task.run(self.current_policy, seeds=seeds, device=self.device).to_dict()
        self.dev_reports.append(report)
        return json.dumps(report, indent=2)

    def submit(self) -> str:
        """Grade the current policy.py on fresh, unseen hidden eval seeds and end the episode."""
        self.submitted = True
        if not self.current_policy:
            self.final_eval_report = {
                "task_name": self.task.name,
                "success_rate": 0.0,
                "error": "NO_POLICY_SUBMITTED",
            }
            return json.dumps(self.final_eval_report, indent=2)
        report = self.task.run(self.current_policy, seeds=self.hidden_eval_seeds, device=self.device).to_dict()
        self.final_eval_report = report
        return json.dumps(
            {
                "status": "submitted",
                "hidden_eval_success_rate": report["success_rate"],
                "latency": report["latency"],
                "force_summary": report["force_summary"],
            },
            indent=2,
        )

    def dispatch_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Execute one agent tool call by name and return JSON string observation."""
        self.turn_count += 1
        if tool_name == "inspect_task":
            return self.inspect_task()
        if tool_name == "write_policy":
            return self.write_policy(str(arguments.get("code", "")))
        if tool_name == "run_rollouts":
            return self.run_rollouts(
                num_worlds=int(arguments.get("num_worlds", 4)),
                seed_offset=int(arguments.get("seed_offset", 0)),
            )
        if tool_name == "submit":
            return self.submit()
        return json.dumps({"status": "error", "message": f"Unknown tool {tool_name!r}"})


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_task",
            "description": "Inspect the manipulation task specification, control frequency, force/latency limits, observation schema, and robot_api helpers.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_policy",
            "description": "Write and statically audit policy.py implementing a real-time (<5 ms/step) closed-loop Policy.step(self, obs) controller.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Full Python source code for policy.py."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_rollouts",
            "description": "Run batched domain-randomized GPU SolverSteel rollouts on dev seeds and return success rate, latency stats, force summary, and failure traces.",
            "parameters": {
                "type": "object",
                "properties": {
                    "num_worlds": {"type": "integer", "default": 4, "description": "Number of parallel randomized worlds (1-8)."},
                    "seed_offset": {"type": "integer", "default": 0, "description": "Offset into dev seeds for testing additional randomizations."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Submit the final policy.py for hidden fresh-seed grading and finish the episode.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]
