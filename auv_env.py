"""MuJoCo Gymnasium environment: 5-Phase ATAL AUV RL Challenge.

The AUV is constrained in X and Y translation and yaw, leaving:
  - Phase 2 (Easy Warm-up) : Depth-only hold (1 output: heave, no pokes)
  - Phase 3 (Vertical Waves): Depth-only hold under vertical Z wave pokes
  - Phase 4 (Anti-Rocking)  : Depth + Roll + Pitch with 4 thrusters [M2,M3,M6,M7]
  - Phase 5 (Hard / Beat PID): Hard vertical + rocking impulses & efficiency

Note: Phase 1 is "Explore & Benchmark" (running pid_baseline.py & animate.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


# Vertical thruster rows [M2, M3, M6, M7] from config/thruster_layout.yaml
# Columns: [roll, pitch, heave]
ATAL_VERTICAL_MIXER = np.array([
    [-1.0,  1.0,  1.0],  # M2: V_front_right
    [-1.0, -1.0,  1.0],  # M3: V_back_right
    [ 1.0, -1.0,  1.0],  # M6: V_back_left
    [ 1.0,  1.0,  1.0],  # M7: V_front_left
], dtype=np.float32)
VERTICAL_INDICES = [1, 2, 5, 6]  # 0-based indices for M2, M3, M6, M7


def mix_3dof_to_vertical4(cmd_3dof: np.ndarray) -> np.ndarray:
    """Map [roll, pitch, heave] -> 4 vertical thruster commands [M2, M3, M6, M7] in [-1, 1]."""
    raw = ATAL_VERTICAL_MIXER @ np.asarray(cmd_3dof, dtype=np.float32)
    m = float(np.max(np.abs(raw)))
    if m > 1.0:
        raw /= m
    return np.clip(raw, -1.0, 1.0)


def state_dict(obs: np.ndarray) -> Dict[str, float]:
    """Unpack either 2-float depth obs (Phases 2-3) or 6-float obs (Phases 4-5)."""
    if len(obs) == 2:
        return {
            "depth_err": float(obs[0]),
            "vz": float(obs[1]),
            "roll": 0.0,
            "pitch": 0.0,
            "wx": 0.0,
            "wy": 0.0,
        }
    return {
        "depth_err": float(obs[0]),
        "roll": float(obs[1]),
        "pitch": float(obs[2]),
        "vz": float(obs[3]),
        "wx": float(obs[4]),
        "wy": float(obs[5]),
    }


def default_depth_reward(obs: np.ndarray, action: np.ndarray, info: dict) -> float:
    """Simple reward for Phases 2-3 (depth only)."""
    depth_err = float(obs[0])
    vz = float(abs(obs[1]))
    effort = float(np.mean(action ** 2))
    return float(1.5 * np.exp(-10.0 * depth_err ** 2) - 1.0 * abs(depth_err) - 0.15 * vz - 0.03 * effort + 0.40)


def default_rocking_reward(obs: np.ndarray, action: np.ndarray, info: dict) -> float:
    """Simple reward for Phases 4-5 (depth + roll/pitch anti-rocking)."""
    depth_err = float(obs[0])
    tilt = float(np.sqrt(obs[1] ** 2 + obs[2] ** 2))
    vz = float(abs(obs[3]))
    ang_rate = float(np.sqrt(obs[4] ** 2 + obs[5] ** 2))
    effort = float(np.mean(action ** 2))

    r_depth = 1.5 * np.exp(-8.0 * depth_err ** 2) - 1.0 * abs(depth_err)
    r_tilt = 1.5 * np.exp(-6.0 * tilt ** 2) - 0.8 * tilt
    return float(r_depth + r_tilt - 0.15 * vz - 0.10 * ang_rate - 0.04 * effort + 0.40)


PHASE_PRESETS = {
    2: {
        "name": "Phase 2: Calm Depth Hold",
        "action_mode": "depth_1",
        "perturbations": False,
        "lock_tilt": True,
        "init_dz": 0.35,
        "init_tilt_deg": 0.0,
        "init_vz": 0.10,
        "poke_interval": (99999, 99999),
        "poke_force_z": (0.0, 0.0),
        "poke_torque": (0.0, 0.0),
        "current_std": 0.0,
    },
    3: {
        "name": "Phase 3: Vertical Wave Pokes",
        "action_mode": "depth_1",
        "perturbations": True,
        "lock_tilt": True,
        "init_dz": 0.40,
        "init_tilt_deg": 0.0,
        "init_vz": 0.15,
        "poke_interval": (80, 130),
        "poke_force_z": (10.0, 18.0),
        "poke_torque": (0.0, 0.0),
        "current_std": 0.6,
    },
    4: {
        "name": "Phase 4: 4-Thruster Anti-Rocking",
        "action_mode": "vertical_4",
        "perturbations": True,
        "lock_tilt": False,
        "init_dz": 0.35,
        "init_tilt_deg": 15.0,
        "init_vz": 0.16,
        "poke_interval": (75, 125),
        "poke_force_z": (10.0, 17.0),
        "poke_torque": (2.4, 4.6),
        "current_std": 0.8,
    },
    5: {
        "name": "Phase 5: Hard Disturbance & Efficiency",
        "action_mode": "vertical_4",
        "perturbations": True,
        "lock_tilt": False,
        "init_dz": 0.55,
        "init_tilt_deg": 26.0,
        "init_vz": 0.25,
        "poke_interval": (55, 95),
        "poke_force_z": (15.0, 25.0),
        "poke_torque": (4.2, 7.2),
        "current_std": 1.4,
    },
}


class AUVDeadBalanceEnv(gym.Env):
    """MuJoCo environment supporting Phases 2-5 of the ATAL RL Challenge."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        phase: int = 4,
        action_mode: Optional[str] = None,
        max_steps: int = 500,
        reward_fn: Optional[Callable[[np.ndarray, np.ndarray, dict], float]] = None,
        xml_path: Optional[str] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        if phase not in PHASE_PRESETS:
            raise ValueError(f"phase must be one of {list(PHASE_PRESETS)}, got {phase!r}")

        self.phase = int(phase)
        self.cfg = PHASE_PRESETS[self.phase]
        self.action_mode = action_mode or self.cfg["action_mode"]
        if self.action_mode not in ("depth_1", "vertical_4", "3dof"):
            raise ValueError(f"Invalid action_mode {self.action_mode!r}")

        self.lock_tilt = bool(self.cfg["lock_tilt"])
        self.perturbations = bool(self.cfg["perturbations"])
        self.target_z = -1.50
        self.max_steps = int(max_steps)
        self.render_mode = render_mode

        if reward_fn is not None:
            self.reward_fn = reward_fn
        elif self.action_mode == "depth_1":
            self.reward_fn = default_depth_reward
        else:
            self.reward_fn = default_rocking_reward

        default_xml = Path(__file__).resolve().parent / "cad" / "auv.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path or default_xml))
        self.data = mujoco.MjData(self.model)

        self.auv_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "auv")
        self.cb_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "cb_site")

        self.dt = 0.02
        self.n_substeps = max(1, int(round(self.dt / self.model.opt.timestep)))

        self.max_thrust = 18.0
        self.reverse_scale = 0.8
        self.motor_tau = 0.05
        self.buoyancy_force = 114.8  # +2.0 N net positive buoyancy

        self.lin_drag = np.array([3.5, 8.0, 10.0], dtype=np.float64)
        self.quad_drag = np.array([8.0, 22.0, 28.0], dtype=np.float64)
        self.ang_lin_drag = np.array([0.35, 0.40, 0.45], dtype=np.float64)
        self.ang_quad_drag = np.array([0.30, 0.35, 0.40], dtype=np.float64)

        if self.action_mode == "depth_1":
            obs_dim, act_dim = 2, 1
        elif self.action_mode == "3dof":
            obs_dim, act_dim = 6, 3
        else:
            obs_dim, act_dim = 6, 4

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self._step_count = 0
        self._thruster_state = np.zeros(8, dtype=np.float64)
        self._current_fz = 0.0
        self._poke_steps_left = 0
        self._poke_force = np.zeros(3, dtype=np.float64)
        self._poke_torque = np.zeros(3, dtype=np.float64)
        self._next_poke_step = 999999
        self._renderer: Optional[mujoco.Renderer] = None

    def _get_obs(self) -> np.ndarray:
        z = float(self.data.xpos[self.auv_body_id, 2])
        depth_err = float(self.target_z - z)
        vz = float(self.data.qvel[0])
        if self.action_mode == "depth_1":
            return np.array([depth_err, vz], dtype=np.float32)
        roll = float(self.data.qpos[1])
        pitch = float(self.data.qpos[2])
        wx = float(self.data.qvel[1])
        wy = float(self.data.qvel[2])
        return np.array([depth_err, roll, pitch, vz, wx, wy], dtype=np.float32)

    def _apply_hydrodynamics_and_perturbations(self) -> None:
        R = self.data.xmat[self.auv_body_id].reshape(3, 3)
        v_world = np.array([0.0, 0.0, float(self.data.qvel[0])], dtype=np.float64)
        w_body = np.array([float(self.data.qvel[1]), float(self.data.qvel[2]), 0.0], dtype=np.float64)
        v_body = R.T @ v_world

        f_drag_body = -self.lin_drag * v_body - self.quad_drag * np.abs(v_body) * v_body
        tau_drag_body = -self.ang_lin_drag * w_body - self.ang_quad_drag * np.abs(w_body) * w_body
        f_drag_world = R @ f_drag_body
        tau_drag_world = R @ tau_drag_body

        f_buoy = np.array([0.0, 0.0, self.buoyancy_force], dtype=np.float64)
        z = float(self.data.xpos[self.auv_body_id, 2])
        if z > -0.05:
            f_buoy *= np.clip((-z + 0.12) / 0.17, 0.0, 1.0)

        auv_origin = self.data.xpos[self.auv_body_id]
        cb_world = self.data.site_xpos[self.cb_site_id]
        tau_buoy = np.cross(cb_world - auv_origin, f_buoy)

        f_ext = f_drag_world + f_buoy + np.array([0.0, 0.0, self._current_fz], dtype=np.float64)
        tau_ext = tau_drag_world + tau_buoy
        if self._poke_steps_left > 0:
            f_ext = f_ext + self._poke_force
            tau_ext = tau_ext + self._poke_torque

        self.data.xfrc_applied[self.auv_body_id, 0:3] = f_ext
        self.data.xfrc_applied[self.auv_body_id, 3:6] = tau_ext

    def _schedule_next_poke(self) -> None:
        lo, hi = self.cfg["poke_interval"]
        self._next_poke_step = self._step_count + int(self.np_random.integers(lo, hi + 1))

    def trigger_poke(
        self,
        force: Optional[np.ndarray] = None,
        torque: Optional[np.ndarray] = None,
        duration_steps: int = 16,
    ) -> None:
        """Inject a vertical force and (in Phases 4-5) a roll/pitch rocking torque."""
        if force is None:
            lo_f, hi_f = self.cfg["poke_force_z"]
            mag = float(self.np_random.uniform(lo_f, hi_f)) if hi_f > 0 else 12.0
            fz = mag * float(self.np_random.choice([-1.0, 1.0]))
            force = np.array([0.0, 0.0, fz], dtype=np.float64)
        if torque is None:
            lo_t, hi_t = self.cfg["poke_torque"]
            if self.lock_tilt or hi_t <= 0.0:
                torque = np.zeros(3, dtype=np.float64)
            else:
                tmag = float(self.np_random.uniform(lo_t, hi_t))
                angles = self.np_random.normal(size=2)
                angles /= max(np.linalg.norm(angles), 1e-6)
                torque = np.array([tmag * angles[0], tmag * angles[1], 0.0], dtype=np.float64)

        self._poke_force = np.asarray(force, dtype=np.float64)
        self._poke_torque = np.asarray(torque, dtype=np.float64)
        self._poke_steps_left = int(duration_steps)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        dz = float(self.np_random.uniform(-self.cfg["init_dz"], self.cfg["init_dz"]))
        tilt_rad = np.deg2rad(self.cfg["init_tilt_deg"])
        self.data.qpos[0] = float(np.clip(dz, -1.1, 1.1))
        self.data.qpos[1] = 0.0 if self.lock_tilt else float(self.np_random.uniform(-tilt_rad, tilt_rad))
        self.data.qpos[2] = 0.0 if self.lock_tilt else float(self.np_random.uniform(-tilt_rad, tilt_rad))

        self.data.qvel[0] = float(self.np_random.uniform(-self.cfg["init_vz"], self.cfg["init_vz"]))
        self.data.qvel[1] = 0.0 if self.lock_tilt else float(self.np_random.uniform(-0.35, 0.35))
        self.data.qvel[2] = 0.0 if self.lock_tilt else float(self.np_random.uniform(-0.35, 0.35))

        self._step_count = 0
        self._thruster_state[:] = 0.0
        self._poke_steps_left = 0
        self._poke_force[:] = 0.0
        self._poke_torque[:] = 0.0
        self._current_fz = 0.0
        if self.perturbations:
            self._schedule_next_poke()
        else:
            self._next_poke_step = 999999

        mujoco.mj_forward(self.model, self.data)
        obs = self._get_obs()
        z = float(self.data.xpos[self.auv_body_id, 2])
        rp = np.rad2deg(self.data.qpos[1:3])
        return obs, {
            "thrusters": np.zeros(8, dtype=np.float32),
            "poked": False,
            "poke_force": np.zeros(3),
            "poke_torque": np.zeros(3),
            "depth": z,
            "depth_err": float(self.target_z - z),
            "tilt_deg": float(np.linalg.norm(rp)),
            "rp_deg": rp,
            "total_thrust_n": 0.0,
        }

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        if self.action_mode == "depth_1":
            v4 = np.full(4, float(act[0]), dtype=np.float32)
        elif self.action_mode == "3dof":
            v4 = mix_3dof_to_vertical4(act)
        else:
            v4 = act

        thruster_cmd = np.zeros(8, dtype=np.float32)
        for k, idx in enumerate(VERTICAL_INDICES):
            thruster_cmd[idx] = v4[k]

        poked_now = False
        if self.perturbations:
            self._current_fz = 0.96 * self._current_fz + 0.04 * float(self.np_random.normal(0.0, self.cfg["current_std"]))
            if self._step_count >= self._next_poke_step:
                self.trigger_poke()
                self._schedule_next_poke()
                poked_now = True

        alpha = self.dt / (self.motor_tau + self.dt)
        self._thruster_state += alpha * (thruster_cmd - self._thruster_state)
        thrust_newtons = np.where(
            self._thruster_state >= 0.0,
            self._thruster_state * self.max_thrust,
            self._thruster_state * self.max_thrust * self.reverse_scale,
        )
        self.data.ctrl[:] = thrust_newtons

        for _ in range(self.n_substeps):
            self._apply_hydrodynamics_and_perturbations()
            mujoco.mj_step(self.model, self.data)
            if self.lock_tilt:
                self.data.qpos[1:3] = 0.0
                self.data.qvel[1:3] = 0.0

        if self._poke_steps_left > 0:
            self._poke_steps_left -= 1

        self._step_count += 1
        obs = self._get_obs()

        z = float(self.data.xpos[self.auv_body_id, 2])
        rp = np.rad2deg(self.data.qpos[1:3])
        tilt_deg = float(np.linalg.norm(rp))
        capsized = abs(rp[0]) > 70.0 or abs(rp[1]) > 70.0
        out_of_bounds = z > -0.15 or z < -3.05 or capsized
        terminated = bool(out_of_bounds)
        truncated = bool(self._step_count >= self.max_steps)

        info = {
            "thrusters": self._thruster_state.astype(np.float32).copy(),
            "thrust_newtons": thrust_newtons.astype(np.float32).copy(),
            "poked": self._poke_steps_left > 0,
            "poked_started": poked_now,
            "poke_force": self._poke_force.copy() if self._poke_steps_left > 0 else np.zeros(3),
            "poke_torque": self._poke_torque.copy() if self._poke_steps_left > 0 else np.zeros(3),
            "depth": z,
            "depth_err": float(self.target_z - z),
            "tilt_deg": tilt_deg,
            "rp_deg": rp,
            "total_thrust_n": float(np.sum(np.abs(thrust_newtons))),
        }

        reward = float(self.reward_fn(obs, act, info))
        if terminated:
            reward -= 15.0

        return obs, reward, terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=720)
        self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
