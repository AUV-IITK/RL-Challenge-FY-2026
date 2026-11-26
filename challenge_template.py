#!/usr/bin/env python3
"""INTRODUCTORY RL TRACK — ATAL AUV 5-Phase Reinforcement Learning Controls!

Pick your PHASE below:
  PHASE = 2 : Calm Depth Hold (easy warm-up! 2 inputs -> 1 output, ~15s)
  PHASE = 3 : Vertical Wave Pokes (depth hold under vertical disturbances, ~15s)
  PHASE = 4 : 4-Thruster Anti-Rocking (depth + roll + pitch -> [M2, M3, M6, M7])
  PHASE = 5 : Hard Disturbances & Efficiency (beat pid_baseline.py!)

Edit `my_reward()` and run:
    python3 challenge_template.py
"""

import argparse
import numpy as np
from auv_env import state_dict
from train import train_policy
from animate import render_video

# ── 1. Pick Your Phase & Simple Knobs ─────────────────────────────────────────
PHASE = 2                   # Start with 2, then work up to 3 -> 4 -> 5!
TOTAL_STEPS = None          # None uses fast defaults (16k for Phase 2-3, 49k for Phase 4-5)
SEED = 42


# ── 2. Design Your Reward Function! ───────────────────────────────────────────
def my_reward(obs: np.ndarray, action: np.ndarray, info: dict) -> float:
    """
    `s = state_dict(obs)` always gives readable names:
        s["depth_err"]   : vertical error from -1.50 m (m)
        s["vz"]          : vertical speed (m/s)
        s["roll"], s["pitch"] : tilt angles (rad, 0 in Phases 2-3)
        s["wx"], s["wy"]      : tilt angular rates (rad/s, 0 in Phases 2-3)
        action           : normalized thruster command(s) in [-1, 1]
    """
    s = state_dict(obs)

    depth_err = abs(s["depth_err"])
    tilt = float(np.sqrt(s["roll"] ** 2 + s["pitch"] ** 2))
    vz = abs(s["vz"])
    ang_rate = float(np.sqrt(s["wx"] ** 2 + s["wy"] ** 2))
    effort = float(np.mean(action ** 2))

    # Phases 2-3 only depend on depth_err, vz, and effort; Phases 4-5 add tilt & ang_rate!
    is_depth_only = len(obs) <= 2
    reward = (
        1.5 * np.exp(-8.0 * depth_err ** 2) - 1.0 * depth_err
        + (0.0 if is_depth_only else 1.5 * np.exp(-6.0 * tilt ** 2) - 0.8 * tilt)
        - 0.15 * vz
        - 0.10 * ang_rate
        - 0.04 * effort
        + 0.40
    )
    return float(reward)


# ── 3. Train & Render Animation! ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom my_reward() across Phases 2-5.")
    parser.add_argument("--phase", type=int, choices=[2, 3, 4, 5], default=PHASE)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    ckpt_path = train_policy(
        reward_fn=my_reward,
        phase=args.phase,
        total_steps=args.steps,
        seed=args.seed,
    )
    render_video(
        checkpoint_path=ckpt_path,
        phase=args.phase,
        gif_also=True,
    )
    print("\nWant to orbit around it live in 3D? Run:")
    print(f"  python3 animate.py --mode viewer --ckpt {ckpt_path}")
