#!/usr/bin/env python3
"""Classical PD/PID baseline across Phases 2-5 for benchmarking against RL."""

from __future__ import annotations

import argparse
import numpy as np

from auv_env import AUVDeadBalanceEnv, PHASE_PRESETS, mix_3dof_to_vertical4, state_dict


class SimplePIDBaseline:
    """Cascaded PD/PID controller supporting depth_1 (Phases 2-3) and vertical_4/3dof (Phases 4-5)."""

    def __init__(self, action_mode: str = "vertical_4"):
        self.action_mode = action_mode
        self.depth_integral = 0.0

    def reset(self) -> None:
        self.depth_integral = 0.0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        s = state_dict(obs)
        self.depth_integral = float(np.clip(self.depth_integral + s["depth_err"] * 0.02, -0.5, 0.5))
        heave_cmd = 1.8 * s["depth_err"] + 0.35 * self.depth_integral - 0.75 * s["vz"] - 0.03

        if self.action_mode == "depth_1":
            return np.array([np.clip(heave_cmd, -1.0, 1.0)], dtype=np.float32)

        roll_cmd = 1.6 * (-s["roll"]) - 0.35 * s["wx"]
        pitch_cmd = 1.6 * (-s["pitch"]) - 0.35 * s["wy"]
        cmd_3dof = np.clip(np.array([roll_cmd, -pitch_cmd, heave_cmd], dtype=np.float32), -1.0, 1.0)
        if self.action_mode == "3dof":
            return cmd_3dof
        return mix_3dof_to_vertical4(cmd_3dof)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classical PD/PID baseline for Phases 2-5.")
    parser.add_argument("--phase", type=int, choices=[2, 3, 4, 5], default=2)
    parser.add_argument("--action-mode", choices=["depth_1", "vertical_4", "3dof"], default=None)
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    env = AUVDeadBalanceEnv(phase=args.phase, action_mode=args.action_mode)
    ctrl = SimplePIDBaseline(action_mode=env.action_mode)
    depth_errs, tilts, thrusts, rets = [], [], [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=100 + ep)
        ctrl.reset()
        ep_ret = 0.0
        for _ in range(env.max_steps):
            act = ctrl(obs)
            obs, r, term, trunc, info = env.step(act)
            ep_ret += r
            depth_errs.append(abs(info["depth_err"]))
            tilts.append(info["tilt_deg"])
            thrusts.append(info["total_thrust_n"])
            if term or trunc:
                break
        rets.append(ep_ret)
    env.close()
    print(
        f"PID Baseline ({PHASE_PRESETS[args.phase]['name']}): "
        f"avg_return={np.mean(rets):.1f}, depth_err={np.mean(depth_errs)*100:.1f} cm, "
        f"tilt={np.mean(tilts):.1f} deg, avg_thrust={np.mean(thrusts):.1f} N"
    )


if __name__ == "__main__":
    main()
