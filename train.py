#!/usr/bin/env python3
"""Lightweight PyTorch PPO trainer supporting Phases 2-5 of the ATAL RL Challenge."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from auv_env import AUVDeadBalanceEnv, PHASE_PRESETS


class RunningNorm:
    """Online Welford mean/std tracker for stabilizing RL observations."""

    def __init__(self, shape: int):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m2 = self.var * self.count + batch_var * batch_count + np.square(delta) * self.count * batch_count / tot
        self.mean = new_mean
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.6))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)

    def act(self, obs_t: torch.Tensor):
        mean = torch.tanh(self.actor(obs_t))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.3))
        dist = Normal(mean, std)
        raw_action = dist.sample()
        return raw_action, dist.log_prob(raw_action).sum(-1), self.critic(obs_t).squeeze(-1)

    def evaluate(self, obs_t: torch.Tensor, raw_action: torch.Tensor):
        mean = torch.tanh(self.actor(obs_t))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.3))
        dist = Normal(mean, std)
        return dist.log_prob(raw_action).sum(-1), dist.entropy().sum(-1), self.critic(obs_t).squeeze(-1)

    def deterministic(self, obs_t: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs_t))


def load_policy(checkpoint_path: str | Path, device: str = "cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    net = ActorCritic(ckpt["obs_dim"], ckpt["act_dim"]).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    obs_mean = ckpt["obs_mean"]
    obs_var = ckpt["obs_var"]

    def policy_fn(obs: np.ndarray) -> np.ndarray:
        norm_obs = np.clip((obs - obs_mean) / np.sqrt(obs_var + 1e-8), -10.0, 10.0).astype(np.float32)
        with torch.no_grad():
            act = net.deterministic(torch.from_numpy(norm_obs).unsqueeze(0).to(device))
        return act.squeeze(0).cpu().numpy()

    return policy_fn, ckpt


def evaluate_policy(env: AUVDeadBalanceEnv, policy_fn, episodes: int = 3, seed: int = 123):
    returns, depth_errs, tilts, thrusts = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        for _ in range(env.max_steps):
            act = policy_fn(obs)
            obs, r, term, trunc, info = env.step(act)
            ep_ret += r
            depth_errs.append(abs(info["depth_err"]))
            tilts.append(info["tilt_deg"])
            thrusts.append(info["total_thrust_n"])
            if term or trunc:
                break
        returns.append(ep_ret)
    return float(np.mean(returns)), float(np.mean(depth_errs)), float(np.mean(tilts)), float(np.mean(thrusts))


def default_ckpt_path(phase: int) -> Path:
    return Path(__file__).resolve().parent / "checkpoints" / f"phase{phase}_policy.pt"


def train_policy(
    reward_fn: Optional[Callable[[np.ndarray, np.ndarray, dict], float]] = None,
    phase: int = 2,
    action_mode: Optional[str] = None,
    total_steps: Optional[int] = None,
    save_path: Optional[str | Path] = None,
    seed: int = 42,
) -> Path:
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    if total_steps is None:
        total_steps = 16_384 if phase <= 3 else 49_152

    env = AUVDeadBalanceEnv(phase=phase, action_mode=action_mode, reward_fn=reward_fn)
    eval_env = AUVDeadBalanceEnv(phase=phase, action_mode=action_mode, reward_fn=reward_fn)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    net = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-4, eps=1e-5)
    obs_norm = RunningNorm(obs_dim)

    rollout_steps = 2048
    minibatch_size = 128
    update_epochs = 10
    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2

    save_path = Path(save_path) if save_path is not None else default_ckpt_path(phase)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    obs, _ = env.reset(seed=seed)
    best_eval_ret = -1e9
    steps_done = 0
    update_idx = 0
    t0 = time.time()

    print(f"Training PPO ({PHASE_PRESETS[phase]['name']}) | mode={env.action_mode} | steps={total_steps:,}")
    print("-" * 82)

    while steps_done < total_steps:
        obs_buf = np.zeros((rollout_steps, obs_dim), dtype=np.float32)
        act_buf = np.zeros((rollout_steps, act_dim), dtype=np.float32)
        logp_buf = np.zeros(rollout_steps, dtype=np.float32)
        rew_buf = np.zeros(rollout_steps, dtype=np.float32)
        done_buf = np.zeros(rollout_steps, dtype=np.float32)
        val_buf = np.zeros(rollout_steps, dtype=np.float32)

        raw_obs_batch = []
        for step in range(rollout_steps):
            raw_obs_batch.append(obs.copy())
            norm_obs = obs_norm.normalize(obs)
            obs_buf[step] = norm_obs

            with torch.no_grad():
                raw_act, logp, val = net.act(torch.from_numpy(norm_obs).unsqueeze(0).to(device))
            raw_act_np = raw_act.squeeze(0).cpu().numpy()

            next_obs, reward, term, trunc, _ = env.step(np.clip(raw_act_np, -1.0, 1.0))
            done = term or trunc

            act_buf[step] = raw_act_np
            logp_buf[step] = float(logp.item())
            rew_buf[step] = reward
            done_buf[step] = float(done)
            val_buf[step] = float(val.item())

            obs = next_obs
            if done:
                obs, _ = env.reset()

        obs_norm.update(np.asarray(raw_obs_batch, dtype=np.float64))
        steps_done += rollout_steps

        with torch.no_grad():
            last_norm = obs_norm.normalize(obs)
            last_val = float(net.critic(torch.from_numpy(last_norm).unsqueeze(0).to(device)).item())

        adv_buf = np.zeros(rollout_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(rollout_steps)):
            next_nonterminal = 1.0 - done_buf[t]
            next_val = last_val if t == rollout_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * next_val * next_nonterminal - val_buf[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        b_obs = torch.from_numpy(obs_buf).to(device)
        b_act = torch.from_numpy(act_buf).to(device)
        b_logp = torch.from_numpy(logp_buf).to(device)
        b_adv = torch.from_numpy((adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)).to(device)
        b_ret = torch.from_numpy(ret_buf).to(device)

        inds = np.arange(rollout_steps)
        for _ in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, rollout_steps, minibatch_size):
                mb = inds[start : start + minibatch_size]
                new_logp, entropy, new_val = net.evaluate(b_obs[mb], b_act[mb])
                ratio = torch.exp(new_logp - b_logp[mb])
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                loss = torch.max(pg1, pg2).mean() + 0.5 * ((new_val - b_ret[mb]) ** 2).mean() - 0.003 * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

        update_idx += 1
        eval_every = 2 if phase <= 3 else 4
        if update_idx % eval_every == 0 or steps_done >= total_steps:
            def _det_policy(o: np.ndarray) -> np.ndarray:
                no = obs_norm.normalize(o)
                with torch.no_grad():
                    return net.deterministic(torch.from_numpy(no).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()

            eval_ret, eval_d, eval_tilt, eval_thr = evaluate_policy(eval_env, _det_policy, episodes=3, seed=seed + 100)
            if eval_ret >= best_eval_ret:
                best_eval_ret = eval_ret
                torch.save({
                    "model_state_dict": net.state_dict(),
                    "obs_dim": obs_dim,
                    "act_dim": act_dim,
                    "obs_mean": obs_norm.mean,
                    "obs_var": obs_norm.var,
                    "action_mode": env.action_mode,
                    "phase": phase,
                    "eval_return": eval_ret,
                }, save_path)

            elapsed = time.time() - t0
            print(
                f"step {steps_done:7,d}/{total_steps:,d} | "
                f"ret {eval_ret:7.1f} | depth_err {eval_d*100:5.1f} cm | "
                f"tilt {eval_tilt:4.1f} deg | thrust {eval_thr:4.1f} N | {elapsed:5.1f}s"
            )

    env.close()
    eval_env.close()
    print("-" * 82)
    print(f"Saved best policy (eval_ret={best_eval_ret:.1f}) -> {save_path}")
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO for Phases 2-5 of the ATAL RL Challenge.")
    parser.add_argument("--phase", type=int, choices=[2, 3, 4, 5], default=2)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--action-mode", choices=["depth_1", "vertical_4", "3dof"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    train_policy(
        phase=args.phase,
        action_mode=args.action_mode,
        total_steps=args.steps,
        save_path=args.out,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
