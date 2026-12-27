#!/usr/bin/env python3
"""Self-contained PyTorch CUDA PPO training script for KART-9000 (Kaggle GPU).

Includes:
- Lightweight 2D KartArena environment (16-dim observation, 18 discrete actions)
- PyTorch ActorCritic MLP (hidden=256)
- On-policy PPO update loop (GAE, clip=0.2, Adam)
- Saves `kart_ppo_metrics.json` and `kart_ppo_model.pt`
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class KartArena2D:
    """Self-contained 2D arena simulator matching KART-9000 PPO interface."""

    OBS_DIM = 16
    ACTION_DIM = 18  # 3 throttle x 3 steer x 2 fire

    def __init__(self, max_steps: int = 300, seed: int = 42) -> None:
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.arena_size = 100.0
        self.reset()

    def _random_pos(self) -> np.ndarray:
        return self.rng.uniform(10.0, self.arena_size - 10.0, size=2).astype(np.float32)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.pos = self._random_pos()
        self.vel = np.zeros(2, dtype=np.float32)
        self.heading = float(self.rng.uniform(-math.pi, math.pi))
        self.hp = 1.0
        self.ammo = 1.0

        self.opp_pos = self._random_pos()
        self.opp_vel = np.zeros(2, dtype=np.float32)
        self.opp_heading = float(self.rng.uniform(-math.pi, math.pi))
        self.opp_hp = 1.0

        self.pickup_pos = self._random_pos()
        return self._get_obs()

    @staticmethod
    def _decode_action(action: int) -> Tuple[float, float, bool]:
        throttle_idx = (action // 6) % 3
        steer_idx = (action // 2) % 3
        fire = bool(action % 2)
        throttle = (-1.0, 0.0, 1.0)[throttle_idx]
        steer = (-1.0, 0.0, 1.0)[steer_idx]
        return throttle, steer, fire

    def _get_obs(self) -> np.ndarray:
        s = self.arena_size
        rel_opp = (self.opp_pos - self.pos) / s
        rel_pick = (self.pickup_pos - self.pos) / s
        dist_opp = float(np.linalg.norm(rel_opp))
        dist_pick = float(np.linalg.norm(rel_pick))
        obs = np.array(
            [
                self.pos[0] / s,
                self.pos[1] / s,
                math.cos(self.heading),
                math.sin(self.heading),
                self.vel[0] / 10.0,
                self.vel[1] / 10.0,
                self.hp,
                self.ammo,
                rel_opp[0],
                rel_opp[1],
                dist_opp,
                self.opp_hp,
                rel_pick[0],
                rel_pick[1],
                dist_pick,
                1.0 - (self.step_count / max(1, self.max_steps)),
            ],
            dtype=np.float32,
        )
        return obs

    def _move_entity(
        self, pos: np.ndarray, vel: np.ndarray, heading: float, throttle: float, steer: float
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        heading += steer * 0.18
        speed = float(np.linalg.norm(vel)) * 0.92 + throttle * 0.85
        speed = max(-3.0, min(6.0, speed))
        vel = np.array([math.cos(heading) * speed, math.sin(heading) * speed], dtype=np.float32)
        pos = np.clip(pos + vel, 2.0, self.arena_size - 2.0)
        return pos, vel, heading

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        self.step_count += 1
        throttle, steer, fire = self._decode_action(action)
        self.pos, self.vel, self.heading = self._move_entity(
            self.pos, self.vel, self.heading, throttle, steer
        )

        # Simple wandering/chasing opponent
        to_agent = self.pos - self.opp_pos
        target_angle = math.atan2(float(to_agent[1]), float(to_agent[0]))
        angle_diff = (target_angle - self.opp_heading + math.pi) % (2.0 * math.pi) - math.pi
        opp_steer = float(np.clip(angle_diff / 0.5, -1.0, 1.0))
        opp_throttle = 0.8 if float(np.linalg.norm(to_agent)) > 18.0 else 0.2
        self.opp_pos, self.opp_vel, self.opp_heading = self._move_entity(
            self.opp_pos, self.opp_vel, self.opp_heading, opp_throttle, opp_steer
        )

        reward = -0.005
        hit = 0.0
        elim = 0.0
        pickup = 0.0

        # Distance shaping towards opponent
        dist_opp = float(np.linalg.norm(self.opp_pos - self.pos))
        if dist_opp < 35.0:
            reward += 0.01

        # Pickup check
        if float(np.linalg.norm(self.pickup_pos - self.pos)) < 6.0:
            self.ammo = min(1.0, self.ammo + 0.5)
            self.hp = min(1.0, self.hp + 0.2)
            self.pickup_pos = self._random_pos()
            reward += 0.5
            pickup = 1.0

        # Firing check (cone alignment + range)
        if fire and self.ammo >= 0.2:
            self.ammo = max(0.0, self.ammo - 0.2)
            if dist_opp < 40.0:
                aim_angle = math.atan2(
                    float(self.opp_pos[1] - self.pos[1]),
                    float(self.opp_pos[0] - self.pos[0]),
                )
                aim_err = abs((aim_angle - self.heading + math.pi) % (2.0 * math.pi) - math.pi)
                if aim_err < 0.35:
                    self.opp_hp -= 0.34
                    reward += 1.5
                    hit = 1.0
                    if self.opp_hp <= 0.0:
                        reward += 5.0
                        elim = 1.0
                        self.opp_pos = self._random_pos()
                        self.opp_hp = 1.0

        # Opponent close-range damage
        if dist_opp < 6.0:
            self.hp -= 0.05
            reward -= 0.25

        done = bool(self.hp <= 0.0 or self.step_count >= self.max_steps)
        info = {"hit": hit, "elim": elim, "pickup": pickup}
        return self._get_obs(), float(reward), done, info


class ActorCritic(nn.Module):
    """Shared-trunk Actor-Critic MLP (hidden=256)."""

    def __init__(self, obs_dim: int = 16, action_dim: int = 18, hidden_size: int = 256) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, action_dim)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        return self.actor(features), self.critic(features).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


@dataclass
class TrainConfig:
    total_steps: int = 10485760
    rollout_steps: int = 1024
    update_epochs: int = 4
    batch_size: int = 128
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_size: int = 256
    seed: int = 42


def compute_gae(
    rewards: List[float],
    dones: List[float],
    values: List[float],
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_non_terminal = 1.0 - dones[t]
        nv = next_value if t == n - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def main() -> int:
    cfg = TrainConfig()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[kart_ppo_gpu] Using device={device} (total_steps={cfg.total_steps})")

    env = KartArena2D(max_steps=300, seed=cfg.seed)
    model = ActorCritic(
        obs_dim=env.OBS_DIM,
        action_dim=env.ACTION_DIM,
        hidden_size=cfg.hidden_size,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    obs = env.reset(seed=cfg.seed)
    ep_reward = 0.0
    ep_rewards: List[float] = []
    history: List[Dict[str, float]] = []
    steps_done = 0
    iteration = 0
    t0 = time.perf_counter()

    while steps_done < cfg.total_steps:
        iteration += 1
        b_obs: List[np.ndarray] = []
        b_actions: List[int] = []
        b_logprobs: List[float] = []
        b_rewards: List[float] = []
        b_dones: List[float] = []
        b_values: List[float] = []
        hits = 0.0
        elims = 0.0
        pickups = 0.0

        for _ in range(cfg.rollout_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(obs_t)
            act_int = int(action.item())
            next_obs, reward, done, info = env.step(act_int)

            b_obs.append(obs)
            b_actions.append(act_int)
            b_logprobs.append(float(log_prob.item()))
            b_rewards.append(reward)
            b_dones.append(float(done))
            b_values.append(float(value.item()))

            hits += info["hit"]
            elims += info["elim"]
            pickups += info["pickup"]
            ep_reward += reward
            steps_done += 1

            if done:
                ep_rewards.append(ep_reward)
                ep_reward = 0.0
                obs = env.reset()
            else:
                obs = next_obs

        with torch.no_grad():
            next_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            _, next_value_t = model(next_obs_t)
            next_value = float(next_value_t.item())

        advantages_np, returns_np = compute_gae(
            b_rewards, b_dones, b_values, next_value, cfg.gamma, cfg.gae_lambda
        )

        obs_tensor = torch.as_tensor(np.asarray(b_obs), dtype=torch.float32, device=device)
        actions_tensor = torch.as_tensor(b_actions, dtype=torch.long, device=device)
        old_logprobs_tensor = torch.as_tensor(b_logprobs, dtype=torch.float32, device=device)
        adv_tensor = torch.as_tensor(advantages_np, dtype=torch.float32, device=device)
        ret_tensor = torch.as_tensor(returns_np, dtype=torch.float32, device=device)
        if adv_tensor.numel() > 1:
            adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)

        n = cfg.rollout_steps
        p_losses: List[float] = []
        v_losses: List[float] = []
        entropies: List[float] = []

        for _ in range(cfg.update_epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, cfg.batch_size):
                mb = perm[start : start + cfg.batch_size]
                _, new_logprob, entropy, new_value = model.get_action_and_value(
                    obs_tensor[mb], actions_tensor[mb]
                )
                ratio = (new_logprob - old_logprobs_tensor[mb]).exp()
                mb_adv = adv_tensor[mb]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((new_value - ret_tensor[mb]) ** 2).mean()
                ent = entropy.mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                entropies.append(float(ent.item()))

        recent_ep = float(np.mean(ep_rewards[-10:])) if ep_rewards else 0.0
        entry = {
            "iteration": iteration,
            "steps": steps_done,
            "mean_ep_reward_10": round(recent_ep, 4),
            "policy_loss": round(float(np.mean(p_losses)), 5),
            "value_loss": round(float(np.mean(v_losses)), 5),
            "entropy": round(float(np.mean(entropies)), 5),
            "hits": int(hits),
            "elims": int(elims),
            "pickups": int(pickups),
        }
        history.append(entry)
        if iteration % 8 == 0 or steps_done >= cfg.total_steps:
            print(
                f"[kart_ppo_gpu] iter={iteration:02d} steps={steps_done} "
                f"ep_rew={entry['mean_ep_reward_10']:.2f} "
                f"p_loss={entry['policy_loss']:.4f} v_loss={entry['value_loss']:.4f} "
                f"ent={entry['entropy']:.3f} hits={entry['hits']} elims={entry['elims']}"
            )

    elapsed = time.perf_counter() - t0
    out_dir = Path(".")
    model_path = out_dir / "kart_ppo_model.pt"
    metrics_path = out_dir / "kart_ppo_metrics.json"

    torch.save(
        {
            "config": cfg.__dict__,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        model_path,
    )
    metrics_payload = {
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "elapsed_seconds": round(elapsed, 3),
        "total_steps": steps_done,
        "episodes_completed": len(ep_rewards),
        "final_mean_ep_reward_10": round(float(np.mean(ep_rewards[-10:])) if ep_rewards else 0.0, 4),
        "config": cfg.__dict__,
        "history": history,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[kart_ppo_gpu] Saved {model_path} and {metrics_path} in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
