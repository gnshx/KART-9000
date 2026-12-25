#!/usr/bin/env python3
"""CLI entrypoint for KART-9000 PPO training (Days 10-12 / Kaggle GPU track)."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

# Ensure repository root is importable when invoked as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.reinforcement.ppo_agent import PPOAgent, PPOConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the KART-9000 PPO agent.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "agents" / "ppo.yaml",
        help="Path to PPO YAML config file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda", "tpu"),
        default="auto",
        help="Compute device to use (auto|cpu|cuda|tpu).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=256,
        help="Number of training steps to run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    config = PPOConfig.from_yaml(args.config) if args.config.exists() else PPOConfig()
    config.device = args.device

    try:
        agent = PPOAgent(config)
    except ImportError as exc:
        print(f"[train_ppo] Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"[train_ppo] Initialized PPOAgent on device={agent.device} "
        f"(lr={config.lr}, gamma={config.gamma}, gae_lambda={config.gae_lambda}, "
        f"clip_range={config.clip_range}, hidden_size={config.hidden_size}, "
        f"steps={args.steps}, seed={args.seed})"
    )

    # Lightweight synthetic rollout loop for smoke verification when no env is bound.
    obs = [0.0] * config.obs_dim
    for step in range(1, args.steps + 1):
        action, log_prob, value = agent.select_action(obs)
        next_obs = [random.uniform(-1.0, 1.0) for _ in range(config.obs_dim)]
        reward = -abs(sum(next_obs)) / max(config.obs_dim, 1)
        done = step % 64 == 0
        agent.store_transition(obs, action, log_prob, reward, done, value)
        obs = [0.0] * config.obs_dim if done else next_obs

        if len(agent.buffer) >= min(config.rollout_steps, args.steps):
            metrics = agent.update(next_value=0.0)
            print(
                f"[train_ppo] step={step}/{args.steps} "
                f"policy_loss={metrics['policy_loss']:.4f} "
                f"value_loss={metrics['value_loss']:.4f} "
                f"entropy={metrics['entropy']:.4f}"
            )

    if len(agent.buffer) > 0:
        metrics = agent.update(next_value=0.0)
        print(
            f"[train_ppo] final update "
            f"policy_loss={metrics['policy_loss']:.4f} "
            f"value_loss={metrics['value_loss']:.4f} "
            f"entropy={metrics['entropy']:.4f}"
        )

    print("[train_ppo] Training run completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
