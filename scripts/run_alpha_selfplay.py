"""Run KART-ALPHA (AlphaZero-style self-play engine)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.selfplay import KartAlphaEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="KART-ALPHA self-play runner")
    parser.add_argument("--games", type=int, default=2, help="Number of self-play games")
    parser.add_argument("--steps", type=int, default=60, help="Max steps per game")
    parser.add_argument("--mcts-sims", type=int, default=12, help="MCTS simulations per move")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "tpu"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    engine = KartAlphaEngine(device=args.device, mcts_sims=args.mcts_sims, seed=args.seed)
    print(f"KART-ALPHA started | device={engine.device} | games={args.games} | mcts_sims={args.mcts_sims}")

    for g in range(args.games):
        t0 = time.perf_counter()
        stats = engine.run_selfplay_game(max_steps=args.steps, num_agents=2, seed=args.seed + g)
        dt = time.perf_counter() - t0
        print(
            f"  Game {g + 1}/{args.games} ({dt:.2f}s) | steps={int(stats['steps'])} | "
            f"p_loss={stats['avg_policy_loss']:.4f} | v_loss={stats['avg_value_loss']:.4f} | "
            f"r0={stats['p0_reward']:.2f} r1={stats['p1_reward']:.2f}"
        )


if __name__ == "__main__":
    main()
