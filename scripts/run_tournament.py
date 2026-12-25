"""Run a deterministic round-robin Elo tournament across baseline bots and KART-ALPHA."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import AggressiveBot, CollectorBot, ExpertBot, RandomBot, WanderBot
from agents.selfplay import KartAlphaEngine
from evaluation.tournaments import KartAlphaPolicy, TournamentAgent, run_round_robin


def build_agent_factories(seed: int) -> List[Callable[[int], TournamentAgent]]:
    alpha_engine = KartAlphaEngine(device="cpu", mcts_sims=8, seed=seed)
    return [
        lambda s: ExpertBot(seed=s),
        lambda s: AggressiveBot(seed=s),
        lambda s: CollectorBot(seed=s),
        lambda s: WanderBot(seed=s),
        lambda s: RandomBot(seed=s),
        lambda s: KartAlphaPolicy(engine=alpha_engine, name="KartAlpha"),
    ]


def print_elo_table(standings: list[dict]) -> None:
    header = f"{'Rank':<5} {'Agent':<15} {'Elo':>8} {'W':>4} {'D':>4} {'L':>4} {'WinRate':>8} {'Elims':>6} {'AvgRew':>8}"
    print(header)
    print("-" * len(header))
    for rank, row in enumerate(standings, start=1):
        print(
            f"{rank:<5} {row['name']:<15} {row['elo']:>8.2f} {row['wins']:>4} {row['draws']:>4} "
            f"{row['losses']:>4} {row['win_rate']:>8.2%} {row['eliminations']:>6} {row['avg_reward']:>8.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="KART-9000 round-robin Elo tournament")
    parser.add_argument("--games-per-pair", type=int, default=2, help="Matches per unordered pair")
    parser.add_argument("--max-steps", type=int, default=300, help="Max steps per match")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    parser.add_argument("--k-factor", type=float, default=32.0, help="Elo K-factor")
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/baseline_tournament.json",
        help="Path to save tournament JSON results",
    )
    args = parser.parse_args()

    factories = build_agent_factories(seed=args.seed)
    results = run_round_robin(
        factories,
        games_per_pair=args.games_per_pair,
        max_steps=args.max_steps,
        seed=args.seed,
        k_factor=args.k_factor,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print_elo_table(results["standings"])
    print(f"\nSaved {results['config']['num_matches']} matches to {out_path}")


if __name__ == "__main__":
    main()
