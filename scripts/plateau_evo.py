from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.baseline.bots import ExpertBot, RandomBot, _steer_toward
from agents.evolutionary.map_elites import MAPElitesArchive
from environments.simulator_2d import KartEnvironment, encode_action

GENOME_BOUNDS: Dict[str, Tuple[float, float]] = {
    "fire_range": (0.25, 0.95),
    "pickup_dist_thresh": (0.20, 0.95),
    "ammo_thresh": (0.05, 0.65),
    "hp_thresh": (0.15, 0.85),
}


class ParameterizedGuidedBot:
    """GuidedTacticBot/ExpertBot parameterized by evolvable thresholds."""

    def __init__(self, genome: Dict[str, float]) -> None:
        self.genome = genome

    def act(self, obs: np.ndarray) -> int:
        hp, ammo = float(obs[6]), float(obs[7])
        opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
        pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])

        if (ammo < self.genome["ammo_thresh"] or hp < self.genome["hp_thresh"]) and pk_dist < self.genome["pickup_dist_thresh"]:
            steer = _steer_toward(obs, pk_dx, pk_dy)
            return encode_action(steer, throttle=2, fire=0)

        if opp_dist < 0.99:
            steer = _steer_toward(obs, opp_dx, opp_dy)
            fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < self.genome["fire_range"]) else 0
            throttle = 2 if opp_dist > 0.18 else 1
            return encode_action(steer, throttle=throttle, fire=fire)

        return encode_action(_steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1])), 2, 0)


def sample_genome(rng: np.random.Generator) -> Dict[str, float]:
    return {
        k: float(rng.uniform(lo, hi))
        for k, (lo, hi) in GENOME_BOUNDS.items()
    }


def mutate_genome(parent: Dict[str, float], rng: np.random.Generator, scale: float = 0.12) -> Dict[str, float]:
    child: Dict[str, float] = {}
    for k, (lo, hi) in GENOME_BOUNDS.items():
        sigma = (hi - lo) * scale
        val = float(parent[k] + rng.normal(0.0, sigma))
        child[k] = float(np.clip(val, lo, hi))
    return child


def evaluate_genome(
    genome: Dict[str, float],
    seeds: List[int],
    max_steps: int = 240,
) -> Tuple[float, Tuple[float, float], Dict[str, float]]:
    bot = ParameterizedGuidedBot(genome)
    total_reward = 0.0
    total_hits = 0
    total_elims = 0
    total_pickups = 0
    total_deaths = 0

    for seed in seeds:
        env = KartEnvironment(num_agents=4, max_steps=max_steps, seed=seed)
        obs = env.reset(seed=seed)
        opponents = {
            1: ExpertBot(seed=seed * 10 + 1),
            2: RandomBot(seed=seed * 10 + 2),
            3: RandomBot(seed=seed * 10 + 3),
        }
        done = False
        ep_reward = 0.0
        while not done:
            actions = {0: bot.act(obs[0])}
            for aid, opp in opponents.items():
                actions[aid] = opp.act(obs[aid])
            obs, rewards, dones, _ = env.step(actions)
            ep_reward += float(rewards[0])
            done = bool(dones[0])

        k = env.karts[0]
        total_reward += ep_reward
        total_hits += k.hits
        total_elims += k.eliminations
        total_pickups += k.pickups_collected
        total_deaths += k.deaths

    n = max(1, len(seeds))
    fitness = total_reward / n
    aggression = min(1.0, (total_hits + 2.0 * total_elims) / (n * 6.0))
    pickup_rate = min(1.0, total_pickups / (n * 4.0))
    stats = {
        "avg_reward": fitness,
        "hits": total_hits,
        "eliminations": total_elims,
        "pickups": total_pickups,
        "deaths": total_deaths,
    }
    return fitness, (aggression, pickup_rate), stats


def main() -> None:
    rng = np.random.default_rng(42)
    archive = MAPElitesArchive(bins=(5, 5))
    eval_seeds = [100, 101, 102, 103, 104, 105]
    max_generations = 8
    patience = 2
    init_pop_size = 12
    children_per_gen = 8

    best_fitness = float("-inf")
    plateau_count = 0
    stop_reason = f"max_generations ({max_generations})"
    history: List[Dict[str, object]] = []

    t_start = time.perf_counter()
    for gen in range(max_generations):
        t_gen = time.perf_counter()
        if gen == 0:
            candidates = [
                {
                    "fire_range": 0.60,
                    "pickup_dist_thresh": 0.90,
                    "ammo_thresh": 0.18,
                    "hp_thresh": 0.45,
                }
            ]
            candidates.extend(sample_genome(rng) for _ in range(init_pop_size - 1))
        else:
            elites = list(archive.cells.values())
            candidates = []
            for _ in range(children_per_gen):
                parent = elites[int(rng.integers(0, len(elites)))].genome
                candidates.append(mutate_genome(parent, rng))

        added = 0
        for genome in candidates:
            fitness, behavior, _ = evaluate_genome(genome, eval_seeds)
            if archive.add(behavior, fitness, genome):
                added += 1

        best = archive.best()
        assert best is not None
        improved = best.fitness > best_fitness + 1e-6
        if improved:
            best_fitness = best.fitness
            plateau_count = 0
        else:
            plateau_count += 1

        elapsed_gen = time.perf_counter() - t_gen
        row = {
            "generation": gen,
            "candidates": len(candidates),
            "archive_updates": added,
            "archive_size": len(archive.cells),
            "coverage": round(archive.coverage(), 4),
            "best_fitness": round(best.fitness, 4),
            "best_descriptor": list(best.descriptor),
            "best_genome": {k: round(v, 4) for k, v in best.genome.items()},
            "improved": improved,
            "plateau_count": plateau_count,
            "elapsed_s": round(elapsed_gen, 3),
        }
        history.append(row)
        print(
            f"Gen {gen}: best={row['best_fitness']:.4f} "
            f"cov={row['coverage']:.2%} ({row['archive_size']}/{archive.bins[0]*archive.bins[1]}) "
            f"improved={improved} plateau={plateau_count} ({elapsed_gen:.2f}s)"
        )

        if plateau_count >= patience:
            stop_reason = f"plateau ({patience} consecutive generations without improvement)"
            break

    best_entry = archive.best()
    assert best_entry is not None
    result = {
        "best_genome": {k: round(v, 4) for k, v in best_entry.genome.items()},
        "best_fitness": round(best_entry.fitness, 4),
        "best_descriptor": list(best_entry.descriptor),
        "archive_coverage": round(archive.coverage(), 4),
        "archive_size": len(archive.cells),
        "total_cells": archive.bins[0] * archive.bins[1],
        "generations_run": len(history),
        "stop_reason": stop_reason,
        "total_elapsed_s": round(time.perf_counter() - t_start, 3),
        "eval_seeds": eval_seeds,
        "generations": history,
    }

    out_path = ROOT / "experiments" / "evo_plateau_loop.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
