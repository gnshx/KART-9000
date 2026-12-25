from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np

from agents.selfplay import KartAlphaEngine
from environments.simulator_2d import KartEnvironment


class TournamentAgent(Protocol):
    name: str

    def act(self, obs: np.ndarray) -> int: ...


class KartAlphaPolicy:
    """Adapter exposing a KartAlphaEngine policy net as a tournament agent."""

    name: str = "KartAlpha"

    def __init__(self, engine: Optional[KartAlphaEngine] = None, seed: int = 42, name: str = "KartAlpha") -> None:
        self.engine = engine if engine is not None else KartAlphaEngine(device="cpu", mcts_sims=8, seed=seed)
        self.name = name

    def act(self, obs: np.ndarray) -> int:
        probs, _ = self.engine.net.predict(obs)
        return int(np.argmax(probs))


@dataclass
class AgentStats:
    name: str
    rating: float = 1000.0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    games: int = 0
    eliminations: int = 0
    total_reward: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "elo": round(self.rating, 2),
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "games": self.games,
            "win_rate": round(self.wins / self.games, 4) if self.games else 0.0,
            "eliminations": self.eliminations,
            "avg_reward": round(self.total_reward / self.games, 3) if self.games else 0.0,
        }


class EloTracker:
    """Standard Elo rating system for head-to-head agent evaluation."""

    def __init__(self, initial_rating: float = 1000.0, k_factor: float = 32.0) -> None:
        self.initial_rating = float(initial_rating)
        self.k_factor = float(k_factor)
        self.ratings: Dict[str, float] = {}

    def get_rating(self, name: str) -> float:
        if name not in self.ratings:
            self.ratings[name] = self.initial_rating
        return self.ratings[name]

    @staticmethod
    def expected_score(rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    def update(self, player_a: str, player_b: str, score_a: float) -> tuple[float, float]:
        ra = self.get_rating(player_a)
        rb = self.get_rating(player_b)
        ea = self.expected_score(ra, rb)
        eb = 1.0 - ea
        new_ra = ra + self.k_factor * (score_a - ea)
        new_rb = rb + self.k_factor * ((1.0 - score_a) - eb)
        self.ratings[player_a] = new_ra
        self.ratings[player_b] = new_rb
        return new_ra, new_rb

    def standings(self) -> List[tuple[str, float]]:
        return sorted(self.ratings.items(), key=lambda kv: kv[1], reverse=True)


def run_match(
    agent_a: TournamentAgent,
    agent_b: TournamentAgent,
    max_steps: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a single deterministic 1v1 match in KartEnvironment."""
    env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=seed)
    obs = {0: env.observe(0), 1: env.observe(1)}
    ep_rewards = [0.0, 0.0]

    for _ in range(max_steps):
        actions = {
            0: int(agent_a.act(obs[0])),
            1: int(agent_b.act(obs[1])),
        }
        obs, rewards, dones, _ = env.step(actions)
        ep_rewards[0] += float(rewards[0])
        ep_rewards[1] += float(rewards[1])
        if all(dones.values()):
            break

    elims_a = int(env.karts[0].eliminations)
    elims_b = int(env.karts[1].eliminations)

    if elims_a > elims_b:
        score_a = 1.0
        winner = agent_a.name
    elif elims_b > elims_a:
        score_a = 0.0
        winner = agent_b.name
    elif ep_rewards[0] > ep_rewards[1] + 1e-6:
        score_a = 1.0
        winner = agent_a.name
    elif ep_rewards[1] > ep_rewards[0] + 1e-6:
        score_a = 0.0
        winner = agent_b.name
    else:
        score_a = 0.5
        winner = "draw"

    return {
        "agent_a": agent_a.name,
        "agent_b": agent_b.name,
        "seed": seed,
        "steps": env.step_count,
        "elims_a": elims_a,
        "elims_b": elims_b,
        "reward_a": round(ep_rewards[0], 3),
        "reward_b": round(ep_rewards[1], 3),
        "score_a": score_a,
        "winner": winner,
    }


def run_round_robin(
    agent_factories: Sequence[Callable[[int], TournamentAgent]],
    games_per_pair: int = 2,
    max_steps: int = 300,
    seed: int = 42,
    initial_rating: float = 1000.0,
    k_factor: float = 32.0,
) -> Dict[str, Any]:
    """Run a deterministic round-robin tournament and compute Elo standings."""
    tracker = EloTracker(initial_rating=initial_rating, k_factor=k_factor)
    stats: Dict[str, AgentStats] = {}
    matches: List[Dict[str, Any]] = []

    sample_agents = [factory(seed + i) for i, factory in enumerate(agent_factories)]
    for agent in sample_agents:
        tracker.get_rating(agent.name)
        stats[agent.name] = AgentStats(name=agent.name, rating=initial_rating)

    match_idx = 0
    n = len(agent_factories)
    for i in range(n):
        for j in range(i + 1, n):
            for g in range(games_per_pair):
                match_seed = seed + match_idx * 101
                match_idx += 1
                a = agent_factories[i](match_seed + 1)
                b = agent_factories[j](match_seed + 2)
                if g % 2 == 1:
                    a, b = b, a

                result = run_match(a, b, max_steps=max_steps, seed=match_seed)
                matches.append(result)

                sa = float(result["score_a"])
                ra, rb = tracker.update(a.name, b.name, sa)
                st_a = stats[a.name]
                st_b = stats[b.name]
                st_a.rating = ra
                st_b.rating = rb
                st_a.games += 1
                st_b.games += 1
                st_a.eliminations += int(result["elims_a"])
                st_b.eliminations += int(result["elims_b"])
                st_a.total_reward += float(result["reward_a"])
                st_b.total_reward += float(result["reward_b"])

                if sa == 1.0:
                    st_a.wins += 1
                    st_b.losses += 1
                elif sa == 0.0:
                    st_b.wins += 1
                    st_a.losses += 1
                else:
                    st_a.draws += 1
                    st_b.draws += 1

    ordered = sorted(stats.values(), key=lambda s: s.rating, reverse=True)
    return {
        "config": {
            "games_per_pair": games_per_pair,
            "max_steps": max_steps,
            "seed": seed,
            "initial_rating": initial_rating,
            "k_factor": k_factor,
            "num_agents": n,
            "num_matches": len(matches),
        },
        "standings": [s.to_dict() for s in ordered],
        "matches": matches,
    }
