"""Final all-bots round-robin Elo tournament with ObstacleAvoidance + StuckRecovery."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import AggressiveBot, CollectorBot, ExpertBot, RandomBot
from agents.selfplay import PolicyValueNet
from controllers.navigation.obstacle_avoidance import ObstacleAvoidanceWrapper
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from environments.simulator_2d import KartEnvironment
from evaluation.tournaments.elo import EloTracker
from scripts.run_guided_comparison import GuidedTacticBot


def load_alpha(path: str):
    net = PolicyValueNet(seed=42, device="cpu")
    w = np.load(path)
    net.W1, net.b1 = w["W1"], w["b1"]
    net.Wp, net.bp = w["Wp"], w["bp"]
    net.Wv, net.bv = w["Wv"], w["bv"]
    return lambda o: int(np.argmax(net.predict(o)[0]))


def main() -> None:
    t0 = time.perf_counter()
    alpha_v3 = load_alpha("models/kart_alpha_v3_bc.npz")
    alpha_ffa = load_alpha("models/kart_alpha_ffa.npz")
    alpha_v5 = load_alpha("models/kart_alpha_v5_ffa.npz")

    builders = {
        "GuidedTactic+AR": lambda e, aid: ObstacleAvoidanceWrapper(
            StuckRecoveryWrapper(GuidedTacticBot().act).act, lambda: e, agent_id=aid
        ).act,
        "ExpertBot+AR": lambda e, aid: ObstacleAvoidanceWrapper(
            StuckRecoveryWrapper(ExpertBot(seed=10 + aid).act).act, lambda: e, agent_id=aid
        ).act,
        "Aggressive+AR": lambda e, aid: ObstacleAvoidanceWrapper(
            StuckRecoveryWrapper(AggressiveBot(seed=20 + aid).act).act, lambda: e, agent_id=aid
        ).act,
        "Collector+AR": lambda e, aid: ObstacleAvoidanceWrapper(
            StuckRecoveryWrapper(CollectorBot(seed=30 + aid).act).act, lambda: e, agent_id=aid
        ).act,
        "KartAlphaV3+AR": lambda e, aid: ObstacleAvoidanceWrapper(
            StuckRecoveryWrapper(alpha_v3).act, lambda: e, agent_id=aid
        ).act,
        "KartAlphaFFA+AR": lambda e, aid: ObstacleAvoidanceWrapper(
            StuckRecoveryWrapper(alpha_ffa).act, lambda: e, agent_id=aid
        ).act,
        "KartAlphaV5+AR": lambda e, aid: ObstacleAvoidanceWrapper(
            StuckRecoveryWrapper(alpha_v5).act, lambda: e, agent_id=aid
        ).act,
        "RandomBot": lambda e, aid: RandomBot(seed=99 + aid).act,
    }

    names = list(builders.keys())
    elo = EloTracker(initial_rating=1000.0, k_factor=24.0)
    stats = {n: {"wins": 0, "losses": 0, "draws": 0, "elims": 0, "hits": 0, "rew": 0.0, "games": 0} for n in names}

    games_per_pair = 2
    match_idx = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            for g in range(games_per_pair):
                seed = 7000 + match_idx
                match_idx += 1
                env = KartEnvironment(num_agents=2, max_steps=250, seed=seed)
                obs = env.reset(seed=seed)
                fn_a = builders[a](env, 0)
                fn_b = builders[b](env, 1)
                ep = [0.0, 0.0]
                while True:
                    obs, r, d, _ = env.step({0: fn_a(obs[0]), 1: fn_b(obs[1])})
                    ep[0] += r[0]
                    ep[1] += r[1]
                    if all(d.values()):
                        break
                stats[a]["games"] += 1
                stats[b]["games"] += 1
                stats[a]["rew"] += ep[0]
                stats[b]["rew"] += ep[1]
                stats[a]["elims"] += env.karts[0].eliminations
                stats[b]["elims"] += env.karts[1].eliminations
                stats[a]["hits"] += env.karts[0].hits
                stats[b]["hits"] += env.karts[1].hits
                if ep[0] > ep[1]:
                    score_a = 1.0
                    stats[a]["wins"] += 1
                    stats[b]["losses"] += 1
                elif ep[1] > ep[0]:
                    score_a = 0.0
                    stats[b]["wins"] += 1
                    stats[a]["losses"] += 1
                else:
                    score_a = 0.5
                    stats[a]["draws"] += 1
                    stats[b]["draws"] += 1
                elo.update(a, b, score_a)

    rows = []
    for n in names:
        s = stats[n]
        rows.append({
            "agent": n,
            "elo": round(elo.get_rating(n), 2),
            "w_d_l": f"{s['wins']}-{s['draws']}-{s['losses']}",
            "win_rate": round(s["wins"] / max(1, s["games"]), 3),
            "avg_reward": round(s["rew"] / max(1, s["games"]), 3),
            "elims": s["elims"],
            "hits": s["hits"],
        })
    rows.sort(key=lambda x: x["elo"], reverse=True)

    elapsed = round(time.perf_counter() - t0, 2)
    out = Path("experiments/final_all_bots_leaderboard.json")
    out.write_text(json.dumps({"matches": match_idx, "elapsed_s": elapsed, "leaderboard": rows}, indent=2))

    print(f"Final All-Bots Tournament ({match_idx} matches in {elapsed}s) — +Avoidance+Recovery:")
    print(f"{'Rank':>4s}  {'Agent':18s} {'Elo':>8s} {'W-D-L':>8s} {'WinRate':>8s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>5s}")
    print("-" * 72)
    for idx, r in enumerate(rows, 1):
        print(f"{idx:4d}  {r['agent']:18s} {r['elo']:8.2f} {r['w_d_l']:>8s} {r['win_rate']*100:7.1f}% {r['avg_reward']:8.3f} {r['elims']:6d} {r['hits']:5d}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
