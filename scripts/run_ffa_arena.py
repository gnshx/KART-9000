"""4-player free-for-all (FFA) arena benchmark across KART-9000's best agents."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.selfplay import PolicyValueNet
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from environments.simulator_2d import KartEnvironment
from scripts.run_guided_comparison import GuidedTacticBot


def main() -> None:
    alpha = PolicyValueNet(seed=42, device="cpu")
    w = np.load("models/kart_alpha_v3_bc.npz")
    alpha.W1, alpha.b1 = w["W1"], w["b1"]
    alpha.Wp, alpha.bp = w["Wp"], w["bp"]
    alpha.Wv, alpha.bv = w["Wv"], w["bv"]
    alpha_fn = lambda o: int(np.argmax(alpha.predict(o)[0]))

    names = ["ExpertBot+Rec", "KartAlphaV3+Rec", "GuidedTactic+Rec", "RandomBot"]
    stats = {n: {"wins": 0, "reward": 0.0, "elims": 0, "hits": 0, "deaths": 0, "pickups": 0} for n in names}

    games = 30
    max_steps = 300
    for g in range(games):
        bots = [
            StuckRecoveryWrapper(ExpertBot(seed=100 + g).act).act,
            StuckRecoveryWrapper(alpha_fn).act,
            StuckRecoveryWrapper(GuidedTacticBot().act).act,
            RandomBot(seed=200 + g).act,
        ]
        env = KartEnvironment(num_agents=4, max_steps=max_steps, seed=4000 + g)
        obs = env.reset(seed=4000 + g)
        ep_r = [0.0] * 4
        while True:
            acts = {i: bots[i](obs[i]) for i in range(4)}
            obs, r, d, _ = env.step(acts)
            for i in range(4):
                ep_r[i] += r[i]
            if all(d.values()):
                break
        winner = int(np.argmax(ep_r))
        stats[names[winner]]["wins"] += 1
        for i, n in enumerate(names):
            k = env.karts[i]
            stats[n]["reward"] += ep_r[i]
            stats[n]["elims"] += k.eliminations
            stats[n]["hits"] += k.hits
            stats[n]["deaths"] += k.deaths
            stats[n]["pickups"] += k.pickups_collected

    rows = []
    for n in names:
        s = stats[n]
        rows.append({
            "agent": n,
            "wins": s["wins"],
            "win_rate": round(s["wins"] / games, 3),
            "avg_reward": round(s["reward"] / games, 3),
            "elims": s["elims"],
            "hits": s["hits"],
            "deaths": s["deaths"],
            "pickups": s["pickups"],
        })
    rows.sort(key=lambda x: (x["wins"], x["avg_reward"]), reverse=True)

    out = Path("experiments/ffa_4p_benchmark.json")
    out.write_text(json.dumps({"games": games, "max_steps": max_steps, "leaderboard": rows}, indent=2))

    print(f"{'Agent':18s} {'Wins':>5s} {'WinRate':>8s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>5s} {'Deaths':>7s} {'Pickups':>8s}")
    print("-" * 72)
    for r in rows:
        print(f"{r['agent']:18s} {r['wins']:5d} {r['win_rate']*100:7.1f}% {r['avg_reward']:8.3f} {r['elims']:6d} {r['hits']:5d} {r['deaths']:7d} {r['pickups']:8d}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
