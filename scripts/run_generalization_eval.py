"""Evaluate generalization of all best KART-9000 agents under unseen randomized physics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.adaptive.domain_randomizer import DomainRandomizer
from agents.baseline import ExpertBot, RandomBot
from agents.selfplay import PolicyValueNet
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from environments.simulator_2d import KartEnvironment
from scripts.run_guided_comparison import GuidedTacticBot


def eval_under_randomization(name: str, make_fn, opponent_fn, games: int = 20, max_steps: int = 200) -> dict:
    dr = DomainRandomizer(seed=3000)
    wins, losses, draws = 0, 0, 0
    total_r, total_elims, total_hits = 0.0, 0, 0

    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=3000 + g)
        dr.apply(env)
        obs = env.reset(seed=3000 + g)
        fn = make_fn()
        ep = [0.0, 0.0]
        while True:
            obs, r, d, _ = env.step({0: fn(obs[0]), 1: opponent_fn(obs[1])})
            ep[0] += r[0]
            ep[1] += r[1]
            if all(d.values()):
                break
        total_r += ep[0]
        total_elims += env.karts[0].eliminations
        total_hits += env.karts[0].hits
        if ep[0] > ep[1]:
            wins += 1
        elif ep[1] > ep[0]:
            losses += 1
        else:
            draws += 1

    return {
        "agent": name,
        "games": games,
        "win_rate": round(wins / games, 3),
        "w_d_l": f"{wins}-{draws}-{losses}",
        "avg_reward": round(total_r / games, 3),
        "elims": total_elims,
        "hits": total_hits,
    }


def main() -> None:
    expert = ExpertBot(seed=1)
    guided = GuidedTacticBot()
    alpha = PolicyValueNet(seed=42, device="cpu")
    w = np.load("models/kart_alpha_v3_bc.npz")
    alpha.W1, alpha.b1 = w["W1"], w["b1"]
    alpha.Wp, alpha.bp = w["Wp"], w["bp"]
    alpha.Wv, alpha.bv = w["Wv"], w["bv"]
    alpha_fn = lambda o: int(np.argmax(alpha.predict(o)[0]))

    candidates = [
        ("ExpertBot", lambda: expert.act),
        ("ExpertBot+Rec", lambda: StuckRecoveryWrapper(expert.act).act),
        ("GuidedTacticBot", lambda: guided.act),
        ("GuidedTactic+Rec", lambda: StuckRecoveryWrapper(guided.act).act),
        ("KartAlphaV3", lambda: alpha_fn),
        ("KartAlphaV3+Rec", lambda: StuckRecoveryWrapper(alpha_fn).act),
    ]

    results = [eval_under_randomization(name, fn, expert.act, games=20) for name, fn in candidates]
    out = Path("experiments/generalization_eval.json")
    out.write_text(json.dumps({"opponent": "ExpertBot", "domain_randomized": True, "results": results}, indent=2))

    print(f"{'Agent':18s} {'WinRate':>8s} {'W-D-L':>8s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>6s}")
    print("-" * 60)
    for r in results:
        print(f"{r['agent']:18s} {r['win_rate']*100:7.1f}% {r['w_d_l']:>8s} {r['avg_reward']:8.3f} {r['elims']:6d} {r['hits']:6d}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
