"""Train KART-ALPHA directly in 4-player FFA arenas and benchmark vs top recovered agents."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.selfplay import KartAlphaEngine
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment
from scripts.run_guided_comparison import GuidedTacticBot


def train_ffa(episodes: int = 80, max_steps: int = 220) -> tuple[KartAlphaEngine, float]:
    engine = KartAlphaEngine(device="cpu", mcts_sims=4, seed=2026)
    w = np.load("models/kart_alpha_v3_bc.npz")
    engine.net.W1, engine.net.b1 = w["W1"].copy(), w["b1"].copy()
    engine.net.Wp, engine.net.bp = w["Wp"].copy(), w["bp"].copy()
    engine.net.Wv, engine.net.bv = w["Wv"].copy(), w["bv"].copy()

    t0 = time.perf_counter()
    for ep in range(episodes):
        env = KartEnvironment(num_agents=4, max_steps=max_steps, seed=5000 + ep)
        obs = env.reset(seed=5000 + ep)
        expert = StuckRecoveryWrapper(ExpertBot(seed=100 + ep).act)
        guided = StuckRecoveryWrapper(GuidedTacticBot().act)
        rand = RandomBot(seed=200 + ep)
        traj = []
        ep_r0 = 0.0
        for _ in range(max_steps):
            # Imitate/blend ExpertBot+Rec teacher in early episodes, shift to own policy later
            a_teacher = expert.act(obs[0])
            pi = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
            pi[a_teacher] = 1.0
            a0 = a_teacher if ep < episodes // 2 else int(np.argmax(engine.net.predict(obs[0])[0]))
            acts = {
                0: a0,
                1: expert.act(obs[1]),
                2: guided.act(obs[2]),
                3: rand.act(obs[3]),
            }
            traj.append((obs[0], pi))
            obs, r, d, _ = env.step(acts)
            ep_r0 += r[0]
            if all(d.values()):
                break
        tv = math.tanh(ep_r0 * 0.1)
        for ob, pi in traj:
            engine.net.train_step(ob, pi, tv, lr=0.002)

    elapsed = time.perf_counter() - t0
    out_model = Path("models/kart_alpha_ffa.npz")
    np.savez(
        out_model,
        W1=engine.net.W1, b1=engine.net.b1,
        Wp=engine.net.Wp, bp=engine.net.bp,
        Wv=engine.net.Wv, bv=engine.net.bv,
    )
    return engine, round(elapsed, 2)


def eval_ffa(alpha_net, games: int = 30, max_steps: int = 300) -> list[dict]:
    alpha_fn = lambda o: int(np.argmax(alpha_net.predict(o)[0]))
    names = ["ExpertBot+Rec", "KartAlphaFFA+Rec", "GuidedTactic+Rec", "RandomBot"]
    stats = {n: {"wins": 0, "reward": 0.0, "elims": 0, "hits": 0, "deaths": 0, "pickups": 0} for n in names}

    for g in range(games):
        bots = [
            StuckRecoveryWrapper(ExpertBot(seed=300 + g).act).act,
            StuckRecoveryWrapper(alpha_fn).act,
            StuckRecoveryWrapper(GuidedTacticBot().act).act,
            RandomBot(seed=400 + g).act,
        ]
        env = KartEnvironment(num_agents=4, max_steps=max_steps, seed=6000 + g)
        obs = env.reset(seed=6000 + g)
        ep_r = [0.0] * 4
        while True:
            obs, r, d, _ = env.step({i: bots[i](obs[i]) for i in range(4)})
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

    rows = [
        {
            "agent": n,
            "wins": stats[n]["wins"],
            "win_rate": round(stats[n]["wins"] / games, 3),
            "avg_reward": round(stats[n]["reward"] / games, 3),
            "elims": stats[n]["elims"],
            "hits": stats[n]["hits"],
            "deaths": stats[n]["deaths"],
            "pickups": stats[n]["pickups"],
        }
        for n in names
    ]
    rows.sort(key=lambda x: (x["wins"], x["avg_reward"]), reverse=True)
    return rows


def main() -> None:
    engine, train_s = train_ffa(episodes=80, max_steps=220)
    rows = eval_ffa(engine.net, games=30, max_steps=300)
    report = {"train_episodes": 80, "train_elapsed_s": train_s, "eval_games": 30, "leaderboard": rows}
    out = Path("experiments/ffa_4p_after_train.json")
    out.write_text(json.dumps(report, indent=2))

    print(f"KART-ALPHA FFA trained in {train_s}s -> 30-game 4P FFA Leaderboard:")
    print(f"{'Agent':18s} {'Wins':>5s} {'WinRate':>8s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>5s} {'Deaths':>7s}")
    print("-" * 64)
    for r in rows:
        print(f"{r['agent']:18s} {r['wins']:5d} {r['win_rate']*100:7.1f}% {r['avg_reward']:8.3f} {r['elims']:6d} {r['hits']:5d} {r['deaths']:7d}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
