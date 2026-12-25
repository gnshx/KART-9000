"""KART-ALPHA v4: Longer league self-play continuing from v3 BC weights."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import AggressiveBot, CollectorBot, ExpertBot, RandomBot
from agents.selfplay import KartAlphaEngine
from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment


def eval_vs(net, opponent, games: int = 20, max_steps: int = 200) -> dict:
    total_r = 0.0
    wins = 0
    elims = 0
    hits = 0
    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=1100 + g)
        obs = env.reset(seed=1100 + g)
        ep_r = [0.0, 0.0]
        while True:
            a0 = int(np.argmax(net.predict(obs[0])[0]))
            a1 = opponent.act(obs[1])
            obs, rewards, dones, _ = env.step({0: a0, 1: a1})
            ep_r[0] += rewards[0]
            ep_r[1] += rewards[1]
            if all(dones.values()):
                break
        total_r += ep_r[0]
        if ep_r[0] > ep_r[1]:
            wins += 1
        elims += env.karts[0].eliminations
        hits += env.karts[0].hits
    return {
        "opponent": opponent.name,
        "games": games,
        "win_rate": round(wins / games, 3),
        "avg_reward": round(total_r / games, 3),
        "elims": elims,
        "hits": hits,
    }


def main() -> None:
    games = 300
    engine = KartAlphaEngine(device="cpu", mcts_sims=6, seed=99)
    # Warm-start from v3 BC weights if present
    v3_path = Path("models/kart_alpha_v3_bc.npz")
    if v3_path.exists():
        w = np.load(v3_path)
        engine.net.W1, engine.net.b1 = w["W1"].copy(), w["b1"].copy()
        engine.net.Wp, engine.net.bp = w["Wp"].copy(), w["bp"].copy()
        engine.net.Wv, engine.net.bv = w["Wv"].copy(), w["bv"].copy()

    rng = np.random.default_rng(99)
    league = [ExpertBot(seed=1), AggressiveBot(seed=2), CollectorBot(seed=3), RandomBot(seed=4)]
    t0 = time.perf_counter()

    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=100, seed=500 + g)
        obs = env.reset(seed=500 + g)
        opp = league[g % len(league)]
        traj = []
        ep_r = 0.0
        while True:
            a0, pi0 = engine.mcts.search(env, 0)
            noise = rng.dirichlet(np.full(ACTION_SPACE_SIZE, 0.3)).astype(np.float32)
            pi_mix = 0.85 * pi0 + 0.15 * noise
            if rng.random() < 0.15:
                a0 = int(rng.choice(ACTION_SPACE_SIZE, p=pi_mix))
            a1 = opp.act(obs[1]) if g % 2 == 0 else engine.mcts.search(env, 1)[0]
            traj.append((obs[0], pi_mix))
            obs, rewards, dones, _ = env.step({0: a0, 1: a1})
            ep_r += rewards[0]
            if all(dones.values()):
                break
        tv = math.tanh(ep_r * 0.1)
        for ob, pi in traj:
            engine.net.train_step(ob, pi, tv, lr=0.0015)

    elapsed = time.perf_counter() - t0
    model_path = Path("models/kart_alpha_v4.npz")
    np.savez(model_path, W1=engine.net.W1, b1=engine.net.b1, Wp=engine.net.Wp, bp=engine.net.bp, Wv=engine.net.Wv, bv=engine.net.bv)

    evals = [
        eval_vs(engine.net, RandomBot(seed=10), games=20),
        eval_vs(engine.net, ExpertBot(seed=20), games=20),
    ]
    report = {"games": games, "elapsed_s": round(elapsed, 2), "model_path": str(model_path), "evaluations": evals}
    Path("experiments/local_alpha_v4_eval.json").write_text(json.dumps(report, indent=2))
    print(f"KART-ALPHA v4 done: {games} games in {elapsed:.2f}s")
    for e in evals:
        print(f"  vs {e['opponent']:10s}: win_rate={e['win_rate']:.1%} avg_rew={e['avg_reward']:.3f} elims={e['elims']} hits={e['hits']}")


if __name__ == "__main__":
    main()
