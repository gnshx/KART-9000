"""KART-ALPHA v2: Self-play + league opponent mix to reduce policy collapse."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import AggressiveBot, ExpertBot, RandomBot
from agents.selfplay import KartAlphaEngine
from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment


def eval_vs(net, opponent, games: int = 10, max_steps: int = 200) -> dict:
    total_r = 0.0
    wins = 0
    elims = 0
    hits = 0
    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=700 + g)
        obs = env.reset(seed=700 + g)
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
    rng = np.random.default_rng(123)
    games = 120
    engine = KartAlphaEngine(device="cpu", mcts_sims=6, seed=123)
    league = [ExpertBot(seed=1), AggressiveBot(seed=2), RandomBot(seed=3)]
    t0 = time.perf_counter()

    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=60, seed=200 + g)
        obs = env.reset(seed=200 + g)
        traj = []
        ep_r = [0.0, 0.0]
        use_league = (g % 2 == 1)
        opp = league[g % len(league)]
        while True:
            a0, pi0 = engine.mcts.search(env, 0)
            # Mix small Dirichlet-like exploration noise into target policy
            noise = rng.dirichlet(np.full(ACTION_SPACE_SIZE, 0.3)).astype(np.float32)
            pi_noisy = 0.75 * pi0 + 0.25 * noise
            if rng.random() < 0.2:
                a0 = int(rng.choice(ACTION_SPACE_SIZE, p=pi_noisy))
            if use_league:
                a1 = opp.act(obs[1])
            else:
                a1, _ = engine.mcts.search(env, 1)
            traj.append((obs[0], pi_noisy, 0))
            obs, rewards, dones, _ = env.step({0: a0, 1: a1})
            ep_r[0] += rewards[0]
            ep_r[1] += rewards[1]
            if all(dones.values()):
                break
        target_v = math.tanh(ep_r[0] * 0.1)
        for ob, pi, _ in traj:
            engine.net.train_step(ob, pi, target_v, lr=0.003)

    elapsed = time.perf_counter() - t0
    model_path = Path("models/kart_alpha_v2.npz")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(model_path, W1=engine.net.W1, b1=engine.net.b1, Wp=engine.net.Wp, bp=engine.net.bp, Wv=engine.net.Wv, bv=engine.net.bv)

    evals = [
        eval_vs(engine.net, RandomBot(seed=10), games=10),
        eval_vs(engine.net, ExpertBot(seed=20), games=10),
    ]
    report = {
        "games": games,
        "elapsed_s": round(elapsed, 2),
        "league_mix": True,
        "dirichlet_noise": 0.25,
        "model_path": str(model_path),
        "evaluations": evals,
    }
    out_path = Path("experiments/local_alpha_v2_eval.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(f"KART-ALPHA v2 done: {games} games in {elapsed:.2f}s")
    for e in evals:
        print(f"  vs {e['opponent']:10s}: win_rate={e['win_rate']:.1%} avg_rew={e['avg_reward']:.3f} elims={e['elims']} hits={e['hits']}")


if __name__ == "__main__":
    main()
