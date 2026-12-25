"""KART-IMITATOR + KART-ALPHA v3: Behavioral cloning warm-start then league self-play."""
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
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=900 + g)
        obs = env.reset(seed=900 + g)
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
    t0 = time.perf_counter()
    engine = KartAlphaEngine(device="cpu", mcts_sims=4, seed=7)
    expert = ExpertBot(seed=1)
    opp_pool = [AggressiveBot(seed=2), RandomBot(seed=3), ExpertBot(seed=4)]

    # Stage 1: Behavioral Cloning warm-start from ExpertBot demonstrations
    bc_losses = []
    for ep in range(40):
        env = KartEnvironment(num_agents=2, max_steps=120, seed=100 + ep)
        obs = env.reset(seed=100 + ep)
        opp = opp_pool[ep % len(opp_pool)]
        while True:
            a_exp = expert.act(obs[0])
            pi = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
            pi[a_exp] = 1.0
            a1 = opp.act(obs[1])
            pl, _ = engine.net.train_step(obs[0], pi, 0.0, lr=0.01)
            bc_losses.append(pl)
            obs, _, dones, _ = env.step({0: a_exp, 1: a1})
            if all(dones.values()):
                break

    bc_eval = [
        eval_vs(engine.net, RandomBot(seed=10), games=10),
        eval_vs(engine.net, ExpertBot(seed=20), games=10),
    ]

    # Stage 2: League self-play fine-tuning (v3)
    rng = np.random.default_rng(7)
    for g in range(60):
        env = KartEnvironment(num_agents=2, max_steps=80, seed=300 + g)
        obs = env.reset(seed=300 + g)
        opp = opp_pool[g % len(opp_pool)]
        traj = []
        ep_r = 0.0
        while True:
            a0, pi0 = engine.mcts.search(env, 0)
            noise = rng.dirichlet(np.full(ACTION_SPACE_SIZE, 0.3)).astype(np.float32)
            pi_mix = 0.8 * pi0 + 0.2 * noise
            a1 = opp.act(obs[1]) if g % 2 == 0 else engine.mcts.search(env, 1)[0]
            traj.append((obs[0], pi_mix))
            obs, rewards, dones, _ = env.step({0: a0, 1: a1})
            ep_r += rewards[0]
            if all(dones.values()):
                break
        tv = math.tanh(ep_r * 0.1)
        for ob, pi in traj:
            engine.net.train_step(ob, pi, tv, lr=0.002)

    elapsed = time.perf_counter() - t0
    model_path = Path("models/kart_alpha_v3_bc.npz")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(model_path, W1=engine.net.W1, b1=engine.net.b1, Wp=engine.net.Wp, bp=engine.net.bp, Wv=engine.net.Wv, bv=engine.net.bv)

    v3_eval = [
        eval_vs(engine.net, RandomBot(seed=10), games=10),
        eval_vs(engine.net, ExpertBot(seed=20), games=10),
    ]
    report = {
        "elapsed_s": round(elapsed, 2),
        "bc_first_loss": round(float(bc_losses[0]), 4),
        "bc_last_loss": round(float(bc_losses[-1]), 4),
        "bc_eval": bc_eval,
        "v3_eval": v3_eval,
        "model_path": str(model_path),
    }
    out = Path("experiments/local_alpha_v3_bc_eval.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"KART-IMITATOR + ALPHA v3 done in {elapsed:.2f}s | bc_loss: {report['bc_first_loss']} -> {report['bc_last_loss']}")
    print("  After BC warm-start:")
    for e in bc_eval:
        print(f"    vs {e['opponent']:10s}: win_rate={e['win_rate']:.1%} avg_rew={e['avg_reward']:.3f} elims={e['elims']} hits={e['hits']}")
    print("  After v3 league self-play:")
    for e in v3_eval:
        print(f"    vs {e['opponent']:10s}: win_rate={e['win_rate']:.1%} avg_rew={e['avg_reward']:.3f} elims={e['elims']} hits={e['hits']}")


if __name__ == "__main__":
    main()
