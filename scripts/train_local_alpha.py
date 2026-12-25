"""Train KART-ALPHA locally via self-play, save weights, and evaluate vs baselines."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.selfplay import KartAlphaEngine
from environments.simulator_2d import KartEnvironment


def eval_vs(net, opponent, games: int = 10, max_steps: int = 200) -> dict:
    total_r = 0.0
    wins = 0
    elims = 0
    hits = 0
    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=500 + g)
        obs = env.reset(seed=500 + g)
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
    games = 100
    engine = KartAlphaEngine(device="cpu", mcts_sims=6, seed=42)
    t0 = time.perf_counter()
    history = []
    for g in range(games):
        stats = engine.run_selfplay_game(max_steps=60, num_agents=2, seed=42 + g)
        history.append({"game": g + 1, "p_loss": round(stats["avg_policy_loss"], 4), "v_loss": round(stats["avg_value_loss"], 4)})
    elapsed = time.perf_counter() - t0

    # Save trained weights
    model_path = Path("models/kart_alpha_local.npz")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        model_path,
        W1=engine.net.W1,
        b1=engine.net.b1,
        Wp=engine.net.Wp,
        bp=engine.net.bp,
        Wv=engine.net.Wv,
        bv=engine.net.bv,
    )

    evals = [
        eval_vs(engine.net, RandomBot(seed=10), games=10),
        eval_vs(engine.net, ExpertBot(seed=20), games=10),
    ]
    report = {
        "games": games,
        "elapsed_s": round(elapsed, 2),
        "first_p_loss": history[0]["p_loss"],
        "last_p_loss": history[-1]["p_loss"],
        "first_v_loss": history[0]["v_loss"],
        "last_v_loss": history[-1]["v_loss"],
        "model_path": str(model_path),
        "evaluations": evals,
    }
    out_path = Path("experiments/local_alpha_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print(f"KART-ALPHA local training done: {games} games in {elapsed:.2f}s")
    print(f"  p_loss: {report['first_p_loss']} -> {report['last_p_loss']}")
    print(f"  v_loss: {report['first_v_loss']} -> {report['last_v_loss']}")
    print(f"  Saved weights: {model_path}")
    for e in evals:
        print(f"  vs {e['opponent']:10s}: win_rate={e['win_rate']:.1%} avg_rew={e['avg_reward']:.3f} elims={e['elims']} hits={e['hits']}")


if __name__ == "__main__":
    main()
