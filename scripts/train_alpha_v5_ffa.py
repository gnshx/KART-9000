"""Train and evaluate KART-ALPHA v5 in 4-player FFA using obstacle-aware teacher trajectories."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.baseline.bots import _steer_toward
from agents.selfplay import KartAlphaEngine
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment, encode_action
from scripts.run_guided_comparison import GuidedTacticBot


class ObstacleAwareTeacher:
    """Inline obstacle-avoidance + stuck-recovery wrapper around ExpertBot."""

    def __init__(self, seed: int, wall_margin: float = 0.12) -> None:
        self.base = StuckRecoveryWrapper(ExpertBot(seed=seed).act)
        self.wall_margin = wall_margin

    def act(self, obs: np.ndarray, env: KartEnvironment | None = None, agent_id: int = 0) -> int:
        x, y = float(obs[0]), float(obs[1])
        cos_h, sin_h = float(obs[4]), float(obs[5])

        # Avoid arena walls before heading straight into them
        if (
            (x < self.wall_margin and cos_h < -0.25)
            or (x > 1.0 - self.wall_margin and cos_h > 0.25)
            or (y < self.wall_margin and sin_h < -0.25)
            or (y > 1.0 - self.wall_margin and sin_h > 0.25)
        ):
            steer = _steer_toward(obs, 0.5 - x, 0.5 - y)
            return encode_action(steer, throttle=2, fire=0)

        # Avoid static obstacles directly ahead if exposed by the environment
        if env is not None and hasattr(env, "obstacles") and hasattr(env, "karts"):
            kart = env.karts[agent_id]
            for obj in env.obstacles:
                dx = obj.x - kart.x
                dy = obj.y - kart.y
                dist = math.hypot(dx, dy)
                if dist < obj.radius + 0.14 * max(env.arena_width, env.arena_height) and dist > 1e-6:
                    dot = (dx / dist) * cos_h + (dy / dist) * sin_h
                    if dot > 0.55:
                        # Steer perpendicular away from obstacle
                        cross = cos_h * dy - sin_h * dx
                        steer = 0 if cross >= 0.0 else 2
                        return encode_action(steer, throttle=2, fire=0)

        return self.base.act(obs)


def train_alpha_v5(episodes: int = 60, max_steps: int = 200) -> tuple[KartAlphaEngine, float]:
    engine = KartAlphaEngine(device="cpu", mcts_sims=4, seed=2026)
    w = np.load("models/kart_alpha_v3_bc.npz")
    engine.net.W1, engine.net.b1 = w["W1"].copy(), w["b1"].copy()
    engine.net.Wp, engine.net.bp = w["Wp"].copy(), w["bp"].copy()
    engine.net.Wv, engine.net.bv = w["Wv"].copy(), w["bv"].copy()

    t0 = time.perf_counter()
    for ep in range(episodes):
        env = KartEnvironment(num_agents=4, max_steps=max_steps, seed=7000 + ep)
        obs = env.reset(seed=7000 + ep)
        teacher = ObstacleAwareTeacher(seed=100 + ep)
        expert = StuckRecoveryWrapper(ExpertBot(seed=200 + ep).act)
        guided = StuckRecoveryWrapper(GuidedTacticBot().act)
        rand = RandomBot(seed=300 + ep)

        traj: list[tuple[np.ndarray, np.ndarray]] = []
        ep_r0 = 0.0
        for _ in range(max_steps):
            a_teacher = teacher.act(obs[0], env=env, agent_id=0)
            pi = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
            pi[a_teacher] = 1.0
            a0 = a_teacher if ep < (episodes * 2) // 3 else int(np.argmax(engine.net.predict(obs[0])[0]))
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
    out_model = Path("models/kart_alpha_v5_ffa.npz")
    np.savez(
        out_model,
        W1=engine.net.W1,
        b1=engine.net.b1,
        Wp=engine.net.Wp,
        bp=engine.net.bp,
        Wv=engine.net.Wv,
        bv=engine.net.bv,
    )
    return engine, round(elapsed, 2)


def eval_alpha_v5(alpha_net, games: int = 20, max_steps: int = 300) -> list[dict]:
    alpha_fn = lambda o: int(np.argmax(alpha_net.predict(o)[0]))
    names = ["ExpertBot+Rec", "KartAlphaV5+Rec", "GuidedTactic+Rec", "RandomBot"]
    stats = {
        n: {"wins": 0, "reward": 0.0, "elims": 0, "hits": 0, "deaths": 0, "pickups": 0}
        for n in names
    }

    for g in range(games):
        bots = [
            StuckRecoveryWrapper(ExpertBot(seed=400 + g).act).act,
            StuckRecoveryWrapper(alpha_fn).act,
            StuckRecoveryWrapper(GuidedTacticBot().act).act,
            RandomBot(seed=500 + g).act,
        ]
        env = KartEnvironment(num_agents=4, max_steps=max_steps, seed=8000 + g)
        obs = env.reset(seed=8000 + g)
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
    engine, train_s = train_alpha_v5(episodes=60, max_steps=200)
    rows = eval_alpha_v5(engine.net, games=20, max_steps=300)
    report = {
        "train_episodes": 60,
        "train_elapsed_s": train_s,
        "eval_games": 20,
        "model": "models/kart_alpha_v5_ffa.npz",
        "leaderboard": rows,
    }
    out = Path("experiments/alpha_v5_ffa_eval.json")
    out.write_text(json.dumps(report, indent=2))

    print(f"KART-ALPHA v5 FFA trained in {train_s}s -> 20-game 4P FFA Leaderboard:")
    print(f"{'Agent':18s} {'Wins':>5s} {'WinRate':>8s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>5s} {'Deaths':>7s} {'Pickups':>8s}")
    print("-" * 72)
    for r in rows:
        print(
            f"{r['agent']:18s} {r['wins']:5d} {r['win_rate']*100:7.1f}% "
            f"{r['avg_reward']:8.3f} {r['elims']:6d} {r['hits']:5d} {r['deaths']:7d} {r['pickups']:8d}"
        )
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
