"""Benchmark raw vs +Recovery vs +Avoidance+Recovery across bots and KartAlphaV3."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.selfplay import PolicyValueNet
from controllers.navigation.obstacle_avoidance import ObstacleAvoidanceWrapper
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from environments.simulator_2d import KartEnvironment, decode_action
from scripts.run_guided_comparison import GuidedTacticBot


def evaluate_agent(
    name: str,
    make_fn,
    max_steps: int = 200,
    seed: int = 42,
) -> dict:
    env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=seed)
    obs = env.reset(seed=seed)
    opp = RandomBot(seed=99)
    act_fn = make_fn(lambda: env)

    stuck_frames = 0
    wall_hits = 0
    prev_pos = (env.karts[0].x, env.karts[0].y)
    prev_col = env.karts[0].collisions

    for _ in range(max_steps):
        a0 = act_fn(obs[0])
        decode_action(a0)
        obs, _, dones, _ = env.step({0: a0, 1: opp.act(obs[1])})
        k = env.karts[0]
        moved = math.hypot(k.x - prev_pos[0], k.y - prev_pos[1])
        if k.alive and moved < 0.05:
            stuck_frames += 1
        if k.collisions > prev_col:
            wall_hits += 1
        prev_pos = (k.x, k.y)
        prev_col = k.collisions
        if all(dones.values()):
            break

    return {
        "agent": name,
        "steps": env.step_count,
        "stuck_frames": stuck_frames,
        "collision_frames": wall_hits,
        "hits": env.karts[0].hits,
        "elims": env.karts[0].eliminations,
        "pickups": env.karts[0].pickups_collected,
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

    agents = [
        ("ExpertBot", expert.act),
        ("GuidedTacticBot", guided.act),
        ("KartAlphaV3", alpha_fn),
    ]

    results = []
    header = f"{'Agent':16s} {'Mode':22s} {'Stuck':>6s} {'Coll':>6s} {'Hits':>6s} {'Elims':>6s}"
    print(header)
    print("-" * len(header))

    for name, fn in agents:
        raw = evaluate_agent(name, lambda _eg, f=fn: f)
        rec = evaluate_agent(name + "+Recovery", lambda _eg, f=fn: StuckRecoveryWrapper(f).act)
        avoid_rec = evaluate_agent(
            name + "+Avoidance+Recovery",
            lambda eg, f=fn: StuckRecoveryWrapper(
                ObstacleAvoidanceWrapper(f, eg, avoid_dist=12.0, lookahead_angle=1.1).act
            ).act,
        )
        results.append(
            {
                "agent": name,
                "raw": raw,
                "recovery": rec,
                "avoidance_recovery": avoid_rec,
            }
        )
        for mode, r in (
            ("raw", raw),
            ("+Recovery", rec),
            ("+Avoidance+Recovery", avoid_rec),
        ):
            print(
                f"{name:16s} {mode:22s} "
                f"{r['stuck_frames']:6d} {r['collision_frames']:6d} "
                f"{r['hits']:6d} {r['elims']:6d}"
            )

    out = Path("experiments/obstacle_avoidance_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
