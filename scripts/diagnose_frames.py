"""Frame-by-frame gameplay bug detector for KART-9000."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.selfplay import PolicyValueNet
from environments.simulator_2d import KartEnvironment, decode_action


def analyze_agent(name: str, act_fn, max_steps: int = 200, seed: int = 42) -> dict:
    env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=seed)
    obs = env.reset(seed=seed)
    opp = RandomBot(seed=99)

    stuck_frames = 0
    wasted_shots = 0
    wall_hits = 0
    prev_pos = (env.karts[0].x, env.karts[0].y)
    prev_col = env.karts[0].collisions

    for _ in range(max_steps):
        a0 = act_fn(obs[0])
        steer, throttle, fire = decode_action(a0)
        opp_dist = float(obs[0][11])
        if fire == 1 and env.karts[0].ammo > 0 and env.karts[0].fire_cooldown <= 0.0 and opp_dist > 0.5:
            wasted_shots += 1
        obs, rewards, dones, _ = env.step({0: a0, 1: opp.act(obs[1])})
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
        "wasted_long_shots": wasted_shots,
        "collision_frames": wall_hits,
        "elims": env.karts[0].eliminations,
        "hits": env.karts[0].hits,
        "pickups": env.karts[0].pickups_collected,
    }


def main() -> None:
    expert = ExpertBot(seed=1)
    alpha = PolicyValueNet(seed=42, device="cpu")
    w = np.load("models/kart_alpha_v3_bc.npz")
    alpha.W1, alpha.b1 = w["W1"], w["b1"]
    alpha.Wp, alpha.bp = w["Wp"], w["bp"]
    alpha.Wv, alpha.bv = w["Wv"], w["bv"]

    reports = [
        analyze_agent("ExpertBot", expert.act),
        analyze_agent("KartAlphaV3", lambda o: int(np.argmax(alpha.predict(o)[0]))),
    ]
    out = Path("experiments/frame_diagnostics.json")
    out.write_text(json.dumps(reports, indent=2))
    print(f"{'Agent':14s} {'Stuck':>6s} {'Wasted':>7s} {'Collide':>8s} {'Elims':>6s} {'Hits':>5s} {'Pickups':>8s}")
    print("-" * 62)
    for r in reports:
        print(f"{r['agent']:14s} {r['stuck_frames']:6d} {r['wasted_long_shots']:7d} {r['collision_frames']:8d} {r['elims']:6d} {r['hits']:5d} {r['pickups']:8d}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
