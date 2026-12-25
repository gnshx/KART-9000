"""Smoke test for KART-9000 2D simulator and baseline bots."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import AggressiveBot, CollectorBot, ExpertBot, RandomBot, WanderBot
from environments.simulator_2d import KartEnvironment


def main() -> None:
    env = KartEnvironment(num_agents=4, max_steps=600, seed=42)
    bots = [
        ExpertBot(seed=1),
        AggressiveBot(seed=2),
        CollectorBot(seed=3),
        RandomBot(seed=4),
    ]
    obs = env.reset(seed=42)
    t0 = time.perf_counter()
    steps = 0
    while True:
        actions = {i: bots[i].act(obs[i]) for i in range(len(bots))}
        obs, rewards, dones, _ = env.step(actions)
        steps += 1
        if all(dones.values()):
            break
    elapsed = time.perf_counter() - t0
    sps = steps / max(1e-6, elapsed)
    metrics = env.get_metrics()

    print(f"KART-9000 smoke test OK: {steps} steps in {elapsed:.3f}s ({sps:.0f} steps/s)")
    for k in metrics["karts"]:
        aid = k["agent_id"]
        print(
            f"  Agent {aid} ({bots[aid].name:13s}): "
            f"score={k['score']} elims={k['eliminations']} hits={k['hits']} "
            f"pickups={k['pickups']} collisions={k['collisions']}"
        )


if __name__ == "__main__":
    main()
