"""Run a deterministic cross-agent benchmark across KART-9000 modules."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import AggressiveBot, CollectorBot, ExpertBot, RandomBot, WanderBot
from agents.fusion.router import FusionRouter
from agents.instruction.tactical_planner import rule_based_tactical_planner
from agents.selfplay import PolicyValueNet
from agents.world_model.mpc_planner import AnalyticalMPCPlanner
from environments.simulator_2d import KartEnvironment


def eval_pair(agent_name: str, act_fn, opponent_fn, games: int = 4, max_steps: int = 180) -> dict:
    total_r = 0.0
    total_elims = 0
    total_hits = 0
    t0 = time.perf_counter()
    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=100 + g)
        obs = env.reset(seed=100 + g)
        while True:
            acts = {0: act_fn(env, obs[0]), 1: opponent_fn(obs[1])}
            obs, rewards, dones, _ = env.step(acts)
            total_r += rewards[0]
            if all(dones.values()):
                break
        total_elims += env.karts[0].eliminations
        total_hits += env.karts[0].hits
    dt = time.perf_counter() - t0
    return {
        "agent": agent_name,
        "games": games,
        "avg_reward": round(total_r / games, 3),
        "elims": total_elims,
        "hits": total_hits,
        "elapsed_s": round(dt, 3),
    }


def main() -> None:
    opp = RandomBot(seed=999)
    expert = ExpertBot(seed=1)
    aggressive = AggressiveBot(seed=2)
    collector = CollectorBot(seed=3)
    wander = WanderBot(seed=4)
    alpha_net = PolicyValueNet(seed=42, device="cpu")
    mpc = AnalyticalMPCPlanner(horizon=2, candidate_actions=(2, 5, 8, 14, 15))
    router = FusionRouter(
        champion_fn=lambda o: expert.act(o),
        recovery_fn=lambda o: 0,
        confidence_threshold=0.4,
    )

    def tactic_act(env, o):
        inst = rule_based_tactical_planner(o)
        return collector.act(o) if inst.skill == "COLLECT" else expert.act(o)

    agents = [
        ("ExpertBot", lambda e, o: expert.act(o)),
        ("AggressiveBot", lambda e, o: aggressive.act(o)),
        ("CollectorBot", lambda e, o: collector.act(o)),
        ("WanderBot", lambda e, o: wander.act(o)),
        ("KartAlpha(untrained)", lambda e, o: int(alpha_net.predict(o)[0].argmax())),
        ("KartTactic", tactic_act),
        ("KartDream(MPC)", lambda e, o: mpc.plan(e, 0)[0]),
        ("KartFusion", lambda e, o: router.select_action(o, confidence=1.0).action),
    ]

    results = [eval_pair(name, fn, opp.act) for name, fn in agents]
    out_path = Path("experiments/full_eval_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"opponent": "RandomBot", "results": results}, indent=2))

    print(f"{'Agent':22s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>6s} {'Time(s)':>8s}")
    print("-" * 54)
    for r in results:
        print(f"{r['agent']:22s} {r['avg_reward']:8.3f} {r['elims']:6d} {r['hits']:6d} {r['elapsed_s']:8.3f}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
