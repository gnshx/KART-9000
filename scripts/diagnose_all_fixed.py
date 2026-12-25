"""Benchmark StuckRecoveryWrapper across ALL bot, agent, and ML/RL families."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import AggressiveBot, CollectorBot, ExpertBot, WanderBot
from agents.fusion.router import FusionRouter
from agents.instruction.tactical_planner import rule_based_tactical_planner
from agents.selfplay import PolicyValueNet
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from scripts.diagnose_frames import analyze_agent


def main() -> None:
    expert = ExpertBot(seed=1)
    aggressive = AggressiveBot(seed=2)
    collector = CollectorBot(seed=3)
    wander = WanderBot(seed=4)
    alpha = PolicyValueNet(seed=42, device="cpu")
    w = np.load("models/kart_alpha_v3_bc.npz")
    alpha.W1, alpha.b1 = w["W1"], w["b1"]
    alpha.Wp, alpha.bp = w["Wp"], w["bp"]
    alpha.Wv, alpha.bv = w["Wv"], w["bv"]
    alpha_fn = lambda o: int(np.argmax(alpha.predict(o)[0]))

    def tactic_fn(o):
        inst = rule_based_tactical_planner(o)
        return collector.act(o) if inst.skill == "COLLECT" else expert.act(o)

    router = FusionRouter(champion_fn=alpha_fn, recovery_fn=lambda o: 0, confidence_threshold=0.4)

    families = [
        ("ExpertBot", expert.act),
        ("AggressiveBot", aggressive.act),
        ("CollectorBot", collector.act),
        ("WanderBot", wander.act),
        ("KartTactic", tactic_fn),
        ("KartAlphaV3", alpha_fn),
        ("KartFusion", lambda o: router.select_action(o, confidence=1.0).action),
    ]

    results = []
    print(f"{'Agent':15s} {'Stuck(raw->fix)':>16s} {'Coll(raw->fix)':>15s} {'Hits(fix)':>10s} {'Elims(fix)':>11s}")
    print("-" * 71)
    for name, fn in families:
        raw = analyze_agent(name, fn)
        fixed = analyze_agent(name + "+Recovery", StuckRecoveryWrapper(fn).act)
        results.append({"agent": name, "raw": raw, "fixed": fixed})
        print(
            f"{name:15s} "
            f"{raw['stuck_frames']:6d} -> {fixed['stuck_frames']:<6d} "
            f"{raw['collision_frames']:5d} -> {fixed['collision_frames']:<6d} "
            f"{fixed['hits']:10d} {fixed['elims']:11d}"
        )

    out = Path("experiments/recovery_fix_all_agents.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
