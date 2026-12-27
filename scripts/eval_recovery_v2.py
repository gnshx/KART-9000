"""Evaluate V1 vs V2 recovery/avoidance controllers on OMEGA paired-seed B1/B3/B4 suite."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance import ObstacleAvoidanceWrapper
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci, load_alpha_policy
from scripts.run_guided_comparison import GuidedTacticBot


def make_policy(name: str, seed: int, eg, aid: int):
    alpha_v3 = load_alpha_policy(Path("models/kart_alpha_v3_bc.npz"))
    if name == "RandomBot":
        return RandomBot(seed=seed).act
    if name == "ExpertBot+RecV1":
        return StuckRecoveryWrapper(ExpertBot(seed=seed).act).act
    if name == "ExpertBot+RecV2":
        return StuckRecoveryV2Wrapper(ExpertBot(seed=seed).act).act
    if name == "Guided+RecV1":
        return StuckRecoveryWrapper(GuidedTacticBot().act).act
    if name == "Guided+RecV2":
        return StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
    if name == "Guided+ARv1":
        # Original (buggy) wrapper order preserved honestly for regression comparison
        return StuckRecoveryWrapper(ObstacleAvoidanceWrapper(GuidedTacticBot().act, eg, agent_id=aid).act).act
    if name == "Guided+ARv2":
        # Fixed order: AvoidV2 wraps RecV2 so even recovery respects obstacles & walls
        return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=aid).act
    if name == "Expert+ARv2":
        return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed).act).act, eg, agent_id=aid).act
    if name == "AlphaV3+RecV1":
        return StuckRecoveryWrapper(alpha_v3).act
    if name == "AlphaV3+RecV2":
        return StuckRecoveryV2Wrapper(alpha_v3).act
    if name == "AlphaV3+ARv2":
        return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(alpha_v3).act, eg, agent_id=aid).act
    raise ValueError(name)


def paired_duel_full(a: str, b: str, num_pairs: int = 50, max_steps: int = 450, base_seed: int = 2000) -> Dict[str, object]:
    rew_scores, cbt_scores, colls_a_l, colls_b_l, stuck_a_l = [], [], [], [], []
    elims_a = hits_a = deaths_a = elims_b = hits_b = 0
    for pid in range(num_pairs):
        seed = base_seed + pid
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e
            pa = make_policy(a, seed * 10 + swap, eg, sa)
            pb = make_policy(b, seed * 10 + 1 - swap, eg, sb)
            tr = {0: 0.0, 1: 0.0}
            st_a = 0
            for _ in range(max_steps):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive and math.hypot(ka.vx, ka.vy) < 1.0:
                    st_a += 1
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            elims_a += ka.eliminations; hits_a += ka.hits; deaths_a += ka.deaths
            elims_b += kb.eliminations; hits_b += kb.hits
            colls_a_l.append(ka.collisions); colls_b_l.append(kb.collisions)
            stuck_a_l.append(st_a / max_steps)
            rew_scores.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            # Combat score: elims -> hits -> pickups
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_scores.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))

    pr_rew = [0.5 * (rew_scores[2 * i] + rew_scores[2 * i + 1]) for i in range(num_pairs)]
    pr_cbt = [0.5 * (cbt_scores[2 * i] + cbt_scores[2 * i + 1]) for i in range(num_pairs)]
    return {
        "matchup": f"{a} vs {b}",
        "games": 2 * num_pairs,
        "reward_score_a": bootstrap_ci(pr_rew, seed=base_seed),
        "combat_score_a": bootstrap_ci(pr_cbt, seed=base_seed + 1),
        "elims": f"{elims_a}-{elims_b}",
        "hits": f"{hits_a}-{hits_b}",
        "deaths_a": deaths_a,
        "avg_colls_a": round(float(np.mean(colls_a_l)), 1),
        "avg_colls_b": round(float(np.mean(colls_b_l)), 1),
        "stuck_frac_a": round(float(np.mean(stuck_a_l)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    matchups = [
        ("Guided+RecV2", "Guided+RecV1"),
        ("Guided+ARv2", "Guided+ARv1"),
        ("Guided+ARv2", "RandomBot"),
        ("ExpertBot+RecV2", "ExpertBot+RecV1"),
        ("Expert+ARv2", "Guided+ARv2"),
        ("AlphaV3+RecV2", "AlphaV3+RecV1"),
        ("AlphaV3+ARv2", "AlphaV3+RecV1"),
    ]
    rows = []
    print(f"{'Matchup':32s} {'RewWR [CI95]':22s} {'CombatWR [CI95]':22s} {'Colls A/B':12s} {'StuckA':7s} {'Elims':7s}")
    print("-" * 108)
    for a, b in matchups:
        r = paired_duel_full(a, b, num_pairs=50, max_steps=450)
        rows.append(r)
        rw, cb = r["reward_score_a"], r["combat_score_a"]
        print(
            f"{r['matchup']:32s} "
            f"{rw['mean']*100:4.1f}% [{rw['ci95_low']*100:4.1f},{rw['ci95_high']*100:4.1f}]  "
            f"{cb['mean']*100:4.1f}% [{cb['ci95_low']*100:4.1f},{cb['ci95_high']*100:4.1f}]  "
            f"{r['avg_colls_a']:5.1f}/{r['avg_colls_b']:<5.1f}  "
            f"{r['stuck_frac_a']*100:5.1f}%  {r['elims']}"
        )

    out = Path("experiments/recovery_avoid_v2_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "matchups": rows}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
