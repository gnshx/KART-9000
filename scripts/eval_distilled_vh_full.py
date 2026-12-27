"""B5-HARD domain-shift transfer + 900s endurance + 4P FFA Finals for promoted `best_distilled_vh.pt`."""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_champs_b5_and_endurance import load_fac, run_paired_series
from scripts.eval_moc_and_ensemble import predict_ensemble
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    all3 = [m_vec, m_ffa, m_8p]
    w_vh = [0.50, 0.25, 0.25]

    print("[B5-HARD] Distilled_VH vs Guided+ARv2 (60 paired games/cell):")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        r = run_paired_series(
            lambda env, sa, seed, sw: (lambda o16: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, sa)))),
            lambda env, sb, seed, sw: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act,
            n_pairs=30, seed_base=130000, max_steps=450, shift=sh,
        )
        if sh == "nominal":
            nom = max(1e-6, r["combat_wr"]["mean"])
        r["shift"] = sh
        r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3)
        b5.append(r)
        print(f"  {sh:15s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    print("\n[ENDURANCE-900s] Distilled_VH vs VecPPO_v2_raw & Ensemble_VH & Guided+ARv2 (60 paired 60s games):")
    endurance = []
    for opp in ("Ensemble_VH", "VecPPO_v2_raw", "FFA_v2_raw", "8P_raw", "Guided+ARv2"):
        def make_pb(env, sb, seed, sw, o=opp):
            if o == "Ensemble_VH":
                return lambda o16: predict_ensemble(all3, w_vh, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "VecPPO_v2_raw":
                return lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "FFA_v2_raw":
                return lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "8P_raw":
                return lambda o16: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, sb)))
            return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act

        r = run_paired_series(
            lambda env, sa, seed, sw: (lambda o16: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, sa)))),
            make_pb,
            n_pairs=30, seed_base=140000, max_steps=900, shift="nominal",
        )
        r["matchup"] = f"Distilled_VH vs {opp} (900s)"
        endurance.append(r)
        print(f"  {r['matchup']:38s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']}")

    print("\n[B4-4P] 4-Player FFA Finals (100 rotated games):")
    l4 = ["Distilled_VH", "Ensemble_VH", "VecPPO_v2_raw", "FFA_v2_raw"]
    s4 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in l4}
    for s in range(25):
        seed = 120000 + s
        for rot in range(4):
            order = l4[rot:] + l4[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "Distilled_VH":
                    pols[i] = lambda o16, aid=i: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Ensemble_VH":
                    pols[i] = lambda o16, aid=i: predict_ensemble(all3, w_vh, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
                else:
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
            tr = {i: 0.0 for i in range(4)}; st = {i: 0 for i in range(4)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(4)})
                for i in range(4):
                    tr[i] += r[i]
                    if env.karts[i].alive and math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                        st[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(4), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]
                s4[nm]["wins"] += int(pl == 1); s4[nm]["rews"].append(tr[i]); s4[nm]["places"].append(pl)
                s4[nm]["elims"] += env.karts[i].eliminations; s4[nm]["deaths"] += env.karts[i].deaths; s4[nm]["stuck"].append(st[i] / 450)
    f4 = {k: {"win_rate": round(v["wins"] / 100, 4), "mean_placement": round(float(np.mean(v["places"])), 2), "avg_reward": round(float(np.mean(v["rews"])), 3), "elims": v["elims"], "deaths": v["deaths"], "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2)} for k, v in s4.items()}
    for k, r in f4.items():
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    out = Path("experiments/distilled_vh_b5_and_endurance.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "b5_vs_guided_arv2": b5, "endurance_900s": endurance, "ffa_4p_b4": f4}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
