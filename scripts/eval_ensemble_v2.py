"""Test MoC_Ensemble (VecPPO_v2 in 1v1 + Ensemble_Eq in crowds) & Ensemble weight ablation + B5-HARD."""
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

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_moc_and_ensemble import load_fac, predict_ensemble
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    all3 = [m_vec, m_ffa, m_8p]

    w_eq = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    w_vh = [0.50, 0.25, 0.25]
    w_ff = [0.20, 0.40, 0.40]

    def make_moc_ens(env: KartEnvironment, aid: int):
        def act(o16: np.ndarray) -> int:
            x30 = featurize_ego(o16, compute_lidar_8(env, aid))
            alive_opps = sum(1 for k in env.karts if k.agent_id != aid and k.alive)
            if alive_opps <= 1:
                return predict_v2(m_vec, x30)
            return predict_ensemble(all3, w_eq, x30)
        return act

    # 1. 1v1 duels: Ensemble_VH (0.5/0.25/0.25) vs VecPPO_v2_raw, FFA_v2_raw, 8P_raw, Guided+ARv2
    print("[B3] Ensemble weight ablation (100 paired games, seeds 70000..70049):")
    duels = []
    for tag, w in [("Ensemble_VH", w_vh), ("Ensemble_FF", w_ff)]:
        for opp in ("VecPPO_v2_raw", "Ensemble_Eq", "Guided+ARv2"):
            rew_sc, cbt_sc, stuck_l = [], [], []
            ea = eb = 0
            for p in range(50):
                seed = 70000 + p
                for swap in (0, 1):
                    env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                    obs = env.reset(seed=seed)
                    sa, sb = (0, 1) if swap == 0 else (1, 0)
                    pa = lambda o16, ww=w: predict_ensemble(all3, ww, featurize_ego(o16, compute_lidar_8(env, sa)))
                    if opp == "VecPPO_v2_raw":
                        pb = lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
                    elif opp == "Ensemble_Eq":
                        pb = lambda o16: predict_ensemble(all3, w_eq, featurize_ego(o16, compute_lidar_8(env, sb)))
                    else:
                        pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
                    tr = {0: 0.0, 1: 0.0}; st = 0
                    for _ in range(450):
                        obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                        tr[0] += r[0]; tr[1] += r[1]
                        if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                            st += 1
                        if d[0]:
                            break
                    ka, kb = env.karts[sa], env.karts[sb]
                    ea += ka.eliminations; eb += kb.eliminations; stuck_l.append(st / 450)
                    rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                    ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                    tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                    cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
            pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(50)]
            pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(50)]
            row = {"matchup": f"{tag} vs {opp}", "games": 100, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
            duels.append(row)
            print(f"  {row['matchup']:30s} rew={row['reward_wr']['mean']*100:5.1f}% [{row['reward_wr']['ci95_low']*100:4.1f},{row['reward_wr']['ci95_high']*100:4.1f}] cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:7s} stuck={row['stuck_pct']:4.1f}%")

    # 2. 8-Player FFA Showdown: Ensemble_Eq vs Ensemble_VH vs Ensemble_FF vs MoC_Ensemble vs individuals
    print("\n[B4-8P] Ensemble Showdown 8P FFA (80 rotated games):")
    l8 = ["MoC_Ensemble", "Ensemble_Eq", "Ensemble_VH", "Ensemble_FF", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2"]
    s8 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in l8}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            order = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "MoC_Ensemble":
                    pols[i] = make_moc_ens(env, i)
                elif nm == "Ensemble_Eq":
                    pols[i] = lambda o16, aid=i: predict_ensemble(all3, w_eq, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Ensemble_VH":
                    pols[i] = lambda o16, aid=i: predict_ensemble(all3, w_vh, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Ensemble_FF":
                    pols[i] = lambda o16, aid=i: predict_ensemble(all3, w_ff, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "8P_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "FFA_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
                else:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=i).act
            tr = {i: 0.0 for i in range(8)}; st = {i: 0 for i in range(8)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(8)})
                for i in range(8):
                    tr[i] += r[i]
                    if env.karts[i].alive and math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                        st[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(8), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]
                s8[nm]["wins"] += int(pl == 1); s8[nm]["rews"].append(tr[i]); s8[nm]["places"].append(pl)
                s8[nm]["elims"] += env.karts[i].eliminations; s8[nm]["deaths"] += env.karts[i].deaths; s8[nm]["stuck"].append(st[i] / 450)
    f8 = {k: {"win_rate": round(v["wins"] / 80, 4), "mean_placement": round(float(np.mean(v["places"])), 2), "avg_reward": round(float(np.mean(v["rews"])), 3), "elims": v["elims"], "deaths": v["deaths"], "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2)} for k, v in s8.items()}
    for k, r in f8.items():
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    # 3. B5-HARD for Ensemble_Eq vs Guided+ARv2
    print("\n[B5-HARD] Ensemble_Eq domain-shift vs Guided+ARv2 (60 paired games/cell):")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = 0
        for p in range(30):
            seed = 130000 + p
            for swap in (0, 1):
                n_obs = 12 if sh == "dense_obstacles" else 6
                env = KartEnvironment(num_agents=2, num_obstacles=n_obs, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                if sh == "slippery_fast":
                    env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                pa = lambda o16: predict_ensemble(all3, w_eq, featurize_ego(o16, compute_lidar_8(env, sa)))
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
                dq = deque([2, 2], maxlen=2) if sh == "latency_2step" else None
                rng = np.random.default_rng(seed * 100 + swap)
                tr = {0: 0.0, 1: 0.0}; st = 0
                for _ in range(450):
                    oa = obs[sa]
                    if sh == "noisy_obs":
                        oa = np.clip(oa + rng.normal(0.0, 0.03, size=oa.shape).astype(np.float32), -2.0, 2.0)
                    aa = pa(oa)
                    if dq is not None:
                        dq.append(aa); aa = dq[0]
                    obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                    tr[0] += r[0]; tr[1] += r[1]
                    if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                        st += 1
                    if d[0]:
                        break
                ka, kb = env.karts[sa], env.karts[sb]
                ea += ka.eliminations; eb += kb.eliminations; stuck_l.append(st / 450)
                rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(30)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(30)]
        row = {"shift": sh, "games": 60, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
        if sh == "nominal":
            nom = max(1e-6, row["combat_wr"]["mean"])
        row["combat_retention"] = round(row["combat_wr"]["mean"] / nom, 3)
        b5.append(row)
        print(f"  {sh:15s} rew={row['reward_wr']['mean']*100:5.1f}% cbt={row['combat_wr']['mean']*100:5.1f}% ret={row['combat_retention']:.2f} E={row['elims']:7s} stuck={row['stuck_pct']:4.1f}%")

    out = Path("experiments/ensemble_v2_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "duels_b3": duels, "ffa_8p_b4": f8, "b5_ensemble_eq": b5}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
