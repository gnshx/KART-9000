"""Grand Championship: FFA_v2_raw (30-dim factored, 4P-trained) vs VecPPO_v2_raw (30-dim factored, 2P-trained)."""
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
from scripts.eval_dagger_b5_and_8p import load_dagger
from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic, predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    cf = torch.load(Path("experiments/kaggle_vec_ppo_ffa_v2/vec_ppo_ffa_v2/best_vec_ppo_v2.pt"), map_location="cpu", weights_only=False)
    m_ffav2 = FactoredActorCritic(obs_dim=30, hidden=512)
    m_ffav2.load_state_dict(cf["state_dict"])
    m_ffav2.eval()

    cv = torch.load(Path("models/checkpoints/best_vec_ppo_v2.pt"), map_location="cpu", weights_only=False)
    m_vecv2 = FactoredActorCritic(obs_dim=30, hidden=512)
    m_vecv2.load_state_dict(cv["state_dict"])
    m_vecv2.eval()

    dagger = load_dagger(Path("models/dagger_lidar30_r2.npz"))
    print(f"[GRAND-CHAMP] FFA_v2 train={cf.get('metrics', {})}")

    # 1. Locked-test paired duels (100 games each, seeds 70000..70049)
    print("\n[B3] Locked-test paired duels (100 games/matchup, FFA_v2_raw):")
    duels = []
    for opp in ("VecPPO_v2_raw", "Guided+ARv2", "Expert+ARv2", "DAggerR2", "RandomBot"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = ha = hb = 0
        for p in range(50):
            seed = 70000 + p
            for swap in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                eg = lambda e=env: e
                pa = lambda o16: predict_v2(m_ffav2, featurize_ego(o16, compute_lidar_8(env, sa)))
                if opp == "VecPPO_v2_raw":
                    pb = lambda o16: predict_v2(m_vecv2, featurize_ego(o16, compute_lidar_8(env, sb)))
                elif opp == "Guided+ARv2":
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
                elif opp == "Expert+ARv2":
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, eg, agent_id=sb).act
                elif opp == "DAggerR2":
                    pb = StuckRecoveryV2Wrapper(lambda o16: dagger.predict(featurize_ego(o16, compute_lidar_8(env, sb)))).act
                else:
                    pb = RandomBot(seed=seed * 10 + sb).act
                tr = {0: 0.0, 1: 0.0}; st = 0
                for _ in range(450):
                    obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                    tr[0] += r[0]; tr[1] += r[1]
                    if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                        st += 1
                    if d[0]:
                        break
                ka, kb = env.karts[sa], env.karts[sb]
                ea += ka.eliminations; eb += kb.eliminations; ha += ka.hits; hb += kb.hits; stuck_l.append(st / 450)
                rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(50)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(50)]
        row = {"matchup": f"FFA_v2_raw vs {opp}", "games": 100, "reward_wr": bootstrap_ci(pr_r, seed=70000), "combat_wr": bootstrap_ci(pr_c, seed=70001), "elims": f"{ea}-{eb}", "hits": f"{ha}-{hb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
        duels.append(row)
        rw, cb = row["reward_wr"], row["combat_wr"]
        print(f"  {row['matchup']:30s} rew={rw['mean']*100:5.1f}% [{rw['ci95_low']*100:4.1f},{rw['ci95_high']*100:4.1f}] cbt={cb['mean']*100:5.1f}% [{cb['ci95_low']*100:4.1f},{cb['ci95_high']*100:4.1f}] E={row['elims']:7s} stuck={row['stuck_pct']:4.1f}%")

    # 2. 4P FFA Grand Showdown (100 rotated games)
    print("\n[B4-4P] 4-Player FFA (100 rotated games):")
    l4 = ["FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2", "Expert+ARv2"]
    s4 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in l4}
    for s in range(25):
        seed = 110000 + s
        for rot in range(4):
            order = l4[rot:] + l4[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "FFA_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffav2, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_vecv2, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                else:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + i).act).act, eg, agent_id=i).act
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
    ffa4_out = {}
    for k, d in s4.items():
        ffa4_out[k] = {"win_rate": round(d["wins"] / 100, 4), "mean_placement": round(float(np.mean(d["places"])), 2), "avg_reward": round(float(np.mean(d["rews"])), 3), "elims": d["elims"], "deaths": d["deaths"], "stuck_pct": round(float(np.mean(d["stuck"])) * 100, 2)}
        print(f"  {k:15s} WR={ffa4_out[k]['win_rate']*100:5.1f}% pl={ffa4_out[k]['mean_placement']:.2f} rew={ffa4_out[k]['avg_reward']:+6.2f} E={d['elims']:3d} D={d['deaths']:3d} stuck={ffa4_out[k]['stuck_pct']:4.1f}%")

    # 3. 8P FFA Grand Showdown (80 rotated games)
    print("\n[B4-8P] 8-Player FFA (80 rotated games):")
    l8 = ["FFA_v2_raw", "VecPPO_v2_raw", "DAggerR2", "Guided+ARv2", "Expert+ARv2", "Guided+RecV2", "RandomBot", "RandomBot"]
    k8 = ["FFA_v2_raw", "VecPPO_v2_raw", "DAggerR2", "Guided+ARv2", "Expert+ARv2", "Guided+RecV2", "RandomBot_avg"]
    s8 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in k8}
    for s in range(10):
        seed = 115000 + s
        for rot in range(8):
            order = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "FFA_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffav2, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_vecv2, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "DAggerR2":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: dagger.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                elif nm == "Expert+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 20 + i).act).act, eg, agent_id=i).act
                elif nm == "Guided+RecV2":
                    pols[i] = StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
                else:
                    pols[i] = RandomBot(seed=seed * 20 + i).act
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
                k = "RandomBot_avg" if nm == "RandomBot" else nm
                s8[k]["wins"] += int(pl == 1); s8[k]["rews"].append(tr[i]); s8[k]["places"].append(pl)
                s8[k]["elims"] += env.karts[i].eliminations; s8[k]["deaths"] += env.karts[i].deaths; s8[k]["stuck"].append(st[i] / 450)
    ffa8_out = {}
    for k, d in s8.items():
        g = len(d["rews"])
        ffa8_out[k] = {"slots": g, "win_rate": round(d["wins"] / g, 4), "mean_placement": round(float(np.mean(d["places"])), 2), "avg_reward": round(float(np.mean(d["rews"])), 3), "elims": d["elims"], "elims_per_slot": round(d["elims"] / g, 2), "deaths": d["deaths"], "stuck_pct": round(float(np.mean(d["stuck"])) * 100, 2)}
        print(f"  {k:15s} WR={ffa8_out[k]['win_rate']*100:5.1f}% pl={ffa8_out[k]['mean_placement']:.2f} rew={ffa8_out[k]['avg_reward']:+6.2f} E/g={ffa8_out[k]['elims_per_slot']:.2f} ({d['elims']}/{d['deaths']} E/D) stuck={ffa8_out[k]['stuck_pct']:4.1f}%")

    out = Path("experiments/grand_champ_ffa_v2_vs_vec_v2.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "ffa_v2_train": cf.get("metrics", {}), "duels": duels, "ffa_4p": ffa4_out, "ffa_8p": ffa8_out}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
