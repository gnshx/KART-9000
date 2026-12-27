"""Benchmark VecPPO v2 (`best_vec_ppo_v2.pt`) on:
  1. 8-Player FFA (80 rotated games, OMEGA B4-8P) vs DAggerR2, Guided+ARv2, Expert+ARv2, Guided+RecV2, Random
  2. Long-horizon 900-step (60s) duels (60 paired games) vs Guided+ARv2 & Expert+ARv2
  3. Real-time CPU inference latency (p50 / p95 / p99 ms per decision — OMEGA target <= 50ms)
"""
from __future__ import annotations

import json
import math
import sys
import time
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
    ckpt_p = Path("models/checkpoints/best_vec_ppo_v2.pt")
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model = FactoredActorCritic(obs_dim=int(ckpt.get("obs_dim", 30)), hidden=int(ckpt.get("hidden", 512)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    dagger = load_dagger(Path("models/dagger_lidar30_r2.npz"))

    # 1. Inference latency benchmark (1,000 live calls including lidar + featurize + torch forward)
    env_lat = KartEnvironment(num_agents=8, num_obstacles=6, max_steps=100, seed=42)
    obs_lat = env_lat.reset(seed=42)
    lats_ms = []
    # Warmup
    for _ in range(20):
        _ = predict_v2(model, featurize_ego(obs_lat[0], compute_lidar_8(env_lat, 0)))
    for _ in range(1000):
        t_s = time.perf_counter()
        _ = predict_v2(model, featurize_ego(obs_lat[0], compute_lidar_8(env_lat, 0)))
        lats_ms.append((time.perf_counter() - t_s) * 1000.0)
    lat_stats = {
        "device": "cpu_1thread",
        "calls": 1000,
        "p50_ms": round(float(np.percentile(lats_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(lats_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(lats_ms, 99)), 4),
        "max_hz_est": round(1000.0 / float(np.mean(lats_ms)), 1),
    }
    print(f"[LATENCY] p50={lat_stats['p50_ms']}ms p95={lat_stats['p95_ms']}ms p99={lat_stats['p99_ms']}ms (~{lat_stats['max_hz_est']} Hz)")

    # 2. 8-Player FFA (80 rotated games)
    lineup = ["VecPPO_v2_raw", "VecPPO_v2+RecV2", "DAggerR2", "Guided+ARv2", "Expert+ARv2", "Guided+RecV2", "RandomBot", "RandomBot"]
    keys = ["VecPPO_v2_raw", "VecPPO_v2+RecV2", "DAggerR2", "Guided+ARv2", "Expert+ARv2", "Guided+RecV2", "RandomBot_avg"]
    st8 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "hits": 0, "deaths": 0, "stuck": []} for k in keys}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(model, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2+RecV2":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: predict_v2(model, featurize_ego(o16, compute_lidar_8(env, aid)))).act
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
            tr = {i: 0.0 for i in range(8)}; stuck = {i: 0 for i in range(8)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(8)})
                for i in range(8):
                    tr[i] += r[i]
                    if env.karts[i].alive and math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                        stuck[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(8), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]
                k = "RandomBot_avg" if nm == "RandomBot" else nm
                st8[k]["wins"] += int(pl == 1); st8[k]["rews"].append(tr[i]); st8[k]["places"].append(pl)
                st8[k]["elims"] += env.karts[i].eliminations; st8[k]["hits"] += env.karts[i].hits
                st8[k]["deaths"] += env.karts[i].deaths; st8[k]["stuck"].append(stuck[i] / 450)

    print("\n[B4-8P] 8-Player FFA (80 rotated games):")
    ffa8_out = {}
    for k, d in st8.items():
        g = len(d["rews"])
        ffa8_out[k] = {
            "slots": g,
            "win_rate": round(d["wins"] / g, 4),
            "mean_placement": round(float(np.mean(d["places"])), 2),
            "avg_reward": round(float(np.mean(d["rews"])), 3),
            "elims": d["elims"],
            "elims_per_slot": round(d["elims"] / g, 2),
            "hits": d["hits"],
            "deaths": d["deaths"],
            "stuck_pct": round(float(np.mean(d["stuck"])) * 100, 2),
        }
        r = ffa8_out[k]
        print(f"  {k:16s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E/g={r['elims_per_slot']:.2f} ({d['elims']}/{d['deaths']} E/D) stuck={r['stuck_pct']:4.1f}%")

    # 3. Long-horizon 900-step (60s) paired duels (60 games each)
    print("\n[LONG-HORIZON] 900-step duels (60 paired games):")
    long_duels = []
    for opp in ("Guided+ARv2", "Expert+ARv2", "DAggerR2"):
        rew_sc, cbt_sc = [], []
        ea = eb = 0
        for p in range(30):
            seed = 95000 + p
            for swap in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=900, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                eg = lambda e=env: e
                pa = lambda o16: predict_v2(model, featurize_ego(o16, compute_lidar_8(env, sa)))
                if opp == "Guided+ARv2":
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
                elif opp == "Expert+ARv2":
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, eg, agent_id=sb).act
                else:
                    pb = StuckRecoveryV2Wrapper(lambda o16: dagger.predict(featurize_ego(o16, compute_lidar_8(env, sb)))).act
                tr = {0: 0.0, 1: 0.0}
                for _ in range(900):
                    obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                    tr[0] += r[0]; tr[1] += r[1]
                    if d[0]:
                        break
                ka, kb = env.karts[sa], env.karts[sb]
                ea += ka.eliminations; eb += kb.eliminations
                rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(30)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(30)]
        row = {"matchup": f"VecPPO_v2_raw vs {opp} (900s)", "games": 60, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}"}
        long_duels.append(row)
        print(f"  {row['matchup']:36s} rew={row['reward_wr']['mean']*100:5.1f}% cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']}")

    out = Path("experiments/vec_ppo_v2_8p_and_latency.json")
    out.write_text(json.dumps({"checkpoint": str(ckpt_p), "elapsed_s": round(time.perf_counter() - t0, 2), "latency": lat_stats, "ffa_8p": ffa8_out, "long_horizon_900s": long_duels}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
