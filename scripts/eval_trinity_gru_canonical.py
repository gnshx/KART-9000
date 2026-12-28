"""Complete canonical benchmark for saved `best_trinity_gru.pt` (single 1.68 MB student)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from environments.simulator_2d.arena_v25 import MAP_TEMPLATES, KartArena25Env
from scripts.distill_robust_gru_mix4arch import eval_duel_vs_model
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_gru_mlp_ensemble_and_occlusion import load_fac, load_gru
from scripts.eval_gru_ppo_canonical import GRUPolicy
from scripts.eval_robust_gru_b5_and_confirm import run_b5_robust, run_drop_confirm
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    student = load_gru(Path("models/checkpoints/best_trinity_gru.pt"))
    m_lg = load_gru(Path("models/checkpoints/best_league_gru_4p.pt"))
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    m_rg = load_gru(Path("models/checkpoints/best_robust_gru.pt"))
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))

    env_l = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=100, seed=42)
    ol = env_l.reset(seed=42)
    gp = GRUPolicy(student, env_l, 0)
    for _ in range(20):
        _ = gp(ol[0])
    lats = []
    for _ in range(1000):
        ts = time.perf_counter()
        _ = gp(ol[0])
        lats.append((time.perf_counter() - ts) * 1000.0)
    lat = {
        "p50_ms": round(float(np.percentile(lats, 50)), 4),
        "p95_ms": round(float(np.percentile(lats, 95)), 4),
        "max_hz_est": round(1000.0 / float(np.mean(lats)), 1),
    }
    print(f"[LATENCY] Trinity_GRU p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms (~{lat['max_hz_est']} Hz)")

    duels = {}
    for nm, mdl, kd in [("VecPPO_v2", m_vec, "mlp"), ("Distilled_VH", m_dis, "mlp"), ("Guided+ARv2", None, "guided")]:
        r = eval_duel_vs_model(student, mdl, kd, games=100, base_seed=70000)
        duels[nm] = r
        rw, cw = r["reward_wr"], r["combat_wr"]
        print(f"  vs {nm:14s} rew={rw['mean']*100:5.1f}% [{rw['ci95_low']*100:4.1f},{rw['ci95_high']*100:4.1f}] cbt={cw['mean']*100:5.1f}% E={r['elims']} slow={r['slow_pct']:.2f}%")

    for nm, gm in [("League_GRU", m_lg), ("Robust_GRU", m_rg)]:
        rs, cs, sls = [], [], []
        ea = eb = 0
        for p in range(50):
            seed = 70000 + p
            for sw in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if sw == 0 else (1, 0)
                pa, pb = GRUPolicy(student, env, sa), GRUPolicy(gm, env, sb)
                tr = {0: 0.0, 1: 0.0}
                al = sl = 0
                for _ in range(450):
                    obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                    tr[0] += r[0]
                    tr[1] += r[1]
                    if env.karts[sa].alive:
                        al += 1
                        if math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                            sl += 1
                    if d[0]:
                        break
                ka, kb = env.karts[sa], env.karts[sb]
                ea += ka.eliminations
                eb += kb.eliminations
                sls.append(sl / max(1, al))
                rs.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cs.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        rr = {
            "games": 100,
            "reward_wr": bootstrap_ci([0.5 * (rs[2 * i] + rs[2 * i + 1]) for i in range(50)]),
            "combat_wr": bootstrap_ci([0.5 * (cs[2 * i] + cs[2 * i + 1]) for i in range(50)]),
            "elims": f"{ea}-{eb}",
            "slow_pct": round(float(np.mean(sls)) * 100, 2),
        }
        duels[nm] = rr
        rw, cw = rr["reward_wr"], rr["combat_wr"]
        print(f"  vs {nm:14s} rew={rw['mean']*100:5.1f}% [{rw['ci95_low']*100:4.1f},{rw['ci95_high']*100:4.1f}] cbt={cw['mean']*100:5.1f}% E={rr['elims']} slow={rr['slow_pct']:.2f}%")

    # 4P FFA
    l4 = ["Trinity_GRU", "VecPPO_v2", "Distilled_VH", "League_GRU"]
    s4 = {k: {"w": 0, "r": [], "pl": [], "e": 0, "d": 0, "sl": []} for k in l4}
    for s in range(25):
        seed = 120000 + s
        for rot in range(4):
            ord4 = l4[rot:] + l4[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, num_pickups=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(ord4):
                if nm == "Trinity_GRU":
                    pols[i] = GRUPolicy(student, env, i)
                elif nm == "League_GRU":
                    pols[i] = GRUPolicy(m_lg, env, i)
                else:
                    mm = m_vec if nm == "VecPPO_v2" else m_dis
                    pols[i] = lambda o, aid=i, mm=mm: predict_v2(mm, featurize_ego(o, compute_lidar_8(env, aid)))
            tr = {i: 0.0 for i in range(4)}
            al = {i: 0 for i in range(4)}
            sl = {i: 0 for i in range(4)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(4)})
                for i in range(4):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                            sl[i] += 1
                if d[0]:
                    break
            for pl, i in enumerate(sorted(range(4), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths)), 1):
                nm = ord4[i]
                s4[nm]["w"] += int(pl == 1)
                s4[nm]["r"].append(tr[i])
                s4[nm]["pl"].append(pl)
                s4[nm]["e"] += env.karts[i].eliminations
                s4[nm]["d"] += env.karts[i].deaths
                s4[nm]["sl"].append(sl[i] / max(1, al[i]))
    f4 = {
        k: {
            "win_rate": round(v["w"] / 100, 4),
            "mean_placement": round(float(np.mean(v["pl"])), 2),
            "avg_reward": round(float(np.mean(v["r"])), 3),
            "elims": v["e"],
            "deaths": v["d"],
            "slow_pct": round(float(np.mean(v["sl"])) * 100, 2),
        }
        for k, v in s4.items()
    }
    print("\n[4P FFA]")
    for k, v in sorted(f4.items(), key=lambda x: -x[1]["win_rate"]):
        print(f"  {k:14s} WR={v['win_rate']*100:5.1f}% pl={v['mean_placement']:.2f} rew={v['avg_reward']:+6.2f} E={v['elims']} D={v['deaths']} slow={v['slow_pct']:.1f}%")

    # 8P FFA
    l8 = ["Trinity_GRU", "Robust_GRU", "Distilled_VH", "League_GRU", "VecPPO_v2", "FFA_v2", "8P_raw", "Guided+ARv2"]
    s8 = {k: {"w": 0, "r": [], "pl": [], "e": 0, "d": 0, "sl": []} for k in l8}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            ord8 = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(ord8):
                if nm == "Trinity_GRU":
                    pols[i] = GRUPolicy(student, env, i)
                elif nm == "Robust_GRU":
                    pols[i] = GRUPolicy(m_rg, env, i)
                elif nm == "League_GRU":
                    pols[i] = GRUPolicy(m_lg, env, i)
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                else:
                    mm = {"Distilled_VH": m_dis, "VecPPO_v2": m_vec, "FFA_v2": m_ffa, "8P_raw": m_8p}[nm]
                    pols[i] = lambda o, aid=i, mm=mm: predict_v2(mm, featurize_ego(o, compute_lidar_8(env, aid)))
            tr = {i: 0.0 for i in range(8)}
            al = {i: 0 for i in range(8)}
            sl = {i: 0 for i in range(8)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(8)})
                for i in range(8):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                            sl[i] += 1
                if d[0]:
                    break
            for pl, i in enumerate(sorted(range(8), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths)), 1):
                nm = ord8[i]
                s8[nm]["w"] += int(pl == 1)
                s8[nm]["r"].append(tr[i])
                s8[nm]["pl"].append(pl)
                s8[nm]["e"] += env.karts[i].eliminations
                s8[nm]["d"] += env.karts[i].deaths
                s8[nm]["sl"].append(sl[i] / max(1, al[i]))
    f8 = {
        k: {
            "win_rate": round(v["w"] / 80, 4),
            "mean_placement": round(float(np.mean(v["pl"])), 2),
            "avg_reward": round(float(np.mean(v["r"])), 3),
            "elims": v["e"],
            "deaths": v["d"],
            "slow_pct": round(float(np.mean(v["sl"])) * 100, 2),
        }
        for k, v in s8.items()
    }
    print("\n[8P FFA]")
    for k, v in sorted(f8.items(), key=lambda x: -x[1]["win_rate"]):
        print(f"  {k:14s} WR={v['win_rate']*100:5.1f}% pl={v['mean_placement']:.2f} rew={v['avg_reward']:+6.2f} E={v['elims']} D={v['deaths']} slow={v['slow_pct']:.1f}%")

    print("\n[DROPOUT STRESS seeds 175000]")
    drp = {}
    for dp in (0.0, 0.25, 0.50):
        r = run_drop_confirm("Robust_GRU", m_dis, student, drop_p=dp, games=60, seed_base=175000)
        drp[f"drop_{int(dp*100)}"] = r
        print(f"  p={dp:.2f} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']} slow={r['slow_pct']:.2f}%")

    print("\n[B5-HARD]")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        r = run_b5_robust(student, sh, games=60)
        if sh == "nominal":
            nom = max(1e-6, r["combat_wr"]["mean"])
        r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3)
        b5.append(r)
        print(f"  {sh:16s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']} slow={r['slow_pct']:.2f}%")

    print("\n[ARENA 2.5D]")
    a25 = {}
    for mp in MAP_TEMPLATES:
        wins = ea = eb = 0
        for g in range(40):
            seed = 190000 + g // 2
            sa, sb = (0, 1) if g % 2 == 0 else (1, 0)
            env = KartArena25Env(map_name=mp, num_agents=2, max_steps=360, seed=seed)
            obs = env.reset(seed=seed)
            pa = GRUPolicy(student, env, sa)
            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
            tr = {0: 0.0, 1: 0.0}
            for _ in range(360):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                tr[0] += r[0]
                tr[1] += r[1]
                if d[0]:
                    break
            ea += env.karts[sa].eliminations
            eb += env.karts[sb].eliminations
            if tr[sa] > tr[sb]:
                wins += 1
        a25[mp] = {"wr": round(wins / 40, 3), "elims": f"{ea}-{eb}"}
        print(f"  {mp:15s} WR={wins/40*100:5.1f}% E={ea}-{eb}")

    out = {
        "teacher": "Grand_Trinity",
        "best_val_kl_noisy": 0.0446,
        "best_val_kl_clean": 0.0191,
        "latency": lat,
        "duels_b3": duels,
        "ffa_4p": f4,
        "ffa_8p": f8,
        "dropout_stress": drp,
        "b5_hard": b5,
        "arena_v25_maps": a25,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    Path("experiments/trinity_gru_eval.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved experiments/trinity_gru_eval.json in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
