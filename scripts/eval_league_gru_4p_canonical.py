"""Full Canonical Benchmark for M16 League GRU 4P (`best_league_gru_4p.pt`).

Pits `League_GRU` (1.68 MB, 437k GRU, 20M T4 Hall-of-Fame league + live occlusion aug) against
every promoted KART-9000 champion across B3 duels, B4-4P, B4-8P, B5-HARD, independent-seed
enemy-dropout stress (`0/25/50%`), Arena 2.5D unseen multi-weapon maps, LidarGatedRecovery, and
1-thread CPU latency.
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
from controllers.recovery.lidar_gated_recovery import LidarGatedRecoveryWrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from environments.simulator_2d.arena_v25 import MAP_TEMPLATES, KartArena25Env
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_dagger_b5_and_8p import load_dagger
from scripts.eval_gru_mlp_ensemble_and_occlusion import load_fac, load_gru
from scripts.eval_gru_ppo_canonical import GRUPolicy
from scripts.eval_robust_gru_b5_and_confirm import run_b5_robust, run_drop_confirm
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def duel_1v1(m_lg, opp_name: str, models: dict, dagger, games: int = 100, base_seed: int = 70000) -> dict:
    rew_sc, cbt_sc, stuck_l = [], [], []
    ea = eb = 0
    for p in range(games // 2):
        seed = base_seed + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e
            pa = GRUPolicy(m_lg, env, sa)
            if opp_name == "Robust_GRU":
                pb = GRUPolicy(models["rgru"], env, sb)
            elif opp_name == "GRU_8P":
                pb = GRUPolicy(models["gru8"], env, sb)
            elif opp_name in ("VecPPO_v2", "Duel_Polish", "Distilled_VH", "FFA_v2", "8P_raw"):
                om = models[opp_name]
                pb = lambda o16, aid=sb, om=om: predict_v2(om, featurize_ego(o16, compute_lidar_8(env, aid)))
            elif opp_name == "Guided+ARv2":
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
            elif opp_name == "Expert+ARv2":
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, eg, agent_id=sb).act
            elif opp_name == "DAggerR2":
                pb = StuckRecoveryV2Wrapper(lambda o16, aid=sb: dagger.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
            else:
                pb = RandomBot(seed=seed * 10 + sb).act
            tr = {0: 0.0, 1: 0.0}; al = sl = 0
            for _ in range(450):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive:
                    al += 1
                    if math.hypot(ka.vx, ka.vy) < 1.0:
                        sl += 1
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations; eb += kb.eliminations; stuck_l.append(sl / max(1, al))
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(games // 2)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(games // 2)]
    return {"matchup": f"League_GRU vs {opp_name}", "games": games, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "slow_pct": round(float(np.mean(stuck_l)) * 100, 2)}


def eval_ffa(lineup: list[str], m_lg, models: dict, seed_sets: int, base_seed: int, num_pickups: int = 8) -> dict:
    n = len(lineup)
    stats = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in lineup}
    tot = seed_sets * n
    for s in range(seed_sets):
        seed = base_seed + s
        for rot in range(n):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=n, num_obstacles=6, num_pickups=num_pickups, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "League_GRU":
                    pols[i] = GRUPolicy(m_lg, env, i)
                elif nm == "Robust_GRU":
                    pols[i] = GRUPolicy(models["rgru"], env, i)
                elif nm == "GRU_8P":
                    pols[i] = GRUPolicy(models["gru8"], env, i)
                else:
                    om = models[nm]
                    pols[i] = lambda o16, aid=i, om=om: predict_v2(om, featurize_ego(o16, compute_lidar_8(env, aid)))
            tr = {i: 0.0 for i in range(n)}; al = {i: 0 for i in range(n)}; sl = {i: 0 for i in range(n)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(n)})
                for i in range(n):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                            sl[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(n), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]
                stats[nm]["wins"] += int(pl == 1); stats[nm]["rews"].append(tr[i]); stats[nm]["places"].append(pl)
                stats[nm]["elims"] += env.karts[i].eliminations; stats[nm]["deaths"] += env.karts[i].deaths
                stats[nm]["stuck"].append(sl[i] / max(1, al[i]))
    return {
        k: {
            "win_rate": round(v["wins"] / tot, 4),
            "mean_placement": round(float(np.mean(v["places"])), 2),
            "avg_reward": round(float(np.mean(v["rews"])), 3),
            "elims": v["elims"],
            "deaths": v["deaths"],
            "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2),
        }
        for k, v in stats.items()
    }


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    m_lg = load_gru(Path("models/checkpoints/best_league_gru_4p.pt"))
    models = {
        "VecPPO_v2": load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt")),
        "Duel_Polish": load_fac(Path("models/checkpoints/best_duel_polish.pt")),
        "Distilled_VH": load_fac(Path("models/checkpoints/best_distilled_vh.pt")),
        "FFA_v2": load_fac(Path("models/checkpoints/best_ffa_v2.pt")),
        "8P_raw": load_fac(Path("models/checkpoints/best_8p_v2.pt")),
        "rgru": load_gru(Path("models/checkpoints/best_robust_gru.pt")),
        "gru8": load_gru(Path("models/checkpoints/best_gru_8p.pt")),
    }
    dagger = load_dagger(Path("models/dagger_lidar30_r2.npz"))

    # Latency
    env_l = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=100, seed=42)
    ol = env_l.reset(seed=42); gp = GRUPolicy(m_lg, env_l, 0)
    for _ in range(20): _ = gp(ol[0])
    lats = []
    for _ in range(1000):
        ts = time.perf_counter(); _ = gp(ol[0]); lats.append((time.perf_counter() - ts) * 1000.0)
    lat = {"p50_ms": round(float(np.percentile(lats, 50)), 4), "p95_ms": round(float(np.percentile(lats, 95)), 4), "max_hz_est": round(1000.0 / float(np.mean(lats)), 1)}
    print(f"[LATENCY] League_GRU p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms (~{lat['max_hz_est']} Hz)")

    print("\n[B3] League_GRU Locked-Test 1v1 Duels (100 paired games/matchup):")
    duels = []
    for opp in ("VecPPO_v2", "Duel_Polish", "Distilled_VH", "Robust_GRU", "FFA_v2", "8P_raw", "Guided+ARv2", "Expert+ARv2", "DAggerR2", "RandomBot"):
        r = duel_1v1(m_lg, opp, models, dagger, games=100, base_seed=70000)
        duels.append(r)
        print(f"  {r['matchup']:28s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[B4-4P] 4P FFA Finals (100 rotated games):")
    f4 = eval_ffa(["League_GRU", "VecPPO_v2", "Distilled_VH", "FFA_v2"], m_lg, models, seed_sets=25, base_seed=120000, num_pickups=6)
    for k, r in sorted(f4.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    print("\n[B4-8P] 8P FFA All-Neural Showdown (80 rotated games):")
    f8 = eval_ffa(["League_GRU", "Robust_GRU", "Distilled_VH", "VecPPO_v2", "FFA_v2", "8P_raw", "GRU_8P", "Duel_Polish"], m_lg, models, seed_sets=10, base_seed=90000, num_pickups=8)
    for k, r in sorted(f8.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    print("\n[B5-HARD] Domain-Shift Transfer vs Guided+ARv2 (60g/cell):")
    b5 = []; nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        r = run_b5_robust(m_lg, sh, games=60)
        if sh == "nominal": nom = max(1e-6, r["combat_wr"]["mean"])
        r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3)
        b5.append(r)
        print(f"  {sh:16s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[DROPOUT-STRESS] Independent seeds 175000 (0%, 25%, 50%):")
    drp = {}
    for dp in (0.0, 0.25, 0.50):
        r = run_drop_confirm("Robust_GRU", models["Distilled_VH"], m_lg, drop_p=dp, games=60, seed_base=175000)
        drp[f"drop_{int(dp*100)}"] = r
        print(f"  p={dp:.2f} League_GRU rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[ARENA-2.5D] Unseen Multi-Weapon Maps (40g/map vs Guided+ARv2):")
    a25 = {}
    for mp in MAP_TEMPLATES:
        wins = ea = eb = 0
        for g in range(40):
            seed = 190000 + g // 2; sa, sb = (0, 1) if g % 2 == 0 else (1, 0)
            env = KartArena25Env(map_name=mp, num_agents=2, max_steps=360, seed=seed)
            obs = env.reset(seed=seed)
            pa = GRUPolicy(m_lg, env, sa)
            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
            tr = {0: 0.0, 1: 0.0}
            for _ in range(360):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                if d[0]: break
            ea += env.karts[sa].eliminations; eb += env.karts[sb].eliminations
            if tr[sa] > tr[sb]: wins += 1
        a25[mp] = {"wr": round(wins / 40, 3), "elims": f"{ea}-{eb}"}
        print(f"  {mp:15s} WR={wins/40*100:5.1f}% E={ea}-{eb}")

    out = {"elapsed_s": round(time.perf_counter() - t0, 2), "latency": lat, "duels_b3": duels, "ffa_4p_b4": f4, "ffa_8p_b4": f8, "b5_hard": b5, "dropout_stress": drp, "arena_v25_maps": a25}
    p_out = Path("experiments/league_gru_4p_canonical_eval.json")
    p_out.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved {p_out} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
