"""Canonical Eval for M17 CTDE Centralized-Critic MAPPO (3 independent seeds: s101, s202, s303).

Tests ALL 3 seeds + their 3-seed probability ensemble (`MAPPO_Ens3`) in canonical `KartEnvironment`
against `VecPPO_v2`, `League_GRU`, `Trinity_GRU`, `Distilled_VH`, `Guided+ARv2`, `B4-4P` (100g),
`B4-8P` (80g), `B5-HARD` (60g/cell), and `Arena 2.5D` unseen multi-weapon maps!
"""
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

from controllers.ensemble_champion import blend_action_probs
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from environments.simulator_2d.arena_v25 import MAP_TEMPLATES, KartArena25Env
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_gru_mlp_ensemble_and_occlusion import load_fac, load_gru
from scripts.eval_gru_ppo_canonical import GRUPolicy
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


@torch.no_grad()
def act_ens3(ms, x30: np.ndarray, fire_thresh: float = 0.45) -> int:
    t = torch.from_numpy(x30).unsqueeze(0)
    prs = []
    for m in ms:
        ls, lt, lf, _ = m(t)
        prs.append((torch.softmax(ls, -1)[0].numpy(), torch.softmax(lt, -1)[0].numpy(), torch.softmax(lf, -1)[0].numpy()))
    return blend_action_probs(prs, (1/3, 1/3, 1/3), fire_thresh=fire_thresh)


def duel_pair(pa_mk, pb_mk, games: int = 100, base_seed: int = 70000) -> dict:
    rs, cs, sls = [], [], []; ea = eb = 0
    for p in range(games // 2):
        seed = base_seed + p
        for sw in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed); sa, sb = (0, 1) if sw == 0 else (1, 0)
            pa, pb = pa_mk(env, sa), pb_mk(env, sb)
            tr = {0: 0.0, 1: 0.0}; al = sl = 0
            for _ in range(450):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                if env.karts[sa].alive:
                    al += 1
                    if math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0: sl += 1
                if d[0]: break
            ka, kb = env.karts[sa], env.karts[sb]; ea += ka.eliminations; eb += kb.eliminations; sls.append(sl / max(1, al))
            rs.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected); tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cs.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    return {"games": games, "reward_wr": bootstrap_ci([0.5*(rs[2*i]+rs[2*i+1]) for i in range(games//2)]), "combat_wr": bootstrap_ci([0.5*(cs[2*i]+cs[2*i+1]) for i in range(games//2)]), "elims": f"{ea}-{eb}", "slow_pct": round(float(np.mean(sls))*100, 2)}


def eval_ffa(lineup, makers, seed_sets, base_seed, num_pickups=6) -> dict:
    n = len(lineup)
    st = {k: {"w": 0, "r": [], "pl": [], "e": 0, "d": 0, "sl": []} for k in lineup}
    tot = seed_sets * n
    for s in range(seed_sets):
        seed = base_seed + s
        for rot in range(n):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=n, num_obstacles=6, num_pickups=num_pickups, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {i: makers[nm](env, i) for i, nm in enumerate(order)}
            tr = {i: 0.0 for i in range(n)}; al = {i: 0 for i in range(n)}; sl = {i: 0 for i in range(n)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(n)})
                for i in range(n):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0: sl[i] += 1
                if d[0]: break
            for pl, i in enumerate(sorted(range(n), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths)), 1):
                nm = order[i]; st[nm]["w"] += int(pl == 1); st[nm]["r"].append(tr[i]); st[nm]["pl"].append(pl)
                st[nm]["e"] += env.karts[i].eliminations; st[nm]["d"] += env.karts[i].deaths; st[nm]["sl"].append(sl[i] / max(1, al[i]))
    return {k: {"win_rate": round(v["w"]/tot,4), "mean_placement": round(float(np.mean(v["pl"])),2), "avg_reward": round(float(np.mean(v["r"])),3), "elims": v["e"], "deaths": v["d"], "slow_pct": round(float(np.mean(v["sl"]))*100,2)} for k,v in st.items()}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    s1 = load_fac(Path("models/checkpoints/best_m17_mappo_s101.pt"))
    s2 = load_fac(Path("models/checkpoints/best_m17_mappo_s202.pt"))
    s3 = load_fac(Path("models/checkpoints/best_m17_mappo_s303.pt"))
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    m_tg = load_gru(Path("models/checkpoints/best_trinity_gru.pt"))
    m_lg = load_gru(Path("models/checkpoints/best_league_gru_4p.pt"))

    mk_mlp = lambda m: (lambda env, aid: (lambda o: predict_v2(m, featurize_ego(o, compute_lidar_8(env, aid)))))
    mk_gru = lambda m: (lambda env, aid: GRUPolicy(m, env, aid))
    mk_e3 = lambda env, aid: (lambda o: act_ens3((s1, s2, s3), featurize_ego(o, compute_lidar_8(env, aid))))
    mk_g = lambda env, aid: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=aid).act

    makers = {
        "MAPPO_s101": mk_mlp(s1), "MAPPO_s202": mk_mlp(s2), "MAPPO_s303": mk_mlp(s3), "MAPPO_Ens3": mk_e3,
        "VecPPO_v2": mk_mlp(m_vec), "Distilled_VH": mk_mlp(m_dis), "FFA_v2": mk_mlp(m_ffa), "8P_raw": mk_mlp(m_8p),
        "Trinity_GRU": mk_gru(m_tg), "League_GRU": mk_gru(m_lg), "Guided+ARv2": mk_g,
    }

    print("[1] All 3 Seeds + Ens3 vs VecPPO_v2 & Trinity_GRU (100 paired games each):")
    duels = {}
    for a in ("MAPPO_s101", "MAPPO_s202", "MAPPO_s303", "MAPPO_Ens3"):
        for b in ("VecPPO_v2", "Trinity_GRU"):
            k = f"{a} vs {b}"
            r = duel_pair(makers[a], makers[b], games=100, base_seed=70000)
            duels[k] = r
            print(f"  {k:28s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")
    for b in ("Distilled_VH", "League_GRU", "Guided+ARv2"):
        k = f"MAPPO_s202 vs {b}"
        r = duel_pair(makers["MAPPO_s202"], makers[b], games=100, base_seed=70000)
        duels[k] = r
        print(f"  {k:28s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[2] 4P FFA Finals (100 rotated games: MAPPO_s202 vs VecPPO_v2 vs FFA_v2 vs 8P_raw):")
    f4_orig = eval_ffa(["MAPPO_s202", "VecPPO_v2", "FFA_v2", "8P_raw"], makers, 25, 120000, 6)
    for k, r in sorted(f4_orig.items(), key=lambda kv: -kv[1]["win_rate"]):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']} D={r['deaths']} slow={r['slow_pct']:.1f}%")

    print("\n[3] 4P FFA Apex Clash (100 rotated games: MAPPO_Ens3 vs MAPPO_s202 vs Trinity_GRU vs Distilled_VH):")
    f4_apex = eval_ffa(["MAPPO_Ens3", "MAPPO_s202", "Trinity_GRU", "Distilled_VH"], makers, 25, 130000, 6)
    for k, r in sorted(f4_apex.items(), key=lambda kv: -kv[1]["win_rate"]):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']} D={r['deaths']} slow={r['slow_pct']:.1f}%")

    print("\n[4] 8P FFA Apex Showdown (80 rotated games):")
    f8 = eval_ffa(["MAPPO_Ens3", "MAPPO_s202", "MAPPO_s303", "Trinity_GRU", "Distilled_VH", "League_GRU", "VecPPO_v2", "8P_raw"], makers, 10, 90000, 8)
    for k, r in sorted(f8.items(), key=lambda kv: -kv[1]["win_rate"]):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']} D={r['deaths']} slow={r['slow_pct']:.1f}%")

    print("\n[5] B5-HARD Shift Transfer: MAPPO_s202 vs Guided+ARv2 (60g/cell):")
    b5 = []; nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        rs, cs, sls = [], [], []; ea = eb = 0
        for p in range(30):
            seed = 85000 + p
            for sw in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=12 if sh == "dense_obstacles" else 6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                if sh == "slippery_fast": env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
                sa, sb = (0, 1) if sw == 0 else (1, 0)
                pa = mk_mlp(s2)(env, sa); pb = mk_g(env, sb)
                lat_q = deque([10, 10], maxlen=2); rng = np.random.default_rng(seed * 31 + sw)
                tr = {0: 0.0, 1: 0.0}; al = sl = 0
                for _ in range(450):
                    oa = obs[sa] + (rng.normal(0, 0.03, obs[sa].shape).astype(np.float32) if sh == "noisy_obs" else 0)
                    aa = pa(oa)
                    if sh == "latency_2step": lat_q.append(aa); aa = lat_q[0]
                    obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])}); tr[0] += r[0]; tr[1] += r[1]
                    if env.karts[sa].alive:
                        al += 1
                        if math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0: sl += 1
                    if d[0]: break
                ka, kb = env.karts[sa], env.karts[sb]; ea += ka.eliminations; eb += kb.eliminations; sls.append(sl / max(1, al))
                rs.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected); tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cs.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        r = {"shift": sh, "reward_wr": bootstrap_ci([0.5*(rs[2*i]+rs[2*i+1]) for i in range(30)]), "combat_wr": bootstrap_ci([0.5*(cs[2*i]+cs[2*i+1]) for i in range(30)]), "elims": f"{ea}-{eb}", "slow_pct": round(float(np.mean(sls))*100, 2)}
        if sh == "nominal": nom = max(1e-6, r["combat_wr"]["mean"])
        r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3); b5.append(r)
        print(f"  {sh:16s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']} slow={r['slow_pct']:.2f}%")

    print("\n[6] Arena 2.5D Unseen Multi-Weapon Maps: MAPPO_s202 (40g/map):")
    a25 = {}
    for mp in MAP_TEMPLATES:
        wins = ea = eb = 0
        for g in range(40):
            seed = 190000 + g // 2; sa, sb = (0, 1) if g % 2 == 0 else (1, 0)
            env = KartArena25Env(map_name=mp, num_agents=2, max_steps=360, seed=seed)
            obs = env.reset(seed=seed); pa = mk_mlp(s2)(env, sa); pb = mk_g(env, sb)
            tr = {0: 0.0, 1: 0.0}
            for _ in range(360):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])}); tr[0] += r[0]; tr[1] += r[1]
                if d[0]: break
            ea += env.karts[sa].eliminations; eb += env.karts[sb].eliminations
            if tr[sa] > tr[sb]: wins += 1
        a25[mp] = {"wr": round(wins/40, 3), "elims": f"{ea}-{eb}"}
        print(f"  {mp:15s} WR={wins/40*100:5.1f}% E={ea}-{eb}")

    out = {"elapsed_s": round(time.perf_counter()-t0, 2), "duels": duels, "ffa_4p_vs_orig3": f4_orig, "ffa_4p_apex": f4_apex, "ffa_8p_apex": f8, "b5_hard_s202": b5, "arena_v25_s202": a25}
    Path("experiments/m17_mappo_3seed_canonical_eval.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved experiments/m17_mappo_3seed_canonical_eval.json in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
