"""Canonical Eval for `best_omega_v3_mappo_gru.pt` (RTX 3060 CTDE+GRU vs JAX_CTDE_100M + Occlusion Aug)."""
from __future__ import annotations

import json
import math
import sys
import time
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
def act_ens5(ms, x30: np.ndarray) -> int:
    t = torch.from_numpy(x30).unsqueeze(0)
    prs = [(torch.softmax(l[0], -1)[0].numpy(), torch.softmax(l[1], -1)[0].numpy(), torch.softmax(l[2], -1)[0].numpy()) for l in (m(t) for m in ms)]
    return blend_action_probs(prs, (0.15, 0.15, 0.15, 0.15, 0.40), fire_thresh=0.45)


def duel(pa_mk, pb_mk, games: int = 100, bs: int = 70000, drop_p: float = 0.0) -> dict:
    rs, cs, sls = [], [], []; ea = eb = 0
    for p in range(games // 2):
        sd = bs + p
        for sw in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=sd)
            obs = env.reset(seed=sd); sa, sb = (0, 1) if sw == 0 else (1, 0)
            pa, pb = pa_mk(env, sa), pb_mk(env, sb)
            rng = np.random.default_rng(sd * 97 + sw)
            tr = {0: 0.0, 1: 0.0}; al = sl = 0
            for _ in range(450):
                oa = obs[sa]
                if drop_p > 0.0 and rng.random() < drop_p:
                    oa = oa.copy(); oa[9:12] = 0.0
                obs, r, d, _ = env.step({sa: pa(oa), sb: pb(obs[sb])})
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


def main() -> None:
    torch.set_num_threads(1); t0 = time.perf_counter()
    ov3 = load_gru(Path("models/checkpoints/best_omega_v3_mappo_gru.pt"))
    ov2 = load_gru(Path("models/checkpoints/best_omega_v2_mappo_gru.pt"))
    mj = load_fac(Path("models/checkpoints/best_jax_ctde_league_100m.pt"))
    s1 = load_fac(Path("models/checkpoints/best_m17_mappo_s101.pt"))
    s2 = load_fac(Path("models/checkpoints/best_m17_mappo_s202.pt"))
    s3 = load_fac(Path("models/checkpoints/best_m17_mappo_s303.pt"))
    m8p = load_fac(Path("models/checkpoints/best_m17_mappo_8p.pt"))
    mv = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    mk_m = lambda m: (lambda e, a: (lambda o: predict_v2(m, featurize_ego(o, compute_lidar_8(e, a)))))
    mk_g = lambda m: (lambda e, a: GRUPolicy(m, e, a))
    mk_e5 = lambda e, a: (lambda o: act_ens5((s1, s2, s3, m8p, mj), featurize_ego(o, compute_lidar_8(e, a))))
    mk_gd = lambda e, a: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda ev=e: ev, agent_id=a).act

    duels = {}
    for nm, pm in (("OMEGA_v2_GRU", mk_g(ov2)), ("JAX_CTDE_100M", mk_m(mj)), ("MAPPO_Ens5", mk_e5), ("VecPPO_v2", mk_m(mv)), ("Guided+ARv2", mk_gd)):
        r = duel(mk_g(ov3), pm, games=100)
        duels[f"OMEGA_v3_GRU vs {nm}"] = r
        print(f"  OMEGA_v3 vs {nm:14s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']} slow={r['slow_pct']:.2f}%")
    d50 = duel(mk_g(ov3), mk_gd, games=60, bs=185000, drop_p=0.50)
    print(f"  OMEGA_v3 Drop50    rew={d50['reward_wr']['mean']*100:5.1f}% cbt={d50['combat_wr']['mean']*100:5.1f}% [{d50['combat_wr']['ci95_low']*100:4.1f},{d50['combat_wr']['ci95_high']*100:4.1f}] E={d50['elims']} slow={d50['slow_pct']:.2f}%")
    a25 = {}
    for mp in MAP_TEMPLATES:
        w = ea = eb = 0
        for g in range(40):
            sd = 190000 + g // 2; sa, sb = (0, 1) if g % 2 == 0 else (1, 0)
            env = KartArena25Env(map_name=mp, num_agents=2, max_steps=360, seed=sd)
            obs = env.reset(seed=sd); pa = mk_g(ov3)(env, sa); pb = mk_gd(env, sb)
            tr = {0: 0.0, 1: 0.0}
            for _ in range(360):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])}); tr[0] += r[0]; tr[1] += r[1]
                if d[0]: break
            ea += env.karts[sa].eliminations; eb += env.karts[sb].eliminations
            if tr[sa] > tr[sb]: w += 1
        a25[mp] = {"wr": round(w / 40, 3), "elims": f"{ea}-{eb}"}
        print(f"  A25 {mp:15s} WR={w/40*100:5.1f}% E={ea}-{eb}")
    out = {"elapsed_s": round(time.perf_counter()-t0, 2), "duels": duels, "drop50_vs_guided": d50, "arena_v25_omega_v3": a25}
    Path("experiments/omega_v3_rtx3060_canonical_eval.json").write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved experiments/omega_v3_rtx3060_canonical_eval.json in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
