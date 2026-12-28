"""Canonical eval of Colab T4 100M-step JAX/XLA PPO 4P checkpoint."""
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
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_gru_mlp_ensemble_and_occlusion import load_fac, load_gru
from scripts.eval_gru_ppo_canonical import GRUPolicy
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def duel(pa_mk, pb_mk, games: int = 100, bs: int = 78000) -> dict:
    rs, cs, sls = [], [], []
    ea = eb = 0
    for p in range(games // 2):
        sd = bs + p
        for sw in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=sd)
            obs = env.reset(seed=sd)
            sa, sb = (0, 1) if sw == 0 else (1, 0)
            pa, pb = pa_mk(env, sa), pb_mk(env, sb)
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
    return {
        "games": games,
        "reward_wr": bootstrap_ci([0.5 * (rs[2 * i] + rs[2 * i + 1]) for i in range(games // 2)]),
        "combat_wr": bootstrap_ci([0.5 * (cs[2 * i] + cs[2 * i + 1]) for i in range(games // 2)]),
        "elims": f"{ea}-{eb}",
        "slow_pct": round(float(np.mean(sls)) * 100, 2),
    }


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    mj = load_fac(Path("models/checkpoints/best_jax_ppo_4p_100m.pt"))
    mv = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    ms2 = load_fac(Path("models/checkpoints/best_m17_mappo_s202.pt"))
    mtg = load_gru(Path("models/checkpoints/best_trinity_gru.pt"))
    mff = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m8 = load_fac(Path("models/checkpoints/best_8p_v2.pt"))

    mk_m = lambda m: (lambda e, a: (lambda o: predict_v2(m, featurize_ego(o, compute_lidar_8(e, a)))))
    mk_g = lambda e, a: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda ev=e: ev, agent_id=a).act

    out: dict = {"duels": {}}
    print("[1] JAX_4P_100M 1v1 Duels (100 paired games each):")
    for nm, pm in (("Guided+ARv2", mk_g), ("VecPPO_v2", mk_m(mv)), ("MAPPO_s202", mk_m(ms2)), ("Trinity_GRU", lambda e, a: GRUPolicy(mtg, e, a))):
        r = duel(mk_m(mj), pm, games=100)
        out["duels"][f"JAX_4P_100M vs {nm}"] = r
        print(f"  JAX_4P_100M vs {nm:12s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']} slow={r['slow_pct']:.2f}%")

    print("\n[2] 4P FFA Finals (100 rotated games: JAX_4P_100M vs VecPPO_v2 vs FFA_v2 vs 8P_raw):")
    makers = {"JAX_4P_100M": mk_m(mj), "VecPPO_v2": mk_m(mv), "FFA_v2": mk_m(mff), "8P_raw": mk_m(m8)}
    lineup = list(makers.keys())
    st = {k: {"w": 0, "r": [], "pl": [], "e": 0, "d": 0, "sl": []} for k in lineup}
    for s in range(25):
        sd = 120000 + s
        for rot in range(4):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, num_pickups=6, max_steps=450, seed=sd)
            obs = env.reset(seed=sd)
            pols = {i: makers[nm](env, i) for i, nm in enumerate(order)}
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
                nm = order[i]
                st[nm]["w"] += int(pl == 1)
                st[nm]["r"].append(tr[i])
                st[nm]["pl"].append(pl)
                st[nm]["e"] += env.karts[i].eliminations
                st[nm]["d"] += env.karts[i].deaths
                st[nm]["sl"].append(sl[i] / max(1, al[i]))
    out["ffa_4p_vs_orig3"] = {
        k: {"win_rate": round(v["w"] / 100, 4), "mean_placement": round(float(np.mean(v["pl"])), 2), "avg_reward": round(float(np.mean(v["r"])), 3), "elims": v["e"], "deaths": v["d"], "slow_pct": round(float(np.mean(v["sl"])) * 100, 2)}
        for k, v in st.items()
    }
    for k, v in sorted(out["ffa_4p_vs_orig3"].items(), key=lambda kv: -kv[1]["win_rate"]):
        print(f"  {k:12s} WR={v['win_rate']*100:5.1f}% pl={v['mean_placement']:.2f} rew={v['avg_reward']:+6.2f} E={v['elims']} D={v['deaths']} slow={v['slow_pct']:.1f}%")

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    Path("experiments/jax_ppo_4p_100m_canonical_eval.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved experiments/jax_ppo_4p_100m_canonical_eval.json in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
