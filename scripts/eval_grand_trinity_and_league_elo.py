"""Grand Trinity Cross-Arch Blend (`League_GRU + Distilled_VH + Robust_GRU`) + 1v1 Elo Check.

Tests whether blending our 3 undisputed role champions overcomes each specialist's tradeoff:
  - `League_GRU`   (`#1` 1v1, 10-0 vs ALL champs, 56% vs VecPPO_v2, turret/aiming bias -> 12-14% slow)
  - `Distilled_VH` (`#1` 4P FFA 39.0%, `#1` B5-HARD 99.3%, 4.9% slow)
  - `Robust_GRU`   (`#1` Occlusion 96.7% at 50% drop, `#1` 8P all-neural 20.0%)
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

from controllers.ensemble_champion import blend_action_probs
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.lidar_gated_recovery import LidarGatedRecoveryWrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_gru_mlp_ensemble_and_occlusion import load_fac, load_gru
from scripts.eval_gru_ppo_canonical import GRUPolicy
from scripts.eval_robust_gru_b5_and_confirm import run_drop_confirm
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


class TrinityPolicy:
    def __init__(self, m_lg, m_dis, m_rg, weights=(0.40, 0.35, 0.25)) -> None:
        self.m_lg = m_lg; self.m_dis = m_dis; self.m_rg = m_rg; self.w = weights
        self.h_lg = torch.zeros(1, m_lg.hidden)
        self.h_rg = torch.zeros(1, m_rg.hidden)

    @torch.no_grad()
    def act_obs_lidar(self, o16: np.ndarray, lid: np.ndarray) -> int:
        t = torch.from_numpy(featurize_ego(o16, lid)).unsqueeze(0)
        self.h_lg = self.m_lg.gru(self.m_lg.enc(t), self.h_lg)
        p1 = self.m_lg.post(self.h_lg)
        ls1, lt1, lf1 = self.m_lg.steer(p1), self.m_lg.throttle(p1), self.m_lg.fire(p1)
        ls2, lt2, lf2, _ = self.m_dis(t)
        self.h_rg = self.m_rg.gru(self.m_rg.enc(t), self.h_rg)
        p3 = self.m_rg.post(self.h_rg)
        ls3, lt3, lf3 = self.m_rg.steer(p3), self.m_rg.throttle(p3), self.m_rg.fire(p3)
        probs = [
            (torch.softmax(ls, -1)[0].numpy(), torch.softmax(lt, -1)[0].numpy(), torch.softmax(lf, -1)[0].numpy())
            for ls, lt, lf in ((ls1, lt1, lf1), (ls2, lt2, lf2), (ls3, lt3, lf3))
        ]
        return blend_action_probs(probs, self.w, fire_thresh=0.45)


def duel(pa_mk, pb_mk, games: int = 100, base_seed: int = 70000, drop_p: float = 0.0) -> dict:
    rew_sc, cbt_sc, slow_l = [], [], []
    ea = eb = 0
    for p in range(games // 2):
        seed = base_seed + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            pa = pa_mk(env, sa); pb = pb_mk(env, sb)
            rng = np.random.default_rng(seed * 131 + swap)
            tr = {0: 0.0, 1: 0.0}; al = sl = 0
            for _ in range(450):
                la = compute_lidar_8(env, sa)
                oa = obs[sa]
                if drop_p > 0 and rng.random() < drop_p:
                    oa = oa.copy(); oa[9:12] = 0.0
                obs, r, d, _ = env.step({sa: pa(oa, la), sb: pb(obs[sb], compute_lidar_8(env, sb))})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive:
                    al += 1
                    if math.hypot(ka.vx, ka.vy) < 1.0: sl += 1
                if d[0]: break
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations; eb += kb.eliminations; slow_l.append(sl / max(1, al))
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected); tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(games // 2)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(games // 2)]
    return {"reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "slow_pct": round(float(np.mean(slow_l)) * 100, 2)}


def eval_ffa(lineup, makers, seed_sets, base_seed, num_pickups=6) -> dict:
    n = len(lineup)
    st = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "slow": []} for k in lineup}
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
                obs, r, d, _ = env.step({i: pols[i](obs[i], compute_lidar_8(env, i)) for i in range(n)})
                for i in range(n):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0: sl[i] += 1
                if d[0]: break
            ranked = sorted(range(n), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]; st[nm]["wins"] += int(pl == 1); st[nm]["rews"].append(tr[i]); st[nm]["places"].append(pl)
                st[nm]["elims"] += env.karts[i].eliminations; st[nm]["deaths"] += env.karts[i].deaths; st[nm]["slow"].append(sl[i] / max(1, al[i]))
    return {k: {"win_rate": round(v["wins"] / tot, 4), "mean_placement": round(float(np.mean(v["places"])), 2), "avg_reward": round(float(np.mean(v["rews"])), 3), "elims": v["elims"], "deaths": v["deaths"], "slow_pct": round(float(np.mean(v["slow"])) * 100, 2)} for k, v in st.items()}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    m_lg = load_gru(Path("models/checkpoints/best_league_gru_4p.pt"))
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    m_rg = load_gru(Path("models/checkpoints/best_robust_gru.pt"))
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))

    def mk_gru(m):
        def _f(env, aid):
            h = [torch.zeros(1, m.hidden)]
            def _a(o, l):
                a, h[0] = m.act_greedy(torch.from_numpy(featurize_ego(o, l)).unsqueeze(0), h[0])
                return a
            return _a
        return _f
    def mk_mlp(m):
        return lambda env, aid: (lambda o, l: predict_v2(m, featurize_ego(o, l)))
    def mk_tri(w):
        def _f(env, aid):
            tp = TrinityPolicy(m_lg, m_dis, m_rg, weights=w)
            return tp.act_obs_lidar
        return _f
    mk_guided = lambda env, aid: (lambda o, l, fn=ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=aid).act: fn(o))

    makers = {
        "Trinity": mk_tri((0.40, 0.35, 0.25)),
        "Trinity_L": mk_tri((0.55, 0.25, 0.20)),
        "League_GRU": mk_gru(m_lg),
        "Distilled_VH": mk_mlp(m_dis),
        "Robust_GRU": mk_gru(m_rg),
        "VecPPO_v2": mk_mlp(m_vec),
        "FFA_v2": mk_mlp(m_ffa),
        "Guided+ARv2": mk_guided,
    }

    print("[1] Trinity 1v1 Duels (100 paired games):")
    duels = {}
    for a, b, dp, sb in [
        ("Trinity", "VecPPO_v2", 0.0, 70000),
        ("Trinity_L", "VecPPO_v2", 0.0, 70000),
        ("Trinity", "Distilled_VH", 0.0, 70000),
        ("Trinity", "League_GRU", 0.0, 70000),
        ("Trinity", "Guided+ARv2", 0.0, 70000),
        ("Trinity", "Guided+ARv2", 0.50, 175000),
        ("Trinity_L", "Guided+ARv2", 0.50, 175000),
    ]:
        key = f"{a} vs {b}" + (f" (drop{int(dp*100)})" if dp else "")
        r = duel(makers[a], makers[b], games=60 if dp else 100, base_seed=sb, drop_p=dp)
        duels[key] = r
        print(f"  {key:36s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[2] 4P FFA (100 rotated games: Trinity vs VecPPO_v2 vs Distilled_VH vs League_GRU):")
    f4 = eval_ffa(["Trinity", "VecPPO_v2", "Distilled_VH", "League_GRU"], makers, seed_sets=25, base_seed=120000, num_pickups=6)
    for k, r in sorted(f4.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} slow={r['slow_pct']:4.1f}%")

    print("\n[3] 8P FFA (80 rotated games: Trinity vs League_GRU vs Robust_GRU vs Distilled_VH vs VecPPO_v2 vs FFA_v2 vs Trinity_L vs Guided):")
    f8 = eval_ffa(["Trinity", "Trinity_L", "League_GRU", "Robust_GRU", "Distilled_VH", "VecPPO_v2", "FFA_v2", "Guided+ARv2"], makers, seed_sets=10, base_seed=90000, num_pickups=8)
    for k, r in sorted(f8.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} slow={r['slow_pct']:4.1f}%")

    out = {"elapsed_s": round(time.perf_counter() - t0, 2), "duels": duels, "ffa_4p": f4, "ffa_8p": f8}
    Path("experiments/grand_trinity_eval.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved experiments/grand_trinity_eval.json in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
