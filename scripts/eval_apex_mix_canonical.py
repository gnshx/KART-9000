"""Canonical Eval: Cross-Arch Apex Ensembles (`Apex_Mix`, `Apex_MT`, `Apex_SafeRouter`).

Tests combining CTDE `MAPPO` (clean 4P/2P/Arena 2.5D #1) with `Trinity_GRU` (100% cbt @ 50% drop)
and `League_GRU` (10-0 1v1 specialist) across:
  1. 1v1 Duels vs `VecPPO_v2`, `MAPPO_Ens3`, `Trinity_GRU`, `Guided+ARv2` (100 paired games each)
  2. 50% Enemy-Dropout Stress vs `Guided+ARv2` (independent locked seed `185000`, 60 games)
  3. 4P FFA Apex Table (100 rotated games)
  4. 8P FFA Apex Table (80 rotated games)
  5. Inference latency p50/p95 on 1-thread CPU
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
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_gru_mlp_ensemble_and_occlusion import load_fac, load_gru
from scripts.eval_gru_ppo_canonical import GRUPolicy
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


@torch.no_grad()
def _mlp_probs(m, t: torch.Tensor):
    ls, lt, lf, _ = m(t)
    return (torch.softmax(ls, -1)[0].numpy(), torch.softmax(lt, -1)[0].numpy(), torch.softmax(lf, -1)[0].numpy())


@torch.no_grad()
def _gru_step_probs(m, t: torch.Tensor, h: torch.Tensor):
    z = m.enc(t)
    hn = m.gru(z, h)
    p = m.post(hn)
    return (
        torch.softmax(m.steer(p), -1)[0].numpy(),
        torch.softmax(m.throttle(p), -1)[0].numpy(),
        torch.softmax(m.fire(p), -1)[0].numpy(),
    ), hn


class MultiArchPolicy:
    def __init__(self, spec, env: KartEnvironment, aid: int, fire_thresh: float = 0.45):
        self.spec = spec
        self.env = env
        self.aid = aid
        self.fire_thresh = fire_thresh
        self.hs = {i: torch.zeros(1, m.hidden) for i, (k, m, _) in enumerate(spec) if k == "gru"}

    def __call__(self, o16: np.ndarray) -> int:
        x30 = featurize_ego(o16, compute_lidar_8(self.env, self.aid))
        t = torch.from_numpy(x30).unsqueeze(0)
        prs, ws = [], []
        for i, (k, m, w) in enumerate(self.spec):
            if k == "gru":
                pr, self.hs[i] = _gru_step_probs(m, t, self.hs[i])
            else:
                pr = _mlp_probs(m, t)
            prs.append(pr)
            ws.append(w)
        return blend_action_probs(prs, tuple(ws), fire_thresh=self.fire_thresh)


class ApexSafeRouterPolicy:
    """Uses `MAPPO_Ens3` on clean frames, switches seamlessly to `Trinity_GRU` on missing/occluded enemy.

    Keeps `Trinity_GRU`'s recurrent hidden state updated on EVERY step so memory never goes stale!
    """

    def __init__(self, mappo_ms, trinity_gru, env: KartEnvironment, aid: int, fire_thresh: float = 0.45):
        self.mappo_ms = mappo_ms
        self.tg = trinity_gru
        self.env = env
        self.aid = aid
        self.fire_thresh = fire_thresh
        self.h = torch.zeros(1, trinity_gru.hidden)

    def __call__(self, o16: np.ndarray) -> int:
        x30 = featurize_ego(o16, compute_lidar_8(self.env, self.aid))
        t = torch.from_numpy(x30).unsqueeze(0)
        pr_tg, self.h = _gru_step_probs(self.tg, t, self.h)
        enemy_missing = (abs(float(o16[9])) < 1e-6 and abs(float(o16[10])) < 1e-6 and float(o16[11]) < 1e-6)
        lidar_blackout = float(np.max(x30[16:24])) < 1e-6
        if enemy_missing or lidar_blackout:
            return blend_action_probs([pr_tg], (1.0,), fire_thresh=self.fire_thresh)
        prs = [_mlp_probs(m, t) for m in self.mappo_ms]
        return blend_action_probs(prs, tuple(1.0 / len(prs) for _ in prs), fire_thresh=self.fire_thresh)


def duel_pair(pa_mk, pb_mk, games: int = 100, base_seed: int = 75000, drop_p: float = 0.0) -> dict:
    rs, cs, sls = [], [], []; ea = eb = 0
    for p in range(games // 2):
        seed = base_seed + p
        for sw in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed); sa, sb = (0, 1) if sw == 0 else (1, 0)
            pa, pb = pa_mk(env, sa), pb_mk(env, sb)
            rng = np.random.default_rng(seed * 97 + sw)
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
    m_tg = load_gru(Path("models/checkpoints/best_trinity_gru.pt"))
    m_lg = load_gru(Path("models/checkpoints/best_league_gru_4p.pt"))

    mk_mlp = lambda m: (lambda env, aid: (lambda o: predict_v2(m, featurize_ego(o, compute_lidar_8(env, aid)))))
    mk_gru = lambda m: (lambda env, aid: GRUPolicy(m, env, aid))
    mk_g = lambda env, aid: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=aid).act

    spec_ens3 = [("mlp", s1, 1/3), ("mlp", s2, 1/3), ("mlp", s3, 1/3)]
    spec_mix = [("mlp", s2, 0.30), ("mlp", s3, 0.25), ("gru", m_tg, 0.30), ("gru", m_lg, 0.15)]
    spec_mt = [("mlp", s1, 1/6), ("mlp", s2, 1/6), ("mlp", s3, 1/6), ("gru", m_tg, 0.50)]

    makers = {
        "MAPPO_Ens3": lambda e, a: MultiArchPolicy(spec_ens3, e, a),
        "Apex_Mix": lambda e, a: MultiArchPolicy(spec_mix, e, a),
        "Apex_MT": lambda e, a: MultiArchPolicy(spec_mt, e, a),
        "Apex_SafeRouter": lambda e, a: ApexSafeRouterPolicy((s1, s2, s3), m_tg, e, a),
        "MAPPO_s202": mk_mlp(s2),
        "MAPPO_s303": mk_mlp(s3),
        "Trinity_GRU": mk_gru(m_tg),
        "League_GRU": mk_gru(m_lg),
        "VecPPO_v2": mk_mlp(m_vec),
        "Distilled_VH": mk_mlp(m_dis),
        "Guided+ARv2": mk_g,
    }

    print("[1] Head-to-Head 1v1 Duels (100 paired games each):")
    duels = {}
    for a in ("Apex_Mix", "Apex_MT", "Apex_SafeRouter"):
        for b in ("VecPPO_v2", "MAPPO_Ens3", "Trinity_GRU", "Guided+ARv2"):
            k = f"{a} vs {b}"
            r = duel_pair(makers[a], makers[b], games=100, base_seed=75000)
            duels[k] = r
            print(f"  {k:32s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[2] 50% Enemy-Dropout Stress vs Guided+ARv2 (independent seed 185000, 60 games):")
    drop50 = {}
    for a in ("MAPPO_Ens3", "Trinity_GRU", "Apex_Mix", "Apex_MT", "Apex_SafeRouter"):
        r = duel_pair(makers[a], makers["Guided+ARv2"], games=60, base_seed=185000, drop_p=0.50)
        drop50[a] = r
        print(f"  {a:18s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% [{r['combat_wr']['ci95_low']*100:4.1f},{r['combat_wr']['ci95_high']*100:4.1f}] E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[3] 4P FFA Grand Clash (100 rotated games):")
    f4 = eval_ffa(["Apex_Mix", "Apex_MT", "Apex_SafeRouter", "MAPPO_Ens3"], makers, 25, 145000, 6)
    for k, r in sorted(f4.items(), key=lambda kv: -kv[1]["win_rate"]):
        print(f"  {k:18s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']} D={r['deaths']} slow={r['slow_pct']:.1f}%")

    print("\n[4] 8P FFA Grand Clash (80 rotated games):")
    f8 = eval_ffa(["Apex_Mix", "Apex_MT", "Apex_SafeRouter", "MAPPO_Ens3", "MAPPO_s303", "Trinity_GRU", "League_GRU", "Distilled_VH"], makers, 10, 155000, 8)
    for k, r in sorted(f8.items(), key=lambda kv: -kv[1]["win_rate"]):
        print(f"  {k:18s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']} D={r['deaths']} slow={r['slow_pct']:.1f}%")

    print("\n[5] Single-Thread CPU Inference Latency (500 calls):")
    lats = {}
    env_b = KartEnvironment(num_agents=2, num_obstacles=6, seed=1)
    obs_b = env_b.reset(seed=1)[0]
    for nm in ("MAPPO_Ens3", "Apex_Mix", "Apex_MT", "Apex_SafeRouter"):
        pol = makers[nm](env_b, 0)
        for _ in range(20): pol(obs_b)
        ts = []
        for _ in range(500):
            ta = time.perf_counter(); pol(obs_b); ts.append((time.perf_counter()-ta)*1000.0)
        lats[nm] = {"p50_ms": round(float(np.percentile(ts, 50)), 3), "p95_ms": round(float(np.percentile(ts, 95)), 3)}
        print(f"  {nm:18s} p50={lats[nm]['p50_ms']:.3f}ms p95={lats[nm]['p95_ms']:.3f}ms")

    out = {"elapsed_s": round(time.perf_counter()-t0, 2), "duels": duels, "drop50_vs_guided": drop50, "ffa_4p_grand": f4, "ffa_8p_grand": f8, "latency_cpu_1t": lats}
    Path("experiments/apex_mix_canonical_eval.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved experiments/apex_mix_canonical_eval.json in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
