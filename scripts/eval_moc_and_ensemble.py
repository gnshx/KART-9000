"""OMEGA Zero-GPU Generalist Test: Mixture-of-Champions (MoC) Router & Logit Ensemble.

All three neural specialists share the exact same 30-dim egocentric obs & factored (3+3+2) heads:
  - VecPPO_v2 (2P Duel King: 83-93% H2H vs FFA/8P, weaker 26.2% in 8P FFA)
  - FFA_v2    (4P/8P Reliability Co-Champ: 37.5% 8P WR, lowest stuck 4.3-5.1%)
  - 8P_raw    (8P Chaos Scorer & Dense/Slippery King: +42.82 rew, 3.88 E/g, 98.3% slippery)

Tests TWO unprivileged real-time generalists (< 0.6 ms CPU):
  1. Ensemble_Eq: equal-weight probability blend across (VecPPO_v2, FFA_v2, 8P_raw)
  2. MoC_Router: switches to VecPPO_v2 when <= 1 nearby opponent (duel mode) and 8P_raw/FFA_v2 in crowds
Compares head-to-head against all three individual specialists on:
  - B3 Locked-test 1v1 duels (100 paired games vs each specialist + Guided+ARv2)
  - B4-4P (100 rotated games: Ensemble_Eq, MoC_Router, VecPPO_v2, FFA_v2)
  - B4-8P (80 rotated games: Ensemble_Eq, MoC_Router, 8P_raw, FFA_v2, VecPPO_v2, Guided+ARv2, Expert+ARv2, Random)
  - CPU 1-thread latency (1,000 calls)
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
from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic, predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def load_fac(path: Path) -> FactoredActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FactoredActorCritic(obs_dim=30, hidden=512)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


@torch.no_grad()
def predict_ensemble(models: list[FactoredActorCritic], weights: list[float], x30: np.ndarray, fire_thresh: float = 0.45) -> int:
    t = torch.from_numpy(x30).unsqueeze(0)
    ps = pt = pf = 0.0
    for m, w in zip(models, weights):
        ls, lt, lf, _ = m(t)
        ps = ps + w * torch.softmax(ls, dim=-1)
        pt = pt + w * torch.softmax(lt, dim=-1)
        pf = pf + w * torch.softmax(lf, dim=-1)
    st = int(ps.argmax(-1).item())
    th = int(pt.argmax(-1).item())
    fr = 1 if float(pf[0, 1].item()) >= fire_thresh else 0
    return (st * 3 + th) * 2 + fr


@torch.no_grad()
def predict_moc(
    m_vec: FactoredActorCritic,
    m_ffa: FactoredActorCritic,
    m_8p: FactoredActorCritic,
    env: KartEnvironment,
    agent_id: int,
    obs16: np.ndarray,
) -> int:
    """Unprivileged meta-router using only public alive opponent count & ego obstacle proximity."""
    x30 = featurize_ego(obs16, compute_lidar_8(env, agent_id))
    alive_opps = sum(1 for k in env.karts if k.agent_id != agent_id and k.alive)
    if alive_opps <= 1:
        return predict_v2(m_vec, x30)
    # In crowds: switch to 8P_raw when tight on obstacles or high-energy multi-kart chaos; else blend FFA+8P
    front_min = float(np.min(x30[16:24]))
    if front_min < 0.35 or alive_opps >= 5:
        return predict_v2(m_8p, x30)
    return predict_ensemble([m_ffa, m_8p], [0.5, 0.5], x30)


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    ens_models = [m_vec, m_ffa, m_8p]
    ens_w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]

    # Latency
    env_l = KartEnvironment(num_agents=8, num_obstacles=6, max_steps=100, seed=42)
    obs_l = env_l.reset(seed=42)
    for _ in range(20):
        _ = predict_ensemble(ens_models, ens_w, featurize_ego(obs_l[0], compute_lidar_8(env_l, 0)))
    lats_ens, lats_moc = [], []
    for _ in range(1000):
        ts = time.perf_counter()
        _ = predict_ensemble(ens_models, ens_w, featurize_ego(obs_l[0], compute_lidar_8(env_l, 0)))
        lats_ens.append((time.perf_counter() - ts) * 1000.0)
        ts = time.perf_counter()
        _ = predict_moc(m_vec, m_ffa, m_8p, env_l, 0, obs_l[0])
        lats_moc.append((time.perf_counter() - ts) * 1000.0)
    lat = {
        "ensemble_eq_p95_ms": round(float(np.percentile(lats_ens, 95)), 4),
        "moc_router_p95_ms": round(float(np.percentile(lats_moc, 95)), 4),
    }
    print(f"[LATENCY] Ensemble_Eq p95={lat['ensemble_eq_p95_ms']}ms | MoC_Router p95={lat['moc_router_p95_ms']}ms")

    # 1. B3 Locked-test 1v1 duels (100 paired games each)
    print("\n[B3] Ensemble_Eq & MoC_Router 1v1 duels (100 paired games, seeds 70000..70049):")
    duels = []
    for hero in ("Ensemble_Eq", "MoC_Router"):
        for opp in ("VecPPO_v2_raw", "FFA_v2_raw", "8P_raw", "Guided+ARv2"):
            rew_sc, cbt_sc, stuck_l = [], [], []
            ea = eb = 0
            for p in range(50):
                seed = 70000 + p
                for swap in (0, 1):
                    env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                    obs = env.reset(seed=seed)
                    sa, sb = (0, 1) if swap == 0 else (1, 0)
                    if hero == "Ensemble_Eq":
                        pa = lambda o16: predict_ensemble(ens_models, ens_w, featurize_ego(o16, compute_lidar_8(env, sa)))
                    else:
                        pa = lambda o16: predict_moc(m_vec, m_ffa, m_8p, env, sa, o16)
                    if opp == "VecPPO_v2_raw":
                        pb = lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
                    elif opp == "FFA_v2_raw":
                        pb = lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, sb)))
                    elif opp == "8P_raw":
                        pb = lambda o16: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, sb)))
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
            row = {"matchup": f"{hero} vs {opp}", "games": 100, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
            duels.append(row)
            print(f"  {row['matchup']:30s} rew={row['reward_wr']['mean']*100:5.1f}% [{row['reward_wr']['ci95_low']*100:4.1f},{row['reward_wr']['ci95_high']*100:4.1f}] cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:7s} stuck={row['stuck_pct']:4.1f}%")

    # 2. B4-4P (100 rotated games)
    print("\n[B4-4P] 4-Player FFA (100 rotated games):")
    l4 = ["MoC_Router", "Ensemble_Eq", "FFA_v2_raw", "VecPPO_v2_raw"]
    s4 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in l4}
    for s in range(25):
        seed = 120000 + s
        for rot in range(4):
            order = l4[rot:] + l4[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "MoC_Router":
                    pols[i] = lambda o16, aid=i: predict_moc(m_vec, m_ffa, m_8p, env, aid, o16)
                elif nm == "Ensemble_Eq":
                    pols[i] = lambda o16, aid=i: predict_ensemble(ens_models, ens_w, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "FFA_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
                else:
                    pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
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
    f4 = {k: {"win_rate": round(v["wins"] / 100, 4), "mean_placement": round(float(np.mean(v["places"])), 2), "avg_reward": round(float(np.mean(v["rews"])), 3), "elims": v["elims"], "deaths": v["deaths"], "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2)} for k, v in s4.items()}
    for k, r in f4.items():
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    # 3. B4-8P (80 rotated games)
    print("\n[B4-8P] 8-Player FFA (80 rotated games):")
    l8 = ["MoC_Router", "Ensemble_Eq", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2", "Expert+ARv2", "RandomBot"]
    s8 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in l8}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            order = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "MoC_Router":
                    pols[i] = lambda o16, aid=i: predict_moc(m_vec, m_ffa, m_8p, env, aid, o16)
                elif nm == "Ensemble_Eq":
                    pols[i] = lambda o16, aid=i: predict_ensemble(ens_models, ens_w, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "8P_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "FFA_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                elif nm == "Expert+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 20 + i).act).act, eg, agent_id=i).act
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
                s8[nm]["wins"] += int(pl == 1); s8[nm]["rews"].append(tr[i]); s8[nm]["places"].append(pl)
                s8[nm]["elims"] += env.karts[i].eliminations; s8[nm]["deaths"] += env.karts[i].deaths; s8[nm]["stuck"].append(st[i] / 450)
    f8 = {k: {"win_rate": round(v["wins"] / 80, 4), "mean_placement": round(float(np.mean(v["places"])), 2), "avg_reward": round(float(np.mean(v["rews"])), 3), "elims": v["elims"], "deaths": v["deaths"], "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2)} for k, v in s8.items()}
    for k, r in f8.items():
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    out = Path("experiments/moc_and_ensemble_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "latency": lat, "duels_b3": duels, "ffa_4p_b4": f4, "ffa_8p_b4": f8}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
