"""Canonical evaluation for Recurrent GRU Actor-Critic PPO (OMEGA M05 `best_gru_ppo_8p.pt`).

Pits GRU_8P_raw (with exact recurrent hidden state!) against all three MLP co-champions
(`VecPPO_v2_raw`, `FFA_v2_raw`, `8P_raw`), `Guided+ARv2`, `Expert+ARv2`, `DAggerR2`, and `RandomBot`
across:
  - B3 Locked-test paired duels (100 games/matchup, seeds 70000..70049)
  - B4-4P 4-Player FFA (100 rotated games)
  - B4-8P 8-Player FFA (80 rotated games)
  - B5-HARD Domain-shift transfer vs Guided+ARv2 (60 paired games/cell)
  - CPU 1-thread latency (1,000 steps)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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


class FactoredGRUActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 30, hidden: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.post = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden // 2), nn.GELU())
        h2 = hidden // 2
        self.steer = nn.Linear(h2, 3)
        self.throttle = nn.Linear(h2, 3)
        self.fire = nn.Linear(h2, 2)
        self.critic = nn.Linear(h2, 1)

    @torch.no_grad()
    def act_greedy(self, x: torch.Tensor, h: torch.Tensor, fire_thresh: float = 0.45):
        h_next = self.gru(self.enc(x), h)
        p = self.post(h_next)
        st = int(self.steer(p).argmax(-1).item())
        th = int(self.throttle(p).argmax(-1).item())
        pf = float(torch.softmax(self.fire(p), dim=-1)[0, 1].item())
        fr = 1 if pf >= fire_thresh else 0
        return (st * 3 + th) * 2 + fr, h_next


class GRUPolicy:
    """Stateful per-episode wrapper holding GRU hidden state."""

    def __init__(self, model: FactoredGRUActorCritic, env: KartEnvironment, agent_id: int) -> None:
        self.model = model
        self.env = env
        self.agent_id = agent_id
        self.h = torch.zeros(1, model.hidden)

    def __call__(self, o16: np.ndarray) -> int:
        x = torch.from_numpy(featurize_ego(o16, compute_lidar_8(self.env, self.agent_id))).unsqueeze(0)
        act, self.h = self.model.act_greedy(x, self.h)
        return act


def load_fac(path: Path) -> FactoredActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FactoredActorCritic(obs_dim=30, hidden=512)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("experiments/kaggle_gru_ppo_8p/gru_ppo_8p/best_gru_ppo_8p.pt"))
    ap.add_argument("--out", type=Path, default=Path("experiments/gru_ppo_8p_canonical_eval.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    t0 = time.perf_counter()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m_gru = FactoredGRUActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 256)))
    m_gru.load_state_dict(ck["state_dict"])
    m_gru.eval()

    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    dagger = load_dagger(Path("models/dagger_lidar30_r2.npz"))

    # Latency
    env_l = KartEnvironment(num_agents=8, num_obstacles=6, max_steps=100, seed=42)
    obs_l = env_l.reset(seed=42)
    gp_l = GRUPolicy(m_gru, env_l, 0)
    for _ in range(20):
        _ = gp_l(obs_l[0])
    lats = []
    for _ in range(1000):
        ts = time.perf_counter()
        _ = gp_l(obs_l[0])
        lats.append((time.perf_counter() - ts) * 1000.0)
    lat_stats = {
        "device": "cpu_1thread",
        "calls": 1000,
        "p50_ms": round(float(np.percentile(lats, 50)), 4),
        "p95_ms": round(float(np.percentile(lats, 95)), 4),
        "p99_ms": round(float(np.percentile(lats, 99)), 4),
        "max_hz_est": round(1000.0 / float(np.mean(lats)), 1),
    }
    print(f"[LATENCY] GRU p50={lat_stats['p50_ms']}ms p95={lat_stats['p95_ms']}ms p99={lat_stats['p99_ms']}ms (~{lat_stats['max_hz_est']} Hz)")

    # 1. Locked-test duels
    print("\n[B3] GRU_8P_raw locked-test paired duels (100 games/matchup):")
    duels = []
    for opp in ("VecPPO_v2_raw", "FFA_v2_raw", "8P_raw", "Guided+ARv2", "Expert+ARv2", "DAggerR2", "RandomBot"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = 0
        for p in range(50):
            seed = 70000 + p
            for swap in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                eg = lambda e=env: e
                pa = GRUPolicy(m_gru, env, sa)
                if opp == "VecPPO_v2_raw":
                    pb = lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
                elif opp == "FFA_v2_raw":
                    pb = lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, sb)))
                elif opp == "8P_raw":
                    pb = lambda o16: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, sb)))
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
                ea += ka.eliminations; eb += kb.eliminations; stuck_l.append(st / 450)
                rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(50)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(50)]
        row = {"matchup": f"GRU_8P_raw vs {opp}", "games": 100, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
        duels.append(row)
        print(f"  {row['matchup']:30s} rew={row['reward_wr']['mean']*100:5.1f}% [{row['reward_wr']['ci95_low']*100:4.1f},{row['reward_wr']['ci95_high']*100:4.1f}] cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:7s} stuck={row['stuck_pct']:4.1f}%")

    # 2. 4P FFA Finals (100 rotated games)
    print("\n[B4-4P] 4-Player FFA (GRU vs 3 MLP Champs, 100 rotated games):")
    l4 = ["GRU_8P_raw", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw"]
    s4 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in l4}
    for s in range(25):
        seed = 120000 + s
        for rot in range(4):
            order = l4[rot:] + l4[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "GRU_8P_raw":
                    pols[i] = GRUPolicy(m_gru, env, i)
                elif nm == "8P_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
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

    # 3. 8P FFA Finals (80 rotated games)
    print("\n[B4-8P] 8-Player FFA (80 rotated games):")
    l8 = ["GRU_8P_raw", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "DAggerR2", "Guided+ARv2", "Expert+ARv2", "RandomBot"]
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
                if nm == "GRU_8P_raw":
                    pols[i] = GRUPolicy(m_gru, env, i)
                elif nm == "8P_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "FFA_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "DAggerR2":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: dagger.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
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

    # 4. B5-HARD Domain-Shift vs Guided+ARv2
    print("\n[B5-HARD] GRU_8P_raw domain-shift vs Guided+ARv2 (60 paired games/cell):")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = 0
        for p in range(30):
            seed = 130000 + p
            for swap in (0, 1):
                n_obs = 12 if sh == "dense_obstacles" else 6
                env = KartEnvironment(num_agents=2, num_obstacles=n_obs, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                if sh == "slippery_fast":
                    env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                pa = GRUPolicy(m_gru, env, sa)
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
                dq = deque([2, 2], maxlen=2) if sh == "latency_2step" else None
                rng = np.random.default_rng(seed * 100 + swap)
                tr = {0: 0.0, 1: 0.0}; st = 0
                for _ in range(450):
                    oa = obs[sa]
                    if sh == "noisy_obs":
                        oa = np.clip(oa + rng.normal(0.0, 0.03, size=oa.shape).astype(np.float32), -2.0, 2.0)
                    aa = pa(oa)
                    if dq is not None:
                        dq.append(aa); aa = dq[0]
                    obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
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
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(30)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(30)]
        row = {"shift": sh, "games": 60, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
        if sh == "nominal":
            nom = max(1e-6, row["combat_wr"]["mean"])
        row["combat_retention"] = round(row["combat_wr"]["mean"] / nom, 3)
        b5.append(row)
        print(f"  {sh:15s} rew={row['reward_wr']['mean']*100:5.1f}% cbt={row['combat_wr']['mean']*100:5.1f}% ret={row['combat_retention']:.2f} E={row['elims']:7s} stuck={row['stuck_pct']:4.1f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"checkpoint": str(args.ckpt), "train_metrics": ck.get("metrics", {}), "elapsed_s": round(time.perf_counter() - t0, 2), "latency": lat_stats, "duels_b3": duels, "ffa_4p_b4": f4, "ffa_8p_b4": f8, "b5_vs_guided_arv2": b5}, indent=2))
    print(f"\nSaved: {args.out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
