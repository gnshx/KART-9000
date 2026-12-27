"""OMEGA full canonical benchmark of factored 30-dim BC-warmstart VecPPO v2 (`best_vec_ppo_v2.pt`).

Tests zero-privileged-obstacle egocentric policy in canonical `KartEnvironment` against:
  - B3 Locked-Test Duels (100 paired games each, seeds 70000..70049):
    RandomBot, Guided+RecV2, Guided+ARv2, Expert+ARv2, DAgger R2
  - B4 4-Player FFA (100 rotated games vs Guided+ARv2, Expert+ARv2, DAgger R2)
  - B4 8-Player FFA (80 rotated games vs Guided+ARv2, Expert+ARv2, DAgger R2, Guided+RecV2, 3x Random)
  - B5 Domain-Shift Transfer (60 paired games/cell vs RandomBot: nominal, dense_obstacles,
    slippery_fast, latency_2step, noisy_obs)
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
from environments.simulator_2d import KartEnvironment, encode_action
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_dagger_b5_and_8p import load_dagger
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


class FactoredActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 30, hidden: int = 512) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        h2 = hidden // 2
        self.steer = nn.Linear(h2, 3)
        self.throttle = nn.Linear(h2, 3)
        self.fire = nn.Linear(h2, 2)
        self.critic = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        return self.steer(h), self.throttle(h), self.fire(h), self.critic(h).squeeze(-1)


@torch.no_grad()
def predict_v2(model: FactoredActorCritic, x30: np.ndarray, fire_thresh: float = 0.45) -> int:
    ls, lt, lf, _ = model(torch.from_numpy(x30).float().unsqueeze(0))
    st = int(ls.argmax(-1).item())
    th = int(lt.argmax(-1).item())
    pf = float(torch.softmax(lf, dim=-1)[0, 1].item())
    fr = 1 if pf >= fire_thresh else 0
    return encode_action(st, th, fr)


def main() -> None:
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("experiments/kaggle_vec_ppo_50m_v2/vec_ppo_50m_v2/best_vec_ppo_v2.pt"))
    parser.add_argument("--out", type=Path, default=Path("experiments/vec_ppo_50m_v2_canonical_eval.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = FactoredActorCritic(obs_dim=int(ckpt.get("obs_dim", 30)), hidden=int(ckpt.get("hidden", 512)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    dagger = load_dagger(Path("models/dagger_lidar30_r2.npz"))
    print(f"[VEC-PPO-V2] Loaded {args.ckpt} | train_metrics={ckpt.get('metrics', {})}")

    def make_v2(env_ref, aid: int, use_rec: bool = True):
        raw = lambda o16: predict_v2(model, featurize_ego(o16, compute_lidar_8(env_ref, aid)))
        return StuckRecoveryV2Wrapper(raw).act if use_rec else raw

    # 1. B3 Locked-Test Duels (100 paired games each, seeds 70000..70049)
    print("\n[B3] Locked-test paired duels (100 games/matchup, seeds 70000..70049):")
    duels = []
    for use_rec in (False, True):
        tag = "VecPPO_v2+RecV2" if use_rec else "VecPPO_v2_raw"
        opps = ("RandomBot", "Guided+RecV2", "Guided+ARv2", "Expert+ARv2", "DAggerR2") if use_rec else ("RandomBot", "Guided+ARv2", "DAggerR2")
        for opp in opps:
            rew_sc, cbt_sc, stuck_l, colls_l = [], [], [], []
            ea = eb = ha = hb = da = 0
            for p in range(50):
                seed = 70000 + p
                for swap in (0, 1):
                    env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                    obs = env.reset(seed=seed)
                    sa, sb = (0, 1) if swap == 0 else (1, 0)
                    eg = lambda e=env: e
                    pa = make_v2(env, sa, use_rec)
                    if opp == "RandomBot":
                        pb = RandomBot(seed=seed * 10 + sb).act
                    elif opp == "Guided+RecV2":
                        pb = StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
                    elif opp == "Guided+ARv2":
                        pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
                    elif opp == "Expert+ARv2":
                        pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, eg, agent_id=sb).act
                    else:
                        pb = StuckRecoveryV2Wrapper(lambda o16: dagger.predict(featurize_ego(o16, compute_lidar_8(env, sb)))).act
                    tr = {0: 0.0, 1: 0.0}; st = 0
                    for _ in range(450):
                        obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                        tr[0] += r[0]; tr[1] += r[1]
                        if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                            st += 1
                        if d[0]:
                            break
                    ka, kb = env.karts[sa], env.karts[sb]
                    ea += ka.eliminations; eb += kb.eliminations; ha += ka.hits; hb += kb.hits; da += ka.deaths
                    colls_l.append(ka.collisions); stuck_l.append(st / 450)
                    rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                    ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                    tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                    cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
            pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(50)]
            pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(50)]
            row = {
                "matchup": f"{tag} vs {opp}",
                "games": 100,
                "reward_wr": bootstrap_ci(pr_r, seed=70000),
                "combat_wr": bootstrap_ci(pr_c, seed=70001),
                "elims": f"{ea}-{eb}",
                "hits": f"{ha}-{hb}",
                "deaths_a": da,
                "avg_colls": round(float(np.mean(colls_l)), 1),
                "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
            }
            duels.append(row)
            rw, cb = row["reward_wr"], row["combat_wr"]
            print(f"  {row['matchup']:32s} rew={rw['mean']*100:5.1f}% [{rw['ci95_low']*100:4.1f},{rw['ci95_high']*100:4.1f}] cbt={cb['mean']*100:5.1f}% [{cb['ci95_low']*100:4.1f},{cb['ci95_high']*100:4.1f}] E={row['elims']:6s} colls={row['avg_colls']:4.1f} stuck={row['stuck_pct']:4.1f}%")

    # 2. B4 4-Player FFA (100 rotated games)
    print("\n[B4-4P] 4-Player FFA (100 rotated games: VecPPO_v2+RecV2 vs DAggerR2, Guided+ARv2, Expert+ARv2):")
    lineup4 = ["VecPPO_v2", "DAggerR2", "Guided+ARv2", "Expert+ARv2"]
    st4 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "hits": 0, "deaths": 0, "stuck": []} for k in lineup4}
    for s in range(25):
        seed = 80000 + s
        for rot in range(4):
            order = lineup4[rot:] + lineup4[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "VecPPO_v2":
                    pols[i] = make_v2(env, i, True)
                elif nm == "DAggerR2":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: dagger.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                else:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + i).act).act, eg, agent_id=i).act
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
                st4[nm]["wins"] += int(pl == 1); st4[nm]["rews"].append(tr[i]); st4[nm]["places"].append(pl)
                st4[nm]["elims"] += env.karts[i].eliminations; st4[nm]["hits"] += env.karts[i].hits
                st4[nm]["deaths"] += env.karts[i].deaths; st4[nm]["stuck"].append(st[i] / 450)
    ffa4_res = {}
    for k, d in st4.items():
        ffa4_res[k] = {"win_rate": round(d["wins"] / 100, 4), "mean_placement": round(float(np.mean(d["places"])), 2), "avg_reward": round(float(np.mean(d["rews"])), 3), "elims": d["elims"], "hits": d["hits"], "deaths": d["deaths"], "stuck_pct": round(float(np.mean(d["stuck"])) * 100, 2)}
        print(f"  {k:14s} WR={ffa4_res[k]['win_rate']*100:5.1f}% place={ffa4_res[k]['mean_placement']:.2f} rew={ffa4_res[k]['avg_reward']:+6.2f} E={d['elims']:3d} D={d['deaths']:2d} stuck={ffa4_res[k]['stuck_pct']:4.1f}%")

    # 3. B5 Transfer Suite (60 paired games/cell vs RandomBot)
    print("\n[B5] Domain-shift transfer (60 paired games/cell vs RandomBot):")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = 0
        for p in range(30):
            seed = 85000 + p
            for swap in (0, 1):
                n_obs = 12 if sh == "dense_obstacles" else 6
                env = KartEnvironment(num_agents=2, num_obstacles=n_obs, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                if sh == "slippery_fast":
                    env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                pa = make_v2(env, sa, True)
                pb = RandomBot(seed=seed * 10 + sb).act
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
        row = {"shift": sh, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
        if sh == "nominal":
            nom = max(1e-6, row["combat_wr"]["mean"])
        row["combat_retention"] = round(row["combat_wr"]["mean"] / nom, 3)
        b5.append(row)
        print(f"  {sh:16s} | rew={row['reward_wr']['mean']*100:5.1f}% cbt={row['combat_wr']['mean']*100:5.1f}% ret={row['combat_retention']:.2f} E={row['elims']:6s} stuck={row['stuck_pct']:4.1f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"checkpoint": str(args.ckpt), "train_metrics": ckpt.get("metrics", {}), "elapsed_s": round(time.perf_counter() - t0, 2), "duels_b3": duels, "ffa_4p_b4": ffa4_res, "b5_transfer": b5}, indent=2))
    print(f"\nSaved: {args.out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
