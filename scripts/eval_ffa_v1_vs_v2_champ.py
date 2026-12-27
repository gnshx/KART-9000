"""Head-to-head canonical benchmark: 4P-FFA v1 (`best_vec_ppo_ffa.pt`, 24-dim flat) vs VecPPO v2 champion (`best_vec_ppo_v2.pt`, 30-dim factored)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic, predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


class FlatActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 24, action_dim: int = ACTION_SPACE_SIZE, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        self.actor = nn.Linear(hidden // 2, action_dim)
        self.critic = nn.Linear(hidden // 2, 1)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.actor(h), self.critic(h).squeeze(-1)


@torch.no_grad()
def predict_flat(m: FlatActorCritic, obs16: np.ndarray, lid8: np.ndarray) -> int:
    x = torch.from_numpy(np.concatenate([obs16, lid8])).float().unsqueeze(0)
    logits, _ = m(x)
    return int(logits.argmax(-1).item())


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    c1 = torch.load(Path("experiments/kaggle_vec_ppo_ffa_v1/vec_ppo_ffa/best_vec_ppo_ffa.pt"), map_location="cpu", weights_only=False)
    m_ffa = FlatActorCritic(obs_dim=int(c1.get("obs_dim", 24)), hidden=int(c1.get("hidden", 512)))
    m_ffa.load_state_dict(c1["state_dict"])
    m_ffa.eval()

    c2 = torch.load(Path("models/checkpoints/best_vec_ppo_v2.pt"), map_location="cpu", weights_only=False)
    m_v2 = FactoredActorCritic(obs_dim=int(c2.get("obs_dim", 30)), hidden=int(c2.get("hidden", 512)))
    m_v2.load_state_dict(c2["state_dict"])
    m_v2.eval()

    print(f"[FFA-v1 vs V2] FFA_v1 train={c1.get('metrics', {})}")

    # 1. Paired duels (80 games each)
    duels = []
    for opp in ("VecPPO_v2_raw", "Guided+ARv2", "RandomBot"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = 0
        for p in range(40):
            seed = 101000 + p
            for swap in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                eg = lambda e=env: e
                pa = lambda o16: predict_flat(m_ffa, o16, compute_lidar_8(env, sa))
                if opp == "VecPPO_v2_raw":
                    pb = lambda o16: predict_v2(m_v2, featurize_ego(o16, compute_lidar_8(env, sb)))
                elif opp == "Guided+ARv2":
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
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
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(40)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(40)]
        row = {"matchup": f"FFA_v1_raw vs {opp}", "games": 80, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
        duels.append(row)
        print(f"  {row['matchup']:30s} rew={row['reward_wr']['mean']*100:5.1f}% cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:7s} stuck={row['stuck_pct']:4.1f}%")

    # 2. 4P FFA showdown (100 rotated games)
    lineup = ["FFA_v1_raw", "VecPPO_v2_raw", "Guided+ARv2", "Expert+ARv2"]
    st4 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in lineup}
    for s in range(25):
        seed = 105000 + s
        for rot in range(4):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "FFA_v1_raw":
                    pols[i] = lambda o16, aid=i: predict_flat(m_ffa, o16, compute_lidar_8(env, aid))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_v2, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                else:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + i).act).act, eg, agent_id=i).act
            tr = {i: 0.0 for i in range(4)}; stuck = {i: 0 for i in range(4)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(4)})
                for i in range(4):
                    tr[i] += r[i]
                    if env.karts[i].alive and math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                        stuck[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(4), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]
                st4[nm]["wins"] += int(pl == 1); st4[nm]["rews"].append(tr[i]); st4[nm]["places"].append(pl)
                st4[nm]["elims"] += env.karts[i].eliminations; st4[nm]["deaths"] += env.karts[i].deaths; st4[nm]["stuck"].append(stuck[i] / 450)

    print("\n[4P FFA SHOWDOWN — 100 rotated games]")
    ffa4_out = {}
    for k, d in st4.items():
        ffa4_out[k] = {"win_rate": round(d["wins"] / 100, 4), "mean_placement": round(float(np.mean(d["places"])), 2), "avg_reward": round(float(np.mean(d["rews"])), 3), "elims": d["elims"], "deaths": d["deaths"], "stuck_pct": round(float(np.mean(d["stuck"])) * 100, 2)}
        print(f"  {k:15s} WR={ffa4_out[k]['win_rate']*100:5.1f}% pl={ffa4_out[k]['mean_placement']:.2f} rew={ffa4_out[k]['avg_reward']:+6.2f} E={d['elims']:3d} D={d['deaths']:3d} stuck={ffa4_out[k]['stuck_pct']:4.1f}%")

    out = Path("experiments/ffa_v1_vs_v2_champ_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "train_metrics_ffa_v1": c1.get("metrics", {}), "duels": duels, "ffa_4p_showdown": ffa4_out}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
