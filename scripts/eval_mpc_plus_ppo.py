"""OMEGA Week 9 Pilot: Value-Guided MPC Lookahead on top of VecPPO_v2 (privileged_sim_clone tier).

Evaluates whether a 4-step cloned-sim lookahead using VecPPO_v2's learned critic V(s)
over 6 candidate actions beats raw VecPPO_v2_raw in 1v1 duels (locked test seeds 70000..70029).
Clearly tagged `privileged_sim_clone` — separate from unprivileged `VecPPO_v2_raw`.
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

from agents.baseline import ExpertBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic, predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


@torch.no_grad()
def mpc_ppo_act(
    model: FactoredActorCritic,
    env: KartEnvironment,
    agent_id: int,
    obs16: np.ndarray,
    horizon: int = 4,
    gamma: float = 0.99,
) -> int:
    # Base action from VecPPO_v2 + 6 forward/steer/fire tactical variations
    base = predict_v2(model, featurize_ego(obs16, compute_lidar_8(env, agent_id)))
    cands = sorted({base, 4, 5, 10, 11, 16, 17})  # L/S/R x FWD x (no-fire, fire)
    best_a = base
    best_val = -1e9
    for a in cands:
        sim = env.clone()
        disc = 1.0
        total = 0.0
        done_any = False
        o_last = None
        for step_i in range(horizon):
            # Opponent assumed to repeat conservative forward or base cruise
            acts = {k.agent_id: 10 for k in sim.karts}
            acts[agent_id] = a
            ob, rew, dn, _ = sim.step(acts)
            total += disc * rew[agent_id]
            disc *= gamma
            o_last = ob[agent_id]
            if dn[agent_id]:
                done_any = True
                break
        if not done_any and o_last is not None:
            x = torch.from_numpy(featurize_ego(o_last, compute_lidar_8(sim, agent_id))).unsqueeze(0)
            _, _, _, v = model(x)
            total += disc * float(v.item())
        if total > best_val:
            best_val = total
            best_a = a
    return best_a


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    ck = torch.load(Path("models/checkpoints/best_vec_ppo_v2.pt"), map_location="cpu", weights_only=False)
    m_vec = FactoredActorCritic(obs_dim=30, hidden=512)
    m_vec.load_state_dict(ck["state_dict"])
    m_vec.eval()

    ck_f = torch.load(Path("models/checkpoints/best_ffa_v2.pt"), map_location="cpu", weights_only=False)
    m_ffa = FactoredActorCritic(obs_dim=30, hidden=512)
    m_ffa.load_state_dict(ck_f["state_dict"])
    m_ffa.eval()

    results = []
    print("[MPC+PPO-PILOT] Privileged 4-step sim-clone lookahead + VecPPO_v2 critic V(s) (40 paired games/matchup):")
    for opp in ("VecPPO_v2_raw", "FFA_v2_raw", "Guided+ARv2"):
        rew_sc, cbt_sc, lats = [], [], []
        ea = eb = 0
        for p in range(20):
            seed = 70000 + p
            for swap in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                if opp == "VecPPO_v2_raw":
                    pb = lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
                elif opp == "FFA_v2_raw":
                    pb = lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, sb)))
                else:
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
                tr = {0: 0.0, 1: 0.0}
                for _ in range(450):
                    ts = time.perf_counter()
                    aa = mpc_ppo_act(m_vec, env, sa, obs[sa], horizon=4)
                    lats.append((time.perf_counter() - ts) * 1000.0)
                    obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                    tr[0] += r[0]
                    tr[1] += r[1]
                    if d[0]:
                        break
                ka, kb = env.karts[sa], env.karts[sb]
                ea += ka.eliminations
                eb += kb.eliminations
                rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(20)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(20)]
        row = {
            "matchup": f"MPC4+VecPPO_v2 (priv) vs {opp}",
            "tier": "privileged_sim_clone",
            "games": 40,
            "reward_wr": bootstrap_ci(pr_r),
            "combat_wr": bootstrap_ci(pr_c),
            "elims": f"{ea}-{eb}",
            "p50_ms": round(float(np.percentile(lats, 50)), 2),
            "p95_ms": round(float(np.percentile(lats, 95)), 2),
        }
        results.append(row)
        print(f"  {row['matchup']:40s} rew={row['reward_wr']['mean']*100:5.1f}% [{row['reward_wr']['ci95_low']*100:4.1f},{row['reward_wr']['ci95_high']*100:4.1f}] cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:7s} p95={row['p95_ms']:.2f}ms")

    out = Path("experiments/mpc_plus_ppo_pilot.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "results": results}, indent=2))
    print(f"Saved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
