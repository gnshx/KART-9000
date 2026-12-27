"""OMEGA B5 Domain-Shift Transfer (vs Guided+ARv2 for non-saturated signal!) + 900-step 3-way endurance duels."""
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

from agents.baseline import RandomBot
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


def run_paired_series(
    pa_fn,
    pb_fn,
    n_pairs: int,
    seed_base: int,
    max_steps: int = 450,
    shift: str = "nominal",
) -> dict:
    rew_sc, cbt_sc, stuck_l = [], [], []
    ea = eb = 0
    for p in range(n_pairs):
        seed = seed_base + p
        for swap in (0, 1):
            n_obs = 12 if shift == "dense_obstacles" else 6
            env = KartEnvironment(num_agents=2, num_obstacles=n_obs, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            if shift == "slippery_fast":
                env.max_speed = 31.0
                env.drag = 0.97
                env.turn_rate = 2.2
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            pa = pa_fn(env, sa, seed, swap)
            pb = pb_fn(env, sb, seed, swap)
            dq = deque([2, 2], maxlen=2) if shift == "latency_2step" else None
            rng = np.random.default_rng(seed * 100 + swap)
            tr = {0: 0.0, 1: 0.0}
            st = 0
            for _ in range(max_steps):
                oa = obs[sa]
                if shift == "noisy_obs":
                    oa = np.clip(oa + rng.normal(0.0, 0.03, size=oa.shape).astype(np.float32), -2.0, 2.0)
                aa = pa(oa)
                if dq is not None:
                    dq.append(aa)
                    aa = dq[0]
                obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                tr[0] += r[0]
                tr[1] += r[1]
                if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                    st += 1
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations
            eb += kb.eliminations
            stuck_l.append(st / max_steps)
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(n_pairs)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(n_pairs)]
    return {
        "games": n_pairs * 2,
        "reward_wr": bootstrap_ci(pr_r),
        "combat_wr": bootstrap_ci(pr_c),
        "elims": f"{ea}-{eb}",
        "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
    }


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    models = {
        "VecPPO_v2_raw": load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt")),
        "FFA_v2_raw": load_fac(Path("models/checkpoints/best_ffa_v2.pt")),
        "8P_raw": load_fac(Path("models/checkpoints/best_8p_v2.pt")),
    }

    shifts = ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs")
    print("[B5-HARD] Domain-shift transfer vs Guided+ARv2 (60 paired games/cell):")
    b5_results = {}
    for name, mdl in models.items():
        b5_results[name] = []
        nom_cbt = None
        for sh in shifts:
            res = run_paired_series(
                lambda env, sa, seed, sw, m=mdl: (lambda o16: predict_v2(m, featurize_ego(o16, compute_lidar_8(env, sa)))),
                lambda env, sb, seed, sw: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act,
                n_pairs=30,
                seed_base=130000,
                max_steps=450,
                shift=sh,
            )
            if sh == "nominal":
                nom_cbt = max(1e-6, res["combat_wr"]["mean"])
            res["shift"] = sh
            res["combat_retention"] = round(res["combat_wr"]["mean"] / nom_cbt, 3)
            b5_results[name].append(res)
            print(f"  {name:14s} | {sh:15s} rew={res['reward_wr']['mean']*100:5.1f}% cbt={res['combat_wr']['mean']*100:5.1f}% ret={res['combat_retention']:.2f} E={res['elims']:7s} stuck={res['stuck_pct']:4.1f}%")

    print("\n[ENDURANCE-900s] 3-Way Champion Round-Robin (60 paired 60s games/pair):")
    pairs = [("VecPPO_v2_raw", "FFA_v2_raw"), ("VecPPO_v2_raw", "8P_raw"), ("FFA_v2_raw", "8P_raw")]
    endurance = []
    for a, b in pairs:
        res = run_paired_series(
            lambda env, sa, seed, sw, m=models[a]: (lambda o16: predict_v2(m, featurize_ego(o16, compute_lidar_8(env, sa)))),
            lambda env, sb, seed, sw, m=models[b]: (lambda o16: predict_v2(m, featurize_ego(o16, compute_lidar_8(env, sb)))),
            n_pairs=30,
            seed_base=140000,
            max_steps=900,
            shift="nominal",
        )
        res["matchup"] = f"{a} vs {b} (900s)"
        endurance.append(res)
        print(f"  {res['matchup']:34s} rew={res['reward_wr']['mean']*100:5.1f}% [{res['reward_wr']['ci95_low']*100:4.1f},{res['reward_wr']['ci95_high']*100:4.1f}] cbt={res['combat_wr']['mean']*100:5.1f}% E={res['elims']}")

    out = Path("experiments/champs_b5_hard_and_endurance.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "b5_vs_guided_arv2": b5_results, "endurance_900s": endurance}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
