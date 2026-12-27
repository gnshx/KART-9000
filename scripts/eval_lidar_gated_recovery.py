"""Test surgical lidar-gated pin recovery on `best_distilled_vh.pt` targeting Section 18 `< 2%` stuck."""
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
from scripts.eval_champs_b5_and_endurance import load_fac
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def main() -> None:
    torch.set_num_threads(1)
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))

    configs = [
        ("raw", False, 0.0, 0.0, 0, 0),
        ("lidar_gate(d=0.14,s=0.05,n=8,r=6)", True, 0.14, 0.05, 8, 6),
        ("lidar_gate(d=0.16,s=0.06,n=6,r=5)", True, 0.16, 0.06, 6, 5),
        ("lidar_gate(d=0.18,s=0.08,n=5,r=5)", True, 0.18, 0.08, 5, 5),
    ]
    out = {}
    for label, enabled, d_th, s_th, n_th, r_len in configs:
        alive_tot = slow_tot = pin_tot = triggers = wins = ea = eb = 0
        for g in range(100):
            seed = 70000 + g // 2
            sa, sb = (0, 1) if g % 2 == 0 else (1, 0)
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
            tr = {0: 0.0, 1: 0.0}
            pin_cnt = 0; rec_left = 0; rec_dir = 0; grace = 5; was_dead = False
            for _ in range(450):
                ka = env.karts[sa]
                if not ka.alive:
                    was_dead = True; pin_cnt = 0; rec_left = 0
                elif was_dead:
                    was_dead = False; grace = 5
                lidar = compute_lidar_8(env, sa)
                if enabled and rec_left > 0:
                    aa = (rec_dir * 3 + 0) * 2 + 0  # reverse + open-side turn
                    rec_left -= 1
                else:
                    aa = predict_v2(m_dis, featurize_ego(obs[sa], lidar))
                    if enabled and ka.alive and grace == 0:
                        spd_n = math.hypot(obs[sa][2], obs[sa][3])
                        front_d = float(min(lidar[0], lidar[1], lidar[7]))
                        if spd_n < s_th and front_d < d_th:
                            pin_cnt += 1
                            if pin_cnt >= n_th:
                                # Turn toward freer side ray (right=1..2 vs left=6..7)
                                rec_dir = 2 if (lidar[1] + lidar[2]) >= (lidar[7] + lidar[6]) else 0
                                rec_left = r_len
                                pin_cnt = 0
                                triggers += 1
                        else:
                            pin_cnt = 0
                obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive:
                    alive_tot += 1
                    if math.hypot(ka.vx, ka.vy) < 1.0:
                        slow_tot += 1
                        near_w = (ka.x < 4.5 or ka.x > 95.5 or ka.y < 4.5 or ka.y > 95.5)
                        near_o = any(math.hypot(ka.x - o.x, ka.y - o.y) < o.radius + 3.5 for o in env.obstacles)
                        if grace == 0 and (near_w or near_o):
                            pin_tot += 1
                if grace > 0:
                    grace -= 1
                if d[0]:
                    break
            ea += env.karts[sa].eliminations; eb += env.karts[sb].eliminations
            if tr[sa] > tr[sb]:
                wins += 1
        row = {
            "reward_wr": round(wins / 100, 4),
            "elims": f"{ea}-{eb}",
            "total_slow_pct": round(100.0 * slow_tot / max(1, alive_tot), 2),
            "true_pin_pct": round(100.0 * pin_tot / max(1, alive_tot), 2),
            "triggers": triggers,
        }
        out[label] = row
        print(f"  {label:36s} WR={row['reward_wr']*100:5.1f}% E={row['elims']:7s} slow={row['total_slow_pct']:4.2f}% TRUE_PIN={row['true_pin_pct']:4.2f}% trig={triggers}")

    p = Path("experiments/lidar_gated_recovery_eval.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved: {p}")


if __name__ == "__main__":
    main()
