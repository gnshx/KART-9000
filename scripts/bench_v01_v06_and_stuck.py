"""Expert Roadmap Sprint 1:
  1. V01-V06 Vectorized Environment Throughput Benchmark (1, 4, 8, 16, 32, 64 envs x rollout=2048/N)
     comparing sequential Python KartEnvironment vs batched PyTorch GPUVecKartEnv(device="cpu").
  2. Stuck-Time Root-Cause Diagnostic for `best_distilled_vh.pt` (spawn accel vs wall/obstacle pin vs
     aim-braking) + RecoveryV2 wrapper test targeting Section 18's `< 2%` stuck acceptance criterion.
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

from agents.baseline import RandomBot
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from notebooks.kart_gpu_vec_8p_ffa.train_vec_ppo_8p_ffa import GPUVecKartEnv
from scripts.eval_champs_b5_and_endurance import load_fac
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def bench_v01_v06() -> list[dict]:
    print("[V01-V06] Vectorized throughput benchmark (2,048 transitions/config on CPU):")
    configs = [("V01", 1, 2048), ("V02", 4, 512), ("V03", 8, 256), ("V04", 16, 128), ("V05", 32, 64), ("V06", 64, 32)]
    out = []
    for cid, n_envs, steps in configs:
        # 1. Batched PyTorch tensor simulator (CPU)
        venv = GPUVecKartEnv(num_envs=n_envs, num_agents=2, max_steps=300, use_lidar=True, device="cpu", seed=42)
        venv.reset()
        t0 = time.perf_counter()
        for _ in range(steps):
            acts = torch.randint(0, 18, (n_envs, 2))
            venv.step(acts)
        dt_vec = time.perf_counter() - t0
        sps_vec = (n_envs * steps) / max(1e-6, dt_vec)

        # 2. Naive Python KartEnvironment list loop (same 2,048 transitions)
        penvs = [KartEnvironment(num_agents=2, num_obstacles=6, max_steps=300, seed=42 + i) for i in range(n_envs)]
        for e in penvs:
            e.reset(seed=42 + id(e) % 1000)
        t1 = time.perf_counter()
        for s_i in range(steps):
            for e in penvs:
                _, _, d, _ = e.step({0: (s_i * 7) % 18, 1: (s_i * 11) % 18})
                if d[0]:
                    e.reset()
        dt_py = time.perf_counter() - t1
        sps_py = (n_envs * steps) / max(1e-6, dt_py)

        row = {
            "id": cid,
            "num_envs": n_envs,
            "rollout_steps": steps,
            "transitions": n_envs * steps,
            "vec_torch_cpu_sps": round(sps_vec, 1),
            "vec_ms_total": round(dt_vec * 1000.0, 2),
            "python_loop_sps": round(sps_py, 1),
            "py_ms_total": round(dt_py * 1000.0, 2),
            "speedup_x": round(sps_vec / max(1e-6, sps_py), 2),
        }
        out.append(row)
        print(f"  {cid} envs={n_envs:2d} x {steps:4d} | vec_cpu={sps_vec:9,.0f}/s | py_loop={sps_py:7,.0f}/s | speedup={row['speedup_x']:.2f}x")
    return out


def diagnose_stuck() -> dict:
    torch.set_num_threads(1)
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    print("\n[STUCK-DIAG] Decomposing zero/low-speed frames for best_distilled_vh.pt (100 games vs Guided+ARv2):")
    res = {}
    for label, use_rec, s_thresh in [("Distilled_VH_raw", False, 0.07), ("Distilled_VH+RecV2(0.07)", True, 0.07), ("Distilled_VH+RecV2(0.12)", True, 0.12)]:
        total_alive = 0
        slow_total = 0
        slow_spawn = 0      # within 5 steps of episode start or respawn
        slow_collision = 0  # colliding with wall/obstacle (<= 0.5 units from wall or obstacle)
        slow_brake = 0      # throttle != 2 (intentionally slowing/coasting/reversing)
        slow_other = 0
        wins = 0
        ea = eb = 0
        for g in range(100):
            seed = 70000 + g // 2
            sa, sb = (0, 1) if g % 2 == 0 else (1, 0)
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            base_pa = lambda o16: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, sa)))
            pa = StuckRecoveryV2Wrapper(base_pa, speed_thresh=s_thresh).act if use_rec else base_pa
            from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
            tr = {0: 0.0, 1: 0.0}
            was_dead = False
            grace = 5
            for step in range(450):
                ka = env.karts[sa]
                if not ka.alive:
                    was_dead = True
                elif was_dead:
                    was_dead = False
                    grace = 5
                aa = pa(obs[sa])
                obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive:
                    total_alive += 1
                    spd = math.hypot(ka.vx, ka.vy)
                    if spd < 1.0:
                        slow_total += 1
                        near_wall = (ka.x < 4.5 or ka.x > 95.5 or ka.y < 4.5 or ka.y > 95.5)
                        near_obs = any(math.hypot(ka.x - ox, ka.y - oy) < orad + 3.5 for ox, oy, orad in [(o.x, o.y, o.radius) for o in env.obstacles])
                        throttle = (aa // 2) % 3
                        if grace > 0:
                            slow_spawn += 1
                        elif near_wall or near_obs:
                            slow_collision += 1
                        elif throttle != 2:
                            slow_brake += 1
                        else:
                            slow_other += 1
                if grace > 0:
                    grace -= 1
                if d[0]:
                    break
            ea += env.karts[sa].eliminations; eb += env.karts[sb].eliminations
            if tr[sa] > tr[sb]:
                wins += 1
        row = {
            "games": 100,
            "reward_wr": round(wins / 100, 4),
            "elims": f"{ea}-{eb}",
            "total_slow_pct": round(100.0 * slow_total / max(1, total_alive), 2),
            "spawn_accel_pct": round(100.0 * slow_spawn / max(1, total_alive), 2),
            "true_pin_collision_pct": round(100.0 * slow_collision / max(1, total_alive), 2),
            "intentional_brake_pct": round(100.0 * slow_brake / max(1, total_alive), 2),
            "other_pct": round(100.0 * slow_other / max(1, total_alive), 2),
        }
        res[label] = row
        print(
            f"  {label:26s} WR={row['reward_wr']*100:5.1f}% E={row['elims']:7s} | "
            f"total_slow={row['total_slow_pct']:4.2f}% = spawn={row['spawn_accel_pct']:4.2f}% + "
            f"TRUE_PIN={row['true_pin_collision_pct']:4.2f}% + brake={row['intentional_brake_pct']:4.2f}% + other={row['other_pct']:4.2f}%"
        )
    return res


def main() -> None:
    t0 = time.perf_counter()
    v_res = bench_v01_v06()
    s_res = diagnose_stuck()
    out = Path("experiments/v01_v06_and_stuck_diag.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "v01_v06_throughput": v_res, "stuck_breakdown": s_res}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
