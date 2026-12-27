"""Benchmark GPUVecKartEnv-trained PPO checkpoints (`best_vec_ppo.pt`) inside canonical KartEnvironment.

Computes exact 8-ray wall/obstacle lidar matching `GPUVecKartEnv._compute_lidar()` so we can
verify sim-to-sim transfer and score `best_vec_ppo.pt` head-to-head against `Guided+ARv2`,
`Expert+ARv2`, and `RandomBot` on OMEGA paired-seed duels + 4P FFA.
"""
from __future__ import annotations

import argparse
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
from scripts.run_guided_comparison import GuidedTacticBot


class VecActorCritic(nn.Module):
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


def compute_lidar_cpu(env: KartEnvironment, agent_id: int, lidar_range: float = 35.0) -> np.ndarray:
    k = env.karts[agent_id]
    out = np.ones(8, dtype=np.float32)
    eps = 1e-5
    for i in range(8):
        ang = k.heading + i * (math.pi / 4.0)
        rdx = math.cos(ang)
        rdy = math.sin(ang)
        d = lidar_range
        if rdx > eps:
            d = min(d, (env.arena_width - k.x) / rdx)
        elif rdx < -eps:
            d = min(d, -k.x / rdx)
        if rdy > eps:
            d = min(d, (env.arena_height - k.y) / rdy)
        elif rdy < -eps:
            d = min(d, -k.y / rdy)
        for ob in env.obstacles:
            ocx = k.x - ob.x
            ocy = k.y - ob.y
            b = ocx * rdx + ocy * rdy
            if b >= 0.0:
                continue
            rad = ob.radius + env.kart_radius * 0.5
            c = ocx * ocx + ocy * ocy - rad * rad
            disc = b * b - c
            if disc >= 0.0:
                t = -b - math.sqrt(disc)
                if 0.0 <= t < d:
                    d = t
        out[i] = max(0.0, min(1.0, d / lidar_range))
    return out


def bootstrap_ci(vals, n_boot: int = 2000, seed: int = 0) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(arr.mean()), 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Eval GPU-vec PPO checkpoint in canonical KartEnvironment")
    parser.add_argument("--ckpt", type=Path, default=Path("models/checkpoints/best_vec_ppo.pt"))
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--out", type=Path, default=Path("experiments/vec_ppo_sim2sim_eval.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = VecActorCritic(obs_dim=int(ckpt.get("obs_dim", 24)), hidden=int(ckpt.get("hidden", 512)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"[VEC-PPO-SIM2SIM] Loaded {args.ckpt} | train_metrics={ckpt.get('metrics', {})}")

    def make_vec_fn(env_ref, aid: int, use_recv2: bool):
        def raw(obs16: np.ndarray) -> int:
            lid = compute_lidar_cpu(env_ref, aid)
            x = torch.from_numpy(np.concatenate([obs16, lid])).float().unsqueeze(0)
            logits, _ = model(x)
            return int(logits.argmax(-1).item())
        return StuckRecoveryV2Wrapper(raw).act if use_recv2 else raw

    opponents = ["RandomBot", "Guided+RecV2", "Guided+ARv2", "Expert+ARv2"]
    duels = []
    t0 = time.perf_counter()
    for use_rec in (False, True):
        tag = "VecPPO+RecV2" if use_rec else "VecPPO_raw"
        for opp_name in opponents:
            rew_sc, cbt_sc, stuck_l = [], [], []
            ea = eb = ha = hb = da = 0
            for p in range(args.pairs):
                seed = 6000 + p
                for swap in (0, 1):
                    env = KartEnvironment(num_agents=2, num_obstacles=5, max_steps=args.max_steps, seed=seed)
                    obs = env.reset(seed=seed)
                    sa, sb = (0, 1) if swap == 0 else (1, 0)
                    eg = lambda e=env: e
                    pa = make_vec_fn(env, sa, use_rec)
                    if opp_name == "RandomBot":
                        pb = RandomBot(seed=seed * 10 + sb).act
                    elif opp_name == "Guided+RecV2":
                        pb = StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
                    elif opp_name == "Guided+ARv2":
                        pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
                    else:
                        pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, eg, agent_id=sb).act
                    tr = {0: 0.0, 1: 0.0}
                    st = 0
                    for _ in range(args.max_steps):
                        obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                        tr[0] += r[0]; tr[1] += r[1]
                        if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                            st += 1
                        if d[0]:
                            break
                    ka, kb = env.karts[sa], env.karts[sb]
                    ea += ka.eliminations; eb += kb.eliminations
                    ha += ka.hits; hb += kb.hits; da += ka.deaths
                    stuck_l.append(st / args.max_steps)
                    rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                    ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                    tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                    cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
            pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(args.pairs)]
            pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(args.pairs)]
            row = {
                "matchup": f"{tag} vs {opp_name}",
                "games": 2 * args.pairs,
                "reward_wr": bootstrap_ci(pr_r),
                "combat_wr": bootstrap_ci(pr_c),
                "elims": f"{ea}-{eb}",
                "hits": f"{ha}-{hb}",
                "deaths_a": da,
                "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
            }
            duels.append(row)
            print(f"  {row['matchup']:30s} rew={row['reward_wr']['mean']*100:5.1f}% cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:7s} H={row['hits']:9s} stuck={row['stuck_pct']:4.1f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"checkpoint": str(args.ckpt), "train_metrics": ckpt.get("metrics", {}), "elapsed_s": round(time.perf_counter() - t0, 2), "duels": duels}, indent=2))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
