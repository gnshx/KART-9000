"""OMEGA First Checkpoint #3: Evaluate legacy PPO checkpoints with vs without contracts.py.

Loads `legacy-ppo-v0` checkpoints (e.g., 10.48M PPO and 65K Kaggle PPO) and evaluates:
  1. Native `KartArena2D` training arena (exact original environment)
  2. `KartEnvironment` (`kart-v1`) WITH validated `contracts.py` translation
  3. `KartEnvironment` (`kart-v1`) RAW (no translation — ablation showing bug impact!)
Requires PyTorch (runs cleanly on CPU on any host with torch installed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import RandomBot
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.contracts import (
    env_obs_to_legacy_ppo_obs,
    legacy_ppo_to_canonical_action,
    schema_metadata,
)
from environments.simulator_2d import KartEnvironment
from scripts.train_ppo_10m_rtx3060 import ActorCritic, KartArena2D


def load_legacy_model(ckpt_path: Path) -> ActorCritic:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else (
        ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    )
    model = ActorCritic(obs_dim=16, action_dim=18, hidden_size=256)
    model.load_state_dict(sd)
    model.eval()
    return model


@torch.no_grad()
def eval_native_arena(model: ActorCritic, games: int = 40, max_steps: int = 300) -> dict:
    rews, hits, elims, pickups = [], 0.0, 0.0, 0.0
    for g in range(games):
        env = KartArena2D(max_steps=max_steps, seed=3000 + g)
        obs = env.reset(seed=3000 + g)
        ep_r = 0.0
        for _ in range(max_steps):
            logits, _ = model(torch.from_numpy(obs).float().unsqueeze(0))
            a = int(logits.argmax(-1).item())
            obs, r, done, info = env.step(a)
            ep_r += r
            hits += info.get("hit", 0.0)
            elims += info.get("elim", 0.0)
            pickups += info.get("pickup", 0.0)
            if done:
                break
        rews.append(ep_r)
    return {
        "arena": "KartArena2D_native",
        "games": games,
        "avg_reward": round(float(np.mean(rews)), 3),
        "std_reward": round(float(np.std(rews)), 3),
        "total_hits": int(hits),
        "total_elims": int(elims),
        "total_pickups": int(pickups),
    }


@torch.no_grad()
def eval_main_sim(model: ActorCritic, *, use_adapter: bool, use_recovery: bool, games: int = 60, max_steps: int = 450) -> dict:
    wins = cbt_wins = elims = hits = deaths = pickups = colls = 0
    rews = []
    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=4000 + g)
        obs = env.reset(seed=4000 + g)
        opp = RandomBot(seed=900 + g)

        def raw_policy(o: np.ndarray) -> int:
            if use_adapter:
                lo = env_obs_to_legacy_ppo_obs(o, env_max_speed=env.max_speed, opp_hp_norm=float(env.karts[1].hp / env.karts[1].max_hp))
                logits, _ = model(torch.from_numpy(lo).float().unsqueeze(0))
                return legacy_ppo_to_canonical_action(int(logits.argmax(-1).item()))
            logits, _ = model(torch.from_numpy(o).float().unsqueeze(0))
            return int(logits.argmax(-1).item())

        p0 = StuckRecoveryV2Wrapper(raw_policy).act if use_recovery else raw_policy
        tr = [0.0, 0.0]
        for _ in range(max_steps):
            obs, r, d, _ = env.step({0: p0(obs[0]), 1: opp.act(obs[1])})
            tr[0] += r[0]; tr[1] += r[1]
            if d[0]:
                break
        k0, k1 = env.karts[0], env.karts[1]
        rews.append(tr[0])
        wins += int(tr[0] > tr[1])
        cbt_wins += int((k0.eliminations, k0.hits, k0.pickups_collected) > (k1.eliminations, k1.hits, k1.pickups_collected))
        elims += k0.eliminations; hits += k0.hits; deaths += k0.deaths
        pickups += k0.pickups_collected; colls += k0.collisions
    return {
        "arena": "KartEnvironment_kart_v1",
        "use_adapter": use_adapter,
        "use_recovery_v2": use_recovery,
        "games": games,
        "reward_win_rate": round(wins / games, 4),
        "combat_win_rate": round(cbt_wins / games, 4),
        "avg_reward": round(float(np.mean(rews)), 3),
        "elims": elims,
        "hits": hits,
        "deaths": deaths,
        "pickups": pickups,
        "avg_colls": round(colls / games, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate legacy PPO ckpt across contract boundary")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--label", default="legacy_ppo")
    parser.add_argument("--out", type=Path, default=Path("experiments/legacy_ppo_compat_eval.json"))
    args = parser.parse_args()

    model = load_legacy_model(args.ckpt)
    print(f"[LEGACY-COMPAT] Loaded {args.label} from {args.ckpt}")
    res = {
        "label": args.label,
        "checkpoint": str(args.ckpt),
        "schema": schema_metadata(),
        "native_arena": eval_native_arena(model),
        "main_sim_raw_buggy": eval_main_sim(model, use_adapter=False, use_recovery=False),
        "main_sim_adapted": eval_main_sim(model, use_adapter=True, use_recovery=False),
        "main_sim_adapted_recv2": eval_main_sim(model, use_adapter=True, use_recovery=True),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res["native_arena"], indent=2))
    print("RAW (unadapted):", res["main_sim_raw_buggy"])
    print("ADAPTED        :", res["main_sim_adapted"])
    print("ADAPTED+RecV2  :", res["main_sim_adapted_recv2"])


if __name__ == "__main__":
    main()
