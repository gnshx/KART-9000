"""OMEGA B4 (8-player FFA) and B5 (domain-shift transfer) evaluation suite.

Measures robustness of frozen KART-9000 controllers under unseen shifts:
  - nominal          (6 obstacles, standard physics, 0-step delay, 0 noise)
  - dense_obstacles  (12 obstacles)
  - slippery_fast    (max_speed=31, drag=0.97, turn_rate=2.2)
  - latency_2step    (2-step / 133 ms control delay queue)
  - noisy_obs        (Gaussian noise std=0.03 on observation vector)
Plus 8-player FFA (B4) with cyclic spawn rotation!
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci, load_alpha_policy
from scripts.run_guided_comparison import GuidedTacticBot


def make_bot(name: str, seed: int, eg, aid: int):
    if name == "RandomBot":
        return RandomBot(seed=seed).act
    if name == "Guided+RecV2":
        return StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
    if name == "Guided+ARv2":
        return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=aid).act
    if name == "Expert+ARv2":
        return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed).act).act, eg, agent_id=aid).act
    if name == "AlphaV3+RecV2":
        return StuckRecoveryV2Wrapper(load_alpha_policy(Path("models/kart_alpha_v3_bc.npz"))).act
    if name == "AlphaV5_FFA+RecV2":
        return StuckRecoveryV2Wrapper(load_alpha_policy(Path("models/kart_alpha_v5_ffa.npz"))).act
    raise ValueError(name)


def run_shift_eval(bot_name: str, shift: str, num_pairs: int = 30, max_steps: int = 450, base_seed: int = 9000) -> dict:
    cbt_scores, rew_scores, stuck_l, colls_l = [], [], [], []
    elims = hits = deaths = 0
    for p in range(num_pairs):
        seed = base_seed + p
        for swap in (0, 1):
            n_obs = 12 if shift == "dense_obstacles" else 6
            env = KartEnvironment(num_agents=2, num_obstacles=n_obs, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            if shift == "slippery_fast":
                env.max_speed = 31.0
                env.drag = 0.97
                env.turn_rate = 2.2
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e
            pa = make_bot(bot_name, seed * 10 + swap, eg, sa)
            pb = make_bot("RandomBot", seed * 10 + 1 - swap, eg, sb)
            delay_q = deque([2, 2], maxlen=2) if shift == "latency_2step" else None
            rng = np.random.default_rng(seed * 100 + swap)
            tr = {0: 0.0, 1: 0.0}
            st = 0
            for _ in range(max_steps):
                oa = obs[sa]
                if shift == "noisy_obs":
                    oa = np.clip(oa + rng.normal(0.0, 0.03, size=oa.shape).astype(np.float32), -2.0, 2.0)
                aa = pa(oa)
                if delay_q is not None:
                    delay_q.append(aa)
                    aa = delay_q[0]
                obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive and math.hypot(ka.vx, ka.vy) < 1.0:
                    st += 1
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            elims += ka.eliminations; hits += ka.hits; deaths += ka.deaths
            colls_l.append(ka.collisions); stuck_l.append(st / max_steps)
            rew_scores.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_scores.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))

    pr_rew = [0.5 * (rew_scores[2 * i] + rew_scores[2 * i + 1]) for i in range(num_pairs)]
    pr_cbt = [0.5 * (cbt_scores[2 * i] + cbt_scores[2 * i + 1]) for i in range(num_pairs)]
    return {
        "bot": bot_name,
        "shift": shift,
        "games": 2 * num_pairs,
        "reward_wr": bootstrap_ci(pr_rew, seed=base_seed),
        "combat_wr": bootstrap_ci(pr_cbt, seed=base_seed + 1),
        "elims": elims,
        "hits": hits,
        "deaths": deaths,
        "avg_colls": round(float(np.mean(colls_l)), 1),
        "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
    }


def run_8p_ffa(num_seeds: int = 10, max_steps: int = 450, base_seed: int = 12000) -> dict:
    lineup = [
        "Guided+ARv2",
        "Expert+ARv2",
        "Guided+RecV2",
        "AlphaV3+RecV2",
        "AlphaV5_FFA+RecV2",
        "RandomBot",
        "RandomBot",
        "RandomBot",
    ]
    labels = ["Guided+ARv2", "Expert+ARv2", "Guided+RecV2", "AlphaV3+RecV2", "AlphaV5_FFA+RecV2", "RandomBot_avg"]
    stats = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "hits": 0, "deaths": 0, "stuck": []} for k in labels}
    for s in range(num_seeds):
        seed = base_seed + s
        for rot in range(8):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {i: make_bot(order[i], seed * 20 + i, eg, i) for i in range(8)}
            tr = {i: 0.0 for i in range(8)}
            st = {i: 0 for i in range(8)}
            for _ in range(max_steps):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(8)})
                for i in range(8):
                    tr[i] += r[i]
                    if env.karts[i].alive and math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                        st[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(8), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for place, i in enumerate(ranked, start=1):
                nm = order[i]
                key = "RandomBot_avg" if nm == "RandomBot" else nm
                stats[key]["rews"].append(tr[i])
                stats[key]["places"].append(place)
                stats[key]["wins"] += int(place == 1)
                stats[key]["elims"] += env.karts[i].eliminations
                stats[key]["hits"] += env.karts[i].hits
                stats[key]["deaths"] += env.karts[i].deaths
                stats[key]["stuck"].append(st[i] / max_steps)

    out = {}
    for k, d in stats.items():
        g = len(d["rews"])
        out[k] = {
            "games_slots": g,
            "win_rate": round(d["wins"] / max(1, g), 4),
            "mean_placement": round(float(np.mean(d["places"])), 2),
            "avg_reward": round(float(np.mean(d["rews"])), 3),
            "elims": d["elims"],
            "hits": d["hits"],
            "deaths": d["deaths"],
            "stuck_pct": round(float(np.mean(d["stuck"])) * 100, 2),
        }
    return {"games": 8 * num_seeds, "results": out}


def main() -> None:
    t0 = time.perf_counter()
    bots = ["Guided+ARv2", "Expert+ARv2", "Guided+RecV2", "AlphaV3+RecV2"]
    shifts = ["nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"]
    b5_rows = []
    print("[OMEGA-B5] Transfer suite (60 paired games per cell vs RandomBot)...")
    for bot in bots:
        nom_wr = None
        for sh in shifts:
            r = run_shift_eval(bot, sh, num_pairs=30, max_steps=450)
            if sh == "nominal":
                nom_wr = max(1e-6, r["combat_wr"]["mean"])
            r["combat_retention"] = round(r["combat_wr"]["mean"] / nom_wr, 3)
            b5_rows.append(r)
            print(f"  {bot:15s} | {sh:16s} | rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} stuck={r['stuck_pct']:4.1f}%")

    print("\n[OMEGA-B4-8P] Running 8-player FFA (80 rotated games)...")
    ffa8 = run_8p_ffa(num_seeds=10, max_steps=450)
    for k, d in ffa8["results"].items():
        print(f"  {k:18s} WR={d['win_rate']*100:5.1f}% place={d['mean_placement']:.2f} rew={d['avg_reward']:+6.2f} E={d['elims']:3d} D={d['deaths']:3d} stuck={d['stuck_pct']:4.1f}%")

    out = Path("experiments/omega_b5_transfer_and_8p.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "b5_transfer": b5_rows, "ffa_8p": ffa8}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
