"""Evaluate unprivileged DAgger R2 (30-dim factored MLP) on OMEGA B5 transfer & 8P FFA."""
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
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import FactoredMLP, featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def load_dagger(path: Path) -> FactoredMLP:
    w = np.load(path)
    h1 = int(w["W1"].shape[1])
    h2 = int(w["W2"].shape[1])
    m = FactoredMLP(in_dim=int(w["W1"].shape[0]), h1=h1, h2=h2, seed=42)
    m.p = {k: w[k] for k in w.files}
    return m


def run_shift(model: FactoredMLP, shift: str, num_pairs: int = 40, max_steps: int = 450, base_seed: int = 51000) -> dict:
    rew_sc, cbt_sc, stuck_l, colls_l = [], [], [], []
    ea = eb = ha = hb = da = 0
    for p in range(num_pairs):
        seed = base_seed + p
        for swap in (0, 1):
            n_obs = 12 if shift == "dense_obstacles" else 6
            env = KartEnvironment(num_agents=2, num_obstacles=n_obs, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            if shift == "slippery_fast":
                env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            pa = StuckRecoveryV2Wrapper(lambda o16: model.predict(featurize_ego(o16, compute_lidar_8(env, sa)))).act
            pb = RandomBot(seed=seed * 10 + sb).act
            dq = deque([2, 2], maxlen=2) if shift == "latency_2step" else None
            rng = np.random.default_rng(seed * 100 + swap)
            tr = {0: 0.0, 1: 0.0}; st = 0
            for _ in range(max_steps):
                oa = obs[sa]
                if shift == "noisy_obs":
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
            ea += ka.eliminations; eb += kb.eliminations; ha += ka.hits; hb += kb.hits; da += ka.deaths
            colls_l.append(ka.collisions); stuck_l.append(st / max_steps)
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(num_pairs)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(num_pairs)]
    return {
        "shift": shift,
        "games": 2 * num_pairs,
        "reward_wr": bootstrap_ci(pr_r),
        "combat_wr": bootstrap_ci(pr_c),
        "elims": f"{ea}-{eb}",
        "hits": f"{ha}-{hb}",
        "deaths_a": da,
        "avg_colls": round(float(np.mean(colls_l)), 1),
        "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
    }


def run_8p_ffa(model: FactoredMLP, num_seeds: int = 10, max_steps: int = 450, base_seed: int = 55000) -> dict:
    lineup = ["DAggerR2", "DAggerR2", "Guided+ARv2", "Expert+ARv2", "Guided+RecV2", "RandomBot", "RandomBot", "RandomBot"]
    keys = ["DAggerR2", "Guided+ARv2", "Expert+ARv2", "Guided+RecV2", "RandomBot_avg"]
    stats = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "hits": 0, "deaths": 0, "stuck": []} for k in keys}
    for s in range(num_seeds):
        seed = base_seed + s
        for rot in range(8):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "DAggerR2":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: model.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                elif nm == "Expert+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 20 + i).act).act, eg, agent_id=i).act
                elif nm == "Guided+RecV2":
                    pols[i] = StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
                else:
                    pols[i] = RandomBot(seed=seed * 20 + i).act
            tr = {i: 0.0 for i in range(8)}; st = {i: 0 for i in range(8)}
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
                k = "RandomBot_avg" if nm == "RandomBot" else nm
                stats[k]["rews"].append(tr[i]); stats[k]["places"].append(place)
                stats[k]["wins"] += int(place == 1)
                stats[k]["elims"] += env.karts[i].eliminations; stats[k]["hits"] += env.karts[i].hits; stats[k]["deaths"] += env.karts[i].deaths
                stats[k]["stuck"].append(st[i] / max_steps)
    out = {}
    for k, d in stats.items():
        g = len(d["rews"])
        out[k] = {
            "slots": g,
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
    model = load_dagger(Path("models/dagger_lidar30_r2.npz"))
    shifts = ["nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"]
    rows = []
    nom_wr = None
    print("[DAGGER-R2 B5] Transfer suite (80 paired games/cell vs RandomBot)...")
    for sh in shifts:
        r = run_shift(model, sh, num_pairs=40)
        if sh == "nominal":
            nom_wr = max(1e-6, r["combat_wr"]["mean"])
        r["combat_retention"] = round(r["combat_wr"]["mean"] / nom_wr, 3)
        rows.append(r)
        print(f"  {sh:16s} | rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:6s} colls={r['avg_colls']:5.1f} stuck={r['stuck_pct']:4.1f}%")

    print("\n[DAGGER-R2 B4-8P] Running 8-player FFA (80 rotated games)...")
    ffa8 = run_8p_ffa(model, num_seeds=10)
    for k, d in ffa8["results"].items():
        print(f"  {k:15s} WR={d['win_rate']*100:5.1f}% place={d['mean_placement']:.2f} rew={d['avg_reward']:+6.2f} E={d['elims']:3d} D={d['deaths']:3d} stuck={d['stuck_pct']:4.1f}%")

    out = Path("experiments/dagger_r2_b5_and_8p.json")
    out.write_text(json.dumps({"model": "models/dagger_lidar30_r2.npz", "elapsed_s": round(time.perf_counter() - t0, 2), "b5_transfer": rows, "ffa_8p": ffa8}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
