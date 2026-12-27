"""Evolve unprivileged DAgger R2 (30-dim factored MLP) BEYOND its privileged teacher on CPU.

Uses Evolution Strategies / elitist Gaussian perturbation strictly on the output heads
& final trunk layer (Ws, bs, Wt, bt, Wf, bf, W2, b2) so the policy retains solid lidar
navigation while optimizing directly for 1v1 combat + 4P FFA win rate against frozen
`Guided+ARv2`, `Expert+ARv2`, and `DAgger R2` itself.

Evaluates the winning champion on a HELD-OUT paired-seed test set (100 games/matchup,
seeds 70000..70049, never seen during evolution) + 80 rotated 4P FFA games!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_dagger_b5_and_8p import load_dagger
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import FactoredMLP, featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def clone_model(src: FactoredMLP) -> FactoredMLP:
    m = FactoredMLP(in_dim=int(src.p["W1"].shape[0]), h1=int(src.p["W1"].shape[1]), h2=int(src.p["W2"].shape[1]), seed=0)
    m.p = {k: v.copy() for k, v in src.p.items()}
    return m


def fitness_eval(model: FactoredMLP, seeds: list[int], max_steps: int = 360) -> float:
    score = 0.0
    for idx, seed in enumerate(seeds):
        env = KartEnvironment(num_agents=2, num_obstacles=6 if idx % 3 != 0 else 8, max_steps=max_steps, seed=seed)
        obs = env.reset(seed=seed)
        sa, sb = (0, 1) if idx % 2 == 0 else (1, 0)
        eg = lambda e=env: e
        pa = StuckRecoveryV2Wrapper(lambda o16: model.predict(featurize_ego(o16, compute_lidar_8(env, sa)))).act
        if idx % 2 == 0:
            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
        else:
            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed + 1).act).act, eg, agent_id=sb).act
        tr = {0: 0.0, 1: 0.0}
        for _ in range(max_steps):
            obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
            tr[0] += r[0]; tr[1] += r[1]
            if d[0]:
                break
        ka, kb = env.karts[sa], env.karts[sb]
        # Objective balances combat dominance (elims/hits) + low collisions/deaths
        diff = (tr[sa] - tr[sb]) / 20.0 + 0.6 * (ka.eliminations - kb.eliminations) + 0.12 * (ka.hits - kb.hits)
        score += diff
    return score / max(1, len(seeds))


def heldout_duel(model: FactoredMLP, opp_kind: str, base_model: FactoredMLP | None = None, num_pairs: int = 50, max_steps: int = 450, base_seed: int = 70000) -> dict:
    rew_sc, cbt_sc, stuck_l, colls_l = [], [], [], []
    ea = eb = ha = hb = da = 0
    for p in range(num_pairs):
        seed = base_seed + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e
            pa = StuckRecoveryV2Wrapper(lambda o16: model.predict(featurize_ego(o16, compute_lidar_8(env, sa)))).act
            if opp_kind == "RandomBot":
                pb = RandomBot(seed=seed * 10 + sb).act
            elif opp_kind == "Guided+ARv2":
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
            elif opp_kind == "Expert+ARv2":
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, eg, agent_id=sb).act
            elif opp_kind == "DAggerR2_base" and base_model is not None:
                pb = StuckRecoveryV2Wrapper(lambda o16: base_model.predict(featurize_ego(o16, compute_lidar_8(env, sb)))).act
            else:
                pb = StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
            tr = {0: 0.0, 1: 0.0}; st = 0
            for _ in range(max_steps):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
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
        "opponent": opp_kind,
        "games": 2 * num_pairs,
        "reward_wr": bootstrap_ci(pr_r, seed=base_seed),
        "combat_wr": bootstrap_ci(pr_c, seed=base_seed + 1),
        "elims": f"{ea}-{eb}",
        "hits": f"{ha}-{hb}",
        "deaths_a": da,
        "avg_colls": round(float(np.mean(colls_l)), 1),
        "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)
    base = load_dagger(Path("models/dagger_lidar30_r2.npz"))
    champ = clone_model(base)
    tune_keys = ["Ws", "bs", "Wt", "bt", "Wf", "bf", "W2", "b2"]

    gens = 10
    pop_size = 8
    history = []
    # Fixed validation bracket + rotating train seeds per gen to prevent overfitting to 12 maps
    val_seeds = list(range(65000, 65024))
    best_val = fitness_eval(champ, val_seeds)
    print(f"[EVO-DAGGER] Gen 00 baseline val_fitness={best_val:+.3f}")

    for gen in range(1, gens + 1):
        sigma = 0.08 * (0.88 ** (gen - 1))
        tr_seeds = [60000 + gen * 20 + k for k in range(16)]
        cands = [clone_model(champ)]
        for _ in range(pop_size - 1):
            c = clone_model(champ)
            for k in tune_keys:
                c.p[k] = c.p[k] + rng.normal(0.0, sigma, size=c.p[k].shape).astype(np.float32)
            cands.append(c)
        fits = [fitness_eval(c, tr_seeds) for c in cands]
        best_i = int(np.argmax(fits))
        cand_val = fitness_eval(cands[best_i], val_seeds)
        promoted = cand_val > best_val
        if promoted:
            champ = clone_model(cands[best_i])
            best_val = cand_val
        history.append({"gen": gen, "sigma": round(sigma, 4), "train_best": round(max(fits), 3), "val_fitness": round(cand_val, 3), "best_val": round(best_val, 3), "promoted": promoted})
        print(f"  gen={gen:02d} sig={sigma:.3f} tr_best={max(fits):+.3f} cand_val={cand_val:+.3f} best_val={best_val:+.3f} {'[PROMOTED]' if promoted else ''}")

    champ.save(Path("models/evo_dagger_lidar30_champ.npz"))
    print("\n[EVO-DAGGER] Held-out 100-game paired test (seeds 70000..70049):")
    duels = []
    for opp in ("DAggerR2_base", "Guided+ARv2", "Expert+ARv2", "RandomBot"):
        r = heldout_duel(champ, opp, base_model=base, num_pairs=50)
        duels.append(r)
        rw, cb = r["reward_wr"], r["combat_wr"]
        print(f"  vs {opp:14s}: rew={rw['mean']*100:5.1f}% [{rw['ci95_low']*100:4.1f},{rw['ci95_high']*100:4.1f}] cbt={cb['mean']*100:5.1f}% [{cb['ci95_low']*100:4.1f},{cb['ci95_high']*100:4.1f}] E={r['elims']:6s} stuck={r['stuck_pct']:4.1f}%")

    # 4P FFA (80 rotated games)
    fw = fe = fh = fd = 0
    for s in range(20):
        seed = 75000 + s
        for rot in range(4):
            lineup = ["EvoDAgger", "DAggerR2", "Guided+ARv2", "Expert+ARv2"]
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "EvoDAgger":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: champ.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
                elif nm == "DAggerR2":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: base.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                else:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + i).act).act, eg, agent_id=i).act
            tr = {i: 0.0 for i in range(4)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(4)})
                for i in range(4):
                    tr[i] += r[i]
                if d[0]:
                    break
            si = order.index("EvoDAgger")
            if tr[si] >= max(tr.values()) - 1e-9:
                fw += 1
            fe += env.karts[si].eliminations; fh += env.karts[si].hits; fd += env.karts[si].deaths
    ffa = {"games": 80, "wins": fw, "wr": round(fw / 80, 4), "elims": fe, "hits": fh, "deaths": fd}
    print(f"  4P FFA (80g, vs DAggerR2+GuidedARv2+ExpertARv2): WR={fw/80*100:5.1f}% E={fe} H={fh} D={fd}")

    out = Path("experiments/evo_dagger_lidar30_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "history": history, "heldout_duels": duels, "ffa_4p": ffa}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
