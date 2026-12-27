"""2-round DAgger (Dataset Aggregation) on the Factored BC+Lidar30 student.

Fixes covariate shift: rolls out the student policy in 2P/4P arenas, asks the privileged
`Guided+ARv2` teacher for corrective labels on the *student's own visited states*, aggregates
them into the dataset, and retrains the factored 3-head MLP (pure egocentric 30-dim input).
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
from environments.simulator_2d import KartEnvironment, decode_action
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import FactoredMLP, featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def collect_rollout(games: int, seed_base: int, student: FactoredMLP | None, beta_teacher: float = 0.0):
    rng = np.random.default_rng(seed_base)
    X, ys, yt, yf, vids = [], [], [], [], []
    for g in range(games):
        n_a = 4 if g % 2 == 0 else 2
        n_o = 6 if g % 3 != 0 else 9
        env = KartEnvironment(num_agents=n_a, num_obstacles=n_o, max_steps=400, seed=seed_base + g)
        obs = env.reset(seed=seed_base + g)
        eg = lambda e=env: e
        t0 = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=0).act
        opps = {
            i: ObstacleAvoidanceV2Wrapper(
                StuckRecoveryV2Wrapper(GuidedTacticBot().act if i % 2 == 0 else ExpertBot(seed=seed_base + g * 10 + i).act).act,
                eg,
                agent_id=i,
            ).act
            for i in range(1, n_a)
        }
        stu_rec = StuckRecoveryV2Wrapper(lambda o16: student.predict(featurize_ego(o16, compute_lidar_8(env, 0)))).act if student else None
        for _ in range(400):
            t_act = t0(obs[0])
            if env.karts[0].alive:
                st, th, fr = decode_action(t_act)
                X.append(featurize_ego(obs[0], compute_lidar_8(env, 0)))
                ys.append(st); yt.append(th); yf.append(fr); vids.append(g)
            # Execute student action (mixed with teacher via beta) to visit student states!
            if stu_rec is not None and rng.random() >= beta_teacher:
                a0 = stu_rec(obs[0])
            else:
                a0 = t_act
            acts = {0: a0}
            for i in range(1, n_a):
                acts[i] = opps[i](obs[i])
            obs, _, d, _ = env.step(acts)
            if d[0]:
                break
    return (
        np.asarray(X, np.float32),
        np.asarray(ys, np.int64),
        np.asarray(yt, np.int64),
        np.asarray(yf, np.int64),
        np.asarray(vids, np.int64),
    )


def eval_model(model: FactoredMLP, tag: str) -> dict:
    duels = []
    for opp_kind in ("RandomBot", "Guided+RecV2", "Guided+ARv2", "Expert+ARv2"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = ha = hb = 0
        for p in range(40):
            seed = 31000 + p
            for swap in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                eg = lambda e=env: e
                pa = StuckRecoveryV2Wrapper(lambda o16: model.predict(featurize_ego(o16, compute_lidar_8(env, sa)))).act
                if opp_kind == "RandomBot":
                    pb = RandomBot(seed=seed * 10 + sb).act
                elif opp_kind == "Guided+RecV2":
                    pb = StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
                elif opp_kind == "Guided+ARv2":
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
                else:
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, eg, agent_id=sb).act
                tr = {0: 0.0, 1: 0.0}; st = 0
                for _ in range(450):
                    obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                    tr[0] += r[0]; tr[1] += r[1]
                    if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                        st += 1
                    if d[0]:
                        break
                ka, kb = env.karts[sa], env.karts[sb]
                ea += ka.eliminations; eb += kb.eliminations
                ha += ka.hits; hb += kb.hits; stuck_l.append(st / 450)
                rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(40)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(40)]
        row = {
            "opponent": opp_kind,
            "reward_wr": bootstrap_ci(pr_r),
            "combat_wr": bootstrap_ci(pr_c),
            "elims": f"{ea}-{eb}",
            "hits": f"{ha}-{hb}",
            "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
        }
        duels.append(row)
        print(f"  [{tag}] vs {opp_kind:13s}: rew={row['reward_wr']['mean']*100:5.1f}% cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:6s} H={row['hits']:8s} stuck={row['stuck_pct']:4.1f}%")

    # 4P FFA (40 rotated games vs Guided+ARv2, Expert+ARv2, RandomBot)
    fw = fe = fh = fd = 0
    for s in range(10):
        seed = 35000 + s
        for rot in range(4):
            lineup = ["DAgger", "Guided+ARv2", "Expert+ARv2", "RandomBot"]
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "DAgger":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: model.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                elif nm == "Expert+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + i).act).act, eg, agent_id=i).act
                else:
                    pols[i] = RandomBot(seed=seed * 10 + i).act
            tr = {i: 0.0 for i in range(4)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(4)})
                for i in range(4):
                    tr[i] += r[i]
                if d[0]:
                    break
            si = order.index("DAgger")
            if tr[si] >= max(tr.values()) - 1e-9:
                fw += 1
            fe += env.karts[si].eliminations; fh += env.karts[si].hits; fd += env.karts[si].deaths
    ffa = {"games": 40, "wins": fw, "wr": round(fw / 40, 4), "elims": fe, "hits": fh, "deaths": fd}
    print(f"  [{tag}] 4P FFA (40g): WR={fw/40*100:5.1f}% E={fe} H={fh} D={fd}")
    return {"duels": duels, "ffa_4p": ffa}


def main() -> None:
    t0 = time.perf_counter()
    print("[DAGGER] Round 0: Teacher rollouts (100 games)...")
    X, ys, yt, yf, vids = collect_rollout(100, 41000, None, beta_teacher=1.0)
    Xv, yvs, yvt, yvf, _ = collect_rollout(25, 49000, None, beta_teacher=1.0)

    rounds = []
    model = FactoredMLP(in_dim=30, h1=192, h2=96, seed=42)
    for rnd in range(3):
        if rnd > 0:
            beta = 0.25 if rnd == 1 else 0.0
            print(f"\n[DAGGER] Round {rnd}: Aggregating 80 student-visited games (beta={beta})...")
            Xn, yns, ynt, ynf, _ = collect_rollout(80, 41000 + rnd * 1000, model, beta_teacher=beta)
            X = np.concatenate([X, Xn], axis=0)
            ys = np.concatenate([ys, yns], axis=0)
            yt = np.concatenate([yt, ynt], axis=0)
            yf = np.concatenate([yf, ynf], axis=0)
        best = model.fit(X, ys, yt, yf, Xv, yvs, yvt, yvf, epochs=18, fire_pos_w=3.5)
        print(f"  Round {rnd} dataset={len(X):,} best_val={best}")
        ev = eval_model(model, f"R{rnd}")
        rounds.append({"round": rnd, "dataset_size": int(len(X)), "best_val": best, **ev})
        if rnd == 2:
            model.save(Path("models/dagger_lidar30_r2.npz"))

    out = Path("experiments/dagger_lidar30_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "rounds": rounds}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
