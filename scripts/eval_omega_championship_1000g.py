"""OMEGA Final Locked-Test 1,000+ Game Round-Robin Championship & Elo Matrix (Expert Plan Sec 4 & 18).

Evaluates 9 diverse agents across ALL 36 unique pairs x 30 paired games (1,080 locked-test duels,
seeds 170000..170014, spawn-swapped), tracking:
  - Elo rating (K=24, starting 1500) + full non-transitive H2H win-rate matrix
  - Elims/min, Deaths/min, Pickups/game, Hits/game, Collisions/game, Alive-low-speed %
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

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_champs_b5_and_endurance import load_fac
from scripts.eval_dagger_b5_and_8p import load_dagger
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    m_pol = load_fac(Path("models/checkpoints/best_duel_polish.pt"))
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    dagger = load_dagger(Path("models/dagger_lidar30_r2.npz"))

    agents = [
        "Distilled_VH",
        "Duel_Polish",
        "VecPPO_v2",
        "FFA_v2",
        "8P_raw",
        "DAggerR2",
        "Guided+ARv2",
        "Expert+ARv2",
        "RandomBot",
    ]
    n_pairs = 15  # 36 pairs x 30 games = 1,080 paired duels!
    max_steps = 450  # 30s at 15 Hz decision rate (0.5 min/game)

    def make_policy(name: str, env: KartEnvironment, aid: int, seed: int):
        eg = lambda e=env: e
        if name == "Distilled_VH":
            return lambda o16: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, aid)))
        if name == "Duel_Polish":
            return lambda o16: predict_v2(m_pol, featurize_ego(o16, compute_lidar_8(env, aid)))
        if name == "VecPPO_v2":
            return lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
        if name == "FFA_v2":
            return lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
        if name == "8P_raw":
            return lambda o16: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
        if name == "DAggerR2":
            return StuckRecoveryV2Wrapper(lambda o16: dagger.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
        if name == "Guided+ARv2":
            return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=aid).act
        if name == "Expert+ARv2":
            return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + aid).act).act, eg, agent_id=aid).act
        return RandomBot(seed=seed * 10 + aid).act

    stats = {
        a: {"w": 0.0, "games": 0, "elims": 0, "deaths": 0, "hits": 0, "pickups": 0, "colls": 0, "slow": 0, "alive_steps": 0}
        for a in agents
    }
    matrix = {a: {b: 0.5 if a == b else 0.0 for b in agents} for a in agents}
    elo = {a: 1500.0 for a in agents}
    games_log = []

    print(f"[CHAMP-1080G] Running {len(agents)*(len(agents)-1)//2} pairs x {n_pairs*2} games = {len(agents)*(len(agents)-1)*n_pairs} locked duels...")
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            a, b = agents[i], agents[j]
            wa = 0.0
            for p in range(n_pairs):
                seed = 170000 + p
                for swap in (0, 1):
                    env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=max_steps, seed=seed)
                    obs = env.reset(seed=seed)
                    sa, sb = (0, 1) if swap == 0 else (1, 0)
                    pa = make_policy(a, env, sa, seed)
                    pb = make_policy(b, env, sb, seed)
                    tr = {0: 0.0, 1: 0.0}
                    for _ in range(max_steps):
                        obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                        tr[0] += r[0]; tr[1] += r[1]
                        for nm, sid in ((a, sa), (b, sb)):
                            kk = env.karts[sid]
                            if kk.alive:
                                stats[nm]["alive_steps"] += 1
                                if math.hypot(kk.vx, kk.vy) < 1.0:
                                    stats[nm]["slow"] += 1
                        if d[0]:
                            break
                    sc_a = 1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5)
                    wa += sc_a
                    games_log.append((a, b, sc_a))
                    for nm, sid in ((a, sa), (b, sb)):
                        kk = env.karts[sid]
                        stats[nm]["games"] += 1
                        stats[nm]["elims"] += kk.eliminations
                        stats[nm]["deaths"] += kk.deaths
                        stats[nm]["hits"] += kk.hits
                        stats[nm]["pickups"] += kk.pickups_collected
                        stats[nm]["colls"] += kk.collisions
            wr_ab = wa / (n_pairs * 2)
            matrix[a][b] = round(wr_ab, 3)
            matrix[b][a] = round(1.0 - wr_ab, 3)
            stats[a]["w"] += wa
            stats[b]["w"] += (n_pairs * 2) - wa

    # Multi-pass order-invariant Elo (average across 10 shuffled passes)
    rng = np.random.default_rng(42)
    elo_acc = {a: 0.0 for a in agents}
    for _ in range(10):
        e = {a: 1500.0 for a in agents}
        order = rng.permutation(len(games_log))
        for idx in order:
            a, b, sa = games_log[idx]
            ea = 1.0 / (1.0 + 10.0 ** ((e[b] - e[a]) / 400.0))
            delta = 24.0 * (sa - ea)
            e[a] += delta
            e[b] -= delta
        for a in agents:
            elo_acc[a] += e[a] / 10.0

    # Detect non-transitive 3-cycles (A > B > C > A at >= 52% each)
    cycles = []
    for i in range(len(agents)):
        for j in range(len(agents)):
            for k in range(len(agents)):
                if i < j < k:
                    a, b, c = agents[i], agents[j], agents[k]
                    if matrix[a][b] > 0.52 and matrix[b][c] > 0.52 and matrix[c][a] > 0.52:
                        cycles.append(f"{a}>{b}>{c}>{a}")
                    elif matrix[a][c] > 0.52 and matrix[c][b] > 0.52 and matrix[b][a] > 0.52:
                        cycles.append(f"{a}>{c}>{b}>{a}")

    board = []
    for a in agents:
        st = stats[a]
        mins = (st["games"] * max_steps) / (15.0 * 60.0)
        board.append({
            "agent": a,
            "elo": round(elo_acc[a], 1),
            "win_rate": round(st["w"] / max(1, st["games"]), 4),
            "games": st["games"],
            "elims_per_min": round(st["elims"] / max(1e-6, mins), 2),
            "deaths_per_min": round(st["deaths"] / max(1e-6, mins), 2),
            "hits_per_game": round(st["hits"] / max(1, st["games"]), 2),
            "pickups_per_game": round(st["pickups"] / max(1, st["games"]), 2),
            "colls_per_game": round(st["colls"] / max(1, st["games"]), 1),
            "slow_pct": round(100.0 * st["slow"] / max(1, st["alive_steps"]), 2),
        })
    board.sort(key=lambda r: -r["elo"])

    print("\n[CHAMP-1080G] Final Elo Leaderboard:")
    for rank, r in enumerate(board, start=1):
        print(
            f"  #{rank} {r['agent']:14s} Elo={r['elo']:6.1f} WR={r['win_rate']*100:5.1f}% "
            f"E/m={r['elims_per_min']:4.2f} D/m={r['deaths_per_min']:4.2f} pk/g={r['pickups_per_game']:4.2f} "
            f"colls={r['colls_per_game']:5.1f} slow={r['slow_pct']:4.2f}%"
        )
    print(f"Non-transitive 3-cycles (>52%): {cycles or 'None'}")

    out = Path("experiments/omega_championship_1080g.json")
    out.write_text(json.dumps({"total_games": len(games_log), "elapsed_s": round(time.perf_counter() - t0, 2), "leaderboard": board, "h2h_matrix": matrix, "nontransitive_cycles": cycles}, indent=2))
    print(f"Saved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
