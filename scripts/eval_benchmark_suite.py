"""OMEGA-aligned reproducible benchmark suite (B1-B4) with paired seeds & bootstrap CIs.

Features:
- Paired scenario seeds with spawn rotation (eliminates spawn advantage bias).
- Matched recovery comparison (recovery ON vs OFF on both sides).
- 95% paired bootstrap confidence intervals over scenario outcomes.
- Explicit reporting of wins, draws, losses, eliminations, hits, deaths, pickups,
  collisions, stuck-frame fraction, and per-decision latency (p50/p95).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.selfplay import PolicyValueNet
from controllers.navigation.obstacle_avoidance import ObstacleAvoidanceWrapper
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from environments.contracts import schema_metadata
from environments.simulator_2d import KartEnvironment
from scripts.run_guided_comparison import GuidedTacticBot


PolicyFactory = Callable[[int, Callable[[], KartEnvironment], int], Callable[[np.ndarray], int]]


def load_alpha_policy(path: Path) -> Callable[[np.ndarray], int]:
    net = PolicyValueNet(seed=42, device="cpu")
    w = np.load(path)
    net.W1, net.b1 = w["W1"], w["b1"]
    net.Wp, net.bp = w["Wp"], w["bp"]
    net.Wv, net.bv = w["Wv"], w["bv"]
    return lambda obs: int(np.argmax(net.predict(obs)[0]))


def bootstrap_ci(values: List[float], n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def make_factory(name: str, alpha_v3_path: Path, alpha_v5_path: Path | None) -> PolicyFactory:
    if name == "RandomBot":
        return lambda s, _eg, _aid: RandomBot(seed=s).act
    if name == "ExpertBot":
        return lambda s, _eg, _aid: ExpertBot(seed=s).act
    if name == "ExpertBot+Rec":
        return lambda s, _eg, _aid: StuckRecoveryWrapper(ExpertBot(seed=s).act).act
    if name == "GuidedTactic":
        return lambda _s, _eg, _aid: GuidedTacticBot().act
    if name == "GuidedTactic+Rec":
        return lambda _s, _eg, _aid: StuckRecoveryWrapper(GuidedTacticBot().act).act
    if name == "GuidedTactic+AR":
        return lambda _s, eg, aid: StuckRecoveryWrapper(ObstacleAvoidanceWrapper(GuidedTacticBot().act, eg, agent_id=aid).act).act
    if name == "AlphaV3":
        fn = load_alpha_policy(alpha_v3_path)
        return lambda _s, _eg, _aid: fn
    if name == "AlphaV3+Rec":
        fn = load_alpha_policy(alpha_v3_path)
        return lambda _s, _eg, _aid: StuckRecoveryWrapper(fn).act
    if name == "AlphaV5_FFA+Rec" and alpha_v5_path and alpha_v5_path.exists():
        fn = load_alpha_policy(alpha_v5_path)
        return lambda _s, _eg, _aid: StuckRecoveryWrapper(fn).act
    raise ValueError(f"Unknown policy: {name}")


def run_paired_duel(
    name_a: str,
    fac_a: PolicyFactory,
    name_b: str,
    fac_b: PolicyFactory,
    *,
    num_pairs: int = 50,
    max_steps: int = 450,
    base_seed: int = 1000,
) -> Dict[str, object]:
    """Run paired duels: each seed runs twice with spawn slots swapped (2 * num_pairs games)."""
    win_indicators: List[float] = []
    rew_diffs: List[float] = []
    wins_a = draws = wins_b = 0
    elims_a = hits_a = deaths_a = pickups_a = colls_a = 0
    stuck_a = total_steps_a = 0
    lat_ms: List[float] = []

    for pair_idx in range(num_pairs):
        seed = base_seed + pair_idx
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            slot_a, slot_b = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e
            pa = fac_a(seed * 10 + swap, eg, slot_a)
            pb = fac_b(seed * 10 + 1 - swap, eg, slot_b)
            tot_r = {0: 0.0, 1: 0.0}
            for _ in range(max_steps):
                t0 = time.perf_counter()
                aa = pa(obs[slot_a])
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                ab = pb(obs[slot_b])
                obs, r, d, _ = env.step({slot_a: aa, slot_b: ab})
                tot_r[0] += r[0]
                tot_r[1] += r[1]
                ka = env.karts[slot_a]
                if ka.alive and math.hypot(ka.vx, ka.vy) < 1.0:
                    stuck_a += 1
                total_steps_a += 1
                if d[0]:
                    break
            ra, rb = tot_r[slot_a], tot_r[slot_b]
            rew_diffs.append(ra - rb)
            if ra > rb + 1e-9:
                wins_a += 1
                win_indicators.append(1.0)
            elif rb > ra + 1e-9:
                wins_b += 1
                win_indicators.append(0.0)
            else:
                draws += 1
                win_indicators.append(0.5)
            ka = env.karts[slot_a]
            elims_a += ka.eliminations
            hits_a += ka.hits
            deaths_a += ka.deaths
            pickups_a += ka.pickups_collected
            colls_a += ka.collisions

    games = 2 * num_pairs
    # Pair-level clustered scores to honor paired-seed statistical structure
    pair_scores = [0.5 * (win_indicators[2 * i] + win_indicators[2 * i + 1]) for i in range(num_pairs)]
    pair_rdiffs = [0.5 * (rew_diffs[2 * i] + rew_diffs[2 * i + 1]) for i in range(num_pairs)]
    lat_arr = np.asarray(lat_ms, dtype=np.float64)
    return {
        "matchup": f"{name_a} vs {name_b}",
        "policy_a": name_a,
        "policy_b": name_b,
        "games": games,
        "num_pairs": num_pairs,
        "wins_a": wins_a,
        "draws": draws,
        "wins_b": wins_b,
        "score_rate_a": bootstrap_ci(pair_scores, seed=base_seed),
        "strict_win_rate_a": round(wins_a / games, 4),
        "reward_diff_a_minus_b": bootstrap_ci(pair_rdiffs, seed=base_seed + 1),
        "elims_a": elims_a,
        "hits_a": hits_a,
        "deaths_a": deaths_a,
        "pickups_a": pickups_a,
        "collisions_a": colls_a,
        "stuck_frac_a": round(stuck_a / max(1, total_steps_a), 4),
        "latency_a_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 4),
            "p95": round(float(np.percentile(lat_arr, 95)), 4),
            "p99": round(float(np.percentile(lat_arr, 99)), 4),
        },
    }


def run_4p_ffa_rotated(
    names: List[str],
    factories: Dict[str, PolicyFactory],
    *,
    num_seeds: int = 25,
    max_steps: int = 450,
    base_seed: int = 5000,
) -> Dict[str, object]:
    """Run 4P FFA with cyclic spawn rotation (4 * num_seeds matches)."""
    assert len(names) == 4
    stats = {
        n: {"wins": 0, "draws": 0, "rews": [], "elims": 0, "deaths": 0, "hits": 0, "pickups": 0, "stuck": 0, "steps": 0, "placements": []}
        for n in names
    }
    for s_idx in range(num_seeds):
        seed = base_seed + s_idx
        for rot in range(4):
            order = names[rot:] + names[:rot]
            env = KartEnvironment(num_agents=4, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {i: factories[order[i]](seed * 10 + i, eg, i) for i in range(4)}
            tot_r = {i: 0.0 for i in range(4)}
            for _ in range(max_steps):
                acts = {i: pols[i](obs[i]) for i in range(4)}
                obs, r, d, _ = env.step(acts)
                for i, nm in enumerate(order):
                    tot_r[i] += r[i]
                    st = stats[nm]
                    st["steps"] += 1
                    if env.karts[i].alive and math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                        st["stuck"] += 1
                if d[0]:
                    break
            best_r = max(tot_r.values())
            winners = [i for i in range(4) if abs(tot_r[i] - best_r) <= 1e-9]
            ranked = sorted(range(4), key=lambda i: (-tot_r[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for rank_idx, i in enumerate(ranked, start=1):
                nm = order[i]
                st = stats[nm]
                st["rews"].append(tot_r[i])
                st["placements"].append(rank_idx)
                st["elims"] += env.karts[i].eliminations
                st["deaths"] += env.karts[i].deaths
                st["hits"] += env.karts[i].hits
                st["pickups"] += env.karts[i].pickups_collected
                if i in winners:
                    if len(winners) == 1:
                        st["wins"] += 1
                    else:
                        st["draws"] += 1

    games = 4 * num_seeds
    out = {}
    for n in names:
        st = stats[n]
        win_ind = [1.0 if p == 1 else 0.0 for p in st["placements"]]
        # Cluster mean across 4 rotations per seed
        seed_win = [float(np.mean(win_ind[4 * k : 4 * k + 4])) for k in range(num_seeds)]
        seed_rew = [float(np.mean(st["rews"][4 * k : 4 * k + 4])) for k in range(num_seeds)]
        out[n] = {
            "games": games,
            "wins": st["wins"],
            "draws": st["draws"],
            "win_rate": bootstrap_ci(seed_win, seed=base_seed),
            "avg_reward": bootstrap_ci(seed_rew, seed=base_seed + 2),
            "mean_placement": round(float(np.mean(st["placements"])), 3),
            "elims": st["elims"],
            "hits": st["hits"],
            "deaths": st["deaths"],
            "pickups": st["pickups"],
            "stuck_frac": round(st["stuck"] / max(1, st["steps"]), 4),
        }
    return {"games": games, "num_seeds": num_seeds, "rotations_per_seed": 4, "participants": names, "results": out}


def main() -> None:
    parser = argparse.ArgumentParser(description="OMEGA paired-seed B1-B4 benchmark suite")
    parser.add_argument("--pairs", type=int, default=50, help="Paired seeds per duel (2 * pairs games)")
    parser.add_argument("--ffa-seeds", type=int, default=25, help="Seeds for 4P FFA (4 * ffa-seeds games)")
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--out", type=Path, default=Path("experiments/omega_b1_b4_baseline.json"))
    args = parser.parse_args()

    alpha_v3 = Path("models/kart_alpha_v3_bc.npz")
    alpha_v5 = Path("models/kart_alpha_v5_ffa.npz")
    facs = {
        n: make_factory(n, alpha_v3, alpha_v5)
        for n in [
            "RandomBot",
            "ExpertBot",
            "ExpertBot+Rec",
            "GuidedTactic",
            "GuidedTactic+Rec",
            "GuidedTactic+AR",
            "AlphaV3",
            "AlphaV3+Rec",
        ]
    }
    if alpha_v5.exists():
        facs["AlphaV5_FFA+Rec"] = make_factory("AlphaV5_FFA+Rec", alpha_v3, alpha_v5)

    t0 = time.perf_counter()
    duel_pairs = [
        ("AlphaV3+Rec", "AlphaV3"),
        ("AlphaV3+Rec", "ExpertBot+Rec"),
        ("AlphaV3+Rec", "ExpertBot"),
        ("AlphaV3+Rec", "GuidedTactic+Rec"),
        ("AlphaV3+Rec", "GuidedTactic+AR"),
        ("GuidedTactic+AR", "ExpertBot+Rec"),
        ("GuidedTactic+AR", "GuidedTactic+Rec"),
        ("GuidedTactic+Rec", "GuidedTactic"),
        ("ExpertBot+Rec", "ExpertBot"),
        ("GuidedTactic+AR", "RandomBot"),
    ]
    if "AlphaV5_FFA+Rec" in facs:
        duel_pairs.append(("AlphaV5_FFA+Rec", "GuidedTactic+AR"))

    duels = []
    print(f"[OMEGA-B3] Running {len(duel_pairs)} paired duels ({2 * args.pairs} games each, max_steps={args.max_steps})...")
    for a, b in duel_pairs:
        res = run_paired_duel(a, facs[a], b, facs[b], num_pairs=args.pairs, max_steps=args.max_steps)
        duels.append(res)
        sc = res["score_rate_a"]
        print(
            f"  {res['matchup']:38s} score={sc['mean']*100:5.1f}% "
            f"[{sc['ci95_low']*100:4.1f}, {sc['ci95_high']*100:4.1f}] "
            f"W-D-L={res['wins_a']}-{res['draws']}-{res['wins_b']} stuckA={res['stuck_frac_a']*100:.1f}%"
        )

    ffa_lineup = ["GuidedTactic+AR", "GuidedTactic+Rec", "ExpertBot+Rec", "AlphaV3+Rec"]
    print(f"\n[OMEGA-B4] Running 4P FFA ({4 * args.ffa_seeds} games, cyclic spawn rotation)...")
    ffa = run_4p_ffa_rotated(ffa_lineup, facs, num_seeds=args.ffa_seeds, max_steps=args.max_steps)
    for n, st in ffa["results"].items():
        wr = st["win_rate"]
        print(
            f"  {n:20s} WR={wr['mean']*100:5.1f}% [{wr['ci95_low']*100:4.1f}, {wr['ci95_high']*100:4.1f}] "
            f"place={st['mean_placement']:.2f} elims={st['elims']} deaths={st['deaths']} stuck={st['stuck_frac']*100:.1f}%"
        )

    report = {
        "schema": schema_metadata(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "config": {"pairs_per_duel": args.pairs, "ffa_seeds": args.ffa_seeds, "max_steps": args.max_steps},
        "privilege_tiers": {
            "RandomBot": "obs_16",
            "ExpertBot": "obs_16",
            "ExpertBot+Rec": "obs_16",
            "GuidedTactic": "obs_16",
            "GuidedTactic+Rec": "obs_16",
            "GuidedTactic+AR": "privileged_obstacles",
            "AlphaV3": "obs_16",
            "AlphaV3+Rec": "obs_16",
            "AlphaV5_FFA+Rec": "obs_16",
        },
        "duels_b3": duels,
        "ffa_4p_b4": ffa,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved: {args.out} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
