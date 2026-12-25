"""Plateau-checked KART-ALPHA league training loop starting from kart_alpha_v3_bc.npz."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.baseline.bots import _steer_toward
from agents.selfplay import PolicyValueNet
from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment, encode_action


class GuidedTacticBot:
    """Range-gated + pickup-first tactical bot distilled from vLLM traces."""

    name = "GuidedTacticBot"

    def act(self, obs: np.ndarray) -> int:
        hp, ammo = float(obs[6]), float(obs[7])
        opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
        pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])

        if ((ammo < 0.7 and pk_dist < 0.25) or hp < 0.45 or ammo < 0.18) and pk_dist < 0.9:
            steer = _steer_toward(obs, pk_dx, pk_dy)
            return encode_action(steer, throttle=2, fire=0)

        if opp_dist < 0.99:
            steer = _steer_toward(obs, opp_dx, opp_dy)
            fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < 0.45) else 0
            throttle = 2 if opp_dist > 0.14 else 1
            return encode_action(steer, throttle=throttle, fire=fire)

        return encode_action(_steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1])), 2, 0)


def load_weights(net: PolicyValueNet, path: Path) -> None:
    w = np.load(path)
    net.W1 = w["W1"].astype(np.float32).copy()
    net.b1 = w["b1"].astype(np.float32).copy()
    net.Wp = w["Wp"].astype(np.float32).copy()
    net.bp = w["bp"].astype(np.float32).copy()
    net.Wv = w["Wv"].astype(np.float32).copy()
    net.bv = w["bv"].astype(np.float32).copy()


def save_weights(net: PolicyValueNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        W1=net.W1.astype(np.float32),
        b1=net.b1.astype(np.float32),
        Wp=net.Wp.astype(np.float32),
        bp=net.bp.astype(np.float32),
        Wv=net.Wv.astype(np.float32),
        bv=net.bv.astype(np.float32),
    )


def evaluate_vs(
    net: PolicyValueNet,
    opponent_factory: Callable[[int], Any],
    games: int = 20,
    max_steps: int = 200,
    base_seed: int = 1300,
) -> Dict[str, Any]:
    wins = 0
    draws = 0
    losses = 0
    total_rew = 0.0
    elims = 0
    hits = 0

    for g in range(games):
        seed = base_seed + g
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=seed)
        obs = env.reset(seed=seed)
        opp = opponent_factory(seed + 17)
        ep = [0.0, 0.0]

        while True:
            probs, _ = net.predict(obs[0])
            action_a = int(np.argmax(probs))
            action_b = int(opp.act(obs[1]))
            obs, r, d, _ = env.step({0: action_a, 1: action_b})
            ep[0] += float(r[0])
            ep[1] += float(r[1])
            if all(d.values()):
                break

        total_rew += ep[0]
        elims += int(env.karts[0].eliminations)
        hits += int(env.karts[0].hits)
        if ep[0] > ep[1]:
            wins += 1
        elif ep[1] > ep[0]:
            losses += 1
        else:
            draws += 1

    return {
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(wins / games, 4),
        "avg_reward": round(total_rew / games, 3),
        "elims": elims,
        "hits": hits,
    }


def train_league_round(
    net: PolicyValueNet,
    round_idx: int,
    num_games: int = 80,
    max_steps: int = 180,
    lr: float = 0.004,
    base_seed: int = 5000,
) -> Dict[str, float]:
    rng = np.random.default_rng(base_seed + round_idx * 1000)
    guided_teacher = GuidedTacticBot()
    expert_teacher = ExpertBot(seed=base_seed + round_idx)

    p_losses: List[float] = []
    v_losses: List[float] = []
    ep_rewards: List[float] = []

    for g in range(num_games):
        seed = base_seed + round_idx * 1000 + g
        # Mix ExpertBot, RandomBot, and GuidedTacticBot in the league
        mod = g % 3
        if mod == 0:
            opp = ExpertBot(seed=seed + 11)
        elif mod == 1:
            opp = RandomBot(seed=seed + 23)
        else:
            opp = GuidedTacticBot()

        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=seed)
        obs = env.reset(seed=seed)
        traj: List[tuple[np.ndarray, int, float]] = []
        ep_r0 = 0.0
        ep_r1 = 0.0

        while True:
            probs, _ = net.predict(obs[0])
            # Slight exploration during league training
            if rng.random() < 0.15:
                a0 = int(rng.choice(ACTION_SPACE_SIZE, p=probs))
            else:
                a0 = int(np.argmax(probs))
            a1 = int(opp.act(obs[1]))
            prev_obs0 = obs[0]
            obs, r, d, _ = env.step({0: a0, 1: a1})
            r0 = float(r[0])
            r1 = float(r[1])
            ep_r0 += r0
            ep_r1 += r1
            traj.append((prev_obs0, a0, r0))
            if all(d.values()):
                break

        ep_rewards.append(ep_r0)
        won = ep_r0 > ep_r1
        target_v = math.tanh(ep_r0 * 0.1)

        # Online update: reinforce own action when winning, distill teacher when not winning
        for o0, a0, _ in traj:
            target_pi = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
            if won:
                target_pi[a0] = 0.90
                target_pi += 0.10 / ACTION_SPACE_SIZE
            else:
                t_act = guided_teacher.act(o0) if (g % 2 == 0) else expert_teacher.act(o0)
                target_pi[t_act] = 0.85
                target_pi[a0] += 0.05
                target_pi += 0.10 / ACTION_SPACE_SIZE
            pl, vl = net.train_step(o0, target_pi, target_v, lr=lr)
            p_losses.append(pl)
            v_losses.append(vl)

    return {
        "games": num_games,
        "avg_policy_loss": round(float(np.mean(p_losses)), 4) if p_losses else 0.0,
        "avg_value_loss": round(float(np.mean(v_losses)), 4) if v_losses else 0.0,
        "avg_train_reward": round(float(np.mean(ep_rewards)), 3) if ep_rewards else 0.0,
    }


def main() -> None:
    baseline_path = Path("models/kart_alpha_v3_bc.npz")
    best_path = Path("models/kart_alpha_best.npz")
    log_path = Path("experiments/alpha_plateau_loop.json")

    max_rounds = 6
    patience = 2
    league_games = 80
    eval_games = 20

    net = PolicyValueNet(seed=42, device="cpu")
    load_weights(net, baseline_path)

    # Round 0: Baseline evaluation
    t0 = time.perf_counter()
    ev_rand = evaluate_vs(net, lambda s: RandomBot(seed=s), games=eval_games, base_seed=1300)
    ev_exp = evaluate_vs(net, lambda s: ExpertBot(seed=s), games=eval_games, base_seed=2300)
    combined = round((ev_rand["win_rate"] + ev_exp["win_rate"]) / 2.0, 4)

    best_combined = combined
    best_round = 0
    no_improve = 0
    save_weights(net, best_path)

    rounds: List[Dict[str, Any]] = [
        {
            "round": 0,
            "stage": "baseline",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "train": None,
            "vs_random": ev_rand,
            "vs_expert": ev_exp,
            "combined_win_rate": combined,
            "is_best": True,
            "no_improve_count": no_improve,
        }
    ]
    print(
        f"Round 0 (baseline) | vs_random={ev_rand['win_rate']:.2%} ({ev_rand['wins']}-{ev_rand['draws']}-{ev_rand['losses']}) "
        f"| vs_expert={ev_exp['win_rate']:.2%} ({ev_exp['wins']}-{ev_exp['draws']}-{ev_exp['losses']}) "
        f"| combined={combined:.2%} | BEST"
    )

    stop_reason = "max_rounds_reached"
    for r in range(1, max_rounds + 1):
        tr_t0 = time.perf_counter()
        tr_stats = train_league_round(net, round_idx=r, num_games=league_games, lr=0.004 * (0.9 ** (r - 1)))
        ev_rand = evaluate_vs(net, lambda s: RandomBot(seed=s), games=eval_games, base_seed=1300)
        ev_exp = evaluate_vs(net, lambda s: ExpertBot(seed=s), games=eval_games, base_seed=2300)
        combined = round((ev_rand["win_rate"] + ev_exp["win_rate"]) / 2.0, 4)
        elapsed = round(time.perf_counter() - tr_t0, 2)

        is_best = combined > best_combined
        if is_best:
            best_combined = combined
            best_round = r
            no_improve = 0
            save_weights(net, best_path)
        else:
            no_improve += 1

        entry = {
            "round": r,
            "stage": "league_selfplay",
            "elapsed_sec": elapsed,
            "train": tr_stats,
            "vs_random": ev_rand,
            "vs_expert": ev_exp,
            "combined_win_rate": combined,
            "is_best": is_best,
            "no_improve_count": no_improve,
        }
        rounds.append(entry)

        tag = "BEST" if is_best else f"no_improve={no_improve}/{patience}"
        print(
            f"Round {r} ({elapsed:.2f}s) | p_loss={tr_stats['avg_policy_loss']:.4f} v_loss={tr_stats['avg_value_loss']:.4f} "
            f"| vs_random={ev_rand['win_rate']:.2%} ({ev_rand['wins']}-{ev_rand['draws']}-{ev_rand['losses']}) "
            f"| vs_expert={ev_exp['win_rate']:.2%} ({ev_exp['wins']}-{ev_exp['draws']}-{ev_exp['losses']}) "
            f"| combined={combined:.2%} | {tag}"
        )

        if no_improve >= patience:
            stop_reason = f"plateau_reached_after_{r}_rounds"
            print(f"Stopping early: {stop_reason}")
            break

    summary = {
        "baseline_weights": str(baseline_path),
        "best_weights": str(best_path),
        "max_rounds": max_rounds,
        "patience": patience,
        "league_games_per_round": league_games,
        "eval_games_per_opponent": eval_games,
        "best_round": best_round,
        "best_combined_win_rate": best_combined,
        "stop_reason": stop_reason,
        "rounds": rounds,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved best weights to {best_path} and log to {log_path}")


if __name__ == "__main__":
    main()
