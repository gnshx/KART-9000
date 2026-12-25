"""Compare ExpertBot, vLLM-Guided TacticBot (range-gated + pickup-first), and trained KART-ALPHA v3."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.baseline.bots import _steer_toward
from agents.selfplay import PolicyValueNet
from environments.simulator_2d import KartEnvironment, encode_action


class GuidedTacticBot:
    """Applies vLLM trace insights: pickup-first when close, range-gated firing."""

    name = "GuidedTacticBot"

    def act(self, obs: np.ndarray) -> int:
        hp, ammo = float(obs[6]), float(obs[7])
        opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
        pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])

        # Grab nearby pickup if ammo isn't full or HP is low
        if ((ammo < 0.7 and pk_dist < 0.25) or hp < 0.45 or ammo < 0.18) and pk_dist < 0.9:
            steer = _steer_toward(obs, pk_dx, pk_dy)
            return encode_action(steer, throttle=2, fire=0)

        # Engage opponent with strict range-gated firing (dist < 0.45)
        if opp_dist < 0.99:
            steer = _steer_toward(obs, opp_dx, opp_dy)
            fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < 0.45) else 0
            throttle = 2 if opp_dist > 0.14 else 1
            return encode_action(steer, throttle=throttle, fire=fire)

        return encode_action(_steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1])), 2, 0)


def head_to_head(name_a: str, fn_a, name_b: str, fn_b, games: int = 20, max_steps: int = 200) -> dict:
    wins_a, wins_b, draws = 0, 0, 0
    rew_a, elims_a, hits_a = 0.0, 0, 0
    for g in range(games):
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=1300 + g)
        obs = env.reset(seed=1300 + g)
        ep = [0.0, 0.0]
        while True:
            obs, r, d, _ = env.step({0: fn_a(obs[0]), 1: fn_b(obs[1])})
            ep[0] += r[0]
            ep[1] += r[1]
            if all(d.values()):
                break
        rew_a += ep[0]
        elims_a += env.karts[0].eliminations
        hits_a += env.karts[0].hits
        if ep[0] > ep[1]:
            wins_a += 1
        elif ep[1] > ep[0]:
            wins_b += 1
        else:
            draws += 1
    return {
        "matchup": f"{name_a} vs {name_b}",
        "games": games,
        "win_rate_a": round(wins_a / games, 3),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "avg_rew_a": round(rew_a / games, 3),
        "elims_a": elims_a,
        "hits_a": hits_a,
    }


def main() -> None:
    expert = ExpertBot(seed=1)
    guided = GuidedTacticBot()
    rand = RandomBot(seed=2)

    alpha = PolicyValueNet(seed=42, device="cpu")
    w = np.load("models/kart_alpha_v3_bc.npz")
    alpha.W1, alpha.b1 = w["W1"], w["b1"]
    alpha.Wp, alpha.bp = w["Wp"], w["bp"]
    alpha.Wv, alpha.bv = w["Wv"], w["bv"]
    alpha_fn = lambda o: int(np.argmax(alpha.predict(o)[0]))

    matchups = [
        head_to_head("GuidedTacticBot", guided.act, "RandomBot", rand.act),
        head_to_head("GuidedTacticBot", guided.act, "ExpertBot", expert.act),
        head_to_head("GuidedTacticBot", guided.act, "KartAlphaV3", alpha_fn),
        head_to_head("KartAlphaV3", alpha_fn, "ExpertBot", expert.act),
    ]
    out = Path("experiments/guided_comparison.json")
    out.write_text(json.dumps({"matchups": matchups}, indent=2))

    print(f"{'Matchup':36s} {'WinRate':>8s} {'W-D-L':>8s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>6s}")
    print("-" * 76)
    for m in matchups:
        print(f"{m['matchup']:36s} {m['win_rate_a']*100:7.1f}% {m['wins_a']}-{m['draws']}-{m['wins_b']:<4d} {m['avg_rew_a']:8.3f} {m['elims_a']:6d} {m['hits_a']:6d}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
