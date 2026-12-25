"""Evaluate StuckRecoveryWrapper win-rate and combat impact in 20-game head-to-head matches."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from agents.selfplay import PolicyValueNet
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from scripts.run_guided_comparison import GuidedTacticBot, head_to_head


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
        head_to_head("ExpertBot+Rec", StuckRecoveryWrapper(expert.act).act, "ExpertBot", expert.act),
        head_to_head("GuidedTactic+Rec", StuckRecoveryWrapper(guided.act).act, "GuidedTacticBot", guided.act),
        head_to_head("KartAlphaV3+Rec", StuckRecoveryWrapper(alpha_fn).act, "KartAlphaV3", alpha_fn),
        head_to_head("KartAlphaV3+Rec", StuckRecoveryWrapper(alpha_fn).act, "RandomBot", rand.act),
        head_to_head("KartAlphaV3+Rec", StuckRecoveryWrapper(alpha_fn).act, "ExpertBot", expert.act),
    ]
    out = Path("experiments/recovery_tournament.json")
    out.write_text(json.dumps({"matchups": matchups}, indent=2))

    print(f"{'Matchup':38s} {'WinRate':>8s} {'W-D-L':>8s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>6s}")
    print("-" * 78)
    for m in matchups:
        print(f"{m['matchup']:38s} {m['win_rate_a']*100:7.1f}% {m['wins_a']}-{m['draws']}-{m['wins_b']:<4d} {m['avg_rew_a']:8.3f} {m['elims_a']:6d} {m['hits_a']:6d}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
