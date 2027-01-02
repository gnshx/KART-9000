"""Rule-based teacher/baseline encoding the owner's `docs/PRO_PLAYBOOK.md` rules.

Non-breaking addition alongside `agents/baseline/bots.py` (`ExpertBot`, `AggressiveBot`,
etc.) using ONLY standard unprivileged `obs_16` + existing `StuckRecoveryV2Wrapper`.

Core rules encoded (weapon-agnostic scope from Round 1 A4):
  1. Never coast mid-fight (always full forward throttle unless reversing out of a pin).
  2. Reverse+turn escape on nose-first pins via `StuckRecoveryV2Wrapper`.
  3. Unarmed (ammo == 0): rush nearest active box; zig-zag slightly when an enemy is close.
  4. Armed: keep box priority when a box is noticeably closer than the enemy (and enemy is
     not right in front); otherwise engage the front enemy and fire on wider forward cone
     including medium/far range.
  5. Ignore low-HP passive retreat (stay aggressive on boxes/kills).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from agents.baseline.bots import BaseBot
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import encode_action


def _angle_diff(obs: np.ndarray, dx: float, dy: float) -> float:
    heading = math.atan2(float(obs[5]), float(obs[4]))
    target = math.atan2(dy, dx)
    return (target - heading + math.pi) % (2.0 * math.pi) - math.pi


def _steer_from_diff(diff: float, deadzone: float = 0.16) -> int:
    if diff > deadzone:
        return 2  # right
    if diff < -deadzone:
        return 0  # left
    return 1  # straight


class ProPlaybookBot(BaseBot):
    """Aggressive box-first, forward-only, recovery-backed Smash Karts playbook bot."""

    name = "ProPlaybookBot"

    def __init__(
        self,
        seed: Optional[int] = None,
        *,
        use_recovery: bool = True,
        fire_cone_rad: float = 0.28,
        fire_max_dist: float = 0.78,
        zigzag_period: int = 8,
    ) -> None:
        super().__init__(seed=seed)
        self.use_recovery = bool(use_recovery)
        self.fire_cone_rad = float(fire_cone_rad)
        self.fire_max_dist = float(fire_max_dist)
        self.zigzag_period = max(2, int(zigzag_period))
        self._step = 0
        self._recovery = StuckRecoveryV2Wrapper(self._raw_act) if use_recovery else None

    def reset(self) -> None:
        self._step = 0
        if self._recovery is not None:
            self._recovery.reset()

    def _raw_act(self, obs: np.ndarray) -> int:
        self._step += 1
        x, y = float(obs[0]), float(obs[1])
        ammo = float(obs[7])
        opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
        pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])

        has_opp = opp_dist < 0.99
        has_pk = pk_dist < 0.99
        has_ammo = ammo > 0.01

        # Opportunistic shot whenever enemy is in front cone (even while chasing a box!)
        opp_diff = _angle_diff(obs, opp_dx, opp_dy) if has_opp else math.pi
        opportunistic_fire = 1 if (has_opp and has_ammo and abs(opp_diff) <= self.fire_cone_rad and opp_dist <= self.fire_max_dist) else 0

        # 1) Unarmed -> box-first (with light zig-zag when enemy is dangerously close)
        if not has_ammo:
            if has_pk:
                diff = _angle_diff(obs, pk_dx, pk_dy)
                if has_opp and opp_dist < 0.28:
                    # Hard S-turn weave while still biasing toward the box
                    phase = (self._step // self.zigzag_period) % 2
                    diff += 0.45 if phase == 0 else -0.45
                return encode_action(_steer_from_diff(diff), throttle=2, fire=0)
            # No active box: weave away from close threat or cruise toward center lane
            if has_opp and opp_dist < 0.35:
                away_diff = _angle_diff(obs, -opp_dx, -opp_dy)
                phase = (self._step // self.zigzag_period) % 2
                away_diff += 0.35 if phase == 0 else -0.35
                return encode_action(_steer_from_diff(away_diff), throttle=2, fire=0)
            return encode_action(_steer_from_diff(_angle_diff(obs, 0.5 - x, 0.5 - y)), throttle=2, fire=0)

        # 2) Armed, close enemy directly ahead -> finish fight immediately (don't turn away for a box)
        if has_opp and opp_dist < 0.26 and abs(opp_diff) < 0.9:
            return encode_action(_steer_from_diff(opp_diff), throttle=2, fire=opportunistic_fire)

        # 3) Armed, nearby box clearly closer than enemy -> grab/refresh box while taking free shots
        if has_pk and pk_dist < 0.45 and (not has_opp or pk_dist < opp_dist * 0.85):
            return encode_action(_steer_from_diff(_angle_diff(obs, pk_dx, pk_dy)), throttle=2, fire=opportunistic_fire)

        # 4) Default armed engagement -> full forward, steer toward enemy, fire across wider medium/far cone
        if has_opp:
            return encode_action(_steer_from_diff(opp_diff), throttle=2, fire=opportunistic_fire)

        if has_pk:
            return encode_action(_steer_from_diff(_angle_diff(obs, pk_dx, pk_dy)), throttle=2, fire=0)

        return encode_action(_steer_from_diff(_angle_diff(obs, 0.5 - x, 0.5 - y)), throttle=2, fire=0)

    def act(self, obs: np.ndarray) -> int:
        if self._recovery is not None:
            return self._recovery.act(obs)
        return self._raw_act(obs)
