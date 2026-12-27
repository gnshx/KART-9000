"""Unprivileged (obs_16-only) escape-arc recovery wrapper for KART-9000 (v2).

Fixes the v1 pinning oscillation where steering toward arena center (0.5, 0.5)
drove the kart straight back into any obstacle sitting between it and center.
Instead, v2 tracks consecutive stuck triggers and executes an escalating:
  1. Sharp reverse-turn arc (backs away from whatever is pinning the nose)
  2. Committed forward tangential arc (breaks past the obstacle edge)
Alternating turn direction on repeated triggers guarantees escape from corners
and circular obstacles using only standard `obs_16` velocity/position signals.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np

from environments.simulator_2d import encode_action


class StuckRecoveryV2Wrapper:
    """Obs-only stuck detector with escalating alternating reverse+arc escape."""

    def __init__(
        self,
        policy_fn,
        speed_thresh: float = 0.07,
        trigger_steps: int = 3,
        reverse_steps: int = 4,
        clear_steps: int = 5,
    ) -> None:
        self.policy_fn = policy_fn
        self.speed_thresh = float(speed_thresh)
        self.trigger_steps = int(trigger_steps)
        self.reverse_steps = int(reverse_steps)
        self.clear_steps = int(clear_steps)
        self._low_speed = 0
        self._step_idx = 0
        self._last_trigger_step = -1000
        self._flip_sign = 1  # alternates between right (2) and left (0)
        self._escalation = 0
        self._phase_left = 0
        self._phase = "idle"  # idle | reverse | clear
        self._pos_hist: deque[tuple[float, float]] = deque(maxlen=6)
        self.triggers = 0

    def reset(self) -> None:
        self._low_speed = 0
        self._step_idx = 0
        self._last_trigger_step = -1000
        self._escalation = 0
        self._phase_left = 0
        self._phase = "idle"
        self._pos_hist.clear()

    def act(self, obs: np.ndarray) -> int:
        self._step_idx += 1
        x, y = float(obs[0]), float(obs[1])
        speed = math.hypot(float(obs[2]), float(obs[3]))
        self._pos_hist.append((x, y))
        if len(self._pos_hist) >= 6:
            # Net displacement over 5 steps cancels zero-mean sensor jitter (e.g., 3% tracking noise)
            ox, oy = self._pos_hist[0]
            net_moved = math.hypot(x - ox, y - oy)
        else:
            net_moved = 1.0

        # Avoid misfiring on spawn frame 1 while alive==1 and accelerating cleanly
        if self._step_idx <= 2:
            return int(self.policy_fn(obs))

        if self._phase == "reverse":
            self._phase_left -= 1
            # Reverse while steering to rotate nose away from pin direction
            rev_steer = 2 if self._flip_sign > 0 else 0
            if self._phase_left <= 0:
                self._phase = "clear"
                self._phase_left = self.clear_steps + min(8, self._escalation * 3)
            return encode_action(rev_steer, throttle=0, fire=0)

        if self._phase == "clear":
            self._phase_left -= 1
            # Drive forward turning slightly the SAME way so we curve around obstacle edge
            clr_steer = 0 if (self._flip_sign > 0 and self._phase_left > 3) else (
                2 if (self._flip_sign < 0 and self._phase_left > 3) else 1
            )
            if self._phase_left <= 0:
                self._phase = "idle"
            return encode_action(clr_steer, throttle=2, fire=0)

        # True pin: low net displacement over window OR low speed (noise-robust!)
        is_stalled = (net_moved < 0.020) or (speed < self.speed_thresh and net_moved < 0.060)
        # Do not count respawn dead frames (alive == 0)
        if float(obs[8]) < 0.5:
            self._low_speed = 0
            return int(self.policy_fn(obs))

        if is_stalled:
            self._low_speed += 1
        else:
            self._low_speed = 0
            if (self._step_idx - self._last_trigger_step) > 40:
                self._escalation = 0

        if self._low_speed >= self.trigger_steps:
            self._low_speed = 0
            self.triggers += 1
            if (self._step_idx - self._last_trigger_step) < 35:
                self._escalation = min(4, self._escalation + 1)
                self._flip_sign *= -1
            else:
                self._escalation = 0
                # Pick turn away from closest wall first
                self._flip_sign = 1 if (x > 0.5) ^ (y > 0.5) else -1
            self._last_trigger_step = self._step_idx
            self._phase = "reverse"
            self._phase_left = self.reverse_steps + min(6, self._escalation * 2)
            rev_steer = 2 if self._flip_sign > 0 else 0
            return encode_action(rev_steer, throttle=0, fire=0)

        return int(self.policy_fn(obs))
