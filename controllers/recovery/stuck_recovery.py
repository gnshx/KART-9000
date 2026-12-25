from __future__ import annotations

import math

import numpy as np

from agents.baseline.bots import _steer_toward
from environments.simulator_2d import encode_action


class StuckRecoveryWrapper:
    """Wraps any policy/bot with automatic stuck detection and escape maneuver."""

    def __init__(self, policy_fn, speed_thresh: float = 0.08, trigger_steps: int = 2, recover_steps: int = 6) -> None:
        self.policy_fn = policy_fn
        self.speed_thresh = speed_thresh
        self.trigger_steps = trigger_steps
        self.recover_steps = recover_steps
        self._low_speed = 0
        self._recover_left = 0

    def act(self, obs: np.ndarray) -> int:
        speed = math.hypot(float(obs[2]), float(obs[3]))
        if self._recover_left > 0:
            self._recover_left -= 1
            # Steer toward center while reversing briefly, then drive out
            steer = _steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1]))
            throttle = 0 if self._recover_left >= 3 else 2
            return encode_action(steer, throttle=throttle, fire=0)

        if speed < self.speed_thresh:
            self._low_speed += 1
        else:
            self._low_speed = 0

        if self._low_speed >= self.trigger_steps:
            self._low_speed = 0
            self._recover_left = self.recover_steps
            return encode_action(2, throttle=0, fire=0)

        return int(self.policy_fn(obs))
