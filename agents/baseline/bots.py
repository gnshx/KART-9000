from __future__ import annotations

import math
from typing import Optional

import numpy as np

from environments.simulator_2d import ACTION_SPACE_SIZE, encode_action


def _steer_toward(obs: np.ndarray, dx: float, dy: float) -> int:
    """Return steer command (0=left, 1=straight, 2=right) to face (dx, dy)."""
    cos_h, sin_h = float(obs[4]), float(obs[5])
    heading = math.atan2(sin_h, cos_h)
    target = math.atan2(dy, dx)
    diff = (target - heading + math.pi) % (2.0 * math.pi) - math.pi
    if diff > 0.18:
        return 2  # right (positive angle in screen coords)
    if diff < -0.18:
        return 0  # left
    return 1  # straight


class BaseBot:
    name: str = "BaseBot"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        raise NotImplementedError


class RandomBot(BaseBot):
    name = "RandomBot"

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(0, ACTION_SPACE_SIZE))


class WanderBot(BaseBot):
    name = "WanderBot"

    def act(self, obs: np.ndarray) -> int:
        x, y = float(obs[0]), float(obs[1])
        # Steer away from walls toward center if near edge
        if x < 0.15 or x > 0.85 or y < 0.15 or y > 0.85:
            steer = _steer_toward(obs, 0.5 - x, 0.5 - y)
        else:
            steer = int(self.rng.choice([0, 1, 1, 1, 2]))
        return encode_action(steer, throttle=2, fire=0)


class CollectorBot(BaseBot):
    name = "CollectorBot"

    def act(self, obs: np.ndarray) -> int:
        pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])
        if pk_dist < 0.99:
            steer = _steer_toward(obs, pk_dx, pk_dy)
        else:
            steer = _steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1]))
        return encode_action(steer, throttle=2, fire=0)


class AggressiveBot(BaseBot):
    name = "AggressiveBot"

    def act(self, obs: np.ndarray) -> int:
        opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
        ammo = float(obs[7])
        if opp_dist < 0.99:
            steer = _steer_toward(obs, opp_dx, opp_dy)
            fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < 0.55) else 0
            return encode_action(steer, throttle=2, fire=fire)
        return encode_action(1, throttle=2, fire=0)


class ExpertBot(BaseBot):
    name = "ExpertBot"

    def act(self, obs: np.ndarray) -> int:
        hp, ammo = float(obs[6]), float(obs[7])
        opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
        pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])

        # Prioritize pickup when low on ammo or HP
        if (ammo < 0.18 or hp < 0.45) and pk_dist < 0.9:
            steer = _steer_toward(obs, pk_dx, pk_dy)
            return encode_action(steer, throttle=2, fire=0)

        # Otherwise engage nearest opponent
        if opp_dist < 0.99:
            steer = _steer_toward(obs, opp_dx, opp_dy)
            fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < 0.6) else 0
            throttle = 2 if opp_dist > 0.18 else 1
            return encode_action(steer, throttle=throttle, fire=fire)

        return encode_action(_steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1])), 2, 0)
