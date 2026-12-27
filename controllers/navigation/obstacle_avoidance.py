"""2D tangent obstacle-avoidance wrapper for KART-9000 policies."""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from agents.baseline.bots import _steer_toward
from environments.simulator_2d import decode_action, encode_action


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ObstacleAvoidanceWrapper:
    """Checks ``env.obstacles`` ahead of a kart and steers smoothly around the tangent."""

    def __init__(
        self,
        policy_fn: Callable[[np.ndarray], int],
        env_getter: Callable[[], Optional[object]],
        avoid_dist: float = 12.0,
        lookahead_angle: float = 1.1,
        agent_id: int = 0,
    ) -> None:
        self.policy_fn = policy_fn
        self.env_getter = env_getter
        self.avoid_dist = float(avoid_dist)
        self.lookahead_angle = float(lookahead_angle)
        self.agent_id = int(agent_id)

    def _find_threat(self, env):
        kart = env.karts[self.agent_id]
        best = None
        best_clearance = self.avoid_dist
        for ob in getattr(env, "obstacles", ()):
            dx = ob.x - kart.x
            dy = ob.y - kart.y
            dist = math.hypot(dx, dy)
            clearance = dist - ob.radius
            if clearance >= best_clearance:
                continue
            angle = math.atan2(dy, dx)
            rel = _wrap_angle(angle - kart.heading)
            if abs(rel) < self.lookahead_angle:
                best = (ob, dist, clearance, angle, rel)
                best_clearance = clearance
        return best

    def act(self, obs: np.ndarray) -> int:
        base_action = int(self.policy_fn(obs))
        env = self.env_getter()
        karts = getattr(env, "karts", None)
        if env is None or karts is None:
            return base_action
        if isinstance(karts, dict):
            if self.agent_id not in karts:
                return base_action
            kart = karts[self.agent_id]
        else:
            if not (0 <= self.agent_id < len(karts)):
                return base_action
            kart = karts[self.agent_id]
        if not kart.alive:
            return base_action

        threat = self._find_threat(env)
        if threat is None:
            return base_action

        ob, dist, clearance, angle, rel = threat
        safe_radius = ob.radius + 2.5
        tangent_offset = math.asin(min(0.99, safe_radius / max(dist, safe_radius + 0.1)))
        # Obstacle left of heading (rel >= 0) -> pass on right (-tangent_offset), else left (+tangent_offset)
        sign = -1.0 if rel >= 0.0 else 1.0
        target_angle = angle + sign * tangent_offset
        steer = _steer_toward(obs, math.cos(target_angle), math.sin(target_angle))
        _, base_throttle, base_fire = decode_action(base_action)
        throttle = 1 if clearance < 2.5 else max(1, base_throttle)
        return encode_action(steer, throttle=throttle, fire=base_fire)
