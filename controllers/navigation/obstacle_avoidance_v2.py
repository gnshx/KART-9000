"""Wall-aware tangent obstacle-avoidance wrapper with side hysteresis (v2).

Fixes v1 bugs:
  - Proper clearance margin (`ob.radius + kart_r + 2.8`, instead of touching `ob.radius + 2.5`).
  - Committed turn-side hysteresis so the kart does not oscillate left/right head-on.
  - Arena wall lookahead so chasing near boundaries deflects cleanly inward.
  - Keeps driving (throttle=2 unless critically close) instead of stalling to coast.

NOTE: Reads `env.obstacles` — labeled `privileged_obstacles` in benchmarks.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from agents.baseline.bots import _steer_toward
from environments.simulator_2d import decode_action, encode_action


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ObstacleAvoidanceV2Wrapper:
    """Privileged 2D obstacle + wall avoidance with committed tangent hysteresis."""

    def __init__(
        self,
        policy_fn: Callable[[np.ndarray], int],
        env_getter: Callable[[], Optional[object]],
        avoid_dist: float = 15.0,
        wall_margin: float = 8.5,
        lookahead_angle: float = 1.25,
        agent_id: int = 0,
    ) -> None:
        self.policy_fn = policy_fn
        self.env_getter = env_getter
        self.avoid_dist = float(avoid_dist)
        self.wall_margin = float(wall_margin)
        self.lookahead_angle = float(lookahead_angle)
        self.agent_id = int(agent_id)
        self._committed_sign: Optional[float] = None
        self._committed_obs_key: Optional[tuple] = None

    def _find_threat(self, env, kart):
        best = None
        best_clearance = self.avoid_dist
        for ob in getattr(env, "obstacles", ()):
            dx = ob.x - kart.x
            dy = ob.y - kart.y
            dist = math.hypot(dx, dy)
            clearance = dist - ob.radius - env.kart_radius
            if clearance >= best_clearance:
                continue
            angle = math.atan2(dy, dx)
            rel = _wrap_angle(angle - kart.heading)
            if abs(rel) < self.lookahead_angle:
                best = (ob, dist, clearance, angle, rel)
                best_clearance = clearance
        return best

    def _wall_deflect(self, env, kart) -> Optional[tuple[float, float]]:
        fx = fy = 0.0
        w, h = env.arena_width, env.arena_height
        m = self.wall_margin
        ch, sh = math.cos(kart.heading), math.sin(kart.heading)
        if kart.x < m and ch < 0.0:
            fx += 1.0
        elif kart.x > w - m and ch > 0.0:
            fx -= 1.0
        if kart.y < m and sh < 0.0:
            fy += 1.0
        elif kart.y > h - m and sh > 0.0:
            fy -= 1.0
        if fx == 0.0 and fy == 0.0:
            return None
        return fx, fy

    def act(self, obs: np.ndarray) -> int:
        base_action = int(self.policy_fn(obs))
        env = self.env_getter()
        if env is None or not getattr(env, "karts", None):
            return base_action
        kart = env.karts[self.agent_id]
        if not kart.alive:
            self._committed_sign = None
            return base_action

        _, base_throttle, base_fire = decode_action(base_action)
        threat = self._find_threat(env, kart)
        if threat is not None:
            ob, dist, clearance, angle, rel = threat
            key = (round(ob.x, 1), round(ob.y, 1))
            if self._committed_obs_key == key and self._committed_sign is not None:
                sign = self._committed_sign
            else:
                sign = -1.0 if rel >= 0.0 else 1.0
                self._committed_sign = sign
                self._committed_obs_key = key

            # Generous safe radius prevents scraping obstacle perimeter
            safe_radius = ob.radius + env.kart_radius + 3.5
            tangent_offset = math.asin(min(0.99, safe_radius / max(dist, safe_radius + 0.1)))
            if clearance < 1.2:
                # Critically close: steer strongly perpendicular away from center
                target_angle = angle + sign * (math.pi * 0.65)
                throttle = 0 if abs(rel) < 0.45 else 2
            else:
                target_angle = angle + sign * tangent_offset
                throttle = 2
            steer = _steer_toward(obs, math.cos(target_angle), math.sin(target_angle))
            return encode_action(steer, throttle=throttle, fire=base_fire if clearance > 2.0 else 0)

        self._committed_sign = None
        self._committed_obs_key = None

        wdef = self._wall_deflect(env, kart)
        if wdef is not None:
            steer = _steer_toward(obs, wdef[0], wdef[1])
            return encode_action(steer, throttle=max(2, base_throttle), fire=base_fire)

        return base_action
