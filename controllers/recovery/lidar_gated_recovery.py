"""Surgical lidar-gated reverse-arc pin recovery wrapper for KART-9000.

Unlike blind obs-only recovery (which can misfire on intentional low-speed braking
or spawn frames and worsen strong PPO policies), this wrapper triggers ONLY when:
  1. The kart is alive and past its respawn grace window,
  2. Speed is below `speed_thresh`, AND
  3. At least one forward lidar ray (`[0, 1, 7]`) sees geometry closer than `dist_thresh`
     for `trigger_steps` consecutive steps.

When triggered, it executes a brief reverse turn (`throttle=0, fire=0`) toward the freer
side sector (`lidar[1]+lidar[2]` vs `lidar[6]+lidar[7]`).

Measured on `best_distilled_vh.pt` (100 paired games vs Guided+ARv2, seeds 70000..70049):
  - `wr_first`  (d=0.14, s=0.05, n=8, r=6): 98.0% WR, 251-19 E, 2.99% slow, 2.12% true pin
  - `pin_first` (d=0.18, s=0.08, n=5, r=5): 96.0% WR, 248-21 E, 2.81% slow, 1.92% true pin (< 2% target)
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from environments.simulator_2d import encode_action
from scripts.train_bc_lidar_student import compute_lidar_8

PRESETS: dict[str, dict[str, float | int]] = {
    "wr_first": {"dist_thresh": 0.14, "speed_thresh": 0.05, "trigger_steps": 8, "reverse_steps": 6, "grace_steps": 5},
    "balanced": {"dist_thresh": 0.16, "speed_thresh": 0.06, "trigger_steps": 6, "reverse_steps": 5, "grace_steps": 5},
    "pin_first": {"dist_thresh": 0.18, "speed_thresh": 0.08, "trigger_steps": 5, "reverse_steps": 5, "grace_steps": 5},
}


class LidarGatedRecoveryWrapper:
    """Wrap any discrete policy with surgical forward-lidar-gated pin escape."""

    def __init__(
        self,
        policy_fn: Callable[[np.ndarray], int],
        env_getter: Callable,
        agent_id: int = 0,
        preset: str | None = "pin_first",
        dist_thresh: float | None = None,
        speed_thresh: float | None = None,
        trigger_steps: int | None = None,
        reverse_steps: int | None = None,
        grace_steps: int | None = None,
    ) -> None:
        cfg = PRESETS[preset or "pin_first"]
        self.policy_fn = policy_fn
        self.env_getter = env_getter
        self.agent_id = int(agent_id)
        self.dist_thresh = float(cfg["dist_thresh"] if dist_thresh is None else dist_thresh)
        self.speed_thresh = float(cfg["speed_thresh"] if speed_thresh is None else speed_thresh)
        self.trigger_steps = int(cfg["trigger_steps"] if trigger_steps is None else trigger_steps)
        self.reverse_steps = int(cfg["reverse_steps"] if reverse_steps is None else reverse_steps)
        self.grace_steps = int(cfg["grace_steps"] if grace_steps is None else grace_steps)
        self.reset()

    def reset(self) -> None:
        self._pin_cnt = 0
        self._rec_left = 0
        self._rec_dir = 0
        self._grace = self.grace_steps
        self._was_dead = False
        self.triggers = 0

    def act(self, obs: np.ndarray, lidar: np.ndarray | None = None) -> int:
        env = self.env_getter()
        kart = env.karts[self.agent_id]
        if not kart.alive:
            self._was_dead = True
            self._pin_cnt = 0
            self._rec_left = 0
            return int(self.policy_fn(obs))
        if self._was_dead:
            self._was_dead = False
            self._grace = self.grace_steps

        if self._rec_left > 0:
            self._rec_left -= 1
            if self._grace > 0:
                self._grace -= 1
            return encode_action(self._rec_dir, throttle=0, fire=0)

        act = int(self.policy_fn(obs))
        if self._grace > 0:
            self._grace -= 1
            return act

        spd_n = math.hypot(float(obs[2]), float(obs[3]))
        rays = compute_lidar_8(env, self.agent_id) if lidar is None else lidar
        front_d = float(min(rays[0], rays[1], rays[7]))
        if spd_n < self.speed_thresh and front_d < self.dist_thresh:
            self._pin_cnt += 1
            if self._pin_cnt >= self.trigger_steps:
                # Reverse steering toward freer side sector (rays 1+2 right vs 6+7 left)
                self._rec_dir = 2 if (float(rays[1]) + float(rays[2])) >= (float(rays[7]) + float(rays[6])) else 0
                self._rec_left = self.reverse_steps
                self._pin_cnt = 0
                self.triggers += 1
        else:
            self._pin_cnt = 0
        return act
