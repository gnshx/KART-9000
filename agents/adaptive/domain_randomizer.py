from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class DomainParams:
    max_speed: float = 24.0
    accel: float = 36.0
    drag: float = 0.94
    turn_rate: float = 2.8
    projectile_speed: float = 55.0


class DomainRandomizer:
    """Randomizes simulator physics parameters for KART-ADAPT (Phase 10)."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def sample(self) -> DomainParams:
        return DomainParams(
            max_speed=float(self.rng.uniform(18.0, 32.0)),
            accel=float(self.rng.uniform(26.0, 48.0)),
            drag=float(self.rng.uniform(0.90, 0.97)),
            turn_rate=float(self.rng.uniform(2.0, 3.8)),
            projectile_speed=float(self.rng.uniform(42.0, 70.0)),
        )

    def apply(self, env, params: Optional[DomainParams] = None) -> DomainParams:
        p = params or self.sample()
        env.max_speed = p.max_speed
        env.accel = p.accel
        env.drag = p.drag
        env.turn_rate = p.turn_rate
        env.projectile_speed = p.projectile_speed
        return p


class FailureMemory:
    """Tracks repeated failure scenarios for targeted offline retraining."""

    def __init__(self, max_entries: int = 500) -> None:
        self.max_entries = max_entries
        self.entries: List[Dict[str, object]] = []

    def record(self, scenario: str, step: int, reward: float, metadata: Optional[dict] = None) -> None:
        if len(self.entries) >= self.max_entries:
            self.entries.pop(0)
        self.entries.append(
            {"scenario": scenario, "step": step, "reward": float(reward), "meta": metadata or {}}
        )
