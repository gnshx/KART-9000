from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class FusionDecision:
    policy_name: str
    action: int
    reason: str


class FusionRouter:
    """Decision router for KART-FUSION (Phase 11).

    Routes control across recovery, world-model planner, tactical fallback,
    and self-play champion based on perception confidence and situation.
    """

    def __init__(
        self,
        champion_fn: Callable[[object], int],
        recovery_fn: Callable[[object], int],
        confidence_threshold: float = 0.4,
        planner_fn: Optional[Callable[[object], int]] = None,
    ) -> None:
        self.champion_fn = champion_fn
        self.recovery_fn = recovery_fn
        self.planner_fn = planner_fn
        self.confidence_threshold = confidence_threshold

    def select_action(self, obs, confidence: float = 1.0, use_planner: bool = False) -> FusionDecision:
        if confidence < self.confidence_threshold:
            return FusionDecision("recovery", int(self.recovery_fn(obs)), "low_confidence")
        if use_planner and self.planner_fn is not None:
            return FusionDecision("world_model", int(self.planner_fn(obs)), "tactical_planning")
        return FusionDecision("selfplay_champion", int(self.champion_fn(obs)), "default")
