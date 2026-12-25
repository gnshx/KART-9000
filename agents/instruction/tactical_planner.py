from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

VALID_SKILLS = ("EXPLORE", "COLLECT", "CHASE", "ATTACK", "EVADE", "RECOVER", "REPOSITION")


@dataclass
class TacticalInstruction:
    """Validated schema for KART-TACTIC strategic instructions (Phase 5)."""

    objective: str
    skill: str
    target_id: Optional[str] = None
    risk_tolerance: float = 0.5
    duration_ms: int = 1500
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.skill not in VALID_SKILLS:
            raise ValueError(f"Invalid skill {self.skill!r}; must be one of {VALID_SKILLS}")
        self.risk_tolerance = max(0.0, min(1.0, float(self.risk_tolerance)))
        self.confidence = max(0.0, min(1.0, float(self.confidence)))


def rule_based_tactical_planner(obs) -> TacticalInstruction:
    """Fast non-LLM fallback planner emitting validated TacticalInstruction."""
    hp, ammo = float(obs[6]), float(obs[7])
    opp_dist, pk_dist = float(obs[11]), float(obs[14])

    if hp < 0.35:
        return TacticalInstruction("survive", "EVADE", risk_tolerance=0.2, confidence=0.9)
    if ammo < 0.18 and pk_dist < 0.9:
        return TacticalInstruction("collect_resource", "COLLECT", target_id="nearest_pickup", risk_tolerance=0.3, confidence=0.85)
    if opp_dist < 0.55 and ammo > 0.0:
        return TacticalInstruction("engage_opponent", "ATTACK", target_id="nearest_opponent", risk_tolerance=0.7, confidence=0.8)
    return TacticalInstruction("pursue_opponent", "CHASE", target_id="nearest_opponent", risk_tolerance=0.5, confidence=0.7)
