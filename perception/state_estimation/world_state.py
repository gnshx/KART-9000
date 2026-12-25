from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class WorldState:
    """Structured perception output for KART-VISION (Phase 3)."""

    timestamp: float
    ego_position: Optional[Tuple[float, float]] = None
    ego_velocity: Optional[Tuple[float, float]] = None
    ego_heading: Optional[float] = None
    opponents: List[dict] = field(default_factory=list)
    obstacles: List[dict] = field(default_factory=list)
    pickups: List[dict] = field(default_factory=list)
    projectiles: List[dict] = field(default_factory=list)
    weapon_type: Optional[str] = None
    score: int = 0
    remaining_time: float = 0.0
    confidence: float = 1.0


def extract_world_state(env, agent_id: int) -> WorldState:
    """Extract a privileged/synthetic WorldState from KartEnvironment."""
    ego = env.karts[agent_id]
    remaining = max(0.0, (env.max_steps - env.step_count) / max(1, env.decision_hz))
    return WorldState(
        timestamp=env.step_count / max(1, env.decision_hz),
        ego_position=(ego.x, ego.y),
        ego_velocity=(ego.vx, ego.vy),
        ego_heading=ego.heading,
        opponents=[
            {"id": k.agent_id, "x": k.x, "y": k.y, "vx": k.vx, "vy": k.vy, "hp": k.hp}
            for k in env.karts
            if k.agent_id != agent_id and k.alive
        ],
        obstacles=[{"x": o.x, "y": o.y, "radius": o.radius} for o in env.obstacles],
        pickups=[
            {"id": p.pickup_id, "x": p.x, "y": p.y}
            for p in env.pickups
            if p.active
        ],
        projectiles=[
            {"owner_id": pr.owner_id, "x": pr.x, "y": pr.y, "vx": pr.vx, "vy": pr.vy}
            for pr in env.projectiles
        ],
        weapon_type="blaster" if ego.ammo > 0 else None,
        score=ego.score,
        remaining_time=remaining,
        confidence=1.0,
    )
