from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class CurriculumStage:
    level: int
    name: str
    num_agents: int
    num_obstacles: int
    promote_threshold: float


DEFAULT_STAGES: List[CurriculumStage] = [
    CurriculumStage(0, "movement", num_agents=1, num_obstacles=0, promote_threshold=0.2),
    CurriculumStage(1, "obstacles", num_agents=1, num_obstacles=4, promote_threshold=0.5),
    CurriculumStage(2, "pickups", num_agents=1, num_obstacles=4, promote_threshold=1.0),
    CurriculumStage(3, "duel_1v1", num_agents=2, num_obstacles=4, promote_threshold=3.0),
    CurriculumStage(4, "arena_4p", num_agents=4, num_obstacles=6, promote_threshold=5.0),
]


class CurriculumManager:
    """Advances training difficulty when rolling performance clears thresholds."""

    def __init__(self, stages: List[CurriculumStage] | None = None) -> None:
        self.stages = stages or list(DEFAULT_STAGES)
        self.index = 0

    @property
    def current(self) -> CurriculumStage:
        return self.stages[self.index]

    def update(self, avg_reward: float) -> bool:
        """Return True if promoted to the next curriculum stage."""
        if self.index < len(self.stages) - 1 and avg_reward >= self.current.promote_threshold:
            self.index += 1
            return True
        return False
