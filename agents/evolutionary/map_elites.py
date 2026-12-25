from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class ArchiveEntry:
    descriptor: Tuple[int, int]
    fitness: float
    genome: dict


class MAPElitesArchive:
    """Behavioral diversity archive for KART-EVO (Phase 9).

    Maps discretized behavior descriptors (e.g. aggression, pickup_rate)
    to the highest-fitness policy genome discovered in that cell.
    """

    def __init__(self, bins: Tuple[int, int] = (5, 5)) -> None:
        self.bins = bins
        self.cells: Dict[Tuple[int, int], ArchiveEntry] = {}

    def _cell(self, b0: float, b1: float) -> Tuple[int, int]:
        i = min(self.bins[0] - 1, max(0, int(b0 * self.bins[0])))
        j = min(self.bins[1] - 1, max(0, int(b1 * self.bins[1])))
        return (i, j)

    def add(self, behavior: Tuple[float, float], fitness: float, genome: dict) -> bool:
        key = self._cell(behavior[0], behavior[1])
        existing = self.cells.get(key)
        if existing is None or fitness > existing.fitness:
            self.cells[key] = ArchiveEntry(descriptor=key, fitness=fitness, genome=dict(genome))
            return True
        return False

    def best(self) -> Optional[ArchiveEntry]:
        if not self.cells:
            return None
        return max(self.cells.values(), key=lambda e: e.fitness)

    def coverage(self) -> float:
        return len(self.cells) / max(1, self.bins[0] * self.bins[1])
