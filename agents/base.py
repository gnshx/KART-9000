"""Universal KART-9000 OMEGA agent interface (expert roadmap Section 4)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional


class BaseGameplayAgent(ABC):
    """Authoritative interaction contract shared by classical, imitation, RL, and hybrid agents."""

    name: str = "unnamed_agent"
    tier: str = "unprivileged"  # "unprivileged" | "privileged_obstacles" | "privileged_sim_clone"

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset per-episode internal state (RNN hidden state, recovery counters, RNG)."""

    def observe(self, observation: Any) -> None:
        """Optional hook for buffering observations prior to action selection."""

    @abstractmethod
    def act(self, observation: Any) -> int:
        """Return canonical kart-v1 discrete action in [0..17]."""

    def update(self, transition: dict[str, Any]) -> Optional[dict[str, float]]:
        """Optional learning step hook for online/continual agents."""
        return None

    def save(self, path: str) -> None:
        """Persist checkpoint/config to disk if stateful."""

    def load(self, path: str) -> None:
        """Restore checkpoint/config from disk if stateful."""


class CallableAgentAdapter(BaseGameplayAgent):
    """Adapts legacy `policy(obs) -> int` callables to `BaseGameplayAgent`."""

    def __init__(
        self,
        fn: Callable[[Any], int],
        name: str,
        tier: str = "unprivileged",
        reset_fn: Optional[Callable[[Optional[int]], None]] = None,
    ) -> None:
        self._fn = fn
        self.name = name
        self.tier = tier
        self._reset_fn = reset_fn

    def reset(self, seed: Optional[int] = None) -> None:
        if self._reset_fn is not None:
            self._reset_fn(seed)

    def act(self, observation: Any) -> int:
        return int(self._fn(observation))
