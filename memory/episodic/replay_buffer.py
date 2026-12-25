from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np


class EpisodeReplayBuffer:
    """Bounded episodic replay buffer for continual learning and offline analysis."""

    def __init__(self, capacity: int = 1000) -> None:
        self.capacity = capacity
        self._buffer: Deque[Dict[str, object]] = deque(maxlen=capacity)

    def add(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        self._buffer.append(
            {
                "obs": np.asarray(obs, dtype=np.float32),
                "action": int(action),
                "reward": float(reward),
                "next_obs": np.asarray(next_obs, dtype=np.float32),
                "done": bool(done),
            }
        )

    def sample(self, batch_size: int, seed: Optional[int] = None) -> List[Dict[str, object]]:
        if not self._buffer:
            return []
        rng = np.random.default_rng(seed)
        n = min(batch_size, len(self._buffer))
        idx = rng.choice(len(self._buffer), size=n, replace=False)
        return [self._buffer[int(i)] for i in idx]

    def __len__(self) -> int:
        return len(self._buffer)
