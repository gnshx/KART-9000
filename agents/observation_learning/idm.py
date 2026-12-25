from __future__ import annotations

from typing import Tuple

import numpy as np


class InverseDynamicsModel:
    """Lightweight Inverse Dynamics Model for KART-WATCH (Phase 4).

    Predicts the discrete action a_t from consecutive state observations (s_t, s_{t+1}).
    """

    def __init__(self, obs_dim: int = 16, action_dim: int = 18, seed: int = 42) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.1, (obs_dim * 2, action_dim)).astype(np.float32)
        self.b = np.zeros(action_dim, dtype=np.float32)

    def predict(self, s_t: np.ndarray, s_tp1: np.ndarray) -> Tuple[int, float]:
        x = np.concatenate([s_t, s_tp1], axis=0)
        logits = x @ self.W + self.b
        logits -= np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        action = int(np.argmax(probs))
        return action, float(probs[action])

    def train_step(self, s_t: np.ndarray, s_tp1: np.ndarray, action: int, lr: float = 0.01) -> float:
        x = np.concatenate([s_t, s_tp1], axis=0)
        logits = x @ self.W + self.b
        logits -= np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        loss = float(-np.log(probs[action] + 1e-8))
        target = np.zeros(self.action_dim, dtype=np.float32)
        target[action] = 1.0
        grad = probs - target
        self.W -= lr * np.outer(x, grad)
        self.b -= lr * grad
        return loss
