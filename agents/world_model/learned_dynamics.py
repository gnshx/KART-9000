from __future__ import annotations

from typing import Tuple

import numpy as np

from environments.simulator_2d import ACTION_SPACE_SIZE


class LearnedDynamicsModel:
    """Neural dynamics model V2 for KART-DREAM (Phase 8).

    Predicts delta_obs (next_obs - obs) and scalar reward from (obs, one_hot(action)).
    Pure NumPy implementation so it runs everywhere without extra dependencies.
    """

    def __init__(self, obs_dim: int = 16, action_dim: int = ACTION_SPACE_SIZE, hidden: int = 64, seed: int = 42) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        rng = np.random.default_rng(seed)
        in_dim = obs_dim + action_dim
        self.W1 = rng.normal(0, 0.1, (in_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W_obs = rng.normal(0, 0.05, (hidden, obs_dim)).astype(np.float32)
        self.b_obs = np.zeros(obs_dim, dtype=np.float32)
        self.W_rew = rng.normal(0, 0.05, (hidden, 1)).astype(np.float32)
        self.b_rew = np.zeros(1, dtype=np.float32)

    def _encode(self, obs: np.ndarray, action: int) -> np.ndarray:
        a = np.zeros(self.action_dim, dtype=np.float32)
        a[int(action) % self.action_dim] = 1.0
        return np.concatenate([obs, a], axis=0)

    def predict(self, obs: np.ndarray, action: int) -> Tuple[np.ndarray, float]:
        x = self._encode(obs, action)
        h = np.tanh(x @ self.W1 + self.b1)
        next_obs = obs + (h @ self.W_obs + self.b_obs)
        reward = float((h @ self.W_rew + self.b_rew)[0])
        return next_obs, reward

    def train_step(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, lr: float = 0.005) -> Tuple[float, float]:
        x = self._encode(obs, action)
        h = np.tanh(x @ self.W1 + self.b1)
        pred_delta = h @ self.W_obs + self.b_obs
        target_delta = next_obs - obs
        pred_rew = float((h @ self.W_rew + self.b_rew)[0])

        err_obs = pred_delta - target_delta
        err_rew = pred_rew - reward
        obs_loss = float(np.mean(err_obs ** 2))
        rew_loss = float(err_rew ** 2)

        d_W_obs = np.outer(h, err_obs)
        d_b_obs = err_obs
        d_W_rew = np.outer(h, np.array([err_rew], dtype=np.float32))
        d_b_rew = np.array([err_rew], dtype=np.float32)
        d_h = (err_obs @ self.W_obs.T) + (err_rew * self.W_rew[:, 0])
        d_z = d_h * (1.0 - h * h)

        self.W_obs -= lr * d_W_obs
        self.b_obs -= lr * d_b_obs
        self.W_rew -= lr * d_W_rew
        self.b_rew -= lr * d_b_rew
        self.W1 -= lr * np.outer(x, d_z)
        self.b1 -= lr * d_z
        return obs_loss, rew_loss
