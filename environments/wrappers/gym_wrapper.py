from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment

try:
    import gymnasium as gym
    from gymnasium import spaces

    _HAS_GYMNASIUM = True
except ImportError:  # pragma: no cover - fallback when gymnasium is absent
    _HAS_GYMNASIUM = False

    class _FallbackDiscrete:
        """Minimal gymnasium.spaces.Discrete replacement."""

        def __init__(self, n: int) -> None:
            self.n = int(n)

        def sample(self, rng: Optional[np.random.Generator] = None) -> int:
            gen = rng if rng is not None else np.random.default_rng()
            return int(gen.integers(0, self.n))

        def contains(self, x: Any) -> bool:
            return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n

    class _FallbackBox:
        """Minimal gymnasium.spaces.Box replacement."""

        def __init__(
            self,
            low: float | np.ndarray,
            high: float | np.ndarray,
            shape: Tuple[int, ...],
            dtype: type = np.float32,
        ) -> None:
            self.low = np.full(shape, low, dtype=dtype) if np.isscalar(low) else np.asarray(low, dtype=dtype)
            self.high = np.full(shape, high, dtype=dtype) if np.isscalar(high) else np.asarray(high, dtype=dtype)
            self.shape = tuple(shape)
            self.dtype = np.dtype(dtype)

        def sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
            gen = rng if rng is not None else np.random.default_rng()
            low = np.where(np.isfinite(self.low), self.low, -1.0)
            high = np.where(np.isfinite(self.high), self.high, 1.0)
            return gen.uniform(low, high, size=self.shape).astype(self.dtype)

        def contains(self, x: Any) -> bool:
            arr = np.asarray(x)
            return (
                arr.shape == self.shape
                and bool(np.all(arr >= self.low))
                and bool(np.all(arr <= self.high))
            )

    class _FallbackEnv:
        """Minimal gymnasium.Env replacement."""

        metadata: Dict[str, Any] = {}

        def render(self) -> None:
            return None

        def close(self) -> None:
            return None

    class _FallbackSpaces:
        Discrete = _FallbackDiscrete
        Box = _FallbackBox

    class _FallbackGym:
        Env = _FallbackEnv

    gym = _FallbackGym  # type: ignore[assignment]
    spaces = _FallbackSpaces  # type: ignore[assignment]


OpponentPolicy = Callable[[np.ndarray], int]


class KartGymWrapper(gym.Env):
    """Single-agent Gymnasium-compatible wrapper around ``KartEnvironment``.

    Exposes the standard 5-tuple ``step`` API:
        obs, reward, terminated, truncated, info
    and 2-tuple ``reset`` API:
        obs, info

    Falls back gracefully to lightweight stub base/space classes when
    ``gymnasium`` is not installed.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        env: Optional[KartEnvironment] = None,
        agent_id: int = 0,
        opponents: Optional[Dict[int, OpponentPolicy]] = None,
        env_kwargs: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = 42,
    ) -> None:
        super().__init__()
        if env is not None:
            self.env = env
        else:
            kwargs = dict(env_kwargs) if env_kwargs else {}
            if "seed" not in kwargs and seed is not None:
                kwargs["seed"] = seed
            self.env = KartEnvironment(**kwargs)

        if not (0 <= agent_id < self.env.num_agents):
            raise ValueError(f"agent_id {agent_id} out of range [0, {self.env.num_agents})")
        self.agent_id = int(agent_id)
        self.opponents: Dict[int, OpponentPolicy] = dict(opponents) if opponents else {}
        self._last_obs: Dict[int, np.ndarray] = {
            k.agent_id: self.env.observe(k.agent_id) for k in self.env.karts
        }
        self._opp_rng = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)
        self.observation_space = spaces.Box(
            low=-2.0,
            high=2.0,
            shape=(16,),
            dtype=np.float32,
        )

    @property
    def has_gymnasium(self) -> bool:
        return _HAS_GYMNASIUM

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        del options
        if seed is not None:
            self._opp_rng = np.random.default_rng(seed)
        self._last_obs = self.env.reset(seed=seed)
        obs = self._last_obs[self.agent_id]
        info: Dict[str, Any] = {
            "step": self.env.step_count,
            "agent_id": self.agent_id,
        }
        return obs, info

    def _select_opponent_action(self, opp_id: int) -> int:
        policy = self.opponents.get(opp_id)
        if policy is not None:
            return int(policy(self._last_obs[opp_id]))
        return int(self._opp_rng.integers(0, ACTION_SPACE_SIZE))

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        actions: Dict[int, int] = {}
        for k in self.env.karts:
            if k.agent_id == self.agent_id:
                actions[k.agent_id] = int(action)
            else:
                actions[k.agent_id] = self._select_opponent_action(k.agent_id)

        obs_dict, rewards, dones, info = self.env.step(actions)
        self._last_obs = obs_dict

        obs = obs_dict[self.agent_id]
        reward = float(rewards[self.agent_id])
        done = bool(dones[self.agent_id])
        terminated = False
        truncated = done
        out_info = dict(info)
        out_info["agent_id"] = self.agent_id
        out_info["all_rewards"] = rewards
        return obs, reward, terminated, truncated, out_info

    def clone(self) -> KartGymWrapper:
        cloned = KartGymWrapper(
            env=self.env.clone(),
            agent_id=self.agent_id,
            opponents=self.opponents,
            seed=None,
        )
        cloned._opp_rng = np.random.default_rng()
        cloned._opp_rng.bit_generator.state = self._opp_rng.bit_generator.state
        cloned._last_obs = {k: v.copy() for k, v in self._last_obs.items()}
        return cloned

    def get_metrics(self) -> Dict[str, Any]:
        return self.env.get_metrics()

    def render(self) -> None:
        return None

    def close(self) -> None:
        return None
