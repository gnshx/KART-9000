"""Modular PPO Actor-Critic agent for KART-9000 (Days 10-12).

Supports PyTorch with automatic CUDA / XLA (TPU) / CPU device detection and
raises a clear, actionable ImportError if PyTorch is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _require_torch() -> Any:
    """Import and return torch, raising a clear error if unavailable."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for PPOAgent but is not installed. "
            "Install it with `pip install torch` (or use a Kaggle GPU/TPU "
            "runtime where PyTorch is pre-installed)."
        ) from exc
    return torch


def resolve_device(requested: str = "auto") -> Any:
    """Resolve a PyTorch device from `auto|cpu|cuda|tpu`.

    Order for `auto`: CUDA -> XLA (TPU via torch_xla) -> CPU.
    """
    torch = _require_torch()
    mode = (requested or "auto").strip().lower()

    if mode == "cpu":
        return torch.device("cpu")

    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested device 'cuda', but CUDA is not available in this environment."
            )
        return torch.device("cuda")

    if mode == "tpu":
        try:
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Requested device 'tpu', but `torch_xla` is not installed."
            ) from exc
        return xm.xla_device()

    if mode != "auto":
        raise ValueError(
            f"Unsupported device '{requested}'. Expected one of: auto, cpu, cuda, tpu."
        )

    # Auto-detection: CUDA -> XLA/TPU -> CPU
    if torch.cuda.is_available():
        return torch.device("cuda")

    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        return xm.xla_device()
    except Exception:
        return torch.device("cpu")


@dataclass
class PPOConfig:
    """Configuration for the PPO Actor-Critic agent."""

    obs_dim: int = 16
    action_dim: int = 4
    lr: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    hidden_size: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    batch_size: int = 64
    rollout_steps: int = 2048
    device: str = "auto"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PPOConfig":
        """Load PPOConfig from a YAML file (falls back to minimal parser if PyYAML is absent)."""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"PPO config file not found: {config_path}")

        data: Dict[str, Any] = {}
        text = config_path.read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore[import-not-found]

            loaded = yaml.safe_load(text) or {}
            if isinstance(loaded, dict):
                data.update(loaded.get("hyperparameters", {}))
                if "device" in loaded.get("training", {}):
                    data["device"] = loaded["training"]["device"]
        except ImportError:
            for raw_line in text.splitlines():
                line = raw_line.split("#", 1)[0].strip()
                if not line or ":" not in line or line.endswith(":"):
                    continue
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()
                if key in {
                    "lr",
                    "gamma",
                    "gae_lambda",
                    "clip_range",
                    "entropy_coef",
                    "value_coef",
                    "max_grad_norm",
                }:
                    data[key] = float(value)
                elif key in {
                    "hidden_size",
                    "update_epochs",
                    "batch_size",
                    "rollout_steps",
                    "obs_dim",
                    "action_dim",
                }:
                    data[key] = int(value)
                elif key == "device":
                    data[key] = value

        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class RolloutBuffer:
    """In-memory rollout storage for on-policy PPO updates."""

    obs: List[Any] = field(default_factory=list)
    actions: List[Any] = field(default_factory=list)
    log_probs: List[Any] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[float] = field(default_factory=list)
    values: List[Any] = field(default_factory=list)

    def add(
        self,
        obs: Any,
        action: Any,
        log_prob: Any,
        reward: float,
        done: bool,
        value: Any,
    ) -> None:
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(float(reward))
        self.dones.append(float(done))
        self.values.append(value)

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()

    def __len__(self) -> int:
        return len(self.rewards)


def build_actor_critic(obs_dim: int, action_dim: int, hidden_size: int) -> Any:
    """Construct a shared-trunk Actor-Critic MLP using PyTorch."""
    torch = _require_torch()
    nn = torch.nn

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Linear(obs_dim, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
            )
            self.actor_head = nn.Linear(hidden_size, action_dim)
            self.critic_head = nn.Linear(hidden_size, 1)

        def forward(self, x: Any) -> Tuple[Any, Any]:
            features = self.backbone(x)
            logits = self.actor_head(features)
            value = self.critic_head(features).squeeze(-1)
            return logits, value

        def get_action_and_value(
            self, x: Any, action: Optional[Any] = None
        ) -> Tuple[Any, Any, Any, Any]:
            logits, value = self.forward(x)
            dist = torch.distributions.Categorical(logits=logits)
            if action is None:
                action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            return action, log_prob, entropy, value

    return ActorCritic()


class PPOAgent:
    """Proximal Policy Optimization (PPO) Actor-Critic agent."""

    def __init__(self, config: Optional[PPOConfig] = None) -> None:
        self.config = config or PPOConfig()
        self.torch = _require_torch()
        self.device = resolve_device(self.config.device)
        self.network = build_actor_critic(
            obs_dim=self.config.obs_dim,
            action_dim=self.config.action_dim,
            hidden_size=self.config.hidden_size,
        ).to(self.device)
        self.optimizer = self.torch.optim.Adam(
            self.network.parameters(), lr=self.config.lr, eps=1e-5
        )
        self.buffer = RolloutBuffer()

    def select_action(self, obs: Any) -> Tuple[int, float, float]:
        """Sample an action for a single observation vector."""
        torch = self.torch
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            if obs_tensor.ndim == 1:
                obs_tensor = obs_tensor.unsqueeze(0)
            action, log_prob, _, value = self.network.get_action_and_value(obs_tensor)
        return (
            int(action.item()),
            float(log_prob.item()),
            float(value.item()),
        )

    def store_transition(
        self,
        obs: Any,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        """Record a transition in the rollout buffer."""
        self.buffer.add(obs, action, log_prob, reward, done, value)

    def compute_gae(self, next_value: float) -> Tuple[Any, Any]:
        """Compute Generalized Advantage Estimation (GAE) and returns."""
        torch = self.torch
        rewards = self.buffer.rewards
        dones = self.buffer.dones
        values = self.buffer.values

        advantages = [0.0] * len(rewards)
        last_gae = 0.0
        for step in reversed(range(len(rewards))):
            if step == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[step]
                nv = next_value
            else:
                next_non_terminal = 1.0 - dones[step]
                nv = float(values[step + 1])
            delta = (
                rewards[step]
                + self.config.gamma * nv * next_non_terminal
                - float(values[step])
            )
            last_gae = (
                delta
                + self.config.gamma
                * self.config.gae_lambda
                * next_non_terminal
                * last_gae
            )
            advantages[step] = last_gae

        adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        val_tensor = torch.tensor(
            [float(v) for v in values], dtype=torch.float32, device=self.device
        )
        ret_tensor = adv_tensor + val_tensor
        return adv_tensor, ret_tensor

    def update(self, next_value: float = 0.0) -> Dict[str, float]:
        """Run PPO clipped surrogate update over the collected rollout buffer."""
        torch = self.torch
        if len(self.buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        advantages, returns = self.compute_gae(next_value)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t = torch.as_tensor(self.buffer.obs, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(
            self.buffer.actions, dtype=torch.long, device=self.device
        )
        old_log_probs_t = torch.as_tensor(
            self.buffer.log_probs, dtype=torch.float32, device=self.device
        )

        n = len(self.buffer)
        batch_size = min(self.config.batch_size, n)
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        updates = 0

        for _ in range(self.config.update_epochs):
            indices = torch.randperm(n, device=self.device)
            for start in range(0, n, batch_size):
                mb_idx = indices[start : start + batch_size]
                _, new_log_probs, entropy, new_values = (
                    self.network.get_action_and_value(
                        obs_t[mb_idx], actions_t[mb_idx]
                    )
                )
                ratio = (new_log_probs - old_log_probs_t[mb_idx]).exp()
                mb_adv = advantages[mb_idx]

                surr1 = ratio * mb_adv
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - self.config.clip_range,
                        1.0 + self.config.clip_range,
                    )
                    * mb_adv
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((new_values - returns[mb_idx]) ** 2).mean()
                entropy_loss = entropy.mean()

                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()

                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy += float(entropy_loss.item())
                updates += 1

        self.buffer.clear()
        denom = max(updates, 1)
        return {
            "policy_loss": total_policy_loss / denom,
            "value_loss": total_value_loss / denom,
            "entropy": total_entropy / denom,
        }

    def save(self, path: str | Path) -> None:
        """Save model and optimizer state dicts to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.torch.save(
            {
                "config": self.config.__dict__,
                "network": self.network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            target,
        )

    def load(self, path: str | Path) -> None:
        """Load model and optimizer state dicts from disk."""
        checkpoint = self.torch.load(Path(path), map_location=self.device)
        self.network.load_state_dict(checkpoint["network"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
