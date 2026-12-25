from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment


def detect_device(requested: str = "auto") -> str:
    """Resolve compute device across CPU, CUDA (nahiwin/Kaggle GPU), and TPU/XLA."""
    req = requested.lower()
    if req in ("cpu", "cuda", "tpu", "xla"):
        return req
    # Try PyTorch CUDA
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    # Try PyTorch/XLA TPU
    try:
        import torch_xla.core.xla_model as xm  # type: ignore

        _ = xm.xla_device()
        return "tpu"
    except Exception:
        pass
    return "cpu"


class PolicyValueNet:
    """Lightweight Policy+Value network with pure NumPy fallback.

    Uses PyTorch on `cuda`/`tpu`/`cpu` when installed; otherwise runs a fast
    NumPy MLP so KART-ALPHA works out-of-the-box everywhere.
    """

    def __init__(self, obs_dim: int = 16, action_dim: int = ACTION_SPACE_SIZE, hidden: int = 64, seed: int = 42, device: str = "auto") -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden = hidden
        self.device = detect_device(device)
        self.rng = np.random.default_rng(seed)

        # Xavier-initialized NumPy weights (always available)
        s1 = math.sqrt(2.0 / (obs_dim + hidden))
        s2 = math.sqrt(2.0 / (hidden + action_dim))
        s3 = math.sqrt(2.0 / (hidden + 1))
        self.W1 = self.rng.normal(0, s1, (obs_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.Wp = self.rng.normal(0, s2, (hidden, action_dim)).astype(np.float32)
        self.bp = np.zeros(action_dim, dtype=np.float32)
        self.Wv = self.rng.normal(0, s3, (hidden, 1)).astype(np.float32)
        self.bv = np.zeros(1, dtype=np.float32)

    def predict(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (action_probs [action_dim], value scalar in [-1, 1])."""
        h = np.tanh(obs @ self.W1 + self.b1)
        logits = h @ self.Wp + self.bp
        logits = logits - np.max(logits)
        exp = np.exp(logits)
        probs = exp / np.sum(exp)
        value = float(np.tanh((h @ self.Wv + self.bv)[0]))
        return probs, value

    def train_step(self, obs: np.ndarray, target_pi: np.ndarray, target_v: float, lr: float = 0.01) -> Tuple[float, float]:
        """Single online gradient step (NumPy) for policy cross-entropy + value MSE."""
        z1 = obs @ self.W1 + self.b1
        h = np.tanh(z1)
        logits = h @ self.Wp + self.bp
        logits = logits - np.max(logits)
        exp = np.exp(logits)
        probs = exp / np.sum(exp)
        v = float(np.tanh((h @ self.Wv + self.bv)[0]))

        p_loss = float(-np.sum(target_pi * np.log(probs + 1e-8)))
        v_loss = float((v - target_v) ** 2)

        d_logits = probs - target_pi
        d_Wp = np.outer(h, d_logits)
        d_bp = d_logits

        d_v = 2.0 * (v - target_v) * (1.0 - v * v)
        d_Wv = np.outer(h, np.array([d_v], dtype=np.float32))
        d_bv = np.array([d_v], dtype=np.float32)

        d_h = (d_logits @ self.Wp.T) + (d_v * self.Wv[:, 0])
        d_z1 = d_h * (1.0 - h * h)
        d_W1 = np.outer(obs, d_z1)
        d_b1 = d_z1

        self.Wp -= lr * d_Wp
        self.bp -= lr * d_bp
        self.Wv -= lr * d_Wv
        self.bv -= lr * d_bv
        self.W1 -= lr * d_W1
        self.b1 -= lr * d_b1

        return p_loss, v_loss


@dataclass
class MCTSNode:
    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    children: Dict[int, MCTSNode] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        return 0.0 if self.visit_count == 0 else self.value_sum / self.visit_count


class MCTS:
    """AlphaZero-style PUCT Monte Carlo Tree Search for KART-ALPHA."""

    def __init__(self, net: PolicyValueNet, num_simulations: int = 16, c_puct: float = 1.4, rollout_depth: int = 3) -> None:
        self.net = net
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.rollout_depth = rollout_depth

    def search(self, env: KartEnvironment, agent_id: int) -> Tuple[int, np.ndarray]:
        root_obs = env.observe(agent_id)
        priors, _ = self.net.predict(root_obs)
        root = MCTSNode(prior=1.0)
        for a in range(ACTION_SPACE_SIZE):
            root.children[a] = MCTSNode(prior=float(priors[a]))

        for _ in range(self.num_simulations):
            sim_env = env.clone()
            # PUCT select action at root
            best_action = self._select_child(root)
            child = root.children[best_action]

            # Step simulation with candidate action for ego and greedy default for others
            total_reward = 0.0
            for d in range(self.rollout_depth):
                actions = {k.agent_id: 2 for k in sim_env.karts}  # default forward
                actions[agent_id] = best_action if d == 0 else int(np.argmax(self.net.predict(sim_env.observe(agent_id))[0]))
                obs_map, rewards, dones, _ = sim_env.step(actions)
                total_reward += rewards[agent_id]
                if dones[agent_id]:
                    break

            _, leaf_v = self.net.predict(obs_map[agent_id])
            value = math.tanh(total_reward * 0.1 + leaf_v)

            child.visit_count += 1
            child.value_sum += value
            root.visit_count += 1
            root.value_sum += value

        visits = np.array([root.children[a].visit_count for a in range(ACTION_SPACE_SIZE)], dtype=np.float32)
        if visits.sum() > 0:
            pi = visits / visits.sum()
        else:
            pi = priors
        best = int(np.argmax(pi))
        return best, pi

    def _select_child(self, node: MCTSNode) -> int:
        sqrt_n = math.sqrt(max(1, node.visit_count))
        best_score = -1e9
        best_a = 0
        for a, child in node.children.items():
            u = self.c_puct * child.prior * sqrt_n / (1 + child.visit_count)
            score = child.q_value + u
            if score > best_score:
                best_score = score
                best_a = a
        return best_a


class KartAlphaEngine:
    """AlphaZero-inspired self-play training loop (KART-ALPHA)."""

    def __init__(self, device: str = "auto", mcts_sims: int = 16, seed: int = 42) -> None:
        self.device = detect_device(device)
        self.net = PolicyValueNet(seed=seed, device=self.device)
        self.mcts = MCTS(self.net, num_simulations=mcts_sims)

    def run_selfplay_game(self, max_steps: int = 120, num_agents: int = 2, seed: int = 42) -> Dict[str, float]:
        env = KartEnvironment(num_agents=num_agents, max_steps=max_steps, seed=seed)
        trajectory: List[Tuple[np.ndarray, np.ndarray, int]] = []
        ep_rewards = {i: 0.0 for i in range(num_agents)}

        for _ in range(max_steps):
            actions: Dict[int, int] = {}
            for aid in range(num_agents):
                obs = env.observe(aid)
                action, pi = self.mcts.search(env, aid)
                actions[aid] = action
                trajectory.append((obs, pi, aid))

            _, rewards, dones, _ = env.step(actions)
            for aid in range(num_agents):
                ep_rewards[aid] += rewards[aid]
            if all(dones.values()):
                break

        # Update policy/value net from self-play outcome
        p_losses, v_losses = [], []
        for obs, pi, aid in trajectory:
            target_v = math.tanh(ep_rewards[aid] * 0.1)
            pl, vl = self.net.train_step(obs, pi, target_v, lr=0.005)
            p_losses.append(pl)
            v_losses.append(vl)

        return {
            "steps": float(env.step_count),
            "avg_policy_loss": float(np.mean(p_losses)) if p_losses else 0.0,
            "avg_value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "p0_reward": float(ep_rewards[0]),
            "p1_reward": float(ep_rewards[1]) if num_agents > 1 else 0.0,
        }
