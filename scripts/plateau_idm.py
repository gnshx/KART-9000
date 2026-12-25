#!/usr/bin/env python3
"""Plateau-checked KART-WATCH Inverse Dynamics Model (IDM) training loop.

Collects 3000 (s_t, s_{t+1}, a_t) transitions from ExpertBot vs RandomBot in
KartEnvironment, splits 80% train / 20% val, and trains InverseDynamicsModel
with early stopping when validation accuracy plateaus for 2 consecutive epochs
(max 15 epochs). Saves metrics to experiments/idm_plateau_loop.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.baseline import ExpertBot, RandomBot
from agents.observation_learning.idm import InverseDynamicsModel
from environments.simulator_2d import KartEnvironment


def collect_transitions(
    target_transitions: int = 3000,
    max_steps_per_ep: int = 300,
    seed: int = 42,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, int]], int]:
    """Collect (s_t, s_{t+1}, action) transitions from ExpertBot vs RandomBot."""
    env = KartEnvironment(num_agents=2, max_steps=max_steps_per_ep, seed=seed)
    expert = ExpertBot(seed=seed + 1)
    random_bot = RandomBot(seed=seed + 2)

    transitions: List[Tuple[np.ndarray, np.ndarray, int]] = []
    episodes = 0

    while len(transitions) < target_transitions:
        obs = env.reset(seed=seed + episodes * 17)
        episodes += 1
        for _ in range(max_steps_per_ep):
            a0 = int(expert.act(obs[0]))
            a1 = int(random_bot.act(obs[1]))
            next_obs, _, dones, _ = env.step({0: a0, 1: a1})

            transitions.append(
                (
                    np.asarray(obs[0], dtype=np.float32),
                    np.asarray(next_obs[0], dtype=np.float32),
                    a0,
                )
            )
            if len(transitions) >= target_transitions:
                break

            obs = next_obs
            if dones.get(0, False) or all(dones.values()):
                break

    return transitions, episodes


def evaluate_idm(
    idm: InverseDynamicsModel,
    dataset: List[Tuple[np.ndarray, np.ndarray, int]],
) -> Tuple[float, float]:
    """Return (accuracy, avg_cross_entropy_loss) on a dataset."""
    if not dataset:
        return 0.0, 0.0

    correct = 0
    total_loss = 0.0
    for s_t, s_tp1, action in dataset:
        x = np.concatenate([s_t, s_tp1], axis=0)
        logits = x @ idm.W + idm.b
        logits -= np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        pred = int(np.argmax(probs))
        if pred == action:
            correct += 1
        total_loss += float(-np.log(probs[action] + 1e-8))

    n = len(dataset)
    return correct / n, total_loss / n


def main() -> int:
    seed = 42
    target_transitions = 3000
    train_ratio = 0.8
    max_epochs = 15
    patience = 2
    lr = 0.01

    t0 = time.perf_counter()
    transitions, episodes = collect_transitions(
        target_transitions=target_transitions,
        max_steps_per_ep=300,
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(transitions))
    split_idx = int(len(transitions) * train_ratio)
    train_data = [transitions[i] for i in indices[:split_idx]]
    val_data = [transitions[i] for i in indices[split_idx:]]

    obs_dim = int(train_data[0][0].shape[0])
    action_dim = 18
    idm = InverseDynamicsModel(obs_dim=obs_dim, action_dim=action_dim, seed=seed)

    history: List[Dict[str, Any]] = []
    best_val_acc = -1.0
    best_epoch = 0
    stale_epochs = 0
    stop_reason = "max_epochs"

    print(
        f"[plateau_idm] Collected {len(transitions)} transitions over {episodes} episodes "
        f"(train={len(train_data)}, val={len(val_data)}, obs_dim={obs_dim}, action_dim={action_dim})"
    )

    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(len(train_data))
        step_losses: List[float] = []
        for idx in perm:
            s_t, s_tp1, action = train_data[idx]
            loss = idm.train_step(s_t, s_tp1, action, lr=lr)
            step_losses.append(loss)

        train_acc, train_loss = evaluate_idm(idm, train_data)
        val_acc, val_loss = evaluate_idm(idm, val_data)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1

        record = {
            "epoch": epoch,
            "train_step_loss_mean": round(float(np.mean(step_losses)), 6),
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "improved": improved,
            "stale_epochs": stale_epochs,
        }
        history.append(record)

        print(
            f"[plateau_idm] epoch={epoch:02d} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"stale={stale_epochs}/{patience}"
        )

        if stale_epochs >= patience:
            stop_reason = f"early_stop_val_acc_plateau_{patience}_epochs"
            print(f"[plateau_idm] Early stopping triggered at epoch {epoch} ({stop_reason}).")
            break

    elapsed = time.perf_counter() - t0
    out_path = REPO_ROOT / "experiments" / "idm_plateau_loop.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "experiment": "kart_watch_idm_plateau_loop",
        "seed": seed,
        "episodes_collected": episodes,
        "total_transitions": len(transitions),
        "train_size": len(train_data),
        "val_size": len(val_data),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "lr": lr,
        "max_epochs": max_epochs,
        "patience": patience,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 6),
        "stop_reason": stop_reason,
        "elapsed_seconds": round(elapsed, 3),
        "history": history,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[plateau_idm] Saved log to {out_path} ({elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
