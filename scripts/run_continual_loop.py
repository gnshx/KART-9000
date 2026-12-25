"""Run offline Phase 8 (KART-DREAM V2 dynamics) + Phase 10 (KART-ADAPT continual loop)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.adaptive.domain_randomizer import DomainRandomizer, FailureMemory
from agents.baseline import ExpertBot
from agents.selfplay import PolicyValueNet
from agents.world_model.learned_dynamics import LearnedDynamicsModel
from controllers.recovery.stuck_recovery import StuckRecoveryWrapper
from environments.simulator_2d import KartEnvironment
from memory.episodic.replay_buffer import EpisodeReplayBuffer


def main() -> None:
    alpha = PolicyValueNet(seed=42, device="cpu")
    w = np.load("models/kart_alpha_v3_bc.npz")
    alpha.W1, alpha.b1 = w["W1"], w["b1"]
    alpha.Wp, alpha.bp = w["Wp"], w["bp"]
    alpha.Wv, alpha.bv = w["Wv"], w["bv"]
    champion = StuckRecoveryWrapper(lambda o: int(np.argmax(alpha.predict(o)[0])))
    expert = ExpertBot(seed=1)

    dr = DomainRandomizer(seed=77)
    failures = FailureMemory(max_entries=200)
    replay = EpisodeReplayBuffer(capacity=2000)
    dynamics = LearnedDynamicsModel(seed=77)

    obs_losses, rew_losses = [], []
    ep_rewards = []
    episodes = 10

    for ep in range(episodes):
        env = KartEnvironment(num_agents=2, max_steps=150, seed=2000 + ep)
        params = dr.apply(env)
        obs = env.reset(seed=2000 + ep)
        total_r = 0.0
        for step in range(150):
            a0 = champion.act(obs[0])
            a1 = expert.act(obs[1])
            next_obs, rewards, dones, _ = env.step({0: a0, 1: a1})
            r0 = float(rewards[0])
            total_r += r0
            done = all(dones.values())
            replay.add(obs[0], a0, r0, next_obs[0], done)
            ol, rl = dynamics.train_step(obs[0], a0, r0, next_obs[0], lr=0.005)
            obs_losses.append(ol)
            rew_losses.append(rl)
            if r0 <= -5.0:
                failures.record("eliminated", step, r0, {"max_speed": round(params.max_speed, 2)})
            obs = next_obs
            if done:
                break
        ep_rewards.append(round(total_r, 3))

    report = {
        "episodes": episodes,
        "transitions_stored": len(replay),
        "failures_recorded": len(failures.entries),
        "avg_reward_under_randomization": round(float(np.mean(ep_rewards)), 3),
        "episode_rewards": ep_rewards,
        "dynamics_obs_loss_first100": round(float(np.mean(obs_losses[:100])), 5),
        "dynamics_obs_loss_last100": round(float(np.mean(obs_losses[-100:])), 5),
        "dynamics_rew_loss_first100": round(float(np.mean(rew_losses[:100])), 5),
        "dynamics_rew_loss_last100": round(float(np.mean(rew_losses[-100:])), 5),
    }
    out = Path("experiments/continual_loop_report.json")
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
