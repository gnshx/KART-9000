from __future__ import annotations

from typing import Tuple

import numpy as np

from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment


class AnalyticalMPCPlanner:
    """Short-horizon Model Predictive Control planner for KART-DREAM (Phase 8).

    Evaluates candidate actions using cloned simulator rollouts and returns
    the action maximizing cumulative reward over a short horizon.
    """

    def __init__(self, horizon: int = 3, candidate_actions: Tuple[int, ...] = (0, 2, 4, 5, 6, 8, 9, 14, 15)) -> None:
        self.horizon = horizon
        self.candidate_actions = candidate_actions

    def plan(self, env: KartEnvironment, agent_id: int) -> Tuple[int, float]:
        best_action = self.candidate_actions[0]
        best_return = -1e9
        for action in self.candidate_actions:
            sim = env.clone()
            total_r = 0.0
            for _ in range(self.horizon):
                acts = {k.agent_id: 2 for k in sim.karts}
                acts[agent_id] = action
                _, rewards, dones, _ = sim.step(acts)
                total_r += rewards[agent_id]
                if dones[agent_id]:
                    break
            if total_r > best_return:
                best_return = total_r
                best_action = action
        return best_action, float(best_return)
