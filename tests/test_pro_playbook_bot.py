from __future__ import annotations

import numpy as np

from agents.baseline.pro_playbook_bot import ProPlaybookBot
from environments.simulator_2d import KartEnvironment, decode_action


def _make_obs(*, ammo: float, opp: tuple[float, float, float], pk: tuple[float, float, float]) -> np.ndarray:
    obs = np.zeros(16, dtype=np.float32)
    obs[0], obs[1] = 0.5, 0.5
    obs[2], obs[3] = 0.4, 0.0
    obs[4], obs[5] = 1.0, 0.0  # facing +x
    obs[6] = 0.15  # low HP (must NOT force retreat)
    obs[7] = ammo
    obs[8] = 1.0
    obs[9], obs[10], obs[11] = opp
    obs[12], obs[13], obs[14] = pk
    return obs


def test_unarmed_prioritizes_box_even_at_low_hp():
    bot = ProPlaybookBot(use_recovery=False)
    # Enemy straight ahead, box slightly left; ammo=0 -> steer left for box, no fire
    obs = _make_obs(ammo=0.0, opp=(0.40, 0.0, 0.40), pk=(0.30, -0.20, 0.36))
    steer, thr, fire = decode_action(bot.act(obs))
    assert steer == 0
    assert thr == 2
    assert fire == 0


def test_armed_fires_at_medium_far_range_and_never_coasts():
    bot = ProPlaybookBot(use_recovery=False)
    # Enemy at d=0.70 (beyond ExpertBot's 0.60 cutoff), slightly right within cone
    obs = _make_obs(ammo=0.5, opp=(0.68, 0.10, 0.69), pk=(0.80, 0.0, 0.80))
    steer, thr, fire = decode_action(bot.act(obs))
    assert thr == 2
    assert fire == 1
    assert steer in (1, 2)


def test_armed_box_grab_still_takes_opportunistic_shot():
    bot = ProPlaybookBot(use_recovery=False)
    # Box closer & slightly ahead, enemy straight ahead -> steer toward box & fire!
    obs = _make_obs(ammo=0.5, opp=(0.50, 0.02, 0.50), pk=(0.30, 0.0, 0.30))
    steer, thr, fire = decode_action(bot.act(obs))
    assert steer == 1 and thr == 2 and fire == 1


def test_runs_full_episode_in_kart_env():
    env = KartEnvironment(num_agents=2, max_steps=60, seed=7)
    obs = env.reset(seed=7)
    b0, b1 = ProPlaybookBot(seed=1), ProPlaybookBot(seed=2)
    b0.reset()
    b1.reset()
    for _ in range(60):
        obs, _, dones, _ = env.step({0: b0.act(obs[0]), 1: b1.act(obs[1])})
        if all(dones.values()):
            break
