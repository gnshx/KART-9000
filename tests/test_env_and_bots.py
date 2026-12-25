from __future__ import annotations

import math

import numpy as np

from agents.baseline.bots import ExpertBot, RandomBot
from environments.simulator_2d import (
    ACTION_SPACE_SIZE,
    KartEnvironment,
    decode_action,
    encode_action,
)
from environments.wrappers import KartGymWrapper


def test_action_encode_decode_round_trip():
    seen = set()
    for steer in range(3):
        for throttle in range(3):
            for fire in range(2):
                action = encode_action(steer, throttle, fire)
                assert 0 <= action < ACTION_SPACE_SIZE
                assert action not in seen
                seen.add(action)
                assert decode_action(action) == (steer, throttle, fire)
    assert len(seen) == ACTION_SPACE_SIZE


def test_deterministic_reset_and_step():
    env_a = KartEnvironment(num_agents=4, max_steps=100, seed=123)
    env_b = KartEnvironment(num_agents=4, max_steps=100, seed=123)

    obs_a = env_a.reset(seed=123)
    obs_b = env_b.reset(seed=123)
    for aid in range(4):
        assert np.array_equal(obs_a[aid], obs_b[aid])

    rng = np.random.default_rng(7)
    for _ in range(30):
        actions = {aid: int(rng.integers(0, ACTION_SPACE_SIZE)) for aid in range(4)}
        obs_a, rew_a, done_a, info_a = env_a.step(actions)
        obs_b, rew_b, done_b, info_b = env_b.step(actions)
        assert info_a == info_b
        assert rew_a == rew_b
        assert done_a == done_b
        for aid in range(4):
            assert np.array_equal(obs_a[aid], obs_b[aid])


def test_clone_fidelity_and_isolation():
    env = KartEnvironment(num_agents=4, max_steps=100, seed=99)
    actions_init = {0: encode_action(2, 2, 1), 1: encode_action(0, 2, 0), 2: 5, 3: 11}
    for _ in range(5):
        env.step(actions_init)

    cloned = env.clone()

    # Identical rollout produces identical states
    step_actions = {0: encode_action(1, 2, 1), 1: encode_action(1, 1, 0), 2: 2, 3: 8}
    obs_orig, rew_orig, done_orig, _ = env.step(step_actions)
    obs_clon, rew_clon, done_clon, _ = cloned.step(step_actions)
    assert rew_orig == rew_clon
    assert done_orig == done_clon
    for aid in range(4):
        assert np.array_equal(obs_orig[aid], obs_clon[aid])

    # Diverging clone must not mutate original
    orig_x = env.karts[0].x
    orig_step = env.step_count
    cloned.step({0: encode_action(0, 0, 1), 1: 0, 2: 0, 3: 0})
    assert env.karts[0].x == orig_x
    assert env.step_count == orig_step


def test_pickup_collection_and_respawn():
    env = KartEnvironment(num_agents=2, num_obstacles=0, num_pickups=1, max_steps=500, seed=1)
    kart = env.karts[0]
    pickup = env.pickups[0]
    kart.x, kart.y = pickup.x, pickup.y
    kart.vx = kart.vy = 0.0
    kart.hp = 50
    kart.ammo = 1

    _, rewards, _, _ = env.step({0: encode_action(1, 1, 0), 1: encode_action(1, 1, 0)})
    assert not pickup.active
    assert kart.pickups_collected == 1
    assert kart.ammo == 3
    assert kart.hp == 70
    assert rewards[0] >= 0.2

    # Advance past pickup respawn time (6.0s at 15 Hz = 90 steps)
    steps_needed = int(math.ceil(env.pickup_respawn_time * env.decision_hz)) + 2
    kart.x, kart.y = 5.0, 5.0  # move away so it doesn't immediately re-collect
    for _ in range(steps_needed):
        env.step({0: encode_action(1, 1, 0), 1: encode_action(1, 1, 0)})
    assert pickup.active


def test_projectile_fire_hit_and_elimination():
    env = KartEnvironment(num_agents=2, num_obstacles=0, num_pickups=0, max_steps=200, seed=2)
    shooter = env.karts[0]
    target = env.karts[1]

    shooter.x, shooter.y, shooter.heading = 30.0, 50.0, 0.0
    shooter.vx = shooter.vy = 0.0
    shooter.ammo = 3
    shooter.fire_cooldown = 0.0

    target.x, target.y, target.heading = 45.0, 50.0, math.pi
    target.vx = target.vy = 0.0
    target.hp = 35  # single hit should eliminate

    _, rewards, _, _ = env.step({0: encode_action(1, 1, 1), 1: encode_action(1, 1, 0)})
    assert shooter.ammo == 2
    assert shooter.fire_cooldown > 0.0
    assert len(env.projectiles) == 1

    hit_seen = False
    for _ in range(30):
        _, r, _, _ = env.step({0: encode_action(1, 1, 0), 1: encode_action(1, 1, 0)})
        if r[0] > 0.0:
            hit_seen = True
            break

    assert hit_seen
    assert shooter.hits >= 1
    assert shooter.eliminations == 1
    assert target.deaths == 1
    assert not target.alive


def test_gym_wrapper_contract_and_determinism():
    opponents = {1: RandomBot(seed=10).act, 2: RandomBot(seed=11).act, 3: RandomBot(seed=12).act}
    wrapper = KartGymWrapper(
        agent_id=0,
        opponents=opponents,
        env_kwargs={"num_agents": 4, "max_steps": 25},
        seed=42,
    )
    obs, info = wrapper.reset(seed=42)
    assert obs.shape == wrapper.observation_space.shape
    assert obs.dtype == np.float32
    assert wrapper.observation_space.contains(obs)
    assert info["agent_id"] == 0
    assert wrapper.action_space.n == ACTION_SPACE_SIZE

    done = False
    steps = 0
    while not done:
        action = wrapper.action_space.sample()
        obs, reward, terminated, truncated, step_info = wrapper.step(action)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert obs.shape == (16,)
        assert "step" in step_info
        done = terminated or truncated
        steps += 1

    assert steps == 25
    assert truncated is True
    assert terminated is False
    wrapper.close()


def test_expert_bot_vs_random_bot_sanity():
    expert_hits = 0
    random_hits = 0
    expert_score = 0
    random_score = 0

    for seed in range(5):
        env = KartEnvironment(num_agents=4, max_steps=300, seed=seed)
        obs = env.reset(seed=seed)
        bots = {
            0: ExpertBot(seed=seed * 10 + 0),
            1: RandomBot(seed=seed * 10 + 1),
            2: RandomBot(seed=seed * 10 + 2),
            3: RandomBot(seed=seed * 10 + 3),
        }
        done = False
        while not done:
            actions = {aid: bot.act(obs[aid]) for aid, bot in bots.items()}
            obs, _, dones, _ = env.step(actions)
            done = dones[0]

        expert_hits += env.karts[0].hits
        expert_score += env.karts[0].score
        for aid in (1, 2, 3):
            random_hits += env.karts[aid].hits
            random_score += env.karts[aid].score

    avg_random_hits = random_hits / 3.0
    avg_random_score = random_score / 3.0
    assert expert_hits >= avg_random_hits
    assert expert_score >= avg_random_score
