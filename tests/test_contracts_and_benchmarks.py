from __future__ import annotations

import math

import numpy as np

from environments.contracts import (
    ACTION_SPACE_SIZE,
    OBS_FIELDS_LEGACY_PPO,
    OBS_FIELDS_V1,
    NamedControl,
    canonical_to_legacy_ppo_action,
    decode_canonical_action,
    decode_legacy_ppo_action,
    encode_canonical_action,
    encode_legacy_ppo_action,
    env_obs_to_legacy_ppo_obs,
    legacy_ppo_obs_to_env_obs,
    legacy_ppo_to_canonical_action,
)
from environments.simulator_2d import KartEnvironment, decode_action, encode_action
from scripts.eval_benchmark_suite import bootstrap_ci


def test_canonical_matches_simulator_and_round_trips_all_18():
    for a in range(ACTION_SPACE_SIZE):
        nc = decode_canonical_action(a)
        assert (nc.steer, nc.throttle, nc.fire) == decode_action(a)
        assert encode_canonical_action(nc) == encode_action(nc.steer, nc.throttle, nc.fire) == a


def test_legacy_ppo_mapping_reconciles_all_18_and_action_14():
    # Documented mismatch in OMEGA_ROADMAP: action 14 differs between schemas!
    c14 = decode_canonical_action(14)
    l14 = decode_legacy_ppo_action(14)
    assert (c14.steer, c14.throttle, c14.fire) == (2, 1, 0)
    assert (l14.steer, l14.throttle, l14.fire) == (1, 2, 0)

    # Full bijection across all 18 actions
    seen_canon = set()
    for legacy_a in range(ACTION_SPACE_SIZE):
        canon_a = legacy_ppo_to_canonical_action(legacy_a)
        assert 0 <= canon_a < ACTION_SPACE_SIZE
        assert canon_a not in seen_canon
        seen_canon.add(canon_a)
        assert canonical_to_legacy_ppo_action(canon_a) == legacy_a
        assert decode_canonical_action(canon_a) == decode_legacy_ppo_action(legacy_a)
    assert len(seen_canon) == ACTION_SPACE_SIZE


def test_translated_legacy_action_produces_expected_motion_and_fire():
    # Legacy action 15 = throttle=2(fwd), steer=1(straight), fire=1(yes)
    canon_a = legacy_ppo_to_canonical_action(15)
    assert decode_canonical_action(canon_a) == NamedControl(steer=1, throttle=2, fire=1)

    env = KartEnvironment(num_agents=2, num_obstacles=0, num_pickups=0, seed=7)
    k0 = env.karts[0]
    k0.x, k0.y, k0.heading, k0.vx, k0.vy, k0.ammo, k0.fire_cooldown = 30.0, 50.0, 0.0, 0.0, 0.0, 3, 0.0
    env.step({0: canon_a, 1: encode_action(1, 1, 0)})
    assert k0.x > 30.0 and abs(k0.y - 50.0) < 1e-6
    assert k0.ammo == 2 and len(env.projectiles) == 1

    # Verify legacy action 14 (steer=1 straight, throttle=2 fwd, fire=0) goes straight forward
    k0.x, k0.y, k0.heading, k0.vx, k0.vy = 30.0, 50.0, 0.0, 0.0, 0.0
    env.step({0: legacy_ppo_to_canonical_action(14), 1: encode_action(1, 1, 0)})
    assert k0.x > 30.0 and abs(k0.heading) < 1e-6


def test_obs_schema_round_trip_and_lengths():
    assert len(OBS_FIELDS_V1) == 16
    assert len(OBS_FIELDS_LEGACY_PPO) == 16

    env = KartEnvironment(num_agents=2, max_steps=100, seed=11)
    env.step({0: encode_action(2, 2, 0), 1: encode_action(0, 2, 0)})
    obs_v1 = env.observe(0)
    leg = env_obs_to_legacy_ppo_obs(obs_v1, env_max_speed=env.max_speed, opp_hp_norm=0.75)
    assert leg.shape == (16,)
    assert math.isclose(float(leg[11]), 0.75, rel_tol=1e-5)
    assert math.isclose(float(leg[15]), 1.0 - float(obs_v1[15]), rel_tol=1e-5)

    back = legacy_ppo_obs_to_env_obs(leg, env_max_speed=env.max_speed, alive=float(obs_v1[8]))
    assert np.allclose(back, obs_v1, atol=1e-5)


def test_bootstrap_ci_deterministic_bounds():
    ci = bootstrap_ci([1.0, 0.5, 1.0, 0.0, 1.0], n_boot=500, seed=42)
    assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]
    assert ci == bootstrap_ci([1.0, 0.5, 1.0, 0.0, 1.0], n_boot=500, seed=42)


def test_v2_recovery_and_avoidance_escape_seed1000_pin():
    """Regression test: Kart must escape obstacle (73.3, 69.5, 4.1) on seed 1000."""
    from agents.baseline import RandomBot
    from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
    from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
    from scripts.run_guided_comparison import GuidedTacticBot

    env = KartEnvironment(num_agents=2, max_steps=450, seed=1000)
    obs = env.reset(seed=1000)
    eg = lambda e=env: e
    p0 = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=0).act
    p1 = RandomBot(seed=1001).act
    for _ in range(450):
        obs, _, d, _ = env.step({0: p0(obs[0]), 1: p1(obs[1])})
        if d[0]:
            break
    # Previously trapped with 294 collisions! Verify massive reduction.
    assert env.karts[0].collisions < 200

