"""Unit tests for OMEGA Phase 5 Arena 2.5D multi-weapon & procedural maps."""
from __future__ import annotations

from environments.simulator_2d.arena_v25 import MAP_TEMPLATES, KartArena25Env, build_map_obstacles
from environments.simulator_2d.env import encode_action


def test_all_map_templates_build_valid_obstacles() -> None:
    for name in MAP_TEMPLATES:
        obs_l = build_map_obstacles(name)
        assert len(obs_l) >= 3
        for o in obs_l:
            assert 0 < o.x < 100 and 0 < o.y < 100 and o.radius > 0


def test_mine_and_rocket_weapons_work() -> None:
    env = KartArena25Env(map_name="central_pillar", num_agents=2, max_steps=50, seed=7)
    env.reset(seed=7)
    env.ext.weapons[0] = "mine"
    env.karts[0].ammo = 2
    _, _, _, info = env.step({0: encode_action(1, 2, 1), 1: encode_action(1, 1, 0)})
    assert info["active_mines"] == 1
    assert env.karts[0].ammo == 1

    env.ext.weapons[0] = "rocket"
    env.karts[0].fire_cooldown = 0.0
    env.step({0: encode_action(1, 2, 1), 1: encode_action(1, 1, 0)})
    assert any(pr.damage == 50 for pr in env.projectiles)
