"""Regression tests for live screen-agent targeting and self-kart filtering."""
from __future__ import annotations

from environments.simulator_2d import decode_action
from perception.state_estimation.world_state import WorldState
from scripts.run_screen_agent import decide_action_from_world_state


def test_does_not_fire_at_pickup_when_only_ego_kart_visible() -> None:
    ws = WorldState(
        timestamp=0.0,
        opponents=[{"cx": 320.0, "cy": 260.0, "area": 12000.0, "confidence": 0.95}],  # ego kart centered
        pickups=[{"cx": 325.0, "cy": 180.0, "area": 2000.0, "confidence": 0.90}],     # pickup near center
        confidence=1.0,
    )
    action, _ = decide_action_from_world_state(ws, frame_width=640.0)
    _, _, fire = decode_action(action)
    assert fire == 0


def test_fires_when_non_ego_enemy_enters_aim_cone() -> None:
    # Enemy at dx = +0.15 (just outside 0.12 ego mask, inside 0.18 aim cone)
    ws = WorldState(
        timestamp=0.0,
        opponents=[
            {"cx": 320.0, "cy": 260.0, "area": 12000.0, "confidence": 0.95},
            {"cx": 368.0, "cy": 190.0, "area": 3000.0, "confidence": 0.85},
        ],
        pickups=[],
        confidence=1.0,
    )
    action, _ = decide_action_from_world_state(ws, frame_width=640.0)
    steer, throttle, fire = decode_action(action)
    assert steer == 2  # turn slightly right toward enemy
    assert throttle == 2
    assert fire == 1
