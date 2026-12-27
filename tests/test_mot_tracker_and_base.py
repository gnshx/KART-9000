"""Unit tests for BaseGameplayAgent contract and TemporalMOTTracker ego-kart separation."""
from __future__ import annotations

from agents.base import BaseGameplayAgent, CallableAgentAdapter
from perception.tracking.mot_tracker import TemporalMOTTracker, estimate_distance_tier


def test_callable_agent_adapter_contract() -> None:
    seen = {"reset": False}
    ag = CallableAgentAdapter(lambda obs: 10, name="cruise", reset_fn=lambda s: seen.__setitem__("reset", True))
    assert isinstance(ag, BaseGameplayAgent)
    ag.reset(seed=7)
    assert seen["reset"] is True
    assert ag.act([0.0] * 16) == 10
    assert ag.tier == "unprivileged"


def test_mot_keeps_centered_enemy_ahead_separate_from_ego_kart() -> None:
    """Fixes expert-review bug: a centered enemy ahead (smaller/higher) must NOT be dropped as ego."""
    tracker = TemporalMOTTracker()
    for step in range(4):
        t = step * 0.05
        # Ego kart anchored lower-center (y=230/360=0.64, h=85), enemy directly ahead at center X (y=120/360=0.33, h=38)
        ws = tracker.update(
            [
                {"cls": "kart", "cx": 320.0, "cy": 230.0, "w": 80.0, "h": 85.0, "confidence": 0.96},
                {"cls": "kart", "cx": 322.0 + step * 3.0, "cy": 120.0, "w": 36.0, "h": 38.0, "confidence": 0.88},
                {"cls": "pickup", "cx": 180.0, "cy": 150.0, "w": 28.0, "h": 28.0, "confidence": 0.90},
            ],
            timestamp=t,
            frame_w=640.0,
            frame_h=360.0,
        )
    assert ws["ego"]["ego_present"] is True
    assert len(ws["enemies"]) == 1, f"Centered enemy must be kept! Got {ws['enemies']}"
    assert abs(ws["enemies"][0]["bearing"]) < 0.10
    assert ws["enemies"][0]["track_id"] != ws["ego"]["track_id"]
    assert len(ws["pickups"]) == 1
    assert ws["masks"] == {"has_enemy": True, "has_pickup": True, "has_ego": True}


def test_distance_tier_ordering() -> None:
    d_near, t_near = estimate_distance_tier(box_h=120.0, cy=300.0, frame_h=360.0)
    d_far, t_far = estimate_distance_tier(box_h=24.0, cy=100.0, frame_h=360.0)
    assert d_near < d_far
    assert t_near == "near"
    assert t_far == "far"
