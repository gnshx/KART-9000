"""Project 3rd-person screen YOLO detections into the 16-float 2D simulator obs vector.

Enables every 2D KART-9000 bot and neural policy (ExpertBot, GuidedTacticBot,
AggressiveBot, CollectorBot, KartAlphaV3/FFA/V5, AgenticVLLMAgent) to consume
live YOLOv8n screen detections without retraining on 3D pixels.
"""
from __future__ import annotations

import math

import numpy as np


def _approx_polar_target(items: list[dict], frame_w: float, frame_h: float, dist_scale: float = 0.18) -> tuple[float, float, float]:
    """Return (dx, dy, dist) in normalized [0..1] 2D arena coords relative to ego facing +x."""
    if not items:
        return 0.0, 0.0, 1.0
    center_x = frame_w * 0.5
    best = max(items, key=lambda t: float(t.get("area", 0.0)))
    cx = float(best.get("cx", center_x))
    area = max(1.0, float(best.get("area", 1.0)))
    # Approximate distance: larger box area = closer target
    area_frac = min(1.0, area / max(1.0, frame_w * frame_h))
    dist = max(0.05, min(0.98, dist_scale / math.sqrt(area_frac + 1e-6)))
    # Screen x offset maps to lateral angle (ego faces heading=0 -> +x, right is +y)
    lateral = (cx - center_x) / max(1.0, center_x)
    dx = dist * math.cos(lateral * 0.8)
    dy = dist * math.sin(lateral * 0.8)
    return float(dx), float(dy), float(dist)


def world_state_to_obs2d(
    world_state,
    frame_w: float = 1280.0,
    frame_h: float = 720.0,
    ego_center_deadzone: float = 0.12,
    hp: float = 1.0,
    ammo: float = 3.0 / 6.0,
) -> np.ndarray:
    """Convert YOLOv8n WorldState (3rd-person screen) -> 16-float 2D obs vector.

    Ego kart sits at arena center (0.5, 0.5) facing heading=0 (cos=1, sin=0).
    Kart boxes within +/- ego_center_deadzone of screen center are filtered out
    so the policy ignores its own kart in 3rd-person view.
    """
    center_x = frame_w * 0.5
    enemies = [
        k for k in (world_state.opponents or [])
        if abs((float(k.get("cx", center_x)) - center_x) / max(1.0, center_x)) > ego_center_deadzone
    ]
    opp_dx, opp_dy, opp_dist = _approx_polar_target(enemies, frame_w, frame_h)
    pk_dx, pk_dy, pk_dist = _approx_polar_target(world_state.pickups or [], frame_w, frame_h)

    return np.array(
        [
            0.5,          # ego x (centered)
            0.5,          # ego y (centered)
            0.3,          # nominal forward vx
            0.0,          # nominal vy
            1.0,          # cos(heading=0)
            0.0,          # sin(heading=0)
            float(hp),    # hp fraction (unknown -> assumed 1.0)
            float(ammo),  # ammo fraction (unknown -> assumed 3/6)
            1.0,          # alive
            opp_dx,
            opp_dy,
            opp_dist,
            pk_dx,
            pk_dy,
            pk_dist,
            0.5,          # normalized match time
        ],
        dtype=np.float32,
    )
