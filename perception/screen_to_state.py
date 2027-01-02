"""Pure-NumPy adapter mapping TemporalMOTTracker screen tracks -> canonical (obs16, lidar8).

Translates third-person screen-space detections (bearing in [-1, 1], D2 normalized distance
in [0, 1]) into the exact egocentric 16-dim + 8-ray contract expected by `featurize_ego` and
our dropout-robust neural champions (`best_robust_gru.pt`, `OcclusionAwareRouterPolicy`).

Honest boundary notes:
  - Screen-only mode cannot directly read world coordinates, wall lidar depth, exact HP, or
    ammo without a HUD OCR reader. Unobserved fields receive neutral mid-arena / healthy /
    open-corridor priors (`x=y=0.5, hp=1.0, ammo=0.5, lidar=0.75`).
  - Missing enemy detections explicitly zero `obs16[9:12]`, matching the exact dropout
    signature `best_robust_gru.pt` was distilled to handle (`96.7%` cbt at 50% dropout).
"""
from __future__ import annotations

import math

import numpy as np


def _pick_nearest_track(tracks: list[dict]) -> dict | None:
    if not tracks:
        return None
    return min(
        tracks,
        key=lambda t: (float(t.get("distance_normalized", 1.0)), -float(t.get("area", 0.0))),
    )


def mot_state_to_obs_lidar(
    tws: dict,
    *,
    step_frac: float = 0.0,
    fov_half_rad: float = 0.65,
    speed_est: float = 0.55,
    default_lidar: float = 0.75,
    enemy_dist_scale: float = 0.60,
    lidar_override: np.ndarray | None = None,
    hud_state: object | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a `TemporalMOTTracker.update()` dict into `(obs16, lidar8)` float32 arrays.

    Bearing sign convention (verified against `KartEnvironment` & `browser_adapter.py`):
      - `bearing > 0` (right of screen) -> `+y` (`o_side > 0`) -> `steer=2` -> key `'d'` (right)
      - `bearing < 0` (left of screen)  -> `-y` (`o_side < 0`) -> `steer=0` -> key `'a'` (left)

    `enemy_dist_scale=0.60` maps D2 normalized screen distance (`near < 0.33, mid < 0.66`)
    onto `best_robust_gru.pt`'s learned firing envelope (`p_fire > 0.45` at `d_sim <= 0.21`,
    i.e. `d_screen <= 0.35`; holds fire & closes gap when `d_screen >= 0.45`).
    """
    obs = np.zeros(16, dtype=np.float32)
    # Neutral mid-arena ego pose facing +x with forward cruising prior
    obs[0] = 0.5
    obs[1] = 0.5
    obs[2] = float(np.clip(speed_est, 0.0, 1.0))
    obs[3] = 0.0
    obs[4] = 1.0  # cos(0)
    obs[5] = 0.0  # sin(0)
    obs[6] = 1.0  # hp prior (healthy until HUD reader wired)
    obs[7] = 0.5  # ammo prior (3/6 shots)
    obs[8] = 1.0  # alive
    if hud_state is not None:
        hp_est = getattr(hud_state, "hp_est", None)
        armed = getattr(hud_state, "armed", None)
        respawning = getattr(hud_state, "respawning", None)
        if hp_est is not None:
            obs[6] = float(np.clip(hp_est, 0.05, 1.0))
        if armed is True:
            obs[7] = 0.5
        elif armed is False:
            obs[7] = 0.0
        if respawning is True:
            obs[8] = 0.0

    enemy = _pick_nearest_track(tws.get("enemies") or [])
    if enemy is not None:
        raw_d = float(np.clip(enemy.get("distance_normalized", 0.5), 0.02, 1.0))
        dist = float(np.clip(raw_d * enemy_dist_scale, 0.02, 1.0))
        theta = float(np.clip(enemy.get("bearing", 0.0), -1.0, 1.0)) * fov_half_rad
        obs[9] = dist * math.cos(theta)
        obs[10] = dist * math.sin(theta)
        obs[11] = dist
    else:
        # Match exact enemy-dropout signature used during Robust_GRU distillation
        obs[9:12] = 0.0

    pickup = _pick_nearest_track(tws.get("pickups") or [])
    if pickup is not None:
        dist = float(np.clip(pickup.get("distance_normalized", 0.5), 0.02, 1.0))
        theta = float(np.clip(pickup.get("bearing", 0.0), -1.0, 1.0)) * fov_half_rad
        obs[12] = dist * math.cos(theta)
        obs[13] = dist * math.sin(theta)
        obs[14] = dist
    else:
        obs[12] = 0.0
        obs[13] = 0.0
        obs[14] = 1.0

    obs[15] = float(np.clip(step_frac, 0.0, 1.0))
    if lidar_override is not None and len(lidar_override) == 8:
        lidar = np.clip(np.asarray(lidar_override, dtype=np.float32), 0.05, 1.0)
    else:
        lidar = np.full(8, float(np.clip(default_lidar, 0.05, 1.0)), dtype=np.float32)
    return obs, lidar
