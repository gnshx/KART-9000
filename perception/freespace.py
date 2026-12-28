"""Lightweight visual free-space & obstacle-clearance estimator for 3D Smash Karts frames.

Complements YOLO kart/pickup detections (which do not detect walls, barriers, or pillars)
by estimating normalized clearance in `[0.10, 1.0]` across forward/diagonal/side sectors
using a low-res ground-patch appearance + vertical-gradient edge detector.

Design goals (OMEGA Phase 3):
  - Pure NumPy (< 0.5 ms per frame on CPU — zero GPU / heavy segmentation cost)
  - Self-calibrating per frame from the lower-center drivable strip immediately ahead of ego
  - Maps cleanly onto the 8-ray lidar contract (`[front, +45R, +90R, +135R, back, -135L, -90L, -45L]`)
    without pretending to output physical meters.
"""
from __future__ import annotations

import numpy as np


def estimate_freespace_lidar8(frame_bgr: np.ndarray, *, thumb_w: int = 64, thumb_h: int = 36) -> np.ndarray:
    """Estimate 8-ray normalized free-space clearances from a BGR/RGB screenshot.

    Returns float32 array of shape `(8,)` matching `compute_lidar_8` ray order:
      - ray 0: front center
      - ray 1: front-right (+45 deg)
      - ray 2: far right (+90 deg)
      - ray 7: front-left (-45 deg)
      - ray 6: far left (-90 deg)
      - rays 3, 4, 5: rear priors (0.75, unobserved in third-person forward camera)
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 8 or frame_bgr.shape[1] < 8:
        return np.full(8, 0.75, dtype=np.float32)

    # Fast stride-subsample (zero cv2 dependency, deterministic < 0.3ms!)
    h, w, _ = frame_bgr.shape
    sy = max(1, h // thumb_h)
    sx = max(1, w // thumb_w)
    sm = frame_bgr[::sy, ::sx, :3].astype(np.float32)
    sh, sw, _ = sm.shape
    if sh < 12 or sw < 12:
        return np.full(8, 0.75, dtype=np.float32)

    # Reference drivable ground patch: strip just ahead of lower-center ego kart (y: 68%-82%, x: 35%-65%)
    g_y0, g_y1 = int(sh * 0.68), max(int(sh * 0.68) + 1, int(sh * 0.82))
    g_x0, g_x1 = int(sw * 0.35), max(int(sw * 0.35) + 1, int(sw * 0.65))
    ground_patch = sm[g_y0:g_y1, g_x0:g_x1, :]
    g_mean = ground_patch.mean(axis=(0, 1))
    g_std = np.maximum(12.0, ground_patch.std(axis=(0, 1)) * 2.2)

    # Color Mahalanobis-like deviation + local vertical gradient (walls/pillars create strong edges)
    col_dev = np.linalg.norm((sm - g_mean) / g_std, axis=2)
    luma = sm.mean(axis=2)
    gy = np.zeros_like(luma)
    gx = np.zeros_like(luma)
    gy[1:, :] = np.abs(luma[1:, :] - luma[:-1, :])
    gx[:, 1:] = np.abs(luma[:, 1:] - luma[:, :-1])
    edge_mag = (gx + gy) / 38.0
    obstacle_map = (col_dev > 1.85) | (edge_mag > 1.0)

    # Cast 5 forward-hemisphere sector columns from bottom-ish horizon row upward toward mid-screen
    # Sector x-ranges (normalized): far-left, front-left, front, front-right, far-right
    sectors = {
        6: (0.00, 0.20),  # far left
        7: (0.18, 0.40),  # front-left
        0: (0.38, 0.62),  # front
        1: (0.60, 0.82),  # front-right
        2: (0.80, 1.00),  # far right
    }
    lidar = np.full(8, 0.75, dtype=np.float32)  # rays 3,4,5 (rear) neutral prior
    y_bot = int(sh * 0.78)
    y_top = int(sh * 0.34)
    span = max(1, y_bot - y_top)

    for ray_idx, (fx0, fx1) in sectors.items():
        x0 = int(sw * fx0)
        x1 = max(x0 + 1, int(sw * fx1))
        # Fraction of columns blocked at each row moving from near (y_bot) -> far (y_top)
        clear_rows = 0
        for row in range(y_bot, y_top - 1, -1):
            occ_frac = float(obstacle_map[row, x0:x1].mean())
            if occ_frac >= 0.58:
                break
            clear_rows += 1
        lidar[ray_idx] = float(np.clip(0.10 + 0.90 * (clear_rows / span), 0.10, 1.0))
    return lidar
