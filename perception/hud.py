"""Lightweight pure-NumPy/OpenCV HUD reader for Smash Karts frames.

Uses the consistent visual landmarks observed across Smash Karts maps (16:9 active
area inside optional letterbox bars):
  - Right-side blue circular weapon button:
      * Empty blue circle -> `armed = False` (no weapon held)
      * Saturated non-blue icon inside the circle -> `armed = True`
      * No blue circle visible -> `armed = None` (unknown / menu / respawn)
  - Top-center heart + white HP bar fill fraction (`hp_est` in `[0, 1]` or `None`).
  - Respawn overlay heuristic (`respawning = True/False/None`): detects the dead/
    respawn state when the weapon circle disappears while the white timer/HP bar or
    bright centered countdown text remains visible.

Honest boundary notes:
  - Calibrated on `160x96` YouTube gameplay frames; full-res desktop/phone crops in
    `artifacts/hud_samples/` should be added before enabling hard firing gates in `--live`.
  - Returns `None` rather than inventing values whenever a landmark is missing/occluded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class HUDState:
    armed: Optional[bool]
    hp_est: Optional[float]
    respawning: Optional[bool]
    blue_ratio: float
    icon_ratio: float
    active_box: Tuple[int, int, int, int]  # (x0, y0, x1, y1)

    def as_dict(self) -> dict:
        return {
            "armed": self.armed,
            "hp_est": None if self.hp_est is None else round(self.hp_est, 3),
            "respawning": self.respawning,
            "blue_ratio": round(self.blue_ratio, 3),
            "icon_ratio": round(self.icon_ratio, 3),
            "active_box": list(self.active_box),
        }


def find_active_box(frame_bgr: np.ndarray, std_thresh: float = 5.0) -> Tuple[int, int, int, int]:
    """Strip solid letterbox bars (black/white/constant columns or rows)."""
    h, w = frame_bgr.shape[:2]
    if h < 16 or w < 16:
        return 0, 0, w, h
    col_std = frame_bgr.std(axis=(0, 2))
    row_std = frame_bgr.std(axis=(1, 2))
    x_on = np.where(col_std > std_thresh)[0]
    y_on = np.where(row_std > std_thresh)[0]
    if len(x_on) < 16 or len(y_on) < 16:
        return 0, 0, w, h
    x0, x1 = int(x_on[0]), int(x_on[-1]) + 1
    y0, y1 = int(y_on[0]), int(y_on[-1]) + 1
    # Guard against tiny non-letterbox crops on low-texture scenes.
    if (x1 - x0) < int(0.55 * w) or (y1 - y0) < int(0.55 * h):
        return 0, 0, w, h
    return x0, y0, x1, y1


def read_hud(frame_bgr: np.ndarray) -> HUDState:
    """Extract conservative `(armed, hp_est, respawning)` estimates from a BGR frame."""
    x0, y0, x1, y1 = find_active_box(frame_bgr)
    crop = frame_bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]

    # Right-side blue circular weapon slot (covers mobile & desktop offsets).
    wc = crop[int(ch * 0.25) : int(ch * 0.62), int(cw * 0.85) : int(cw * 0.995)]
    if wc.size == 0:
        return HUDState(None, None, None, 0.0, 0.0, (x0, y0, x1, y1))

    wc_hsv = cv2.cvtColor(wc, cv2.COLOR_BGR2HSV)
    h, s, v = wc_hsv[:, :, 0], wc_hsv[:, :, 1], wc_hsv[:, :, 2]
    blue_mask = (h >= 94) & (h <= 128) & (s >= 90) & (v >= 85)
    icon_mask = (~blue_mask) & (s >= 80) & (v >= 75)
    blue_ratio = float(blue_mask.mean())
    icon_ratio = float(icon_mask.mean())

    if blue_ratio >= 0.14:
        # Weapon button clearly present. Strong non-blue saturated icon inside -> armed.
        if icon_ratio >= 0.24:
            armed: Optional[bool] = True
        elif icon_ratio <= 0.14:
            armed = False
        else:
            armed = None
    else:
        armed = None

    # Top-center HP bar (white fill inside blue/white capsule beside heart icon).
    hp_roi = crop[int(ch * 0.03) : int(ch * 0.13), int(cw * 0.34) : int(cw * 0.50)]
    hp_est: Optional[float] = None
    if hp_roi.size > 0:
        hp_hsv = cv2.cvtColor(hp_roi, cv2.COLOR_BGR2HSV)
        white_col = ((hp_hsv[:, :, 1] < 50) & (hp_hsv[:, :, 2] > 180)).mean(axis=0)
        filled_cols = white_col > 0.28
        if float(filled_cols.mean()) > 0.02:
            # Estimate bar fill fraction from rightmost filled column when HP bar is visible.
            right_idx = int(np.where(filled_cols)[0][-1]) + 1
            hp_est = float(np.clip(right_idx / max(1, len(white_col)), 0.05, 1.0))

    # Respawn heuristic: weapon button absent + bright centered countdown/text band.
    respawning: Optional[bool] = None
    if blue_ratio < 0.12:
        mid = crop[int(ch * 0.26) : int(ch * 0.58), int(cw * 0.30) : int(cw * 0.70)]
        if mid.size > 0:
            mid_hsv = cv2.cvtColor(mid, cv2.COLOR_BGR2HSV)
            bright_text = float(((mid_hsv[:, :, 1] < 45) & (mid_hsv[:, :, 2] > 215)).mean())
            respawning = bright_text > 0.04
    else:
        respawning = False

    return HUDState(
        armed=armed,
        hp_est=hp_est,
        respawning=respawning,
        blue_ratio=blue_ratio,
        icon_ratio=icon_ratio,
        active_box=(x0, y0, x1, y1),
    )
