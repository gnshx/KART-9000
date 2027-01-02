from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from perception.hud import find_active_box, read_hud


def test_letterbox_strip():
    img = np.zeros((100, 160, 3), dtype=np.uint8)
    img[10:90, :] = np.random.default_rng(0).integers(0, 255, (80, 160, 3), dtype=np.uint8)
    x0, y0, x1, y1 = find_active_box(img)
    assert x0 == 0 and x1 == 160
    assert 8 <= y0 <= 12 and 88 <= y1 <= 92


def test_synthetic_unarmed_and_armed_weapon_circle():
    base = np.full((120, 200, 3), 120, dtype=np.uint8)
    # Draw solid blue weapon circle on right side (BGR blue = (230, 120, 20))
    cv2.circle(base, (182, 52), 14, (230, 120, 20), -1)
    s_empty = read_hud(base)
    assert s_empty.armed is False
    assert s_empty.respawning is False

    # Paint a bright green/orange weapon icon inside the circle
    armed = base.copy()
    cv2.circle(armed, (182, 52), 10, (40, 220, 60), -1)
    s_armed = read_hud(armed)
    assert s_armed.armed is True
    assert s_armed.respawning is False


def test_real_channel_frames_if_present():
    root = Path("datasets/human_gameplay/action_frames")
    p_respawn = root / "-xZwODFjXJc/f_0030.jpg"
    p_armed = root / "2Jl2Qq4GUbg/f_0025.jpg"
    p_empty = root / "3YpOuiieKPQ/f_0013.jpg"
    if not (p_respawn.exists() and p_armed.exists() and p_empty.exists()):
        return
    assert read_hud(cv2.imread(str(p_armed))).armed is True
    assert read_hud(cv2.imread(str(p_empty))).armed is False
    assert read_hud(cv2.imread(str(p_respawn))).respawning is True
