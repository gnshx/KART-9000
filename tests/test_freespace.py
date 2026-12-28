"""Unit tests for visual free-space 8-ray clearance estimator."""
from __future__ import annotations

import numpy as np

from perception.freespace import estimate_freespace_lidar8


def test_uniform_ground_is_open() -> None:
    frame = np.full((180, 320, 3), 120, dtype=np.uint8)
    lid = estimate_freespace_lidar8(frame)
    assert lid.shape == (8,)
    assert lid[0] > 0.90 and lid[1] > 0.90 and lid[7] > 0.90
    assert np.all((lid >= 0.10) & (lid <= 1.0))


def test_left_wall_blocks_left_sector_only() -> None:
    frame = np.full((180, 320, 3), (90, 150, 90), dtype=np.uint8)  # uniform green turf
    # Paint a bright solid red wall right across the left/front-left near foreground
    frame[95:145, 0:115, :] = (230, 30, 30)
    lid = estimate_freespace_lidar8(frame)
    # Left rays (6, 7) must report substantially lower clearance than right rays (1, 2)
    assert lid[6] < lid[2] - 0.35
    assert lid[7] < lid[1] - 0.35
