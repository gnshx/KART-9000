"""Unit tests for `perception.screen_to_state.mot_state_to_obs_lidar`."""
from __future__ import annotations

import numpy as np

from perception.screen_to_state import mot_state_to_obs_lidar
from scripts.train_bc_lidar_factored import featurize_ego


def test_bearing_sign_and_dropout_masking() -> None:
    tws_right = {
        "enemies": [{"bearing": 0.5, "distance_normalized": 0.4, "area": 1000.0}],
        "pickups": [{"bearing": -0.5, "distance_normalized": 0.3, "area": 500.0}],
    }
    o16, lid = mot_state_to_obs_lidar(tws_right, step_frac=0.25)
    x30 = featurize_ego(o16, lid)
    assert np.all(np.isfinite(x30))
    assert o16[10] > 0.0 and x30[25] > 0.0  # right enemy -> +side (steer=2/'d')
    assert o16[13] < 0.0 and x30[27] < 0.0  # left pickup -> -side (steer=0/'a')
    assert abs(o16[11] - 0.4 * 0.60) < 1e-6

    tws_empty = {"enemies": [], "pickups": []}
    o_e, lid_e = mot_state_to_obs_lidar(tws_empty)
    assert np.allclose(o_e[9:12], 0.0)
    assert o_e[14] == 1.0
    assert lid_e.shape == (8,) and np.all(np.isfinite(featurize_ego(o_e, lid_e)))
