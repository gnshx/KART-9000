"""Unit tests for pure-NumPy factored ensemble probability blending."""
from __future__ import annotations

import numpy as np

from controllers.ensemble_champion import (
    MIXED_ARCH_PRESETS,
    WEIGHT_PRESETS,
    blend_action_probs,
    should_use_memory_policy,
)


def test_should_use_memory_policy() -> None:
    o_vis = np.zeros(16, dtype=np.float32)
    o_vis[11] = 0.35
    o_drop = np.zeros(16, dtype=np.float32)
    assert should_use_memory_policy(o_vis) is False
    assert should_use_memory_policy(o_drop) is True


def test_weight_presets_sum_to_one() -> None:
    for name, w in WEIGHT_PRESETS.items():
        assert len(w) == 3, name
        assert abs(sum(w) - 1.0) < 1e-9, name
    for name, spec in MIXED_ARCH_PRESETS.items():
        assert all(k in ("mlp", "gru") for k, _, _ in spec), name
        assert abs(sum(w for _, _, w in spec) - 1.0) < 1e-9, name


def test_blend_action_probs_favors_higher_weight() -> None:
    # Model 0 wants steer=2, throttle=2, fire=1 (action 17)
    m0 = (np.array([0.0, 0.1, 0.9]), np.array([0.0, 0.1, 0.9]), np.array([0.1, 0.9]))
    # Models 1 & 2 want steer=0, throttle=1, fire=0 (action 2)
    m1 = (np.array([0.8, 0.1, 0.1]), np.array([0.1, 0.8, 0.1]), np.array([0.9, 0.1]))
    assert blend_action_probs([m0, m1, m1], (0.50, 0.25, 0.25), fire_thresh=0.45) == 17
    assert blend_action_probs([m0, m1, m1], (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), fire_thresh=0.45) == 2


def test_blend_action_probs_fire_threshold() -> None:
    p_mid = (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.56, 0.44]))
    assert blend_action_probs([p_mid], (1.0,), fire_thresh=0.45) == 10  # fire=0
    assert blend_action_probs([p_mid], (1.0,), fire_thresh=0.40) == 11  # fire=1
