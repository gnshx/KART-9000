"""Unit tests for LidarGatedRecoveryWrapper."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from controllers.recovery.lidar_gated_recovery import LidarGatedRecoveryWrapper
from environments.simulator_2d import decode_action, encode_action


def _obs(vx: float = 0.0, vy: float = 0.0) -> np.ndarray:
    o = np.zeros(16, dtype=np.float32)
    o[2] = vx
    o[3] = vy
    o[8] = 1.0
    return o


def _env(alive: bool = True):
    return SimpleNamespace(karts=[SimpleNamespace(alive=alive)])


def test_open_space_slow_never_triggers() -> None:
    base_act = encode_action(1, throttle=2, fire=1)
    env = _env(True)
    w = LidarGatedRecoveryWrapper(lambda _o: base_act, lambda: env, preset="pin_first")
    open_lidar = np.ones(8, dtype=np.float32)
    for _ in range(30):
        assert w.act(_obs(0.0, 0.0), lidar=open_lidar) == base_act
    assert w.triggers == 0


def test_wall_pin_triggers_toward_freer_side() -> None:
    base_act = encode_action(1, throttle=2, fire=0)
    env = _env(True)
    w = LidarGatedRecoveryWrapper(lambda _o: base_act, lambda: env, preset="pin_first")
    # Right side (1,2) much freer than left side (6,7)
    lidar_r = np.array([0.08, 0.30, 0.90, 1.0, 1.0, 0.5, 0.10, 0.10], dtype=np.float32)
    for _ in range(5 + 4):  # 5 grace + 4 pin steps
        assert w.act(_obs(0.01, 0.0), lidar=lidar_r) == base_act
    # 5th pin step arms recovery; next `reverse_steps=5` steps emit reverse + steer=2
    assert w.act(_obs(0.01, 0.0), lidar=lidar_r) == base_act
    assert w.triggers == 1
    for _ in range(5):
        st, th, fr = decode_action(w.act(_obs(0.01, 0.0), lidar=lidar_r))
        assert (st, th, fr) == (2, 0, 0)
    # After recovery finishes, delegates back to base policy
    assert w.act(_obs(0.4, 0.0), lidar=np.ones(8, dtype=np.float32)) == base_act

    # Opposite freer side -> steer=0
    w.reset()
    lidar_l = np.array([0.08, 0.10, 0.10, 0.5, 1.0, 1.0, 0.90, 0.30], dtype=np.float32)
    for _ in range(5 + 5):
        w.act(_obs(0.01, 0.0), lidar=lidar_l)
    st, th, fr = decode_action(w.act(_obs(0.01, 0.0), lidar=lidar_l))
    assert (st, th, fr) == (0, 0, 0)


def test_dead_and_respawn_grace_suppress_triggers() -> None:
    base_act = encode_action(1, throttle=2, fire=0)
    state = {"env": _env(True)}
    w = LidarGatedRecoveryWrapper(lambda _o: base_act, lambda: state["env"], preset="pin_first")
    pin_lidar = np.full(8, 0.05, dtype=np.float32)
    for _ in range(5 + 4):  # burn grace + 4 pin steps (1 away from trigger)
        w.act(_obs(0.0, 0.0), lidar=pin_lidar)
    state["env"] = _env(False)
    w.act(_obs(0.0, 0.0), lidar=pin_lidar)
    state["env"] = _env(True)
    # Respawn grace restarts: 5 grace + 4 pin steps must still NOT trigger
    for _ in range(5 + 4):
        assert w.act(_obs(0.0, 0.0), lidar=pin_lidar) == base_act
    assert w.triggers == 0
