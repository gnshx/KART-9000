"""Canonical action, control, and observation contracts for KART-9000.

Reconciles the legacy standalone PPO trainer (`KartArena2D`, throttle-first action
encoding and heading-before-velocity observation order) with the main simulator
(`KartEnvironment` and `GPUVecKartEnv`, steer-first action encoding and
velocity-before-heading observation order).

Legacy checkpoints are preserved untouched; translate them explicitly at the boundary
through named controls rather than passing raw integer action IDs across schemas.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

CANONICAL_SCHEMA_VERSION = "kart-v1"
LEGACY_PPO_SCHEMA_VERSION = "legacy-ppo-v0"
ACTION_SPACE_SIZE = 18

# Canonical 16-dim observation layout used by KartEnvironment and GPUVecKartEnv (base[:16]).
OBS_FIELDS_V1: Tuple[str, ...] = (
    "x_norm",
    "y_norm",
    "vx_norm",
    "vy_norm",
    "cos_heading",
    "sin_heading",
    "hp_norm",
    "ammo_norm",
    "alive",
    "opp_dx_norm",
    "opp_dy_norm",
    "opp_dist_norm",
    "pickup_dx_norm",
    "pickup_dy_norm",
    "pickup_dist_norm",
    "time_elapsed_frac",
)

# Extra 8-ray lidar extension appended by GPUVecKartEnv(use_lidar=True).
LIDAR_FIELDS_V1: Tuple[str, ...] = tuple(f"lidar_{i * 45}deg" for i in range(8))

# Legacy 16-dim observation layout used by standalone scripts/train_ppo_{1m,10m}_rtx3060.py.
OBS_FIELDS_LEGACY_PPO: Tuple[str, ...] = (
    "x_norm",
    "y_norm",
    "cos_heading",
    "sin_heading",
    "vx_over_10",
    "vy_over_10",
    "hp_norm",
    "ammo_norm",
    "opp_dx_norm",
    "opp_dy_norm",
    "opp_dist_norm",
    "opp_hp_norm",
    "pickup_dx_norm",
    "pickup_dy_norm",
    "pickup_dist_norm",
    "time_remaining_frac",
)

STEER_NAMES = {0: "left", 1: "straight", 2: "right"}
THROTTLE_NAMES = {0: "reverse", 1: "coast", 2: "forward"}


@dataclass(frozen=True)
class NamedControl:
    """Schema-independent discrete control command."""

    steer: int  # 0=left, 1=straight, 2=right
    throttle: int  # 0=reverse, 1=coast, 2=forward
    fire: int  # 0=no, 1=yes

    def __post_init__(self) -> None:
        if self.steer not in (0, 1, 2):
            raise ValueError(f"steer must be in {{0,1,2}}, got {self.steer}")
        if self.throttle not in (0, 1, 2):
            raise ValueError(f"throttle must be in {{0,1,2}}, got {self.throttle}")
        if self.fire not in (0, 1):
            raise ValueError(f"fire must be in {{0,1}}, got {self.fire}")

    def as_dict(self) -> Dict[str, object]:
        return {
            "steer": STEER_NAMES[self.steer],
            "throttle": THROTTLE_NAMES[self.throttle],
            "fire": bool(self.fire),
        }


def decode_canonical_action(action: int) -> NamedControl:
    """Decode `kart-v1` (steer-first) discrete action into NamedControl."""
    a = int(action) % ACTION_SPACE_SIZE
    fire = a % 2
    rem = a // 2
    throttle = rem % 3
    steer = rem // 3
    return NamedControl(steer=steer, throttle=throttle, fire=fire)


def encode_canonical_action(ctrl: NamedControl) -> int:
    """Encode NamedControl into `kart-v1` (steer-first) discrete action."""
    return (ctrl.steer * 3 + ctrl.throttle) * 2 + ctrl.fire


def decode_legacy_ppo_action(action: int) -> NamedControl:
    """Decode `legacy-ppo-v0` (throttle-first) discrete action into NamedControl."""
    a = int(action) % ACTION_SPACE_SIZE
    throttle = (a // 6) % 3
    steer = (a // 2) % 3
    fire = a % 2
    return NamedControl(steer=steer, throttle=throttle, fire=fire)


def encode_legacy_ppo_action(ctrl: NamedControl) -> int:
    """Encode NamedControl into `legacy-ppo-v0` (throttle-first) discrete action."""
    return (ctrl.throttle * 3 + ctrl.steer) * 2 + ctrl.fire


def legacy_ppo_to_canonical_action(legacy_action: int) -> int:
    """Translate a raw action emitted by a `legacy-ppo-v0` checkpoint to `kart-v1`."""
    return encode_canonical_action(decode_legacy_ppo_action(legacy_action))


def canonical_to_legacy_ppo_action(canonical_action: int) -> int:
    """Translate a `kart-v1` action into the `legacy-ppo-v0` action space."""
    return encode_legacy_ppo_action(decode_canonical_action(canonical_action))


def env_obs_to_legacy_ppo_obs(
    obs: np.ndarray,
    *,
    env_max_speed: float = 24.0,
    opp_hp_norm: float = 1.0,
) -> np.ndarray:
    """Adapt a `kart-v1` 16+ dim observation into `legacy-ppo-v0` layout.

    Note: `KartEnvironment.observe()` does not expose opponent HP directly, so
    `opp_hp_norm` defaults to 1.0 unless supplied from engine state. This explicit
    limitation is why legacy PPO policies should always be scored separately from
    native `kart-v1` policies.
    """
    arr = np.asarray(obs, dtype=np.float32)
    if arr.shape[-1] < 16:
        raise ValueError(f"Expected >=16 features, got {arr.shape}")
    # Convert velocity from v / env_max_speed to v / 10.0 (clipped gently only if needed)
    vel_scale = float(env_max_speed) / 10.0
    out = np.empty(16, dtype=np.float32)
    out[0] = arr[0]  # x_norm
    out[1] = arr[1]  # y_norm
    out[2] = arr[4]  # cos_heading
    out[3] = arr[5]  # sin_heading
    out[4] = arr[2] * vel_scale  # vx_over_10
    out[5] = arr[3] * vel_scale  # vy_over_10
    out[6] = arr[6]  # hp_norm
    out[7] = arr[7]  # ammo_norm
    out[8] = arr[9]  # opp_dx_norm
    out[9] = arr[10]  # opp_dy_norm
    out[10] = arr[11]  # opp_dist_norm
    out[11] = float(opp_hp_norm)  # opp_hp_norm (unavailable in base obs)
    out[12] = arr[12]  # pickup_dx_norm
    out[13] = arr[13]  # pickup_dy_norm
    out[14] = arr[14]  # pickup_dist_norm
    out[15] = 1.0 - arr[15]  # time_remaining_frac
    return out


def legacy_ppo_obs_to_env_obs(
    obs: np.ndarray,
    *,
    env_max_speed: float = 24.0,
    alive: float = 1.0,
) -> np.ndarray:
    """Adapt a `legacy-ppo-v0` 16-dim observation into `kart-v1` base layout."""
    arr = np.asarray(obs, dtype=np.float32)
    if arr.shape[-1] != 16:
        raise ValueError(f"Expected 16 features, got {arr.shape}")
    inv_scale = 10.0 / float(env_max_speed)
    out = np.empty(16, dtype=np.float32)
    out[0] = arr[0]
    out[1] = arr[1]
    out[2] = arr[4] * inv_scale
    out[3] = arr[5] * inv_scale
    out[4] = arr[2]
    out[5] = arr[3]
    out[6] = arr[6]
    out[7] = arr[7]
    out[8] = float(alive)
    out[9] = arr[8]
    out[10] = arr[9]
    out[11] = arr[10]
    out[12] = arr[12]
    out[13] = arr[13]
    out[14] = arr[14]
    out[15] = 1.0 - arr[15]
    return out


def schema_metadata() -> Dict[str, object]:
    """Return JSON-serializable schema contract metadata for experiment logs."""
    return {
        "canonical_schema": CANONICAL_SCHEMA_VERSION,
        "legacy_ppo_schema": LEGACY_PPO_SCHEMA_VERSION,
        "action_space_size": ACTION_SPACE_SIZE,
        "canonical_action_order": "steer(3) x throttle(3) x fire(2)",
        "legacy_ppo_action_order": "throttle(3) x steer(3) x fire(2)",
        "obs_fields_v1": list(OBS_FIELDS_V1),
        "lidar_fields_v1": list(LIDAR_FIELDS_V1),
        "obs_fields_legacy_ppo": list(OBS_FIELDS_LEGACY_PPO),
        "env_obs_to_legacy_caveat": "opp_hp_norm defaults to 1.0 because KartEnvironment.observe() omits opponent HP",
    }
