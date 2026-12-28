"""OMEGA Phase 5: Arena 2.5D Multi-Weapon & Procedural Map Extension (non-breaking).

Extends the canonical `KartEnvironment` (`kart-v1`) WITHOUT altering existing benchmarks:
  - Weapon pickups cycle across: `bullet` (fast direct), `rocket` (splash AoE),
    `mine` (dropped behind ego, proximity trigger), `rapid` (low-cooldown burst),
    and `shield` (temporary damage absorption).
  - Named procedural map layouts: `open_ring`, `corridors`, `central_pillar`, `gauntlet`.
  - Preserves exact 18-action encoding `(steer * 3 + throttle) * 2 + fire`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .env import KartEnvironment, decode_action
from .types import Obstacle, Pickup, Projectile

WEAPON_TYPES = ("bullet", "rocket", "mine", "rapid", "shield")
MAP_TEMPLATES = ("open_ring", "corridors", "central_pillar", "gauntlet")


@dataclass
class Mine:
    owner_id: int
    x: float
    y: float
    radius: float = 3.2
    ttl: float = 12.0
    damage: int = 55


@dataclass
class Arena25State:
    weapons: Dict[int, str] = field(default_factory=dict)
    shield_timers: Dict[int, float] = field(default_factory=dict)
    pickup_weapons: Dict[int, str] = field(default_factory=dict)
    mines: List[Mine] = field(default_factory=list)


def build_map_obstacles(map_name: str, w: float = 100.0, h: float = 100.0) -> List[Obstacle]:
    """Deterministic procedural obstacle layouts for unseen-map generalization testing."""
    cx, cy = w * 0.5, h * 0.5
    if map_name == "open_ring":
        return [
            Obstacle(cx + 26.0 * math.cos(a), cy + 26.0 * math.sin(a), 4.2)
            for a in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5)
        ]
    if map_name == "corridors":
        return [
            Obstacle(28.0, 32.0, 6.5),
            Obstacle(72.0, 32.0, 6.5),
            Obstacle(28.0, 68.0, 6.5),
            Obstacle(72.0, 68.0, 6.5),
            Obstacle(cx, 22.0, 4.5),
            Obstacle(cx, 78.0, 4.5),
        ]
    if map_name == "central_pillar":
        return [
            Obstacle(cx, cy, 10.5),
            Obstacle(22.0, 22.0, 4.5),
            Obstacle(78.0, 78.0, 4.5),
        ]
    if map_name == "gauntlet":
        return [
            Obstacle(25.0, cy, 5.0),
            Obstacle(50.0, 30.0, 5.5),
            Obstacle(50.0, 70.0, 5.5),
            Obstacle(75.0, cy, 5.0),
            Obstacle(25.0, 20.0, 3.8),
            Obstacle(75.0, 80.0, 3.8),
        ]
    raise ValueError(f"Unknown map template: {map_name}")


class KartArena25Env(KartEnvironment):
    """Multi-weapon & named-map extension of `KartEnvironment` (100% compatible API)."""

    def __init__(self, map_name: str = "corridors", **kwargs) -> None:
        self.map_name = map_name
        self.ext = Arena25State()
        super().__init__(**kwargs)

    def reset(self, seed: Optional[int] = None) -> Dict[int, np.ndarray]:
        obs = super().reset(seed=seed)
        if self.map_name in MAP_TEMPLATES:
            self.obstacles = build_map_obstacles(self.map_name, self.arena_width, self.arena_height)
        self.ext = Arena25State(
            weapons={k.agent_id: "bullet" for k in self.karts},
            shield_timers={k.agent_id: 0.0 for k in self.karts},
            pickup_weapons={p.pickup_id: WEAPON_TYPES[p.pickup_id % len(WEAPON_TYPES)] for p in self.pickups},
            mines=[],
        )
        return {k.agent_id: self.observe(k.agent_id) for k in self.karts}

    def step(
        self, actions: Dict[int, int]
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float], Dict[int, bool], Dict[str, object]]:
        # Snapshot pre-step pickups & weapons, apply special weapon spawns on fire
        pre_pks = {p.pickup_id: p.active for p in self.pickups}
        decoded = {k.agent_id: decode_action(actions.get(k.agent_id, 2)) for k in self.karts}
        masked_actions = dict(actions)

        for k in self.karts:
            aid = k.agent_id
            if self.ext.shield_timers.get(aid, 0.0) > 0.0:
                self.ext.shield_timers[aid] = max(0.0, self.ext.shield_timers[aid] - self.substeps * self.dt)
            if not k.alive:
                continue
            _, _, fire = decoded[aid]
            wp = self.ext.weapons.get(aid, "bullet")
            if fire and k.ammo > 0 and k.fire_cooldown <= 0.0:
                if wp == "mine":
                    bx = k.x - math.cos(k.heading) * (self.kart_radius + 3.0)
                    by = k.y - math.sin(k.heading) * (self.kart_radius + 3.0)
                    self.ext.mines.append(Mine(owner_id=aid, x=bx, y=by))
                    k.ammo -= 1
                    k.fire_cooldown = 0.55
                    # Suppress default projectile spawn
                    st, th, _ = decoded[aid]
                    masked_actions[aid] = (st * 3 + th) * 2
                elif wp == "rocket":
                    # Faster heavier projectile; base step handles fire_cooldown & ammo
                    vx = math.cos(k.heading) * 62.0
                    vy = math.sin(k.heading) * 62.0
                    self.projectiles.append(
                        Projectile(
                            owner_id=aid,
                            x=k.x + math.cos(k.heading) * (self.kart_radius + 1.5),
                            y=k.y + math.sin(k.heading) * (self.kart_radius + 1.5),
                            vx=vx,
                            vy=vy,
                            ttl=2.2,
                            radius=1.8,
                            damage=50,
                        )
                    )
                    k.ammo -= 1
                    k.fire_cooldown = 0.70
                    st, th, _ = decoded[aid]
                    masked_actions[aid] = (st * 3 + th) * 2
                elif wp == "rapid":
                    k.fire_cooldown = min(k.fire_cooldown, 0.0)
                    # Shorter cooldown applied right after parent step

        obs, rewards, dones, info = super().step(masked_actions)

        # Grant shield / weapon change on newly collected pickups, shorten rapid cooldown
        for p in self.pickups:
            if pre_pks.get(p.pickup_id, False) and not p.active:
                wp = self.ext.pickup_weapons[p.pickup_id]
                # Attribute to closest living kart
                best_k = min(
                    (k for k in self.karts if k.alive),
                    key=lambda k: math.hypot(k.x - p.x, k.y - p.y),
                    default=None,
                )
                if best_k is not None:
                    if wp == "shield":
                        self.ext.shield_timers[best_k.agent_id] = 4.0
                    else:
                        self.ext.weapons[best_k.agent_id] = wp
                # Rotate next pickup type
                self.ext.pickup_weapons[p.pickup_id] = WEAPON_TYPES[
                    (WEAPON_TYPES.index(wp) + 1) % len(WEAPON_TYPES)
                ]

        for k in self.karts:
            if self.ext.weapons.get(k.agent_id) == "rapid" and k.fire_cooldown > 0.20:
                k.fire_cooldown = 0.20

        # Resolve active mines
        step_dt = self.substeps * self.dt
        nxt_mines: List[Mine] = []
        for mn in self.ext.mines:
            mn.ttl -= step_dt
            if mn.ttl <= 0.0:
                continue
            detonated = False
            for k in self.karts:
                if not k.alive or k.agent_id == mn.owner_id:
                    continue
                if math.hypot(k.x - mn.x, k.y - mn.y) < self.kart_radius + mn.radius:
                    dmg = mn.damage // 3 if self.ext.shield_timers.get(k.agent_id, 0.0) > 0.0 else mn.damage
                    k.hp -= dmg
                    self.karts[mn.owner_id].hits += 1
                    rewards[mn.owner_id] += 4.0
                    rewards[k.agent_id] -= 1.5
                    if k.hp <= 0:
                        k.alive = False
                        k.respawn_timer = self.respawn_time
                        k.deaths += 1
                        self.karts[mn.owner_id].eliminations += 1
                        rewards[mn.owner_id] += 10.0
                        rewards[k.agent_id] -= 4.0
                    detonated = True
                    break
            if not detonated:
                nxt_mines.append(mn)
        self.ext.mines = nxt_mines

        info["map_name"] = self.map_name
        info["weapons"] = dict(self.ext.weapons)
        info["active_mines"] = len(self.ext.mines)
        return obs, rewards, dones, info
