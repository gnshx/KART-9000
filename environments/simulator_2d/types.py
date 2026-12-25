from __future__ import annotations

from dataclasses import dataclass


@dataclass
class KartState:
    agent_id: int
    x: float
    y: float
    vx: float
    vy: float
    heading: float
    hp: int = 100
    max_hp: int = 100
    score: int = 0
    eliminations: int = 0
    deaths: int = 0
    hits: int = 0
    pickups_collected: int = 0
    collisions: int = 0
    ammo: int = 3
    fire_cooldown: float = 0.0
    respawn_timer: float = 0.0
    alive: bool = True

    def clone(self) -> KartState:
        return KartState(
            agent_id=self.agent_id,
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            heading=self.heading,
            hp=self.hp,
            max_hp=self.max_hp,
            score=self.score,
            eliminations=self.eliminations,
            deaths=self.deaths,
            hits=self.hits,
            pickups_collected=self.pickups_collected,
            collisions=self.collisions,
            ammo=self.ammo,
            fire_cooldown=self.fire_cooldown,
            respawn_timer=self.respawn_timer,
            alive=self.alive,
        )


@dataclass
class Obstacle:
    x: float
    y: float
    radius: float


@dataclass
class Pickup:
    pickup_id: int
    x: float
    y: float
    radius: float = 2.5
    active: bool = True
    respawn_timer: float = 0.0

    def clone(self) -> Pickup:
        return Pickup(
            pickup_id=self.pickup_id,
            x=self.x,
            y=self.y,
            radius=self.radius,
            active=self.active,
            respawn_timer=self.respawn_timer,
        )


@dataclass
class Projectile:
    owner_id: int
    x: float
    y: float
    vx: float
    vy: float
    ttl: float = 2.0
    radius: float = 1.0
    damage: int = 35

    def clone(self) -> Projectile:
        return Projectile(
            owner_id=self.owner_id,
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            ttl=self.ttl,
            radius=self.radius,
            damage=self.damage,
        )
