"""Standalone LIVE Multi-Model Qwen Agentic Benchmark on Kaggle Tesla T4 (zero mock).

Tests Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, and Qwen2.5-7B-Instruct (4-bit if
bitsandbytes installs cleanly, else fp16/bf16) on:
  1. KART-9000 game-understanding JSON probe (4 canonical cases)
  2. Live 2D combat matches vs RandomBot (hierarchical_skill & reflexion_memory)
  3. Real inference latency (ms/decision) & JSON validity rate
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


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


import math
from typing import Dict, List, Optional, Tuple

import numpy as np


# 18 discrete actions: steer (3) x throttle (3) x fire (2)
# steer:    0=left, 1=straight, 2=right
# throttle: 0=reverse, 1=coast, 2=forward
# fire:     0=no, 1=yes
ACTION_SPACE_SIZE = 18


def decode_action(action: int) -> Tuple[int, int, int]:
    """Decode discrete action [0..17] into (steer, throttle, fire)."""
    action = int(action) % ACTION_SPACE_SIZE
    fire = action % 2
    rem = action // 2
    throttle = rem % 3
    steer = rem // 3
    return steer, throttle, fire


def encode_action(steer: int, throttle: int, fire: int) -> int:
    """Encode (steer [0..2], throttle [0..2], fire [0..1]) into discrete action [0..17]."""
    return (steer * 3 + throttle) * 2 + fire


class KartEnvironment:
    """Deterministic headless 2D kart-combat arena.

    Supports cloning for MCTS / AlphaZero-style self-play (`KART-ALPHA`).
    """

    def __init__(
        self,
        num_agents: int = 4,
        arena_width: float = 100.0,
        arena_height: float = 100.0,
        physics_hz: int = 60,
        decision_hz: int = 15,
        max_steps: int = 900,
        num_obstacles: int = 6,
        num_pickups: int = 6,
        seed: Optional[int] = 42,
    ) -> None:
        self.num_agents = num_agents
        self.arena_width = arena_width
        self.arena_height = arena_height
        self.physics_hz = physics_hz
        self.decision_hz = decision_hz
        self.substeps = max(1, physics_hz // decision_hz)
        self.dt = 1.0 / physics_hz
        self.max_steps = max_steps
        self.num_obstacles = num_obstacles
        self.num_pickups = num_pickups

        # Kart physics constants
        self.kart_radius = 2.5
        self.max_speed = 24.0
        self.accel = 36.0
        self.reverse_accel = 20.0
        self.drag = 0.94
        self.turn_rate = 2.8  # rad/s
        self.projectile_speed = 55.0
        self.fire_cooldown_time = 0.45
        self.respawn_time = 2.0
        self.pickup_respawn_time = 6.0

        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.karts: List[KartState] = []
        self.obstacles: List[Obstacle] = []
        self.pickups: List[Pickup] = []
        self.projectiles: List[Projectile] = []
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> Dict[int, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.projectiles = []

        # Procedural obstacles (kept away from center ring)
        self.obstacles = []
        for _ in range(self.num_obstacles):
            ox = float(self.rng.uniform(18.0, self.arena_width - 18.0))
            oy = float(self.rng.uniform(18.0, self.arena_height - 18.0))
            rad = float(self.rng.uniform(3.5, 6.0))
            self.obstacles.append(Obstacle(x=ox, y=oy, radius=rad))

        # Procedural pickups
        self.pickups = []
        for pid in range(self.num_pickups):
            px = float(self.rng.uniform(10.0, self.arena_width - 10.0))
            py = float(self.rng.uniform(10.0, self.arena_height - 10.0))
            self.pickups.append(Pickup(pickup_id=pid, x=px, y=py))

        # Spawn karts on a circle
        self.karts = []
        cx, cy = self.arena_width * 0.5, self.arena_height * 0.5
        spawn_r = min(self.arena_width, self.arena_height) * 0.36
        for i in range(self.num_agents):
            angle = (2.0 * math.pi * i) / max(1, self.num_agents)
            x = cx + spawn_r * math.cos(angle)
            y = cy + spawn_r * math.sin(angle)
            heading = angle + math.pi  # face center
            self.karts.append(KartState(agent_id=i, x=x, y=y, vx=0.0, vy=0.0, heading=heading))

        return {k.agent_id: self.observe(k.agent_id) for k in self.karts}

    def clone(self) -> KartEnvironment:
        """Fast state clone for MCTS lookahead."""
        env = object.__new__(KartEnvironment)
        env.num_agents = self.num_agents
        env.arena_width = self.arena_width
        env.arena_height = self.arena_height
        env.physics_hz = self.physics_hz
        env.decision_hz = self.decision_hz
        env.substeps = self.substeps
        env.dt = self.dt
        env.max_steps = self.max_steps
        env.num_obstacles = self.num_obstacles
        env.num_pickups = self.num_pickups
        env.kart_radius = self.kart_radius
        env.max_speed = self.max_speed
        env.accel = self.accel
        env.reverse_accel = self.reverse_accel
        env.drag = self.drag
        env.turn_rate = self.turn_rate
        env.projectile_speed = self.projectile_speed
        env.fire_cooldown_time = self.fire_cooldown_time
        env.respawn_time = self.respawn_time
        env.pickup_respawn_time = self.pickup_respawn_time
        env.rng = np.random.default_rng()
        env.rng.bit_generator.state = self.rng.bit_generator.state
        env.step_count = self.step_count
        env.karts = [k.clone() for k in self.karts]
        env.obstacles = list(self.obstacles)
        env.pickups = [p.clone() for p in self.pickups]
        env.projectiles = [pr.clone() for pr in self.projectiles]
        return env

    def _respawn_kart(self, kart: KartState) -> None:
        kart.x = float(self.rng.uniform(10.0, self.arena_width - 10.0))
        kart.y = float(self.rng.uniform(10.0, self.arena_height - 10.0))
        kart.vx = 0.0
        kart.vy = 0.0
        kart.heading = float(self.rng.uniform(-math.pi, math.pi))
        kart.hp = kart.max_hp
        kart.ammo = 3
        kart.alive = True
        kart.respawn_timer = 0.0

    def step(
        self, actions: Dict[int, int]
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float], Dict[int, bool], Dict[str, object]]:
        rewards = {k.agent_id: 0.0 for k in self.karts}
        decoded = {k.agent_id: decode_action(actions.get(k.agent_id, 2)) for k in self.karts}

        for _ in range(self.substeps):
            self._physics_substep(decoded, rewards)

        self.step_count += 1
        done = self.step_count >= self.max_steps
        dones = {k.agent_id: done for k in self.karts}
        obs = {k.agent_id: self.observe(k.agent_id) for k in self.karts}
        info = {"step": self.step_count, "done": done}
        return obs, rewards, dones, info

    def _physics_substep(
        self, decoded: Dict[int, Tuple[int, int, int]], rewards: Dict[int, float]
    ) -> None:
        dt = self.dt

        # Update karts
        for kart in self.karts:
            if not kart.alive:
                kart.respawn_timer -= dt
                if kart.respawn_timer <= 0.0:
                    self._respawn_kart(kart)
                continue

            if kart.fire_cooldown > 0.0:
                kart.fire_cooldown -= dt

            steer, throttle, fire = decoded[kart.agent_id]
            steer_val = steer - 1  # -1, 0, +1
            kart.heading += steer_val * self.turn_rate * dt

            cos_h = math.cos(kart.heading)
            sin_h = math.sin(kart.heading)
            if throttle == 2:
                kart.vx += cos_h * self.accel * dt
                kart.vy += sin_h * self.accel * dt
            elif throttle == 0:
                kart.vx -= cos_h * self.reverse_accel * dt
                kart.vy -= sin_h * self.reverse_accel * dt

            # Drag & speed clamp
            kart.vx *= self.drag ** (dt * 60.0)
            kart.vy *= self.drag ** (dt * 60.0)
            speed = math.hypot(kart.vx, kart.vy)
            if speed > self.max_speed:
                scale = self.max_speed / speed
                kart.vx *= scale
                kart.vy *= scale

            kart.x += kart.vx * dt
            kart.y += kart.vy * dt

            # Wall collisions
            r = self.kart_radius
            hit_wall = False
            if kart.x < r:
                kart.x = r
                kart.vx *= -0.4
                hit_wall = True
            elif kart.x > self.arena_width - r:
                kart.x = self.arena_width - r
                kart.vx *= -0.4
                hit_wall = True
            if kart.y < r:
                kart.y = r
                kart.vy *= -0.4
                hit_wall = True
            elif kart.y > self.arena_height - r:
                kart.y = self.arena_height - r
                kart.vy *= -0.4
                hit_wall = True
            if hit_wall:
                kart.collisions += 1
                rewards[kart.agent_id] -= 0.02

            # Obstacle collisions
            for obs in self.obstacles:
                dx = kart.x - obs.x
                dy = kart.y - obs.y
                dist = math.hypot(dx, dy)
                min_d = r + obs.radius
                if dist < min_d and dist > 1e-6:
                    nx, ny = dx / dist, dy / dist
                    kart.x = obs.x + nx * min_d
                    kart.y = obs.y + ny * min_d
                    kart.vx *= 0.3
                    kart.vy *= 0.3
                    kart.collisions += 1
                    rewards[kart.agent_id] -= 0.02

            # Fire projectile
            if fire == 1 and kart.ammo > 0 and kart.fire_cooldown <= 0.0:
                kart.ammo -= 1
                kart.fire_cooldown = self.fire_cooldown_time
                px = kart.x + cos_h * (r + 1.5)
                py = kart.y + sin_h * (r + 1.5)
                self.projectiles.append(
                    Projectile(
                        owner_id=kart.agent_id,
                        x=px,
                        y=py,
                        vx=cos_h * self.projectile_speed,
                        vy=sin_h * self.projectile_speed,
                    )
                )

        # Update pickups
        for p in self.pickups:
            if not p.active:
                p.respawn_timer -= dt
                if p.respawn_timer <= 0.0:
                    p.active = True
                continue
            for kart in self.karts:
                if not kart.alive:
                    continue
                if math.hypot(kart.x - p.x, kart.y - p.y) < self.kart_radius + p.radius:
                    p.active = False
                    p.respawn_timer = self.pickup_respawn_time
                    kart.ammo = min(6, kart.ammo + 2)
                    kart.hp = min(kart.max_hp, kart.hp + 20)
                    kart.pickups_collected += 1
                    rewards[kart.agent_id] += 0.2
                    break

        # Update projectiles
        alive_projectiles: List[Projectile] = []
        for pr in self.projectiles:
            pr.x += pr.vx * dt
            pr.y += pr.vy * dt
            pr.ttl -= dt
            if pr.ttl <= 0.0 or pr.x < 0 or pr.x > self.arena_width or pr.y < 0 or pr.y > self.arena_height:
                continue
            hit = False
            for obs in self.obstacles:
                if math.hypot(pr.x - obs.x, pr.y - obs.y) < pr.radius + obs.radius:
                    hit = True
                    break
            if hit:
                continue
            for kart in self.karts:
                if not kart.alive or kart.agent_id == pr.owner_id:
                    continue
                if math.hypot(pr.x - kart.x, pr.y - kart.y) < pr.radius + self.kart_radius:
                    kart.hp -= pr.damage
                    owner = self.karts[pr.owner_id]
                    owner.hits += 1
                    rewards[owner.agent_id] += 1.0
                    if kart.hp <= 0:
                        kart.alive = False
                        kart.deaths += 1
                        kart.respawn_timer = self.respawn_time
                        owner.eliminations += 1
                        owner.score += 1
                        rewards[owner.agent_id] += 10.0
                        rewards[kart.agent_id] -= 5.0
                    hit = True
                    break
            if not hit:
                alive_projectiles.append(pr)
        self.projectiles = alive_projectiles

    def observe(self, agent_id: int) -> np.ndarray:
        """Compact 16-float state vector for fast policy & MCTS input."""
        ego = self.karts[agent_id]
        inv_w = 1.0 / self.arena_width
        inv_h = 1.0 / self.arena_height

        # Nearest opponent
        opp_dx, opp_dy, opp_dist = 0.0, 0.0, 1.0
        for other in self.karts:
            if other.agent_id == agent_id or not other.alive:
                continue
            dx = (other.x - ego.x) * inv_w
            dy = (other.y - ego.y) * inv_h
            d = math.hypot(dx, dy)
            if d < opp_dist:
                opp_dist, opp_dx, opp_dy = d, dx, dy

        # Nearest active pickup
        pk_dx, pk_dy, pk_dist = 0.0, 0.0, 1.0
        for p in self.pickups:
            if not p.active:
                continue
            dx = (p.x - ego.x) * inv_w
            dy = (p.y - ego.y) * inv_h
            d = math.hypot(dx, dy)
            if d < pk_dist:
                pk_dist, pk_dx, pk_dy = d, dx, dy

        return np.array(
            [
                ego.x * inv_w,
                ego.y * inv_h,
                ego.vx / self.max_speed,
                ego.vy / self.max_speed,
                math.cos(ego.heading),
                math.sin(ego.heading),
                ego.hp / ego.max_hp,
                ego.ammo / 6.0,
                1.0 if ego.alive else 0.0,
                opp_dx,
                opp_dy,
                opp_dist,
                pk_dx,
                pk_dy,
                pk_dist,
                self.step_count / max(1, self.max_steps),
            ],
            dtype=np.float32,
        )

    def get_metrics(self) -> Dict[str, object]:
        return {
            "step": self.step_count,
            "karts": [
                {
                    "agent_id": k.agent_id,
                    "score": k.score,
                    "eliminations": k.eliminations,
                    "deaths": k.deaths,
                    "hits": k.hits,
                    "pickups": k.pickups_collected,
                    "collisions": k.collisions,
                    "hp": k.hp,
                }
                for k in self.karts
            ],
        }


import math
from typing import Optional

import numpy as np



def _steer_toward(obs: np.ndarray, dx: float, dy: float) -> int:
    """Return steer command (0=left, 1=straight, 2=right) to face (dx, dy)."""
    cos_h, sin_h = float(obs[4]), float(obs[5])
    heading = math.atan2(sin_h, cos_h)
    target = math.atan2(dy, dx)
    diff = (target - heading + math.pi) % (2.0 * math.pi) - math.pi
    if diff > 0.18:
        return 2  # right (positive angle in screen coords)
    if diff < -0.18:
        return 0  # left
    return 1  # straight


class BaseBot:
    name: str = "BaseBot"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        raise NotImplementedError


class RandomBot(BaseBot):
    name = "RandomBot"

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(0, ACTION_SPACE_SIZE))


class WanderBot(BaseBot):
    name = "WanderBot"

    def act(self, obs: np.ndarray) -> int:
        x, y = float(obs[0]), float(obs[1])
        # Steer away from walls toward center if near edge
        if x < 0.15 or x > 0.85 or y < 0.15 or y > 0.85:
            steer = _steer_toward(obs, 0.5 - x, 0.5 - y)
        else:
            steer = int(self.rng.choice([0, 1, 1, 1, 2]))
        return encode_action(steer, throttle=2, fire=0)


class CollectorBot(BaseBot):
    name = "CollectorBot"

    def act(self, obs: np.ndarray) -> int:
        pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])
        if pk_dist < 0.99:
            steer = _steer_toward(obs, pk_dx, pk_dy)
        else:
            steer = _steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1]))
        return encode_action(steer, throttle=2, fire=0)


class AggressiveBot(BaseBot):
    name = "AggressiveBot"

    def act(self, obs: np.ndarray) -> int:
        opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
        ammo = float(obs[7])
        if opp_dist < 0.99:
            steer = _steer_toward(obs, opp_dx, opp_dy)
            fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < 0.55) else 0
            return encode_action(steer, throttle=2, fire=fire)
        return encode_action(1, throttle=2, fire=0)


class ExpertBot(BaseBot):
    name = "ExpertBot"

    def act(self, obs: np.ndarray) -> int:
        hp, ammo = float(obs[6]), float(obs[7])
        opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
        pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])

        # Prioritize pickup when low on ammo or HP
        if (ammo < 0.18 or hp < 0.45) and pk_dist < 0.9:
            steer = _steer_toward(obs, pk_dx, pk_dy)
            return encode_action(steer, throttle=2, fire=0)

        # Otherwise engage nearest opponent
        if opp_dist < 0.99:
            steer = _steer_toward(obs, opp_dx, opp_dy)
            fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < 0.6) else 0
            throttle = 2 if opp_dist > 0.18 else 1
            return encode_action(steer, throttle=throttle, fire=fire)

        return encode_action(_steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1])), 2, 0)


from dataclasses import dataclass
from typing import Optional

VALID_SKILLS = ("EXPLORE", "COLLECT", "CHASE", "ATTACK", "EVADE", "RECOVER", "REPOSITION")


@dataclass
class TacticalInstruction:
    """Validated schema for KART-TACTIC strategic instructions (Phase 5)."""

    objective: str
    skill: str
    target_id: Optional[str] = None
    risk_tolerance: float = 0.5
    duration_ms: int = 1500
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.skill not in VALID_SKILLS:
            raise ValueError(f"Invalid skill {self.skill!r}; must be one of {VALID_SKILLS}")
        self.risk_tolerance = max(0.0, min(1.0, float(self.risk_tolerance)))
        self.confidence = max(0.0, min(1.0, float(self.confidence)))


def rule_based_tactical_planner(obs) -> TacticalInstruction:
    """Fast non-LLM fallback planner emitting validated TacticalInstruction."""
    hp, ammo = float(obs[6]), float(obs[7])
    opp_dist, pk_dist = float(obs[11]), float(obs[14])

    if hp < 0.35:
        return TacticalInstruction("survive", "EVADE", risk_tolerance=0.2, confidence=0.9)
    if ammo < 0.18 and pk_dist < 0.9:
        return TacticalInstruction("collect_resource", "COLLECT", target_id="nearest_pickup", risk_tolerance=0.3, confidence=0.85)
    if opp_dist < 0.55 and ammo > 0.0:
        return TacticalInstruction("engage_opponent", "ATTACK", target_id="nearest_opponent", risk_tolerance=0.7, confidence=0.8)
    return TacticalInstruction("pursue_opponent", "CHASE", target_id="nearest_opponent", risk_tolerance=0.5, confidence=0.7)


SYSTEM_PROMPT = (
    "You are KART-9000, an autonomous kart-combat agent. "
    "Arena is 100x100. Weapons fire straight ahead along your heading. "
    "Pickups restore HP (+20) and ammo (+2). Eliminating an opponent gives +10 reward; "
    "hitting gives +1; wall/obstacle collision gives -0.02; dying gives -5. "
    "Decision rules:\n"
    "- If ammo == 0 -> COLLECT\n"
    "- If hp <= 35% -> EVADE or COLLECT\n"
    "- If ammo >= 1 and opponent dist <= 35 -> ATTACK\n"
    "- If opponent dist > 35 and ammo >= 1 -> CHASE\n"
    "Examples:\n"
    'State: hp=25% ammo=2 opp_dist=30 pk_dist=10 -> {"skill":"EVADE","reason":"low hp"}\n'
    'State: hp=85% ammo=0 opp_dist=20 pk_dist=12 -> {"skill":"COLLECT","reason":"no ammo"}\n'
    'State: hp=90% ammo=3 opp_dist=15 pk_dist=45 -> {"skill":"ATTACK","reason":"ammo and close"}\n'
    'State: hp=95% ammo=3 opp_dist=80 pk_dist=70 -> {"skill":"CHASE","reason":"far target"}\n'
    "Reply with valid JSON only."
)

PROBE_CASES = [
    {"id": "low_hp_pickup", "state": "pos=(50,50) hp=20% ammo=3 nearest_opponent=(dx=40,dy=0,dist=40) nearest_pickup=(dx=8,dy=0,dist=8)", "expected_skills": ["EVADE", "COLLECT"]},
    {"id": "empty_ammo", "state": "pos=(30,30) hp=90% ammo=0 nearest_opponent=(dx=20,dy=0,dist=20) nearest_pickup=(dx=10,dy=5,dist=11)", "expected_skills": ["COLLECT"]},
    {"id": "clear_shot", "state": "pos=(50,50) hp=100% ammo=4 nearest_opponent=(dx=18,dy=0,dist=18) nearest_pickup=(dx=-40,dy=0,dist=40)", "expected_skills": ["ATTACK", "CHASE"]},
    {"id": "distant_opponent", "state": "pos=(10,10) hp=100% ammo=2 nearest_opponent=(dx=70,dy=70,dist=99) nearest_pickup=(dx=60,dy=60,dist=85)", "expected_skills": ["CHASE", "EXPLORE", "COLLECT"]},
]


def obs_to_prompt(obs, memory: List[str] | None = None) -> str:
    hp, ammo = float(obs[6]), float(obs[7])
    opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
    pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])
    lines = [
        f"pos=({obs[0]*100:.1f},{obs[1]*100:.1f}) hp={hp*100:.0f}% ammo={round(ammo*6)}",
        f"nearest_opponent=(dx={opp_dx*100:.1f}, dy={opp_dy*100:.1f}, dist={opp_dist*100:.1f})",
        f"nearest_pickup=(dx={pk_dx*100:.1f}, dy={pk_dy*100:.1f}, dist={pk_dist*100:.1f})",
        f"available_skills={list(VALID_SKILLS)}",
    ]
    if memory:
        lines.append("recent_events=" + " | ".join(memory[-4:]))
    lines.append('Respond JSON: {"skill": "<SKILL>", "reason": "<short>"}')
    return "\n".join(lines)


def extract_json_skill(raw: str) -> tuple[str, bool]:
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            skill = str(obj.get("skill", "")).upper().strip()
            if skill in VALID_SKILLS:
                return skill, True
        except Exception:
            pass
    for sk in VALID_SKILLS:
        if sk in text.upper():
            return sk, False
    return "ATTACK", False


@torch.no_grad()
def gen_skill(tok, model, user_prompt: str, max_new_tokens: int = 40) -> tuple[str, float]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    ms = (time.perf_counter() - t0) * 1000.0
    raw = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return raw, ms


def run_model(model_id: str, games: int = 4, max_steps: int = 120, replan_every: int = 15) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\n[LIVE-LLM] Loading {model_id} ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    load_kw = dict(torch_dtype=dtype, device_map="auto")
    quant_mode = str(dtype)
    if "7B" in model_id:
        try:
            from transformers import BitsAndBytesConfig
            load_kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype), device_map="auto")
            quant_mode = "nf4_4bit"
        except Exception as e:
            print(f"  (bitsandbytes unavailable, using {dtype}: {e})")
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    model.eval()

    probe_passed = probe_json = 0
    probe_lats = []
    probe_traces = []
    for case in PROBE_CASES:
        p = f"{case['state']}\navailable_skills={list(VALID_SKILLS)}\nRespond JSON only: {{\"skill\": \"<SKILL>\", \"reason\": \"<short>\"}}"
        raw, ms = gen_skill(tok, model, p)
        skill, jok = extract_json_skill(raw)
        ok = skill in case["expected_skills"]
        probe_passed += int(ok)
        probe_json += int(jok)
        probe_lats.append(ms)
        probe_traces.append({"id": case["id"], "got": skill, "expected": case["expected_skills"], "json_ok": jok, "ok": ok, "ms": round(ms, 1), "raw": raw[:180]})
        print(f"  PROBE {case['id']:18s} -> {skill:8s} json={jok} ok={ok} ({ms:.0f}ms)")

    controllers = {
        "COLLECT": CollectorBot(seed=1),
        "ATTACK": ExpertBot(seed=2),
        "CHASE": AggressiveBot(seed=3),
        "EVADE": WanderBot(seed=4),
        "EXPLORE": WanderBot(seed=5),
        "RECOVER": WanderBot(seed=6),
        "REPOSITION": CollectorBot(seed=7),
    }
    arch_results = {}
    for arch in ("hierarchical_skill", "reflexion_memory"):
        wins = elims = hits = calls = json_ok_cnt = 0
        total_r = 0.0
        lats = []
        for g in range(games):
            env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=800 + g)
            obs = env.reset(seed=800 + g)
            opp = RandomBot(seed=99 + g)
            mem: List[str] = []
            cur_skill = "ATTACK"
            ep_r = [0.0, 0.0]
            for step in range(max_steps):
                if step % replan_every == 0:
                    raw, ms = gen_skill(tok, model, obs_to_prompt(obs[0], mem if arch == "reflexion_memory" else None))
                    cur_skill, jok = extract_json_skill(raw)
                    json_ok_cnt += int(jok)
                    lats.append(ms)
                    calls += 1
                a0 = controllers[cur_skill].act(obs[0])
                a1 = opp.act(obs[1])
                obs, r, d, _ = env.step({0: a0, 1: a1})
                ep_r[0] += r[0]; ep_r[1] += r[1]
                if r[0] >= 10.0:
                    mem.append("elim:+10")
                elif r[0] >= 1.0:
                    mem.append("hit:+1")
                elif float(obs[0][6]) < 0.4:
                    mem.append("low_hp")
                if all(d.values()):
                    break
            total_r += ep_r[0]
            wins += int(ep_r[0] > ep_r[1])
            elims += env.karts[0].eliminations
            hits += env.karts[0].hits
        arch_results[arch] = {
            "games": games,
            "win_rate": round(wins / games, 3),
            "avg_reward": round(total_r / games, 3),
            "elims": elims,
            "hits": hits,
            "llm_calls": calls,
            "json_valid_rate": round(json_ok_cnt / max(1, calls), 3),
            "avg_latency_ms": round(float(np.mean(lats)), 1) if lats else 0.0,
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 1) if lats else 0.0,
        }
        print(f"  PLAY {arch:20s}: WR={wins/games*100:.0f}% rew={total_r/games:+.2f} E={elims} H={hits} lat={arch_results[arch]['avg_latency_ms']}ms json={arch_results[arch]['json_valid_rate']*100:.0f}%")

    del model, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_id,
        "quant_mode": quant_mode,
        "probe_passed": probe_passed,
        "probe_total": len(PROBE_CASES),
        "probe_json_valid": probe_json,
        "probe_avg_ms": round(float(np.mean(probe_lats)), 1),
        "probe_traces": probe_traces,
        "architectures": arch_results,
    }


def main() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate", "bitsandbytes"], check=False)
    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("experiments")
    models = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
    results = []
    for mid in models:
        try:
            results.append(run_model(mid, games=4, max_steps=120, replan_every=15))
        except Exception as exc:
            print(f"[ERROR] {mid}: {exc}")
            results.append({"model": mid, "error": str(exc)})
    out_path = out_dir / "live_qwen_agents_eval.json"
    out_path.write_text(json.dumps({"gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "results": results}, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
