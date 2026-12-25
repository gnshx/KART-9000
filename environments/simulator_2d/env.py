from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .types import KartState, Obstacle, Pickup, Projectile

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
