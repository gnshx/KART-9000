"""Self-contained PyTorch CUDA AlphaZero-style self-play kernel for Kaggle GPU (nahiwin).

Trains a Policy+Value MLP (hidden=256) with AdamW and optional AMP mixed precision
across 500 self-play / league games in an embedded 2D KartArena environment.
Saves:
  - kart_alpha_torch.pt
  - kart_alpha_torch_metrics.json
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_SPACE_SIZE = 18
OBS_DIM = 16


def encode_action(steer: int, throttle: int, fire: int) -> int:
    return (steer * 3 + throttle) * 2 + fire


def decode_action(action: int) -> Tuple[int, int, int]:
    action = int(action) % ACTION_SPACE_SIZE
    fire = action % 2
    rem = action // 2
    throttle = rem % 3
    steer = rem // 3
    return steer, throttle, fire


def _steer_toward(obs: np.ndarray, dx: float, dy: float) -> int:
    heading = math.atan2(float(obs[5]), float(obs[4]))
    target = math.atan2(dy, dx)
    diff = (target - heading + math.pi) % (2.0 * math.pi) - math.pi
    if diff > 0.18:
        return 2
    if diff < -0.18:
        return 0
    return 1


@dataclass
class KartState:
    agent_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    heading: float = 0.0
    hp: float = 100.0
    max_hp: float = 100.0
    ammo: int = 3
    alive: bool = True
    fire_cooldown: float = 0.0
    respawn_timer: float = 0.0
    eliminations: int = 0
    hits: int = 0
    pickups_collected: int = 0


@dataclass
class Obstacle:
    x: float
    y: float
    radius: float


@dataclass
class Pickup:
    x: float
    y: float
    radius: float = 2.2
    active: bool = True
    respawn_timer: float = 0.0


@dataclass
class Projectile:
    owner_id: int
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.8
    damage: float = 34.0
    ttl: float = 1.6


class KartArena:
    """Self-contained deterministic 2D kart-combat arena."""

    def __init__(self, num_agents: int = 2, max_steps: int = 180, seed: int = 42) -> None:
        self.num_agents = num_agents
        self.arena_width = 100.0
        self.arena_height = 100.0
        self.dt = 1.0 / 60.0
        self.substeps = 4
        self.max_steps = max_steps
        self.kart_radius = 2.5
        self.max_speed = 24.0
        self.accel = 36.0
        self.reverse_accel = 20.0
        self.drag = 0.94
        self.turn_rate = 2.8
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
        self.reset(seed)

    def reset(self, seed: int) -> Dict[int, np.ndarray]:
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.projectiles = []
        self.obstacles = [
            Obstacle(
                float(self.rng.uniform(18.0, self.arena_width - 18.0)),
                float(self.rng.uniform(18.0, self.arena_height - 18.0)),
                float(self.rng.uniform(3.5, 6.0)),
            )
            for _ in range(6)
        ]
        self.pickups = [
            Pickup(
                float(self.rng.uniform(10.0, self.arena_width - 10.0)),
                float(self.rng.uniform(10.0, self.arena_height - 10.0)),
            )
            for _ in range(6)
        ]
        cx, cy = self.arena_width * 0.5, self.arena_height * 0.5
        spawn_r = min(self.arena_width, self.arena_height) * 0.36
        self.karts = []
        for i in range(self.num_agents):
            ang = (2.0 * math.pi * i) / max(1, self.num_agents)
            self.karts.append(
                KartState(
                    agent_id=i,
                    x=cx + spawn_r * math.cos(ang),
                    y=cy + spawn_r * math.sin(ang),
                    heading=ang + math.pi,
                )
            )
        return {k.agent_id: self.observe(k.agent_id) for k in self.karts}

    def step(self, actions: Dict[int, int]) -> Tuple[Dict[int, np.ndarray], Dict[int, float], bool]:
        rewards = {k.agent_id: 0.0 for k in self.karts}
        decoded = {k.agent_id: decode_action(actions.get(k.agent_id, 2)) for k in self.karts}
        for _ in range(self.substeps):
            self._substep(decoded, rewards)
        self.step_count += 1
        done = self.step_count >= self.max_steps
        obs = {k.agent_id: self.observe(k.agent_id) for k in self.karts}
        return obs, rewards, done

    def _substep(self, decoded: Dict[int, Tuple[int, int, int]], rewards: Dict[int, float]) -> None:
        dt = self.dt
        for k in self.karts:
            if not k.alive:
                k.respawn_timer -= dt
                if k.respawn_timer <= 0.0:
                    k.x = float(self.rng.uniform(10.0, self.arena_width - 10.0))
                    k.y = float(self.rng.uniform(10.0, self.arena_height - 10.0))
                    k.vx = k.vy = 0.0
                    k.heading = float(self.rng.uniform(-math.pi, math.pi))
                    k.hp = k.max_hp
                    k.ammo = 3
                    k.alive = True
                continue
            if k.fire_cooldown > 0.0:
                k.fire_cooldown -= dt
            steer, throttle, fire = decoded[k.agent_id]
            k.heading += (steer - 1) * self.turn_rate * dt
            ch, sh = math.cos(k.heading), math.sin(k.heading)
            if throttle == 2:
                k.vx += ch * self.accel * dt
                k.vy += sh * self.accel * dt
            elif throttle == 0:
                k.vx -= ch * self.reverse_accel * dt
                k.vy -= sh * self.reverse_accel * dt
            k.vx *= self.drag ** (dt * 60.0)
            k.vy *= self.drag ** (dt * 60.0)
            spd = math.hypot(k.vx, k.vy)
            if spd > self.max_speed:
                s = self.max_speed / spd
                k.vx *= s
                k.vy *= s
            k.x += k.vx * dt
            k.y += k.vy * dt

            r = self.kart_radius
            hit_wall = False
            if k.x < r:
                k.x, k.vx, hit_wall = r, k.vx * -0.4, True
            elif k.x > self.arena_width - r:
                k.x, k.vx, hit_wall = self.arena_width - r, k.vx * -0.4, True
            if k.y < r:
                k.y, k.vy, hit_wall = r, k.vy * -0.4, True
            elif k.y > self.arena_height - r:
                k.y, k.vy, hit_wall = self.arena_height - r, k.vy * -0.4, True
            if hit_wall:
                rewards[k.agent_id] -= 0.02

            for o in self.obstacles:
                dx, dy = k.x - o.x, k.y - o.y
                d = math.hypot(dx, dy)
                md = r + o.radius
                if 1e-6 < d < md:
                    k.x, k.y = o.x + dx / d * md, o.y + dy / d * md
                    k.vx *= 0.3
                    k.vy *= 0.3
                    rewards[k.agent_id] -= 0.02

            if fire == 1 and k.ammo > 0 and k.fire_cooldown <= 0.0:
                k.ammo -= 1
                k.fire_cooldown = self.fire_cooldown_time
                self.projectiles.append(
                    Projectile(
                        owner_id=k.agent_id,
                        x=k.x + ch * (r + 1.5),
                        y=k.y + sh * (r + 1.5),
                        vx=ch * self.projectile_speed,
                        vy=sh * self.projectile_speed,
                    )
                )

        for p in self.pickups:
            if not p.active:
                p.respawn_timer -= dt
                if p.respawn_timer <= 0.0:
                    p.active = True
                continue
            for k in self.karts:
                if k.alive and math.hypot(k.x - p.x, k.y - p.y) < self.kart_radius + p.radius:
                    p.active = False
                    p.respawn_timer = self.pickup_respawn_time
                    k.ammo = min(6, k.ammo + 2)
                    k.hp = min(k.max_hp, k.hp + 20.0)
                    k.pickups_collected += 1
                    rewards[k.agent_id] += 0.2
                    break

        alive_p: List[Projectile] = []
        for pr in self.projectiles:
            pr.x += pr.vx * dt
            pr.y += pr.vy * dt
            pr.ttl -= dt
            if pr.ttl <= 0 or pr.x < 0 or pr.x > self.arena_width or pr.y < 0 or pr.y > self.arena_height:
                continue
            if any(math.hypot(pr.x - o.x, pr.y - o.y) < pr.radius + o.radius for o in self.obstacles):
                continue
            hit = False
            for k in self.karts:
                if k.alive and k.agent_id != pr.owner_id and math.hypot(pr.x - k.x, pr.y - k.y) < pr.radius + self.kart_radius:
                    k.hp -= pr.damage
                    owner = self.karts[pr.owner_id]
                    owner.hits += 1
                    rewards[owner.agent_id] += 1.0
                    if k.hp <= 0:
                        k.alive = False
                        k.respawn_timer = self.respawn_time
                        owner.eliminations += 1
                        rewards[owner.agent_id] += 10.0
                        rewards[k.agent_id] -= 5.0
                    hit = True
                    break
            if not hit:
                alive_p.append(pr)
        self.projectiles = alive_p

    def observe(self, agent_id: int) -> np.ndarray:
        ego = self.karts[agent_id]
        inv_w, inv_h = 1.0 / self.arena_width, 1.0 / self.arena_height
        opp_dx, opp_dy, opp_dist = 0.0, 0.0, 1.0
        for other in self.karts:
            if other.agent_id != agent_id and other.alive:
                dx, dy = (other.x - ego.x) * inv_w, (other.y - ego.y) * inv_h
                d = math.hypot(dx, dy)
                if d < opp_dist:
                    opp_dx, opp_dy, opp_dist = dx, dy, d
        pk_dx, pk_dy, pk_dist = 0.0, 0.0, 1.0
        for p in self.pickups:
            if p.active:
                dx, dy = (p.x - ego.x) * inv_w, (p.y - ego.y) * inv_h
                d = math.hypot(dx, dy)
                if d < pk_dist:
                    pk_dx, pk_dy, pk_dist = dx, dy, d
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


def expert_action(obs: np.ndarray) -> int:
    hp, ammo = float(obs[6]), float(obs[7])
    opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
    pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])
    if (ammo < 0.18 or hp < 0.45) and pk_dist < 0.9:
        return encode_action(_steer_toward(obs, pk_dx, pk_dy), throttle=2, fire=0)
    if opp_dist < 0.99:
        steer = _steer_toward(obs, opp_dx, opp_dy)
        fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < 0.6) else 0
        return encode_action(steer, throttle=2 if opp_dist > 0.18 else 1, fire=fire)
    return encode_action(_steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1])), 2, 0)


def guided_action(obs: np.ndarray) -> int:
    hp, ammo = float(obs[6]), float(obs[7])
    opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
    pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])
    if ((ammo < 0.7 and pk_dist < 0.25) or hp < 0.45 or ammo < 0.18) and pk_dist < 0.9:
        return encode_action(_steer_toward(obs, pk_dx, pk_dy), throttle=2, fire=0)
    if opp_dist < 0.99:
        steer = _steer_toward(obs, opp_dx, opp_dy)
        fire = 1 if (steer == 1 and ammo > 0.0 and opp_dist < 0.45) else 0
        return encode_action(steer, throttle=2 if opp_dist > 0.14 else 1, fire=fire)
    return encode_action(_steer_toward(obs, 0.5 - float(obs[0]), 0.5 - float(obs[1])), 2, 0)


class AlphaPolicyValueNet(nn.Module):
    """Policy+Value MLP with hidden size 256."""

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_SPACE_SIZE, hidden: int = 256) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.policy_head = nn.Linear(hidden, action_dim)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        logits = self.policy_head(h)
        value = torch.tanh(self.value_head(h)).squeeze(-1)
        return logits, value


def train(num_games: int = 5000, max_steps: int = 180, seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"KART-ALPHA PyTorch GPU | device={device} | games={num_games} | amp={use_cuda}")

    model = AlphaPolicyValueNet(OBS_DIM, ACTION_SPACE_SIZE, hidden=256).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda) if hasattr(torch, "amp") else None

    t0 = time.perf_counter()
    metrics: List[Dict[str, float]] = []
    wins_recent = 0

    for g in range(1, num_games + 1):
        env = KartArena(num_agents=2, max_steps=max_steps, seed=seed + g)
        obs = env.reset(seed + g)
        mode = g % 4  # 0: self-play, 1: expert, 2: guided, 3: random

        obs_buf: List[np.ndarray] = []
        act_buf: List[int] = []
        rew_0 = 0.0
        rew_1 = 0.0

        model.eval()
        with torch.no_grad():
            for _ in range(max_steps):
                x0 = torch.from_numpy(obs[0]).unsqueeze(0).to(device)
                logits0, _ = model(x0)
                probs0 = F.softmax(logits0, dim=-1).squeeze(0).cpu().numpy()
                eps = max(0.05, 0.30 * (1.0 - g / num_games))
                if rng.random() < eps:
                    a0 = int(rng.choice(ACTION_SPACE_SIZE, p=probs0))
                else:
                    a0 = int(np.argmax(probs0))

                if mode == 0:
                    x1 = torch.from_numpy(obs[1]).unsqueeze(0).to(device)
                    logits1, _ = model(x1)
                    probs1 = F.softmax(logits1, dim=-1).squeeze(0).cpu().numpy()
                    a1 = int(rng.choice(ACTION_SPACE_SIZE, p=probs1))
                elif mode == 1:
                    a1 = expert_action(obs[1])
                elif mode == 2:
                    a1 = guided_action(obs[1])
                else:
                    a1 = int(rng.integers(0, ACTION_SPACE_SIZE))

                obs_buf.append(obs[0].copy())
                act_buf.append(a0)
                obs, r, done = env.step({0: a0, 1: a1})
                rew_0 += r[0]
                rew_1 += r[1]
                if done:
                    break

        won = rew_0 > rew_1
        if won:
            wins_recent += 1

        # Build targets: reinforce winning trajectory; otherwise distill guided/expert teacher
        targets_a = np.array(
            act_buf if won else [guided_action(o) if (g % 2 == 0) else expert_action(o) for o in obs_buf],
            dtype=np.int64,
        )
        target_v = math.tanh(rew_0 * 0.1)

        bx = torch.from_numpy(np.stack(obs_buf)).to(device)
        ba = torch.from_numpy(targets_a).to(device)
        bv = torch.full((len(obs_buf),), target_v, dtype=torch.float32, device=device)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        if use_cuda and scaler is not None:
            with torch.amp.autocast("cuda"):
                logits, values = model(bx)
                p_loss = F.cross_entropy(logits, ba)
                v_loss = F.mse_loss(values, bv)
                loss = p_loss + 0.5 * v_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, values = model(bx)
            p_loss = F.cross_entropy(logits, ba)
            v_loss = F.mse_loss(values, bv)
            loss = p_loss + 0.5 * v_loss
            loss.backward()
            optimizer.step()

        if g % 25 == 0 or g == 1 or g == num_games:
            win_rate = wins_recent / 25.0 if g % 25 == 0 else float(won)
            if g % 25 == 0:
                wins_recent = 0
            rec = {
                "game": g,
                "mode": mode,
                "policy_loss": round(float(p_loss.item()), 4),
                "value_loss": round(float(v_loss.item()), 4),
                "reward_p0": round(float(rew_0), 3),
                "win_rate_25": round(float(win_rate), 3),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            metrics.append(rec)
            print(
                f"Game {g:3d}/{num_games} | p_loss={rec['policy_loss']:.4f} "
                f"v_loss={rec['value_loss']:.4f} | r0={rec['reward_p0']:.2f} "
                f"| wr={rec['win_rate_25']:.2f} | {rec['elapsed_sec']:.1f}s"
            )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "obs_dim": OBS_DIM,
            "action_dim": ACTION_SPACE_SIZE,
            "hidden": 256,
            "num_games": num_games,
        },
        Path("kart_alpha_torch.pt"),
    )
    out = {
        "device": str(device),
        "amp_enabled": use_cuda,
        "num_games": num_games,
        "hidden": 256,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "checkpoints": metrics,
    }
    Path("kart_alpha_torch_metrics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved kart_alpha_torch.pt and kart_alpha_torch_metrics.json")


if __name__ == "__main__":
    train(num_games=500, max_steps=180, seed=42)
