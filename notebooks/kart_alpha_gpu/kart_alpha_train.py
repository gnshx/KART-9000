"""Self-contained KART-ALPHA self-play trainer for Kaggle GPU / TPU."""
import json
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

# Device detection (CUDA GPU / TPU XLA / CPU)
DEVICE = "cpu"
try:
    import torch
    if torch.cuda.is_available():
        DEVICE = f"cuda ({torch.cuda.get_device_name(0)})"
except Exception:
    pass
if DEVICE == "cpu":
    try:
        import torch_xla.core.xla_model as xm
        _ = xm.xla_device()
        DEVICE = "tpu (XLA)"
    except Exception:
        pass

print(f"[KART-ALPHA] Running on device: {DEVICE}")

ACTION_SPACE_SIZE = 18


def decode_action(action: int) -> Tuple[int, int, int]:
    action = int(action) % ACTION_SPACE_SIZE
    return (action // 2) // 3, (action // 2) % 3, action % 2


@dataclass
class Kart:
    agent_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    heading: float = 0.0
    hp: int = 100
    ammo: int = 3
    score: int = 0
    cooldown: float = 0.0
    alive: bool = True
    respawn: float = 0.0


class FastArena:
    def __init__(self, num_agents: int = 2, max_steps: int = 120, seed: int = 42):
        self.num_agents = num_agents
        self.max_steps = max_steps
        self.w = self.h = 100.0
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.karts: List[Kart] = []
        self.projectiles: List[List[float]] = []
        self.reset(seed)

    def reset(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.projectiles = []
        self.karts = [
            Kart(0, 20.0, 50.0, heading=0.0),
            Kart(1, 80.0, 50.0, heading=math.pi),
        ][: self.num_agents]

    def clone(self) -> "FastArena":
        c = FastArena.__new__(FastArena)
        c.num_agents, c.max_steps, c.w, c.h = self.num_agents, self.max_steps, self.w, self.h
        c.rng = np.random.default_rng()
        c.rng.bit_generator.state = self.rng.bit_generator.state
        c.step_count = self.step_count
        c.karts = [Kart(**k.__dict__) for k in self.karts]
        c.projectiles = [p[:] for p in self.projectiles]
        return c

    def observe(self, aid: int) -> np.ndarray:
        ego = self.karts[aid]
        opp = self.karts[1 - aid] if self.num_agents > 1 else ego
        dx, dy = (opp.x - ego.x) / self.w, (opp.y - ego.y) / self.h
        return np.array([
            ego.x / self.w, ego.y / self.h, ego.vx / 24.0, ego.vy / 24.0,
            math.cos(ego.heading), math.sin(ego.heading), ego.hp / 100.0, ego.ammo / 6.0,
            dx, dy, math.hypot(dx, dy), self.step_count / max(1, self.max_steps),
        ], dtype=np.float32)

    def step(self, actions: Dict[int, int]):
        rewards = {k.agent_id: 0.0 for k in self.karts}
        dt = 1.0 / 60.0
        for _ in range(4):
            for k in self.karts:
                if not k.alive:
                    k.respawn -= dt
                    if k.respawn <= 0:
                        k.alive, k.hp, k.ammo = True, 100, 3
                        k.x = float(self.rng.uniform(15, 85))
                        k.y = float(self.rng.uniform(15, 85))
                    continue
                if k.cooldown > 0:
                    k.cooldown -= dt
                st, th, fire = decode_action(actions.get(k.agent_id, 2))
                k.heading += (st - 1) * 2.8 * dt
                c, s = math.cos(k.heading), math.sin(k.heading)
                if th == 2:
                    k.vx += c * 36.0 * dt
                    k.vy += s * 36.0 * dt
                elif th == 0:
                    k.vx -= c * 20.0 * dt
                    k.vy -= s * 20.0 * dt
                k.vx *= 0.94
                k.vy *= 0.94
                k.x = min(max(k.x + k.vx * dt, 2.5), self.w - 2.5)
                k.y = min(max(k.y + k.vy * dt, 2.5), self.h - 2.5)
                if fire == 1 and k.ammo > 0 and k.cooldown <= 0:
                    k.ammo -= 1
                    k.cooldown = 0.45
                    self.projectiles.append([k.agent_id, k.x + c * 4, k.y + s * 4, c * 55, s * 55, 2.0])
            nxt = []
            for p in self.projectiles:
                p[1] += p[3] * dt
                p[2] += p[4] * dt
                p[5] -= dt
                if p[5] <= 0 or not (0 <= p[1] <= self.w and 0 <= p[2] <= self.h):
                    continue
                hit = False
                for k in self.karts:
                    if k.alive and k.agent_id != int(p[0]) and math.hypot(p[1] - k.x, p[2] - k.y) < 3.5:
                        k.hp -= 35
                        rewards[int(p[0])] += 1.0
                        if k.hp <= 0:
                            k.alive, k.respawn = False, 2.0
                            self.karts[int(p[0])].score += 1
                            rewards[int(p[0])] += 10.0
                            rewards[k.agent_id] -= 5.0
                        hit = True
                        break
                if not hit:
                    nxt.append(p)
            self.projectiles = nxt
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return rewards, done


def main():
    rng = np.random.default_rng(42)
    W1 = rng.normal(0, 0.2, (12, 64)).astype(np.float32)
    b1 = np.zeros(64, dtype=np.float32)
    Wp = rng.normal(0, 0.2, (64, ACTION_SPACE_SIZE)).astype(np.float32)
    bp = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
    Wv = rng.normal(0, 0.2, (64, 1)).astype(np.float32)
    bv = np.zeros(1, dtype=np.float32)

    def predict(obs):
        h = np.tanh(obs @ W1 + b1)
        lg = h @ Wp + bp
        lg -= np.max(lg)
        e = np.exp(lg)
        return e / np.sum(e), float(np.tanh((h @ Wv + bv)[0]))

    def train(obs, pi, tv, lr=0.005):
        nonlocal W1, b1, Wp, bp, Wv, bv
        h = np.tanh(obs @ W1 + b1)
        lg = h @ Wp + bp
        lg -= np.max(lg)
        p = np.exp(lg) / np.sum(np.exp(lg))
        v = float(np.tanh((h @ Wv + bv)[0]))
        d_lg = p - pi
        d_v = 2.0 * (v - tv) * (1.0 - v * v)
        d_h = d_lg @ Wp.T + d_v * Wv[:, 0]
        d_z = d_h * (1.0 - h * h)
        Wp -= lr * np.outer(h, d_lg)
        bp -= lr * d_lg
        Wv -= lr * np.outer(h, [d_v])
        bv -= lr * np.array([d_v], dtype=np.float32)
        W1 -= lr * np.outer(obs, d_z)
        b1 -= lr * d_z
        return float(-np.sum(pi * np.log(p + 1e-8))), float((v - tv) ** 2)

    games = 1000
    t0 = time.perf_counter()
    results = []
    for g in range(games):
        env = FastArena(num_agents=2, max_steps=120, seed=42 + g)
        traj = []
        ep_r = {0: 0.0, 1: 0.0}
        while True:
            acts = {}
            for aid in (0, 1):
                obs = env.observe(aid)
                probs, _ = predict(obs)
                a = int(rng.choice(ACTION_SPACE_SIZE, p=probs))
                pi = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
                pi[a] = 1.0
                acts[aid] = a
                traj.append((obs, pi, aid))
            r, done = env.step(acts)
            ep_r[0] += r[0]
            ep_r[1] += r[1]
            if done:
                break
        pl, vl = [], []
        for obs, pi, aid in traj:
            p_l, v_l = train(obs, pi, math.tanh(ep_r[aid] * 0.1))
            pl.append(p_l)
            vl.append(v_l)
        results.append({
            "game": g + 1,
            "policy_loss": round(float(np.mean(pl)), 4),
            "value_loss": round(float(np.mean(vl)), 4),
            "r0": round(ep_r[0], 2),
            "r1": round(ep_r[1], 2),
        })
        if (g + 1) % 5 == 0:
            print(f"[KART-ALPHA] Game {g+1}/{games} | p_loss={results[-1]['policy_loss']} | v_loss={results[-1]['value_loss']}")

    summary = {"device": DEVICE, "games": games, "elapsed_s": round(time.perf_counter() - t0, 2), "results": results}
    with open("kart_alpha_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[KART-ALPHA] Done in {summary['elapsed_s']}s. Saved kart_alpha_metrics.json")


if __name__ == "__main__":
    main()
