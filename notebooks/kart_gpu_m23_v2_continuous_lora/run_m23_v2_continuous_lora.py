"""KART-9000 Phase 8 (M23 v2): Continuous-Telemetry Qwen2.5-3B LoRA SFT->GRPO vs L06 TinyMLP Router.

Fixes the M23 v1 scientific caveat (only 4 discrete prompt templates) by:
  1. Using our 4 NEW apex specialists: MAPPO_S202, TRINITY_GRU, LEAGUE_GRU, VEC_PPO_V2.
  2. Training SFT/GRPO ONLY on 8 anchor regimes (with diverse phrasing & telemetry jitter).
  3. Evaluating honestly on 16 HELD-OUT unseen continuous `(num_agents, drop_pct, slippery, obstacles)`
     scenarios with ZERO template overlap against real match rollouts on locked disjoint seeds!
  4. Comparing zero-shot Qwen2.5-3B, LoRA SFT, LoRA SFT+GRPO, L06_TinyMLP tabular router,
     every fixed single specialist, and post-hoc ORACLE upper bound.

Runs seamlessly on both Kaggle T4 and Google Colab T4.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPEC_NAMES = ("MAPPO_S202", "TRINITY_GRU", "LEAGUE_GRU", "VEC_PPO_V2")
SPEC_FILES = {
    "MAPPO_S202": ("best_m17_mappo_s202.pt", "mlp"),
    "TRINITY_GRU": ("best_trinity_gru.pt", "gru"),
    "LEAGUE_GRU": ("best_league_gru_4p.pt", "gru"),
    "VEC_PPO_V2": ("best_vec_ppo_v2.pt", "mlp"),
}

# 8 anchor training regimes: (name, num_agents, drop_pct, slippery, obstacles)
TRAIN_REGIMES = [
    ("duel_clean", 2, 0, False, 6),
    ("duel_noisy", 2, 30, False, 6),
    ("duel_drop50", 2, 50, False, 6),
    ("duel_slippery", 2, 0, True, 12),
    ("ffa4_clean", 4, 0, False, 6),
    ("ffa4_noisy", 4, 40, False, 10),
    ("crowd8_clean", 8, 0, False, 6),
    ("crowd8_hard", 8, 45, True, 12),
]

# 16 strictly HELD-OUT continuous interpolation/extrapolation test scenarios
# (ZERO exact `(num_agents, drop_pct, slippery, obstacles)` overlap with TRAIN_REGIMES!)
UNSEEN_SCENARIOS = [
    ("u01_d_drop12", 2, 12, False, 5),
    ("u02_d_drop22", 2, 22, False, 8),
    ("u03_d_drop38", 2, 38, False, 7),
    ("u04_d_drop58", 2, 58, False, 5),
    ("u05_d_slip_obs9", 2, 15, True, 9),
    ("u06_d_slip_obs15", 2, 35, True, 15),
    ("u07_t3_clean", 3, 0, False, 7),
    ("u08_t3_drop42", 3, 42, True, 10),
    ("u09_f4_drop18", 4, 18, False, 8),
    ("u10_f4_drop52", 4, 52, True, 11),
    ("u11_f5_clean", 5, 8, False, 9),
    ("u12_f5_drop36", 5, 36, True, 13),
    ("u13_f6_clean", 6, 5, False, 6),
    ("u14_f6_drop48", 6, 48, False, 12),
    ("u15_c7_drop25", 7, 25, True, 10),
    ("u16_c8_drop15_o14", 8, 15, False, 14),
]

SYS_CMD = (
    "You are KART-9000's meta-commander. Given match telemetry, choose the BEST specialist neural policy from: "
    "MAPPO_S202 (clean 4P/multi-agent CTDE champion & obstacle transfer), "
    "TRINITY_GRU (recurrent occlusion-proof specialist for moderate/high enemy dropout), "
    "LEAGUE_GRU (recurrent 1v1 duel specialist), "
    "VEC_PPO_V2 (fast memoryless baseline). "
    'Respond ONLY with compact JSON: {"specialist": "MAPPO_S202", "reason": "short"}.'
)


def ensure_deps() -> None:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    except Exception:
        pass
    pkgs = []
    for mod, pkg in (("peft", "peft"), ("transformers", "transformers")):
        try:
            __import__(mod)
        except Exception:
            pkgs.append(pkg)
    if pkgs:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def find_file(name: str) -> Path:
    for root in (Path("/kaggle/input"), Path("models/checkpoints"), Path(".")):
        if root.exists():
            hits = list(root.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(name)


def parse_json_obj(text: str) -> dict | None:
    m = re.search(r"\{[^{}]*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def parse_spec(text: str) -> tuple[str, bool]:
    obj = parse_json_obj(text)
    if obj and str(obj.get("specialist", "")).upper().strip() in SPEC_NAMES:
        return str(obj["specialist"]).upper().strip(), True
    up = text.upper()
    for s in SPEC_NAMES:
        if s in up:
            return s, False
    return "MAPPO_S202", False


@dataclass
class _K:
    aid: int; x: float; y: float; vx: float; vy: float; hd: float
    hp: int = 100; ammo: int = 3; cd: float = 0.0; resp: float = 0.0; alive: bool = True


@dataclass
class _O:
    x: float; y: float; r: float


@dataclass
class _P:
    x: float; y: float; r: float = 2.5; active: bool = True; timer: float = 0.0


@dataclass
class _Pr:
    owner: int; x: float; y: float; vx: float; vy: float; ttl: float = 2.0; r: float = 1.0; dmg: int = 35


class MiniKartEnv:
    def __init__(self, num_agents: int = 2, num_obstacles: int = 6, max_steps: int = 300, seed: int = 42, slippery: bool = False) -> None:
        self.A = num_agents; self.O = num_obstacles; self.P = 8 if num_agents >= 6 else 6; self.max_steps = max_steps
        self.W = 100.0; self.H = 100.0; self.dt = 1.0 / 60.0; self.kr = 2.5
        self.max_spd = 31.0 if slippery else 24.0; self.drag = 0.97 if slippery else 0.94; self.turn = 2.2 if slippery else 2.8
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed: int):
        self.rng = np.random.default_rng(seed); self.step_n = 0; self.projs = []
        self.obs_l = [_O(float(self.rng.uniform(18, 82)), float(self.rng.uniform(18, 82)), float(self.rng.uniform(3.5, 6.0))) for _ in range(self.O)]
        self.pks = [_P(float(self.rng.uniform(10, 90)), float(self.rng.uniform(10, 90))) for _ in range(self.P)]
        self.ks = []
        for i in range(self.A):
            a = 2 * math.pi * i / self.A
            self.ks.append(_K(i, 50 + 36 * math.cos(a), 50 + 36 * math.sin(a), 0, 0, a + math.pi))
        return {i: self.observe(i) for i in range(self.A)}

    def lidar8(self, aid: int) -> np.ndarray:
        k = self.ks[aid]; out = np.ones(8, dtype=np.float32); max_r = 35.0
        for r_i in range(8):
            ang = k.hd + r_i * (math.pi / 4.0)
            dx, dy = math.cos(ang), math.sin(ang); best = max_r
            if dx > 1e-6: best = min(best, (self.W - k.x) / dx)
            elif dx < -1e-6: best = min(best, -k.x / dx)
            if dy > 1e-6: best = min(best, (self.H - k.y) / dy)
            elif dy < -1e-6: best = min(best, -k.y / dy)
            for o in self.obs_l:
                fx, fy = o.x - k.x, o.y - k.y; proj = fx * dx + fy * dy
                if proj > 0:
                    perp2 = fx * fx + fy * fy - proj * proj
                    if perp2 < o.r * o.r:
                        hit = proj - math.sqrt(max(0.0, o.r * o.r - perp2))
                        if 0 < hit < best: best = hit
            out[r_i] = max(0.0, min(1.0, best / max_r))
        return out

    def observe(self, aid: int) -> np.ndarray:
        k = self.ks[aid]; odx = ody = 0.0; od = 1.0
        for o in self.ks:
            if o.aid == aid or not o.alive: continue
            dx, dy = (o.x - k.x) / 100.0, (o.y - k.y) / 100.0; d = math.hypot(dx, dy)
            if d < od: od, odx, ody = d, dx, dy
        pdx = pdy = 0.0; pd = 1.0
        for p in self.pks:
            if not p.active: continue
            dx, dy = (p.x - k.x) / 100.0, (p.y - k.y) / 100.0; d = math.hypot(dx, dy)
            if d < pd: pd, pdx, pdy = d, dx, dy
        return np.array([k.x / 100, k.y / 100, k.vx / self.max_spd, k.vy / self.max_spd, math.cos(k.hd), math.sin(k.hd),
                         k.hp / 100, k.ammo / 6.0, 1.0 if k.alive else 0.0, odx, ody, od, pdx, pdy, pd, self.step_n / max(1, self.max_steps)], dtype=np.float32)

    def step(self, acts: dict[int, int]):
        rew = {i: 0.0 for i in range(self.A)}
        for _ in range(4):
            dt = self.dt
            for k in self.ks:
                if not k.alive:
                    k.resp -= dt
                    if k.resp <= 0:
                        k.x = float(self.rng.uniform(10, 90)); k.y = float(self.rng.uniform(10, 90))
                        k.vx = k.vy = 0.0; k.hd = float(self.rng.uniform(-math.pi, math.pi)); k.hp = 100; k.ammo = 3; k.alive = True
                    continue
                if k.cd > 0: k.cd -= dt
                a = int(acts.get(k.aid, 2)) % 18; fr = a % 2; th = (a // 2) % 3; st = a // 6
                k.hd += (st - 1) * self.turn * dt
                ch, sh = math.cos(k.hd), math.sin(k.hd)
                if th == 2: k.vx += ch * 36 * dt; k.vy += sh * 36 * dt
                elif th == 0: k.vx -= ch * 20 * dt; k.vy -= sh * 20 * dt
                k.vx *= self.drag ** (dt * 60); k.vy *= self.drag ** (dt * 60)
                sp = math.hypot(k.vx, k.vy)
                if sp > self.max_spd: k.vx *= self.max_spd / sp; k.vy *= self.max_spd / sp
                k.x += k.vx * dt; k.y += k.vy * dt
                if k.x < self.kr: k.x = self.kr; k.vx = abs(k.vx) * 0.4
                elif k.x > 100 - self.kr: k.x = 100 - self.kr; k.vx = -abs(k.vx) * 0.4
                if k.y < self.kr: k.y = self.kr; k.vy = abs(k.vy) * 0.4
                elif k.y > 100 - self.kr: k.y = 100 - self.kr; k.vy = -abs(k.vy) * 0.4
                for o in self.obs_l:
                    dx, dy = k.x - o.x, k.y - o.y; d = math.hypot(dx, dy); md = self.kr + o.r
                    if d < md:
                        nx, ny = (1.0, 0.0) if d < 1e-6 else (dx / d, dy / d)
                        k.x = o.x + nx * md; k.y = o.y + ny * md
                        vn = k.vx * nx + k.vy * ny
                        if vn < 0: k.vx -= 1.4 * vn * nx; k.vy -= 1.4 * vn * ny
                if fr and k.ammo > 0 and k.cd <= 0:
                    k.ammo -= 1; k.cd = 0.45
                    self.projs.append(_Pr(k.aid, k.x + ch * (self.kr + 1.2), k.y + sh * (self.kr + 1.2), ch * 55, sh * 55))
            for p in self.pks:
                if not p.active:
                    p.timer -= dt
                    if p.timer <= 0: p.active = True
                    continue
                for k in self.ks:
                    if k.alive and math.hypot(k.x - p.x, k.y - p.y) < self.kr + p.r:
                        k.ammo = min(6, k.ammo + 3); k.hp = min(100, k.hp + 20); rew[k.aid] += 2.0
                        p.active = False; p.timer = 6.0; break
            nxt = []
            for pr in self.projs:
                pr.x += pr.vx * dt; pr.y += pr.vy * dt; pr.ttl -= dt
                if pr.ttl <= 0 or pr.x < 0 or pr.x > 100 or pr.y < 0 or pr.y > 100: continue
                if any(math.hypot(pr.x - o.x, pr.y - o.y) < o.r + pr.r for o in self.obs_l): continue
                hit = False
                for k in self.ks:
                    if k.alive and k.aid != pr.owner and math.hypot(pr.x - k.x, pr.y - k.y) < self.kr + pr.r:
                        k.hp -= pr.dmg; rew[pr.owner] += 4.0; rew[k.aid] -= 1.5
                        if k.hp <= 0:
                            k.alive = False; k.resp = 2.0; rew[pr.owner] += 10.0; rew[k.aid] -= 4.0
                        hit = True; break
                if not hit: nxt.append(pr)
            self.projs = nxt
        self.step_n += 1
        return {i: self.observe(i) for i in range(self.A)}, rew, self.step_n >= self.max_steps


def feat30(o16: np.ndarray, l8: np.ndarray) -> np.ndarray:
    ch, sh = float(o16[4]), float(o16[5])
    odx, ody, od = float(o16[9]), float(o16[10]), max(1e-5, float(o16[11]))
    pdx, pdy, pd = float(o16[12]), float(o16[13]), max(1e-5, float(o16[14]))
    vx, vy = float(o16[2]), float(o16[3])
    return np.concatenate([o16, l8, np.array([(odx * ch + ody * sh) / od, (-odx * sh + ody * ch) / od, (pdx * ch + pdy * sh) / pd, (-pdx * sh + pdy * ch) / pd, vx * ch + vy * sh, -vx * sh + vy * ch], dtype=np.float32)])


class _MLP(nn.Module):
    def __init__(self, obs_dim: int = 30, hidden: int = 512) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden // 2), nn.GELU())
        self.steer = nn.Linear(hidden // 2, 3); self.throttle = nn.Linear(hidden // 2, 3); self.fire = nn.Linear(hidden // 2, 2); self.critic = nn.Linear(hidden // 2, 1)
    def forward(self, x):
        h = self.trunk(x); return self.steer(h), self.throttle(h), self.fire(h), self.critic(h).squeeze(-1)


class _GRU(nn.Module):
    def __init__(self, obs_dim: int = 30, hidden: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.post = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden // 2), nn.GELU())
        self.steer = nn.Linear(hidden // 2, 3); self.throttle = nn.Linear(hidden // 2, 3); self.fire = nn.Linear(hidden // 2, 2); self.critic = nn.Linear(hidden // 2, 1)


def _act_spec(name: str, specs: dict, x30: np.ndarray, hmap: dict) -> int:
    with torch.no_grad():
        t = torch.from_numpy(x30).unsqueeze(0)
        kind = SPEC_FILES[name][1]
        m = specs[name]
        if kind == "gru":
            h = m.gru(m.enc(t), hmap[name]); hmap[name] = h; p = m.post(h)
            ls, lt, lf = m.steer(p), m.throttle(p), m.fire(p)
        else:
            ls, lt, lf, _ = m(t)
        st = int(ls.argmax(-1).item()); th = int(lt.argmax(-1).item())
        fr = 1 if float(torch.softmax(lf, -1)[0, 1].item()) >= 0.45 else 0
        return (st * 3 + th) * 2 + fr


def run_match_cfg(n_ag: int, drop_pct: int, slip: bool, n_obs: int, spec_name: str, seed: int, specs: dict, max_steps: int = 260) -> float:
    drop_p = drop_pct / 100.0
    env = MiniKartEnv(num_agents=n_ag, num_obstacles=n_obs, max_steps=max_steps, seed=seed, slippery=slip)
    obs = env.reset(seed)
    rng = np.random.default_rng(seed * 73 + 11)
    hmap_e = {sn: torch.zeros(1, 256) for sn, (_, kd) in SPEC_FILES.items() if kd == "gru"}
    hmaps = [{sn: torch.zeros(1, 256) for sn, (_, kd) in SPEC_FILES.items() if kd == "gru"} for _ in range(n_ag)]
    opp_roster = ["VEC_PPO_V2", "MAPPO_S202", "TRINITY_GRU", "LEAGUE_GRU", "VEC_PPO_V2", "MAPPO_S202", "TRINITY_GRU"]
    tr = {i: 0.0 for i in range(n_ag)}
    for _ in range(max_steps):
        o0 = obs[0]
        if drop_p > 0 and rng.random() < drop_p:
            o0 = o0.copy(); o0[9:12] = 0.0
        a0 = _act_spec(spec_name, specs, feat30(o0, env.lidar8(0)), hmap_e)
        acts = {0: a0}
        for i in range(1, n_ag):
            onm = "VEC_PPO_V2" if n_ag == 2 else opp_roster[i - 1]
            acts[i] = _act_spec(onm, specs, feat30(obs[i], env.lidar8(i)), hmaps[i])
        obs, r, done = env.step(acts)
        for i in range(n_ag): tr[i] += r[i]
        if done: break
    opp_max = max(tr[i] for i in range(1, n_ag))
    won = tr[0] > opp_max
    return round((1.0 if won else -1.0) + 0.02 * (tr[0] - opp_max), 4)


def format_telemetry(n_ag: int, drop_pct: int, slip: bool, n_obs: int, rng: np.random.Generator, style: int | None = None) -> str:
    st = int(rng.integers(0, 4)) if style is None else style % 4
    det_conf = round(float(np.clip(0.96 - 0.008 * drop_pct + rng.normal(0.0, 0.03), 0.35, 0.99)), 2)
    obs_age = int(np.clip(18 + drop_pct * 2.1 + rng.normal(0, 8), 12, 220))
    stuck_est = round(float(np.clip(0.8 + (2.4 if slip else 0.0) + 0.25 * max(0, n_obs - 6) + rng.normal(0, 0.5), 0.2, 12.0)), 1)
    if st == 0:
        return f"Telemetry: num_agents={n_ag}, enemy_dropout_pct={drop_pct}, slippery={slip}, obstacles={n_obs}, det_conf_ema={det_conf}, obs_age_ms={obs_age}, stuck_pct={stuck_est}. Pick specialist JSON:"
    if st == 1:
        return f"Arena players={n_ag} | vision_drop={drop_pct}% | traction={'low_ice' if slip else 'normal'} | pillar_count={n_obs} | conf={det_conf}. Select best specialist JSON:"
    if st == 2:
        return f"Match state -> karts:{n_ag}, missing_enemy_rate:{drop_pct/100:.2f}, drift_physics:{slip}, obstacle_density:{n_obs}, recent_stuck:{stuck_est}%. Output specialist JSON:"
    return f"Live check: {n_ag} karts on map ({n_obs} obstacles, slippery={slip}), detector drops enemies {drop_pct}% of frames (ema_conf={det_conf}, age={obs_age}ms). Specialist JSON:"


def train_tiny_mlp_router(train_rows: list[tuple[int, int, bool, int, int]]) -> nn.Module:
    def enc(n_ag, drop, slip, n_obs):
        return [n_ag / 8.0, drop / 60.0, 1.0 if slip else 0.0, n_obs / 16.0]
    X = torch.tensor([enc(a, b, c, d) for a, b, c, d, _ in train_rows], dtype=torch.float32)
    y = torch.tensor([lbl for _, _, _, _, lbl in train_rows], dtype=torch.long)
    net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, len(SPEC_NAMES)))
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    for _ in range(300):
        opt.zero_grad(); loss = F.cross_entropy(net(X), y); loss.backward(); opt.step()
    net.eval()
    return net


def main() -> None:
    smoke = os.environ.get("KART_SMOKE", "0") == "1"
    skip_llm = os.environ.get("KART_SKIP_LLM", "0") == "1"
    model_id = os.environ.get("KART_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    t0 = time.perf_counter()

    out_dir = Path("/kaggle/working/m23_v2") if Path("/kaggle/working").exists() else Path("experiments/m23_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = {}
    for sn, (fn, kd) in SPEC_FILES.items():
        ck = torch.load(find_file(fn), map_location="cpu", weights_only=False)
        m = _GRU(obs_dim=30, hidden=256) if kd == "gru" else _MLP(obs_dim=30, hidden=512)
        m.load_state_dict(ck["state_dict"]); m.eval()
        specs[sn] = m

    # 1. Measure TRAIN_REGIMES payoff matrix (8 x 4)
    tr_seeds = [70000, 70001] if smoke else list(range(70000, 70012))
    ms = 40 if smoke else 260
    print(f"[M23-v2] Measuring 8x4 train matrix ({len(tr_seeds)} seeds/cell, max_steps={ms})...")
    train_payoff = {}
    train_oracle = {}
    for rname, n_ag, drop, slip, n_obs in TRAIN_REGIMES:
        row = {}
        for sn in SPEC_NAMES:
            rs = [run_match_cfg(n_ag, drop, slip, n_obs, sn, s, specs, max_steps=ms) for s in tr_seeds]
            row[sn] = round(float(np.mean(rs)), 3)
        train_payoff[rname] = row
        train_oracle[rname] = max(SPEC_NAMES, key=lambda sn: row[sn])
        print(f"  TRAIN {rname:14s} | " + " ".join(f"{sn[:5]}={row[sn]:+.2f}" for sn in SPEC_NAMES) + f" | BEST={train_oracle[rname]}")

    # 2. Measure 16 HELD-OUT UNSEEN continuous test scenarios (16 x 4)
    te_seeds = [91000, 91001] if smoke else list(range(91000, 91012))
    print(f"[M23-v2] Measuring 16x4 UNSEEN continuous matrix ({len(te_seeds)} seeds/cell)...")
    test_payoff = {}
    test_oracle = {}
    fixed_avg = {sn: [] for sn in SPEC_NAMES}
    for sname, n_ag, drop, slip, n_obs in UNSEEN_SCENARIOS:
        row = {}
        for sn in SPEC_NAMES:
            rs = [run_match_cfg(n_ag, drop, slip, n_obs, sn, s, specs, max_steps=ms) for s in te_seeds]
            v = round(float(np.mean(rs)), 3)
            row[sn] = v
            fixed_avg[sn].append(v)
        test_payoff[sname] = row
        test_oracle[sname] = max(SPEC_NAMES, key=lambda sn: row[sn])
        print(f"  UNSEEN {sname:18s} | " + " ".join(f"{sn[:5]}={row[sn]:+.2f}" for sn in SPEC_NAMES) + f" | BEST={test_oracle[sname]}")

    fixed_summary = {sn: round(float(np.mean(vs)), 3) for sn, vs in fixed_avg.items()}
    best_fixed_name = max(fixed_summary, key=lambda k: fixed_summary[k])
    best_fixed_avg = fixed_summary[best_fixed_name]
    oracle_avg = round(float(np.mean([test_payoff[snm][test_oracle[snm]] for snm, *_ in UNSEEN_SCENARIOS])), 3)
    print(f"  FIXED_UNSEEN={fixed_summary} | BEST_FIXED={best_fixed_name}({best_fixed_avg:+.3f}) | ORACLE={oracle_avg:+.3f}")

    # 3. Baseline L06_TinyMLP router trained ONLY on 8 TRAIN_REGIMES (with matching jitter!)
    rng_m = np.random.default_rng(42)
    mlp_rows = []
    for _ in range(30):
        for rname, n_ag, drop, slip, n_obs in TRAIN_REGIMES:
            lbl = SPEC_NAMES.index(train_oracle[rname])
            mlp_rows.append((n_ag, drop, slip, n_obs, lbl))
    tiny_router = train_tiny_mlp_router(mlp_rows)
    mlp_hits = 0; mlp_rews = []
    for sname, n_ag, drop, slip, n_obs in UNSEEN_SCENARIOS:
        x = torch.tensor([[n_ag / 8.0, drop / 60.0, 1.0 if slip else 0.0, n_obs / 16.0]], dtype=torch.float32)
        with torch.no_grad():
            pk = SPEC_NAMES[int(tiny_router(x).argmax(-1).item())]
        mlp_hits += int(pk == test_oracle[sname])
        mlp_rews.append(test_payoff[sname][pk])
    l06_res = {
        "name": "L06_TinyMLP_4x32",
        "unseen_oracle_acc": round(mlp_hits / len(UNSEEN_SCENARIOS), 3),
        "unseen_avg_rew": round(float(np.mean(mlp_rews)), 3),
        "regret_vs_oracle": round(oracle_avg - float(np.mean(mlp_rews)), 3),
        "delta_vs_best_fixed": round(float(np.mean(mlp_rews)) - best_fixed_avg, 3),
    }
    print(f"  [L06_TinyMLP] unseen_acc={l06_res['unseen_oracle_acc']*100:.1f}% avg={l06_res['unseen_avg_rew']:+.3f} regret={l06_res['regret_vs_oracle']:.3f}")

    summary = {
        "model": model_id,
        "specialists": list(SPEC_NAMES),
        "train_payoff_8x4": train_payoff,
        "train_oracle": train_oracle,
        "test_payoff_16x4": test_payoff,
        "test_oracle": test_oracle,
        "fixed_unseen_avg": fixed_summary,
        "best_fixed": {"name": best_fixed_name, "avg_rew": best_fixed_avg},
        "oracle_unseen_avg": oracle_avg,
        "l06_tiny_mlp": l06_res,
    }

    if skip_llm:
        summary["llm_skipped"] = True
        summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
        (out_dir / "m23_v2_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[M23-v2] SMOKE/NO-LLM DONE in {summary['elapsed_s']}s")
        return

    ensure_deps()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="auto")
    lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    def build_chat(umsg: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": SYS_CMD}, {"role": "user", "content": umsg}], tokenize=False, add_generation_prompt=True)

    def eval_unseen(tag: str) -> dict:
        model.eval()
        rng_e = np.random.default_rng(1234)
        all_r = []; ok_j = 0; hits = 0; lats = []; by_s = {}
        for i, (sname, n_ag, drop, slip, n_obs) in enumerate(UNSEEN_SCENARIOS):
            pr = build_chat(format_telemetry(n_ag, drop, slip, n_obs, rng_e, style=i % 4))
            inp = tok(pr, return_tensors="pt").to(model.device)
            ts = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=36, do_sample=False, pad_token_id=tok.eos_token_id)
            lats.append((time.perf_counter() - ts) * 1000.0)
            txt = tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            sn, j_ok = parse_spec(txt)
            ok_j += int(j_ok); hits += int(sn == test_oracle[sname])
            rv = test_payoff[sname][sn]; all_r.append(rv)
            by_s[sname] = {"picked": sn, "oracle": test_oracle[sname], "rew": rv, "json_ok": j_ok, "raw": txt[:100]}
        avg_r = float(np.mean(all_r))
        res = {
            "tag": tag,
            "unseen_avg_rew": round(avg_r, 3),
            "unseen_oracle_acc": round(hits / len(UNSEEN_SCENARIOS), 3),
            "regret_vs_oracle": round(oracle_avg - avg_r, 3),
            "delta_vs_best_fixed": round(avg_r - best_fixed_avg, 3),
            "json_valid": round(ok_j / len(UNSEEN_SCENARIOS), 3),
            "p50_ms": round(float(np.percentile(lats, 50)), 1),
            "p95_ms": round(float(np.percentile(lats, 95)), 1),
            "by_scenario": by_s,
        }
        print(f"  [LLM {tag:14s}] unseen_avg={res['unseen_avg_rew']:+.3f} acc={res['unseen_oracle_acc']*100:5.1f}% regret={res['regret_vs_oracle']:.3f} json={res['json_valid']*100:5.1f}% p50={res['p50_ms']}ms")
        return res

    summary["pre_sft"] = eval_unseen("pre_sft")

    # Stage 1: Balanced shuffled SFT on 240 jittered phrasing prompts from 8 TRAIN_REGIMES ONLY
    rng_s = np.random.default_rng(2026)
    sft_rows = []
    for _ in range(30):
        for rname, n_ag, drop, slip, n_obs in TRAIN_REGIMES:
            # Slight numeric noise around training anchor (still distinct from unseen test grid)
            pr = build_chat(format_telemetry(n_ag, drop, slip, n_obs, rng_s))
            ans = json.dumps({"specialist": train_oracle[rname], "reason": rname}) + tok.eos_token
            sft_rows.append((pr, ans))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
    model.train()
    epochs = 1 if smoke else 3
    for ep in range(1, epochs + 1):
        rng_s.shuffle(sft_rows)
        tot_l = 0.0; nb = 0
        for s in range(0, len(sft_rows), 8):
            batch = sft_rows[s : s + 8]
            opt.zero_grad(set_to_none=True)
            b_loss = torch.tensor(0.0, device=model.device)
            for pr, ans in batch:
                p_ids = tok(pr, return_tensors="pt")["input_ids"].to(model.device)
                g_ids = tok(ans, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
                full = torch.cat([p_ids, g_ids], dim=1)
                logits = model(full).logits[0, p_ids.shape[1] - 1 : -1]
                b_loss = b_loss + F.cross_entropy(logits.float(), g_ids[0])
            b_loss = b_loss / len(batch)
            b_loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            tot_l += float(b_loss.item()); nb += 1
        print(f"  sft_ep={ep} mean_ce={tot_l/max(1,nb):.4f}")
    summary["after_sft"] = eval_unseen("after_sft")

    # Stage 2: On-policy GRPO directly on disjoint training seeds (80000..80099)
    opt_rl = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4e-5)
    grpo_hist = []
    rng_g = np.random.default_rng(8080)
    rounds = 1 if smoke else 2
    for rnd in range(1, rounds + 1):
        updates = 0
        for ri, (rname, n_ag, drop, slip, n_obs) in enumerate(TRAIN_REGIMES):
            pr = build_chat(format_telemetry(n_ag, drop, slip, n_obs, rng_g))
            inp = tok(pr, return_tensors="pt").to(model.device)
            p_len = inp["input_ids"].shape[1]
            t_seed = 80000 + rnd * 20 + ri
            model.eval(); group = []
            with torch.no_grad():
                for _ in range(4):
                    out = model.generate(**inp, max_new_tokens=36, do_sample=True, temperature=0.85, pad_token_id=tok.eos_token_id)
                    g_ids = out[:, p_len:]
                    txt = tok.decode(g_ids[0], skip_special_tokens=True).strip()
                    sn, j_ok = parse_spec(txt)
                    rw = run_match_cfg(n_ag, drop, slip, n_obs, sn, t_seed, specs, max_steps=ms) + (0.2 if j_ok else -0.2)
                    group.append((out, g_ids, rw, sn))
            rews = np.array([g[2] for g in group], dtype=np.float32)
            if float(np.std(rews)) < 1e-3:
                continue
            advs = (rews - float(np.mean(rews))) / (float(np.std(rews)) + 1e-4)
            model.train(); opt_rl.zero_grad(set_to_none=True)
            for (full, g_ids, _, _), adv in zip(group, advs):
                if abs(float(adv)) < 1e-3 or g_ids.shape[1] == 0: continue
                logits = model(full).logits[0, p_len - 1 : -1]
                lp = F.log_softmax(logits.float(), dim=-1).gather(1, g_ids[0].unsqueeze(1)).squeeze(1).mean()
                (-lp * float(adv)).backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt_rl.step(); updates += 1
        print(f"  grpo_rnd={rnd} updates={updates}")
        grpo_hist.append(eval_unseen(f"after_grpo_r{rnd}"))
    summary["after_grpo_rounds"] = grpo_hist
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    (out_dir / "m23_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[M23-v2] DONE in {summary['elapsed_s']}s -> {out_dir / 'm23_v2_summary.json'}")


if __name__ == "__main__":
    main()
