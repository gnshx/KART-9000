"""OMEGA M09 vs M10 CPU Study: BC-MLP Student (obs_16 vs obs_24 lidar) distilled from Guided+ARv2.

Tests how much of the privileged `Guided+ARv2` teacher's 4P FFA and 1v1 combat dominance
can be recovered purely from egocentric sensor rays (8-ray obstacle/wall lidar, zero
direct obstacle coordinates) using compact NumPy neural policies trained with Adam.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.run_guided_comparison import GuidedTacticBot


def compute_lidar_8(env: KartEnvironment, agent_id: int, lidar_range: float = 35.0) -> np.ndarray:
    k = env.karts[agent_id]
    out = np.ones(8, dtype=np.float32)
    eps = 1e-5
    for i in range(8):
        ang = k.heading + i * (math.pi / 4.0)
        rdx, rdy = math.cos(ang), math.sin(ang)
        d = lidar_range
        if rdx > eps:
            d = min(d, (env.arena_width - k.x) / rdx)
        elif rdx < -eps:
            d = min(d, -k.x / rdx)
        if rdy > eps:
            d = min(d, (env.arena_height - k.y) / rdy)
        elif rdy < -eps:
            d = min(d, -k.y / rdy)
        for ob in env.obstacles:
            ocx, ocy = k.x - ob.x, k.y - ob.y
            b = ocx * rdx + ocy * rdy
            if b >= 0.0:
                continue
            rad = ob.radius + env.kart_radius * 0.5
            c = ocx * ocx + ocy * ocy - rad * rad
            disc = b * b - c
            if disc >= 0.0:
                t = -b - math.sqrt(disc)
                if 0.0 <= t < d:
                    d = t
        out[i] = max(0.0, min(1.0, d / lidar_range))
    return out


class NumpyMLP:
    """2-hidden-layer tanh MLP trained with Adam & softmax cross-entropy."""

    def __init__(self, in_dim: int, h1: int = 128, h2: int = 64, out_dim: int = ACTION_SPACE_SIZE, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": (rng.normal(0, math.sqrt(2.0 / in_dim), (in_dim, h1))).astype(np.float32),
            "b1": np.zeros(h1, dtype=np.float32),
            "W2": (rng.normal(0, math.sqrt(2.0 / h1), (h1, h2))).astype(np.float32),
            "b2": np.zeros(h2, dtype=np.float32),
            "W3": (rng.normal(0, math.sqrt(1.0 / h2), (h2, out_dim))).astype(np.float32),
            "b3": np.zeros(out_dim, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, x: np.ndarray):
        z1 = x @ self.p["W1"] + self.p["b1"]
        a1 = np.tanh(z1)
        z2 = a1 @ self.p["W2"] + self.p["b2"]
        a2 = np.tanh(z2)
        logits = a2 @ self.p["W3"] + self.p["b3"]
        return logits, (x, a1, a2)

    def predict(self, x: np.ndarray) -> int:
        logits, _ = self.forward(x[None, :])
        return int(np.argmax(logits[0]))

    def step_adam(self, grads: dict, lr: float = 2e-3, wd: float = 1e-4) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.p:
            g = grads[k] + (wd * self.p[k] if k.startswith("W") else 0.0)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mh = self.m[k] / (1.0 - b1 ** self.t)
            vh = self.v[k] / (1.0 - b2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)

    def train_bc(self, X: np.ndarray, y: np.ndarray, Xv: np.ndarray, yv: np.ndarray, epochs: int = 18, bs: int = 256) -> dict:
        rng = np.random.default_rng(7)
        best_acc = 0.0
        best_p = {k: v.copy() for k, v in self.p.items()}
        n = X.shape[0]
        hist = []
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            tr_loss = 0.0
            nb = 0
            for s in range(0, n, bs):
                idx = perm[s : s + bs]
                xb, yb = X[idx], y[idx]
                logits, (_, a1, a2) = self.forward(xb)
                logits -= logits.max(axis=1, keepdims=True)
                ex = np.exp(logits)
                probs = ex / ex.sum(axis=1, keepdims=True)
                m = float(xb.shape[0])
                tr_loss += float(-np.log(np.clip(probs[np.arange(len(yb)), yb], 1e-8, 1.0)).mean())
                nb += 1

                dlog = probs
                dlog[np.arange(len(yb)), yb] -= 1.0
                dlog /= m
                gW3 = a2.T @ dlog
                gb3 = dlog.sum(axis=0)
                da2 = dlog @ self.p["W3"].T
                dz2 = da2 * (1.0 - a2 * a2)
                gW2 = a1.T @ dz2
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ self.p["W2"].T
                dz1 = da1 * (1.0 - a1 * a1)
                gW1 = xb.T @ dz1
                gb1 = dz1.sum(axis=0)
                self.step_adam({"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}, lr=2.5e-3)

            vl, _ = self.forward(Xv)
            vacc = float((vl.argmax(axis=1) == yv).mean())
            if vacc > best_acc:
                best_acc = vacc
                best_p = {k: v.copy() for k, v in self.p.items()}
            hist.append({"epoch": ep, "loss": round(tr_loss / max(1, nb), 4), "val_acc": round(vacc, 4)})
        self.p = best_p
        return {"best_val_acc": round(best_acc, 4), "history": hist}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.p)


def collect_teacher_data(games: int = 120, max_steps: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X24, y, vids = [], [], []
    for g in range(games):
        n_agents = 4 if g % 2 == 0 else 2
        n_obs = 6 if g % 3 != 0 else 9
        env = KartEnvironment(num_agents=n_agents, num_obstacles=n_obs, max_steps=max_steps, seed=15000 + g)
        obs = env.reset(seed=15000 + g)
        eg = lambda e=env: e
        teachers = {
            i: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act if i % 2 == 0 else ExpertBot(seed=g * 10 + i).act).act, eg, agent_id=i).act
            for i in range(n_agents)
        }
        for _ in range(max_steps):
            acts = {}
            for i in range(n_agents):
                a = teachers[i](obs[i])
                acts[i] = a
                if i == 0 and env.karts[0].alive:
                    lid = compute_lidar_8(env, 0)
                    X24.append(np.concatenate([obs[0], lid]))
                    y.append(a)
                    vids.append(g)
            obs, _, d, _ = env.step(acts)
            if d[0]:
                break
    return np.asarray(X24, dtype=np.float32), np.asarray(y, dtype=np.int64), np.asarray(vids, dtype=np.int64)


def eval_student(model: NumpyMLP, use_lidar: bool, opp_kind: str, num_pairs: int = 40, max_steps: int = 450) -> dict:
    rew_sc, cbt_sc, stuck_l = [], [], []
    ea = eb = ha = hb = 0
    for p in range(num_pairs):
        seed = 21000 + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=max_steps, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e

            def stu_raw(o16: np.ndarray) -> int:
                x = np.concatenate([o16, compute_lidar_8(env, sa)]) if use_lidar else o16
                return model.predict(x)

            pa = StuckRecoveryV2Wrapper(stu_raw).act
            if opp_kind == "RandomBot":
                pb = RandomBot(seed=seed * 10 + sb).act
            elif opp_kind == "Guided+RecV2":
                pb = StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
            else:
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act

            tr = {0: 0.0, 1: 0.0}
            st = 0
            for _ in range(max_steps):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                    st += 1
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations; eb += kb.eliminations
            ha += ka.hits; hb += kb.hits
            stuck_l.append(st / max_steps)
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            cbt_sc.append(1.0 if (ka.eliminations, ka.hits, ka.pickups_collected) > (kb.eliminations, kb.hits, kb.pickups_collected) else (0.0 if (kb.eliminations, kb.hits, kb.pickups_collected) > (ka.eliminations, ka.hits, ka.pickups_collected) else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(num_pairs)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(num_pairs)]
    return {
        "opponent": opp_kind,
        "games": 2 * num_pairs,
        "reward_wr": bootstrap_ci(pr_r),
        "combat_wr": bootstrap_ci(pr_c),
        "elims": f"{ea}-{eb}",
        "hits": f"{ha}-{hb}",
        "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[BC-LIDAR] Collecting 120-game teacher dataset (Guided/Expert+ARv2)...")
    X24, y, vids = collect_teacher_data(games=120, max_steps=400)
    # Episode-level split (no frame leakage)
    is_val = vids >= 102
    print(f"  samples={len(y)} train={(~is_val).sum()} val={is_val.sum()}")

    results = {}
    for label, use_lid in [("bc_obs16", False), ("bc_lidar24", True)]:
        X = X24 if use_lid else X24[:, :16]
        m = NumpyMLP(in_dim=X.shape[1], h1=128, h2=64, seed=42)
        tr = m.train_bc(X[~is_val], y[~is_val], X[is_val], y[is_val], epochs=20, bs=256)
        m.save(Path(f"models/{label}_student.npz"))
        ev = [eval_student(m, use_lid, opp, num_pairs=40) for opp in ("RandomBot", "Guided+RecV2", "Guided+ARv2")]
        print(f"\n[{label}] val_acc={tr['best_val_acc']*100:.2f}%")
        for r in ev:
            print(f"  vs {r['opponent']:14s}: rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:6s} H={r['hits']:8s} stuck={r['stuck_pct']:4.1f}%")
        results[label] = {"val_acc": tr["best_val_acc"], "history": tr["history"], "evals": ev}

    out = Path("experiments/bc_lidar_ablation.json")
    out.write_text(json.dumps({"samples": int(len(y)), "elapsed_s": round(time.perf_counter() - t0, 2), "results": results}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
