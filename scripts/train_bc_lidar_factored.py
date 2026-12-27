"""Test factored-head (steer/throttle/fire) + relative-bearing features for BC+Lidar student.

Diagnoses why 18-class flat CE BC+Lidar navigated well (5.7% stuck) yet only landed 1 elim:
  - Sparse `fire=1` gets suppressed in flat 18-class softmax.
  - Adding egocentric target bearings (sin/cos angle diff from heading to opponent & pickup)
    + factored 3-head CE with mild fire class weighting lets the student aim & shoot cleanly
    without any privileged obstacle coordinates.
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
from environments.simulator_2d import KartEnvironment, decode_action, encode_action
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_student import compute_lidar_8


def featurize_ego(obs16: np.ndarray, lidar8: np.ndarray) -> np.ndarray:
    """30-dim pure egocentric features: obs16 + lidar8 + ego-frame bearings & closing info."""
    ch, sh = float(obs16[4]), float(obs16[5])
    # Rotate (dx, dy) into kart frame: fwd = dx*ch + dy*sh, side = -dx*sh + dy*ch
    odx, ody, od = float(obs16[9]), float(obs16[10]), max(1e-5, float(obs16[11]))
    pdx, pdy, pd = float(obs16[12]), float(obs16[13]), max(1e-5, float(obs16[14]))
    o_fwd = (odx * ch + ody * sh) / od
    o_side = (-odx * sh + ody * ch) / od
    p_fwd = (pdx * ch + pdy * sh) / pd
    p_side = (-pdx * sh + pdy * ch) / pd
    vx, vy = float(obs16[2]), float(obs16[3])
    v_fwd = vx * ch + vy * sh
    v_side = -vx * sh + vy * ch
    extra = np.array([o_fwd, o_side, p_fwd, p_side, v_fwd, v_side], dtype=np.float32)
    return np.concatenate([obs16, lidar8, extra]).astype(np.float32)


class FactoredMLP:
    """2-hidden-layer tanh MLP with factored heads: steer(3), throttle(3), fire(2)."""

    def __init__(self, in_dim: int = 30, h1: int = 128, h2: int = 64, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": rng.normal(0, math.sqrt(2.0 / in_dim), (in_dim, h1)).astype(np.float32),
            "b1": np.zeros(h1, dtype=np.float32),
            "W2": rng.normal(0, math.sqrt(2.0 / h1), (h1, h2)).astype(np.float32),
            "b2": np.zeros(h2, dtype=np.float32),
            "Ws": rng.normal(0, math.sqrt(1.0 / h2), (h2, 3)).astype(np.float32),
            "bs": np.zeros(3, dtype=np.float32),
            "Wt": rng.normal(0, math.sqrt(1.0 / h2), (h2, 3)).astype(np.float32),
            "bt": np.zeros(3, dtype=np.float32),
            "Wf": rng.normal(0, math.sqrt(1.0 / h2), (h2, 2)).astype(np.float32),
            "bf": np.zeros(2, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, x: np.ndarray):
        a1 = np.tanh(x @ self.p["W1"] + self.p["b1"])
        a2 = np.tanh(a1 @ self.p["W2"] + self.p["b2"])
        return (
            a2 @ self.p["Ws"] + self.p["bs"],
            a2 @ self.p["Wt"] + self.p["bt"],
            a2 @ self.p["Wf"] + self.p["bf"],
            (x, a1, a2),
        )

    def predict(self, x: np.ndarray, fire_thresh: float = 0.42) -> int:
        ls, lt, lf, _ = self.forward(x[None, :])
        st = int(np.argmax(ls[0]))
        th = int(np.argmax(lt[0]))
        fl = lf[0] - lf[0].max()
        pf1 = float(np.exp(fl[1]) / np.exp(fl).sum())
        fr = 1 if pf1 >= fire_thresh else 0
        return encode_action(st, th, fr)

    def _head_grad(self, logits: np.ndarray, y: np.ndarray, cls_w: np.ndarray):
        lg = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(lg) / np.exp(lg).sum(axis=1, keepdims=True)
        sw = cls_w[y]
        loss = float((-np.log(np.clip(probs[np.arange(len(y)), y], 1e-8, 1.0)) * sw).mean())
        dl = probs
        dl[np.arange(len(y)), y] -= 1.0
        dl *= (sw[:, None] / float(len(y)))
        return dl, loss

    def step_adam(self, grads: dict, lr: float = 2.5e-3, wd: float = 1e-4) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.p:
            g = grads[k] + (wd * self.p[k] if k.startswith("W") else 0.0)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mh = self.m[k] / (1.0 - b1 ** self.t)
            vh = self.v[k] / (1.0 - b2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)

    def fit(self, X, ys, yt, yf, Xv, yvs, yvt, yvf, epochs: int = 22, bs: int = 256, fire_pos_w: float = 3.0) -> dict:
        rng = np.random.default_rng(7)
        ws = np.ones(3, dtype=np.float32)
        wt = np.ones(3, dtype=np.float32)
        wf = np.array([1.0, fire_pos_w], dtype=np.float32)
        best = -1.0
        best_p = {k: v.copy() for k, v in self.p.items()}
        best_detail = {}
        n = len(X)
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            for s in range(0, n, bs):
                idx = perm[s : s + bs]
                xb = X[idx]
                ls, lt, lf, (_, a1, a2) = self.forward(xb)
                ds, _ = self._head_grad(ls, ys[idx], ws)
                dt, _ = self._head_grad(lt, yt[idx], wt)
                df, _ = self._head_grad(lf, yf[idx], wf)
                da2 = ds @ self.p["Ws"].T + dt @ self.p["Wt"].T + df @ self.p["Wf"].T
                dz2 = da2 * (1.0 - a2 * a2)
                da1 = dz2 @ self.p["W2"].T
                dz1 = da1 * (1.0 - a1 * a1)
                self.step_adam({
                    "Ws": a2.T @ ds, "bs": ds.sum(0),
                    "Wt": a2.T @ dt, "bt": dt.sum(0),
                    "Wf": a2.T @ df, "bf": df.sum(0),
                    "W2": a1.T @ dz2, "b2": dz2.sum(0),
                    "W1": xb.T @ dz1, "b1": dz1.sum(0),
                })
            ls, lt, lf, _ = self.forward(Xv)
            ps, pt, pf = ls.argmax(1), lt.argmax(1), lf.argmax(1)
            sa, ta, fa = float((ps == yvs).mean()), float((pt == yvt).mean()), float((pf == yvf).mean())
            tp = int(((pf == 1) & (yvf == 1)).sum())
            fp = int(((pf == 1) & (yvf == 0)).sum())
            fn = int(((pf == 0) & (yvf == 1)).sum())
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            score = (sa + ta + f1) / 3.0
            if score > best:
                best = score
                best_p = {k: v.copy() for k, v in self.p.items()}
                best_detail = {"epoch": ep, "steer_acc": round(sa, 4), "thr_acc": round(ta, 4), "fire_acc": round(fa, 4), "fire_f1": round(f1, 4)}
        self.p = best_p
        return best_detail

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.p)


def main() -> None:
    t0 = time.perf_counter()
    print("[BC-FACTORED] Collecting 160-game Guided+ARv2/Expert+ARv2 teacher dataset...")
    X, ys, yt, yf, vids = [], [], [], [], []
    for g in range(160):
        n_a = 4 if g % 2 == 0 else 2
        n_o = 6 if g % 3 != 0 else 9
        env = KartEnvironment(num_agents=n_a, num_obstacles=n_o, max_steps=400, seed=18000 + g)
        obs = env.reset(seed=18000 + g)
        eg = lambda e=env: e
        teachers = {
            i: ObstacleAvoidanceV2Wrapper(
                StuckRecoveryV2Wrapper(GuidedTacticBot().act if i % 2 == 0 else ExpertBot(seed=g * 10 + i).act).act,
                eg,
                agent_id=i,
            ).act
            for i in range(n_a)
        }
        for _ in range(400):
            acts = {}
            for i in range(n_a):
                a = teachers[i](obs[i])
                acts[i] = a
                if i == 0 and env.karts[0].alive:
                    st, th, fr = decode_action(a)
                    X.append(featurize_ego(obs[0], compute_lidar_8(env, 0)))
                    ys.append(st); yt.append(th); yf.append(fr); vids.append(g)
            obs, _, d, _ = env.step(acts)
            if d[0]:
                break

    X = np.asarray(X, np.float32)
    ys, yt, yf, vids = map(lambda z: np.asarray(z, np.int64), (ys, yt, yf, vids))
    is_val = vids >= 136
    print(f"  samples={len(X)} train={(~is_val).sum()} val={is_val.sum()} fire_pos_rate={yf.mean()*100:.2f}%")

    model = FactoredMLP(in_dim=30, h1=160, h2=80, seed=42)
    best = model.fit(X[~is_val], ys[~is_val], yt[~is_val], yf[~is_val], X[is_val], ys[is_val], yt[is_val], yf[is_val], epochs=24, fire_pos_w=3.5)
    model.save(Path("models/bc_lidar30_factored.npz"))
    print(f"  BEST: {best}")

    # Evaluate in 80 paired duels vs RandomBot, Guided+RecV2, Guided+ARv2, Expert+ARv2
    evals = []
    for opp_kind in ("RandomBot", "Guided+RecV2", "Guided+ARv2", "Expert+ARv2"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = ha = hb = 0
        for p in range(40):
            seed = 25000 + p
            for swap in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                eg = lambda e=env: e
                pa = StuckRecoveryV2Wrapper(lambda o16: model.predict(featurize_ego(o16, compute_lidar_8(env, sa)))).act
                if opp_kind == "RandomBot":
                    pb = RandomBot(seed=seed * 10 + sb).act
                elif opp_kind == "Guided+RecV2":
                    pb = StuckRecoveryV2Wrapper(GuidedTacticBot().act).act
                elif opp_kind == "Guided+ARv2":
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
                else:
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, eg, agent_id=sb).act
                tr = {0: 0.0, 1: 0.0}
                st = 0
                for _ in range(450):
                    obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                    tr[0] += r[0]; tr[1] += r[1]
                    if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                        st += 1
                    if d[0]:
                        break
                ka, kb = env.karts[sa], env.karts[sb]
                ea += ka.eliminations; eb += kb.eliminations
                ha += ka.hits; hb += kb.hits; stuck_l.append(st / 450)
                rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(40)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(40)]
        row = {
            "opponent": opp_kind,
            "games": 80,
            "reward_wr": bootstrap_ci(pr_r),
            "combat_wr": bootstrap_ci(pr_c),
            "elims": f"{ea}-{eb}",
            "hits": f"{ha}-{hb}",
            "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2),
        }
        evals.append(row)
        print(f"  vs {opp_kind:14s}: rew={row['reward_wr']['mean']*100:5.1f}% cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:6s} H={row['hits']:8s} stuck={row['stuck_pct']:4.1f}%")

    # Also test 4P FFA (40 rotated games)
    ffa_wins = ffa_elims = ffa_hits = ffa_deaths = 0
    for s in range(10):
        seed = 29000 + s
        for rot in range(4):
            lineup = ["Student30", "Guided+ARv2", "Expert+ARv2", "RandomBot"]
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "Student30":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: model.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                elif nm == "Expert+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + i).act).act, eg, agent_id=i).act
                else:
                    pols[i] = RandomBot(seed=seed * 10 + i).act
            tr = {i: 0.0 for i in range(4)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(4)})
                for i in range(4):
                    tr[i] += r[i]
                if d[0]:
                    break
            si = order.index("Student30")
            if tr[si] >= max(tr.values()) - 1e-9:
                ffa_wins += 1
            ffa_elims += env.karts[si].eliminations
            ffa_hits += env.karts[si].hits
            ffa_deaths += env.karts[si].deaths
    ffa_res = {"games": 40, "wins": ffa_wins, "wr": round(ffa_wins / 40, 4), "elims": ffa_elims, "hits": ffa_hits, "deaths": ffa_deaths}
    print(f"  4P FFA (40 games) : WR={ffa_wins/40*100:5.1f}% E={ffa_elims} H={ffa_hits} D={ffa_deaths}")

    out = Path("experiments/bc_lidar30_factored_eval.json")
    out.write_text(json.dumps({"samples": int(len(X)), "fire_pos_rate": round(float(yf.mean()), 4), "best_val": best, "duels": evals, "ffa_4p": ffa_res, "elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
