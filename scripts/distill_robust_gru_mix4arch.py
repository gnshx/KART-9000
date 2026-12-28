"""Teacher-Student Dropout Distillation: Clean Mix_4Arch -> Robust Recurrent GRU (`best_robust_gru.pt`).

OMEGA Phase 9 Hypothesis:
  - Previous `Distilled_GRU` was trained on CLEAN Markovian states (so MLP beat it).
  - In `gru_mlp_ensemble_and_occlusion.json`, Recurrent `GRU_8P` held `ret=0.99` on 25% enemy-detection
    dropout while memoryless `Distilled_VH` crashed to `ret=0.82` (67 E vs 155 E nominal).
  - Here, the teacher `Mix_4Arch` sees the CLEAN observation sequence `x_clean` (stateful!), while
    the student GRU (warm-started from `best_gru_8p.pt`, 437k params, ~0.15ms p95) sees CORRUPTED
    sequences simulating real YOLO failures:
      * 35% chunks: random 25-40% enemy-detection dropout (`o16[9:12] = 0`)
      * 20% chunks: 3-step consecutive lidar blackout (`lidar8 = 0`)
      * 20% chunks: 25% frame freeze (hold previous frame)
      * 25% chunks: clean nominal (preserve sharp combat!)
  - Also evaluates zero-training `OcclusionAwareRouter` (uses `Mix_4Arch` when enemy visible,
    switches to warm `GRU_8P` when enemy drops!).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers.ensemble_champion import blend_action_probs
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_gru_mlp_ensemble_and_occlusion import (
    MixedArchPolicy,
    apply_occlusion,
    eval_ffa_lineup,
    load_fac,
    load_gru,
    make_specs,
)
from scripts.eval_gru_ppo_canonical import FactoredGRUActorCritic, GRUPolicy
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def corrupt_seq(o16_seq: np.ndarray, lid_seq: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    T = o16_seq.shape[0]
    out = np.empty((T, 30), dtype=np.float32)
    prev_o, prev_l = o16_seq[0].copy(), lid_seq[0].copy()
    p_drop = float(rng.uniform(0.25, 0.40))
    for t in range(T):
        o = o16_seq[t]
        l = lid_seq[t]
        if mode == "enemy_drop":
            if rng.random() < p_drop:
                o = o.copy()
                o[9:12] = 0.0
        elif mode == "lidar_blackout":
            if (t % 10) in (3, 4, 5):
                l = np.zeros_like(l)
        elif mode == "frame_freeze":
            if t > 0 and rng.random() < 0.25:
                o, l = prev_o, prev_l
            else:
                prev_o, prev_l = o.copy(), l.copy()
        elif mode == "mixed":
            if rng.random() < 0.20:
                o = o.copy()
                o[9:12] = 0.0
            if (t % 12) in (4, 5, 6):
                l = np.zeros_like(l)
        out[t] = featurize_ego(o, l)
    return out


class OcclusionAwareRouter:
    """Learned-specialist router: uses Mix_4Arch when enemy visible, warm GRU_8P when dropped."""

    def __init__(self, models: dict) -> None:
        self.mix = MixedArchPolicy(make_specs("Mix_4Arch", models))
        self.gru_m = models["gru"]
        self.h = torch.zeros(1, self.gru_m.hidden)

    @torch.no_grad()
    def act_step(self, o16_in: np.ndarray, lid_in: np.ndarray) -> int:
        x30 = featurize_ego(o16_in, lid_in)
        t = torch.from_numpy(x30).unsqueeze(0)
        # Keep GRU hidden state warm on EVERY step
        hn = self.gru_m.gru(self.gru_m.enc(t), self.h)
        self.h = hn
        enemy_visible = float(o16_in[11]) > 1e-4
        if enemy_visible:
            return self.mix.act_features(x30)
        # Also keep Mix_4Arch's internal GRU state synced via unused call? No, step act_features only if needed
        p = self.gru_m.post(hn)
        st = int(self.gru_m.steer(p).argmax(-1).item())
        th = int(self.gru_m.throttle(p).argmax(-1).item())
        pf = float(torch.softmax(self.gru_m.fire(p), dim=-1)[0, 1].item())
        return (st * 3 + th) * 2 + (1 if pf >= 0.45 else 0)


def eval_policy_occ(bot_name: str, models: dict, gru_student, occ_mode: str, games: int = 60, base_seed: int = 75000) -> dict:
    rew_sc, cbt_sc, stuck_l = [], [], []
    ea = eb = 0
    for p in range(games // 2):
        seed = base_seed + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e
            rng = np.random.default_rng(seed * 97 + swap)
            prev_st: dict = {}

            if bot_name == "Robust_GRU":
                pol = GRUPolicy(gru_student, env, sa)
                act_fn = lambda oi, li, p=pol: p.model.act_greedy(
                    torch.from_numpy(featurize_ego(oi, li)).unsqueeze(0), p.h
                )
            elif bot_name == "OcclusionRouter":
                rt = OcclusionAwareRouter(models)
                act_fn = None
            elif bot_name == "Distilled_VH":
                m_dis = models["dis"]
                act_fn = None
            else:
                raise ValueError(bot_name)

            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
            tr = {0: 0.0, 1: 0.0}
            al = sl = 0
            for step in range(450):
                la = compute_lidar_8(env, sa)
                oi, li = apply_occlusion(obs[sa], la, occ_mode, step, rng, prev_st)
                if bot_name == "Robust_GRU":
                    aa, pol.h = act_fn(oi, li)
                elif bot_name == "OcclusionRouter":
                    aa = rt.act_step(oi, li)
                else:
                    aa = predict_v2(m_dis, featurize_ego(oi, li))
                obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive:
                    al += 1
                    if math.hypot(ka.vx, ka.vy) < 1.0:
                        sl += 1
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations; eb += kb.eliminations
            stuck_l.append(sl / max(1, al))
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(games // 2)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(games // 2)]
    return {
        "occ_mode": occ_mode,
        "games": games,
        "reward_wr": bootstrap_ci(pr_r),
        "combat_wr": bootstrap_ci(pr_c),
        "elims": f"{ea}-{eb}",
        "slow_pct": round(float(np.mean(stuck_l)) * 100, 2),
    }


def eval_duel_vs_model(gru_student, opp_model, opp_kind: str, games: int = 100, base_seed: int = 70000) -> dict:
    rew_sc, cbt_sc, stuck_l = [], [], []
    ea = eb = 0
    for p in range(games // 2):
        seed = base_seed + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            pa = GRUPolicy(gru_student, env, sa)
            if opp_kind == "guided":
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
            else:
                pb = lambda o16, aid=sb: predict_v2(opp_model, featurize_ego(o16, compute_lidar_8(env, aid)))
            tr = {0: 0.0, 1: 0.0}; al = sl = 0
            for _ in range(450):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive:
                    al += 1
                    if math.hypot(ka.vx, ka.vy) < 1.0:
                        sl += 1
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations; eb += kb.eliminations; stuck_l.append(sl / max(1, al))
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(games // 2)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(games // 2)]
    return {"games": games, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "slow_pct": round(float(np.mean(stuck_l)) * 100, 2)}


def eval_ffa_with_robust(lineup: list[str], models: dict, gru_student, seed_sets: int, base_seed: int, num_pickups: int = 8) -> dict:
    n = len(lineup)
    stats = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in lineup}
    tot = seed_sets * n
    for s in range(seed_sets):
        seed = base_seed + s
        for rot in range(n):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=n, num_obstacles=6, num_pickups=num_pickups, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "Robust_GRU":
                    pols[i] = GRUPolicy(gru_student, env, i)
                else:
                    pc = MixedArchPolicy(make_specs(nm, models))
                    pols[i] = lambda o16, aid=i, pc=pc: pc.act_features(featurize_ego(o16, compute_lidar_8(env, aid)))
            tr = {i: 0.0 for i in range(n)}; al = {i: 0 for i in range(n)}; sl = {i: 0 for i in range(n)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(n)})
                for i in range(n):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                            sl[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(n), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]
                stats[nm]["wins"] += int(pl == 1); stats[nm]["rews"].append(tr[i]); stats[nm]["places"].append(pl)
                stats[nm]["elims"] += env.karts[i].eliminations; stats[nm]["deaths"] += env.karts[i].deaths
                stats[nm]["stuck"].append(sl[i] / max(1, al[i]))
    return {
        k: {
            "win_rate": round(v["wins"] / tot, 4),
            "mean_placement": round(float(np.mean(v["places"])), 2),
            "avg_reward": round(float(np.mean(v["rews"])), 3),
            "elims": v["elims"],
            "deaths": v["deaths"],
            "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2),
        }
        for k, v in stats.items()
    }


def main() -> None:
    torch.set_num_threads(12)
    torch.manual_seed(42)
    t0 = time.perf_counter()

    models = {
        "vec": load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt")),
        "ffa": load_fac(Path("models/checkpoints/best_ffa_v2.pt")),
        "8p": load_fac(Path("models/checkpoints/best_8p_v2.pt")),
        "dis": load_fac(Path("models/checkpoints/best_distilled_vh.pt")),
        "gru": load_gru(Path("models/checkpoints/best_gru_8p.pt")),
    }

    # 1. Collect T=32 sequential chunks labeled by CLEAN stateful Mix_4Arch teacher
    rng = np.random.default_rng(2026)
    T = 32
    raw_o: list[np.ndarray] = []
    raw_l: list[np.ndarray] = []
    t_ps: list[np.ndarray] = []
    t_pt: list[np.ndarray] = []
    t_pf: list[np.ndarray] = []

    scenarios = [(2, 6, False, 100), (2, 12, False, 35), (2, 6, True, 35), (4, 6, False, 60), (8, 6, False, 40)]
    print("[ROBUST-GRU] Collecting T=32 clean teacher-labeled sequences (Mix_4Arch)...")
    with torch.no_grad():
        for n_ag, n_obs, slip, eps in scenarios:
            for _ in range(eps):
                seed = int(rng.integers(400000, 990000))
                env = KartEnvironment(num_agents=n_ag, num_obstacles=n_obs, num_pickups=8 if n_ag == 8 else 4, max_steps=256, seed=seed)
                obs = env.reset(seed=seed)
                if slip:
                    env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
                teacher0 = MixedArchPolicy(make_specs("Mix_4Arch", models))
                pols = {}
                for i in range(1, n_ag):
                    rp = int(rng.integers(0, 10))
                    if rp < 3:
                        pols[i] = lambda o16, aid=i: predict_v2(models["dis"], featurize_ego(o16, compute_lidar_8(env, aid)))
                    elif rp < 5:
                        pols[i] = lambda o16, aid=i: predict_v2(models["vec"], featurize_ego(o16, compute_lidar_8(env, aid)))
                    elif rp < 7:
                        pols[i] = lambda o16, aid=i: predict_v2(models["8p"], featurize_ego(o16, compute_lidar_8(env, aid)))
                    else:
                        pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=i).act

                bo, bl, bps, bpt, bpf = [], [], [], [], []
                for _step in range(256):
                    o0 = obs[0]
                    l0 = compute_lidar_8(env, 0)
                    x30 = featurize_ego(o0, l0)
                    xt = torch.from_numpy(x30).unsqueeze(0)
                    probs = []
                    for idx, (kind, m, w) in enumerate(teacher0.specs):
                        if kind == "gru":
                            hn = m.gru(m.enc(xt), teacher0.h[idx])
                            teacher0.h[idx] = hn
                            p = m.post(hn)
                            ls, lt, lf = m.steer(p), m.throttle(p), m.fire(p)
                        else:
                            ls, lt, lf, _ = m(xt)
                        probs.append((
                            torch.softmax(ls, -1)[0].numpy(),
                            torch.softmax(lt, -1)[0].numpy(),
                            torch.softmax(lf, -1)[0].numpy(),
                        ))
                    ps_s = sum(w * pr[0] for (_, _, w), pr in zip(teacher0.specs, probs))
                    pt_s = sum(w * pr[1] for (_, _, w), pr in zip(teacher0.specs, probs))
                    pf_s = sum(w * pr[2] for (_, _, w), pr in zip(teacher0.specs, probs))
                    a0 = blend_action_probs(probs, teacher0.weights, fire_thresh=0.45)

                    bo.append(o0.copy()); bl.append(l0.copy())
                    bps.append(ps_s); bpt.append(pt_s); bpf.append(pf_s)
                    if len(bo) == T:
                        raw_o.append(np.stack(bo)); raw_l.append(np.stack(bl))
                        t_ps.append(np.stack(bps)); t_pt.append(np.stack(bpt)); t_pf.append(np.stack(bpf))
                        bo, bl, bps, bpt, bpf = [], [], [], [], []

                    acts = {0: a0}
                    for i in range(1, n_ag):
                        acts[i] = pols[i](obs[i])
                    obs, _, d, _ = env.step(acts)
                    if d[0]:
                        break

    N = len(raw_o)
    print(f"  collected {N} chunks x T={T} = {N*T:,} sequential steps")

    # Build corrupted student inputs matching YOLO dropout modes
    modes = ("clean", "enemy_drop", "lidar_blackout", "frame_freeze", "mixed")
    probs_m = (0.25, 0.30, 0.15, 0.15, 0.15)
    XC_noisy = np.empty((N, T, 30), dtype=np.float32)
    XC_clean = np.empty((N, T, 30), dtype=np.float32)
    for i in range(N):
        md = str(rng.choice(modes, p=probs_m))
        XC_noisy[i] = corrupt_seq(raw_o[i], raw_l[i], md, rng)
        for t in range(T):
            XC_clean[i, t] = featurize_ego(raw_o[i][t], raw_l[i][t])

    X_t = torch.from_numpy(XC_noisy)
    X_cl_t = torch.from_numpy(XC_clean)
    PS = torch.from_numpy(np.stack(t_ps).astype(np.float32))
    PT = torch.from_numpy(np.stack(t_pt).astype(np.float32))
    PF = torch.from_numpy(np.stack(t_pf).astype(np.float32))

    perm = torch.randperm(N)
    n_val = max(32, N // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # 2. Warm-start Robust_GRU from best_gru_8p.pt (inherits 20M steps RL!)
    student = FactoredGRUActorCritic(obs_dim=30, hidden=256)
    ck_g = torch.load(Path("models/checkpoints/best_gru_8p.pt"), map_location="cpu", weights_only=False)
    student.load_state_dict(ck_g["state_dict"])
    opt = torch.optim.AdamW(student.parameters(), lr=6e-4, weight_decay=1e-4)
    epochs = 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mb = 64
    best_kl = 1e9
    best_sd = None
    hist = []
    print(f"[ROBUST-GRU] Training warm-started GRU ({tr_idx.numel()} tr / {n_val} val chunks, {epochs} ep)...")
    for ep in range(1, epochs + 1):
        student.train()
        p_tr = tr_idx[torch.randperm(tr_idx.numel())]
        tl = nb = 0.0
        for s in range(0, p_tr.numel(), mb):
            idx = p_tr[s : s + mb]
            h = torch.zeros(idx.numel(), 256)
            loss = torch.tensor(0.0)
            for t in range(T):
                h = student.gru(student.enc(X_t[idx, t]), h)
                p = student.post(h)
                loss = loss + (
                    F.kl_div(F.log_softmax(student.steer(p), -1), PS[idx, t], reduction="batchmean")
                    + F.kl_div(F.log_softmax(student.throttle(p), -1), PT[idx, t], reduction="batchmean")
                    + F.kl_div(F.log_softmax(student.fire(p), -1), PF[idx, t], reduction="batchmean")
                )
            loss = loss / T
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            tl += float(loss.item()); nb += 1
        sched.step()

        student.eval()
        with torch.no_grad():
            def val_stats(X_in):
                h = torch.zeros(val_idx.numel(), 256)
                vkl = sa = ta = fa = 0.0
                for t in range(T):
                    h = student.gru(student.enc(X_in[val_idx, t]), h)
                    p = student.post(h)
                    ls, lt, lf = student.steer(p), student.throttle(p), student.fire(p)
                    vkl += float(
                        F.kl_div(F.log_softmax(ls, -1), PS[val_idx, t], reduction="batchmean")
                        + F.kl_div(F.log_softmax(lt, -1), PT[val_idx, t], reduction="batchmean")
                        + F.kl_div(F.log_softmax(lf, -1), PF[val_idx, t], reduction="batchmean")
                    )
                    sa += float((ls.argmax(-1) == PS[val_idx, t].argmax(-1)).float().mean())
                    ta += float((lt.argmax(-1) == PT[val_idx, t].argmax(-1)).float().mean())
                    fa += float((lf.argmax(-1) == PF[val_idx, t].argmax(-1)).float().mean())
                return vkl / T, sa / T, ta / T, fa / T
            vkl_n, sa, ta, fa = val_stats(X_t)
            vkl_c, _, _, _ = val_stats(X_cl_t)
        row = {"ep": ep, "tr_kl": round(tl / nb, 4), "val_kl_noisy": round(vkl_n, 4), "val_kl_clean": round(vkl_c, 4), "s_agr": round(sa, 4), "t_agr": round(ta, 4), "f_agr": round(fa, 4)}
        hist.append(row)
        print(f"  ep={ep:02d} tr={row['tr_kl']:.4f} val_noisy={row['val_kl_noisy']:.4f} val_clean={row['val_kl_clean']:.4f} agr=({sa*100:.1f}%,{ta*100:.1f}%,{fa*100:.1f}%)")
        if vkl_n < best_kl:
            best_kl = vkl_n
            best_sd = {k: v.clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_sd)
    student.eval()
    ckpt_out = Path("experiments/robust_gru_mix4arch/best_robust_gru.pt")
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_sd, "obs_dim": 30, "hidden": 256, "teacher": "Mix_4Arch", "best_val_kl_noisy": round(best_kl, 5)}, ckpt_out)

    # Switch to 1 thread for canonical eval latency consistency
    torch.set_num_threads(1)

    # 3. Latency check
    env_l = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=100, seed=42)
    ol = env_l.reset(seed=42)
    gp = GRUPolicy(student, env_l, 0)
    for _ in range(20):
        _ = gp(ol[0])
    lats = []
    for _ in range(1000):
        ts = time.perf_counter()
        _ = gp(ol[0])
        lats.append((time.perf_counter() - ts) * 1000.0)
    lat = {"p50_ms": round(float(np.percentile(lats, 50)), 4), "p95_ms": round(float(np.percentile(lats, 95)), 4), "max_hz_est": round(1000.0 / float(np.mean(lats)), 1)}
    print(f"\n[LATENCY] Robust_GRU p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms (~{lat['max_hz_est']} Hz)")

    # 4. Canonical B3 Duels (100g/pair)
    print("\n[EVAL-B3] Robust_GRU nominal duels (100 paired games):")
    duels = {}
    for nm, mdl, kind in [("Guided+ARv2", None, "guided"), ("VecPPO_v2", models["vec"], "mlp"), ("Distilled_VH", models["dis"], "mlp")]:
        r = eval_duel_vs_model(student, mdl, kind, games=100, base_seed=70000)
        duels[nm] = r
        print(f"  Robust_GRU vs {nm:14s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    # 5. B4-8P & B4-4P Showdown
    print("\n[EVAL-8P] 8-Player FFA (80 rotated games):")
    f8 = eval_ffa_with_robust(["Robust_GRU", "Mix_4Arch", "Mix_DG", "Ensemble_VH", "Distilled_VH", "GRU_8P", "8P_raw", "FFA_v2"], models, student, seed_sets=10, base_seed=90000, num_pickups=8)
    for k, r in sorted(f8.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    print("\n[EVAL-4P] 4-Player FFA (100 rotated games):")
    f4 = eval_ffa_with_robust(["Robust_GRU", "Mix_4Arch", "Distilled_VH", "VecPPO_v2"], models, student, seed_sets=25, base_seed=120000, num_pickups=6)
    for k, r in sorted(f4.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    # 6. Occlusion Showdown (identical seeds 75000 vs Guided+ARv2!)
    print("\n[EVAL-OCCLUSION] Robust_GRU vs OcclusionRouter vs Distilled_VH (60g/cell, seeds 75000):")
    occ = {}
    for bn in ("Robust_GRU", "OcclusionRouter"):
        occ[bn] = {}
        nom_c = None
        for md in ("nominal", "lidar_blackout_3step", "enemy_dropout_25pct", "frame_freeze_30pct"):
            r = eval_policy_occ(bn, models, student, md, games=60, base_seed=75000)
            if md == "nominal":
                nom_c = max(1e-6, r["combat_wr"]["mean"])
            r["combat_retention"] = round(r["combat_wr"]["mean"] / nom_c, 3)
            occ[bn][md] = r
            print(f"  {bn:16s} | {md:20s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    rep = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "chunks": N,
        "steps": N * T,
        "best_val_kl_noisy": round(best_kl, 5),
        "history": hist,
        "latency": lat,
        "duels_b3": duels,
        "ffa_8p": f8,
        "ffa_4p": f4,
        "occlusion_vs_guided": occ,
    }
    p_out = Path("experiments/robust_gru_mix4arch_eval.json")
    p_out.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Saved {p_out} in {rep['elapsed_s']}s")


if __name__ == "__main__":
    main()
