"""OMEGA Zero-GPU Architecture Ablation: Distill Ensemble_VH -> Recurrent GRU Student (437k params).

Also completes missing baseline duel cells for `best_distilled_vh.pt` (vs RandomBot, Expert+ARv2, DAggerR2)
so every champion row in KART-9000 has 100% complete locked-test coverage.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_champs_b5_and_endurance import load_fac, run_paired_series
from scripts.eval_dagger_b5_and_8p import load_dagger
from scripts.eval_gru_ppo_canonical import FactoredGRUActorCritic, GRUPolicy
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


@torch.no_grad()
def teacher_probs(models, weights, x_t):
    ps = pt = pf = 0.0
    for m, w in zip(models, weights):
        ls, lt, lf, _ = m(x_t)
        ps = ps + w * F.softmax(ls, dim=-1)
        pt = pt + w * F.softmax(lt, dim=-1)
        pf = pf + w * F.softmax(lf, dim=-1)
    return ps, pt, pf


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    dagger = load_dagger(Path("models/dagger_lidar30_r2.npz"))
    teachers = [m_vec, m_ffa, m_8p]
    w_vh = (0.50, 0.25, 0.25)

    # 1. Fill missing baseline cells for best_distilled_vh.pt (100 paired games each)
    print("[DISTILL-BASELINES] best_distilled_vh.pt vs RandomBot / Expert+ARv2 / DAggerR2:")
    extra_duels = []
    for opp in ("RandomBot", "Expert+ARv2", "DAggerR2"):
        def make_pb(env, sb, seed, sw, o=opp):
            if o == "RandomBot":
                return RandomBot(seed=seed * 10 + sb).act
            if o == "Expert+ARv2":
                return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + sb).act).act, lambda e=env: e, agent_id=sb).act
            return StuckRecoveryV2Wrapper(lambda o16: dagger.predict(featurize_ego(o16, compute_lidar_8(env, sb)))).act
        r = run_paired_series(
            lambda env, sa, seed, sw: (lambda o16: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, sa)))),
            make_pb, n_pairs=50, seed_base=70000, max_steps=450, shift="nominal",
        )
        r["matchup"] = f"Distilled_VH vs {opp}"
        extra_duels.append(r)
        print(f"  {r['matchup']:30s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    # 2. Collect sequential trajectory chunks (T=32) for Recurrent GRU distillation
    rng = np.random.default_rng(303)
    T = 32
    chunks_x: list[np.ndarray] = []
    scenarios = [(2, 6, False, 80), (2, 12, False, 30), (2, 6, True, 30), (4, 6, False, 50), (8, 6, False, 30)]
    print("\n[GRU-DISTILL] Collecting sequential T=32 chunks across 2P/4P/8P/shifts...")
    for n_ag, n_obs, slip, eps in scenarios:
        for _ in range(eps):
            seed = int(rng.integers(300000, 950000))
            env = KartEnvironment(num_agents=n_ag, num_obstacles=n_obs, num_pickups=8 if n_ag == 8 else 4, max_steps=256, seed=seed)
            obs = env.reset(seed=seed)
            if slip:
                env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
            pols = {}
            for i in range(n_ag):
                rp = int(rng.integers(0, 10))
                if rp < 4:
                    pols[i] = lambda o16, aid=i: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif rp < 6:
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif rp < 8:
                    pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
                else:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=i).act
            buf = []
            for _step in range(256):
                buf.append(featurize_ego(obs[0], compute_lidar_8(env, 0)))
                obs, _, d, _ = env.step({i: pols[i](obs[i]) for i in range(n_ag)})
                if len(buf) == T:
                    chunks_x.append(np.stack(buf, axis=0))
                    buf = []
                if d[0]:
                    break
    XC = np.stack(chunks_x, axis=0).astype(np.float32)  # (N, T, 30)
    N = XC.shape[0]
    print(f"  collected {N} chunks x T={T} = {N*T:,} sequential steps")

    # Label with Ensemble_VH soft probabilities
    X_flat = torch.from_numpy(XC.reshape(-1, 30))
    ps_l, pt_l, pf_l = [], [], []
    with torch.no_grad():
        for s in range(0, X_flat.shape[0], 4096):
            ps, pt, pf = teacher_probs(teachers, w_vh, X_flat[s : s + 4096])
            ps_l.append(ps); pt_l.append(pt); pf_l.append(pf)
    PS = torch.cat(ps_l).reshape(N, T, 3)
    PT = torch.cat(pt_l).reshape(N, T, 3)
    PF = torch.cat(pf_l).reshape(N, T, 2)
    X_t = torch.from_numpy(XC)

    perm = torch.randperm(N)
    n_val = max(16, N // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    gru = FactoredGRUActorCritic(obs_dim=30, hidden=256)
    opt = torch.optim.AdamW(gru.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mb = 64
    best_kl = 1e9
    best_sd = None
    hist = []
    print(f"[GRU-DISTILL] Training GRU ({sum(p.numel() for p in gru.parameters()):,} params, {tr_idx.numel()} tr / {n_val} val chunks, {epochs} ep)...")
    for ep in range(1, epochs + 1):
        gru.train()
        p_tr = tr_idx[torch.randperm(tr_idx.numel())]
        tl = nb = 0.0
        for s in range(0, p_tr.numel(), mb):
            idx = p_tr[s : s + mb]
            h = torch.zeros(idx.numel(), 256)
            loss = torch.tensor(0.0)
            for t in range(T):
                h = gru.gru(gru.enc(X_t[idx, t]), h)
                p = gru.post(h)
                loss = loss + (
                    F.kl_div(F.log_softmax(gru.steer(p), -1), PS[idx, t], reduction="batchmean")
                    + F.kl_div(F.log_softmax(gru.throttle(p), -1), PT[idx, t], reduction="batchmean")
                    + F.kl_div(F.log_softmax(gru.fire(p), -1), PF[idx, t], reduction="batchmean")
                )
            loss = loss / T
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
            opt.step()
            tl += float(loss.item()); nb += 1
        sched.step()

        gru.eval()
        with torch.no_grad():
            h = torch.zeros(val_idx.numel(), 256)
            vkl = sa = ta = fa = 0.0
            for t in range(T):
                h = gru.gru(gru.enc(X_t[val_idx, t]), h)
                p = gru.post(h)
                ls, lt, lf = gru.steer(p), gru.throttle(p), gru.fire(p)
                vkl += float(
                    F.kl_div(F.log_softmax(ls, -1), PS[val_idx, t], reduction="batchmean")
                    + F.kl_div(F.log_softmax(lt, -1), PT[val_idx, t], reduction="batchmean")
                    + F.kl_div(F.log_softmax(lf, -1), PF[val_idx, t], reduction="batchmean")
                )
                sa += float((ls.argmax(-1) == PS[val_idx, t].argmax(-1)).float().mean())
                ta += float((lt.argmax(-1) == PT[val_idx, t].argmax(-1)).float().mean())
                fa += float((lf.argmax(-1) == PF[val_idx, t].argmax(-1)).float().mean())
            vkl /= T; sa /= T; ta /= T; fa /= T
        row = {"ep": ep, "tr_kl": round(tl / max(1, nb), 5), "val_kl": round(vkl, 5), "s_agr": round(sa, 4), "t_agr": round(ta, 4), "f_agr": round(fa, 4)}
        hist.append(row)
        print(f"  ep={ep:02d} tr_kl={row['tr_kl']:.5f} val_kl={row['val_kl']:.5f} agr=(s={sa:.3f}, t={ta:.3f}, f={fa:.3f})")
        if vkl < best_kl:
            best_kl = vkl
            best_sd = {k: v.detach().clone() for k, v in gru.state_dict().items()}

    gru.load_state_dict(best_sd)
    gru.eval()
    ckpt_p = Path("experiments/distilled_gru_eval/best_distilled_gru.pt")
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_sd, "arch": "gru", "obs_dim": 30, "hidden": 256, "best_val_kl": round(best_kl, 5)}, ckpt_p)

    # 3. Single-thread canonical benchmark
    torch.set_num_threads(1)
    env_l = KartEnvironment(num_agents=8, num_obstacles=6, max_steps=100, seed=42)
    obs_l = env_l.reset(seed=42)
    gp = GRUPolicy(gru, env_l, 0)
    for _ in range(20):
        _ = gp(obs_l[0])
    lats = []
    for _ in range(1000):
        ts = time.perf_counter()
        _ = gp(obs_l[0])
        lats.append((time.perf_counter() - ts) * 1000.0)
    lat = {"p50_ms": round(float(np.percentile(lats, 50)), 4), "p95_ms": round(float(np.percentile(lats, 95)), 4)}
    print(f"\n[LATENCY] Distilled_GRU (437k) p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms")

    print("\n[B3] Distilled_GRU locked-test duels (100 paired games):")
    duels = []
    for opp in ("Distilled_VH", "VecPPO_v2_raw", "FFA_v2_raw", "8P_raw", "Guided+ARv2"):
        def make_pb(env, sb, seed, sw, o=opp):
            if o == "Distilled_VH":
                return lambda o16: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "VecPPO_v2_raw":
                return lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "FFA_v2_raw":
                return lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "8P_raw":
                return lambda o16: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, sb)))
            return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
        r = run_paired_series(
            lambda env, sa, seed, sw: GRUPolicy(gru, env, sa),
            make_pb, n_pairs=50, seed_base=70000, max_steps=450, shift="nominal",
        )
        r["matchup"] = f"Distilled_GRU vs {opp}"
        duels.append(r)
        print(f"  {r['matchup']:32s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    print("\n[B5-HARD] Distilled_GRU vs Guided+ARv2 (60 paired games/cell):")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        r = run_paired_series(
            lambda env, sa, seed, sw: GRUPolicy(gru, env, sa),
            lambda env, sb, seed, sw: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act,
            n_pairs=30, seed_base=130000, max_steps=450, shift=sh,
        )
        if sh == "nominal":
            nom = max(1e-6, r["combat_wr"]["mean"])
        r["shift"] = sh; r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3)
        b5.append(r)
        print(f"  {sh:15s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    out = Path("experiments/distilled_gru_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "distilled_vh_extra_duels": extra_duels, "gru_chunks": int(N), "train_history": hist, "best_val_kl": round(best_kl, 5), "latency": lat, "duels_b3": duels, "b5_vs_guided_arv2": b5}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
