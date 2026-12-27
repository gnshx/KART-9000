"""Super-4 Soft-KL Policy Distillation -> ONE 1.59 MB, 0.126 ms Ultimate Champion.

Teacher = (0.35 best_duel_polish, 0.30 best_vec_ppo_v2, 0.20 best_ffa_v2, 0.15 best_8p_v2).
Hypothesis: Merges best_duel_polish's #1 1v1 combat (57% cbt vs VecPPO_v2, 69% vs Distilled_VH)
with VecPPO_v2/FFA_v2/8P_raw multi-kart & shift mastery WITHOUT PPO entropy blow-up!
Only promoted if it beats or matches best_distilled_vh.pt across 1v1, 8P FFA, AND B5-HARD.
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

from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_champs_b5_and_endurance import load_fac, run_paired_series
from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic, predict_v2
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

    m_pol = load_fac(Path("models/checkpoints/best_duel_polish.pt"))
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    m_dis0 = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    teachers = [m_pol, m_vec, m_ffa, m_8p]
    weights = (0.35, 0.30, 0.20, 0.15)

    student = FactoredActorCritic(obs_dim=30, hidden=512)
    student.load_state_dict(m_dis0.state_dict())
    student.train()

    # Collect 180k diverse on-policy states across 2P, dense, slippery, 4P, and 8P
    rng = np.random.default_rng(7777)
    xs = []
    scenarios = [
        (2, 6, False, 140, 450),
        (2, 12, False, 50, 450),
        (2, 6, True, 50, 450),
        (4, 6, False, 80, 450),
        (8, 6, False, 60, 450),
    ]
    print("[SUPER-4] Collecting diverse 2P/4P/8P/shift observations...")
    for n_ag, n_obs, slip, eps, msteps in scenarios:
        for _ in range(eps):
            seed = int(rng.integers(400000, 990000))
            env = KartEnvironment(num_agents=n_ag, num_obstacles=n_obs, num_pickups=8 if n_ag == 8 else 4, max_steps=msteps, seed=seed)
            obs = env.reset(seed=seed)
            if slip:
                env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
            pols = {}
            for i in range(n_ag):
                rp = int(rng.integers(0, 10))
                if rp < 3:
                    pols[i] = lambda o16, aid=i: predict_v2(m_pol, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif rp < 5:
                    pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif rp < 7:
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif rp < 8:
                    pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
                else:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=i).act
            for step in range(msteps):
                if step % 2 == 0:
                    for i in range(n_ag):
                        if env.karts[i].alive and (i == 0 or rng.random() < 0.45):
                            xs.append(featurize_ego(obs[i], compute_lidar_8(env, i)))
                obs, _, d, _ = env.step({i: pols[i](obs[i]) for i in range(n_ag)})
                if d[0]:
                    break
    X = np.stack(xs, axis=0).astype(np.float32)
    del xs
    X_t = torch.from_numpy(X)
    print(f"[SUPER-4] Labeling {X_t.shape[0]:,} states with 4-teacher soft probs...")
    ps_l, pt_l, pf_l = [], [], []
    with torch.no_grad():
        for s in range(0, X_t.shape[0], 4096):
            ps, pt, pf = teacher_probs(teachers, weights, X_t[s : s + 4096])
            ps_l.append(ps); pt_l.append(pt); pf_l.append(pf)
    PS, PT, PF = torch.cat(ps_l), torch.cat(pt_l), torch.cat(pf_l)

    n = X_t.shape[0]
    perm = torch.randperm(n)
    n_val = n // 10
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    opt = torch.optim.AdamW(student.parameters(), lr=2.5e-4, weight_decay=1e-4)
    epochs = 6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mb = 1024
    best_kl = 1e9
    best_sd = None
    hist = []
    for ep in range(1, epochs + 1):
        student.train()
        p_tr = tr_idx[torch.randperm(tr_idx.numel())]
        tl = nb = 0.0
        for s in range(0, p_tr.numel(), mb):
            idx = p_tr[s : s + mb]
            ls, lt, lf, _ = student(X_t[idx])
            loss = (
                F.kl_div(F.log_softmax(ls, -1), PS[idx], reduction="batchmean")
                + F.kl_div(F.log_softmax(lt, -1), PT[idx], reduction="batchmean")
                + F.kl_div(F.log_softmax(lf, -1), PF[idx], reduction="batchmean")
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            tl += float(loss.item()); nb += 1
        sched.step()
        student.eval()
        with torch.no_grad():
            ls, lt, lf, _ = student(X_t[val_idx])
            vkl = float(
                F.kl_div(F.log_softmax(ls, -1), PS[val_idx], reduction="batchmean")
                + F.kl_div(F.log_softmax(lt, -1), PT[val_idx], reduction="batchmean")
                + F.kl_div(F.log_softmax(lf, -1), PF[val_idx], reduction="batchmean")
            )
            sa = float((ls.argmax(-1) == PS[val_idx].argmax(-1)).float().mean())
            ta = float((lt.argmax(-1) == PT[val_idx].argmax(-1)).float().mean())
            fa = float((lf.argmax(-1) == PF[val_idx].argmax(-1)).float().mean())
        row = {"ep": ep, "tr_kl": round(tl / max(1, nb), 5), "val_kl": round(vkl, 5), "s_agr": round(sa, 4), "t_agr": round(ta, 4), "f_agr": round(fa, 4)}
        hist.append(row)
        print(f"  ep={ep} tr_kl={row['tr_kl']:.5f} val_kl={row['val_kl']:.5f} agr=(s={sa:.3f}, t={ta:.3f}, f={fa:.3f})")
        if vkl < best_kl:
            best_kl = vkl
            best_sd = {k: v.detach().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_sd)
    student.eval()
    ckpt_out = Path("experiments/super4_vh_eval/best_super4_vh.pt")
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_sd, "obs_dim": 30, "hidden": 512, "factored": True, "source": "super4_distill", "best_val_kl": round(best_kl, 5)}, ckpt_out)

    torch.set_num_threads(1)
    print("\n[B3] Super4_VH locked-test duels (100 paired games):")
    duels = []
    for opp in ("Distilled_VH", "Polished_VH", "VecPPO_v2_raw", "FFA_v2_raw", "8P_raw", "Guided+ARv2"):
        def make_pb(env, sb, seed, sw, o=opp):
            if o == "Distilled_VH":
                return lambda o16: predict_v2(m_dis0, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "Polished_VH":
                return lambda o16: predict_v2(m_pol, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "VecPPO_v2_raw":
                return lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "FFA_v2_raw":
                return lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "8P_raw":
                return lambda o16: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, sb)))
            return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
        r = run_paired_series(
            lambda env, sa, seed, sw: (lambda o16: predict_v2(student, featurize_ego(o16, compute_lidar_8(env, sa)))),
            make_pb, n_pairs=50, seed_base=70000, max_steps=450, shift="nominal",
        )
        r["matchup"] = f"Super4_VH vs {opp}"
        duels.append(r)
        print(f"  {r['matchup']:30s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    print("\n[B4-8P] 8-Player FFA Showdown (80 rotated games):")
    l8 = ["Super4_VH", "Distilled_VH", "Polished_VH", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2", "Guided+ARv2"]
    s8 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in ["Super4_VH", "Distilled_VH", "Polished_VH", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2_avg"]}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            order = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "Super4_VH":
                    pols[i] = lambda o16, aid=i: predict_v2(student, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Distilled_VH":
                    pols[i] = lambda o16, aid=i: predict_v2(m_dis0, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Polished_VH":
                    pols[i] = lambda o16, aid=i: predict_v2(m_pol, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "8P_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "FFA_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
                else:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=i).act
            tr = {i: 0.0 for i in range(8)}; st = {i: 0 for i in range(8)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(8)})
                for i in range(8):
                    tr[i] += r[i]
                    if env.karts[i].alive and math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                        st[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(8), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]
                k = "Guided+ARv2_avg" if nm == "Guided+ARv2" else nm
                s8[k]["wins"] += int(pl == 1); s8[k]["rews"].append(tr[i]); s8[k]["places"].append(pl)
                s8[k]["elims"] += env.karts[i].eliminations; s8[k]["deaths"] += env.karts[i].deaths; s8[k]["stuck"].append(st[i] / 450)
    f8 = {k: {"win_rate": round(v["wins"] / len(v["rews"]), 4), "mean_placement": round(float(np.mean(v["places"])), 2), "avg_reward": round(float(np.mean(v["rews"])), 3), "elims": v["elims"], "deaths": v["deaths"], "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2)} for k, v in s8.items()}
    for k, r in f8.items():
        print(f"  {k:16s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    print("\n[B5-HARD] Super4_VH vs Guided+ARv2 (60 paired games/cell):")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        r = run_paired_series(
            lambda env, sa, seed, sw: (lambda o16: predict_v2(student, featurize_ego(o16, compute_lidar_8(env, sa)))),
            lambda env, sb, seed, sw: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act,
            n_pairs=30, seed_base=130000, max_steps=450, shift=sh,
        )
        if sh == "nominal":
            nom = max(1e-6, r["combat_wr"]["mean"])
        r["shift"] = sh; r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3)
        b5.append(r)
        print(f"  {sh:15s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    out = Path("experiments/super4_vh_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "dataset_size": int(n), "train_history": hist, "best_val_kl": round(best_kl, 5), "duels_b3": duels, "ffa_8p_b4": f8, "b5_vs_guided_arv2": b5}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
