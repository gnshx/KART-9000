"""OMEGA Zero-GPU Policy Distillation: Ensemble_VH (3x1.59MB) -> Single FactoredActorCritic (1.59MB).

Uses soft-label KL distillation over all 3 factored heads (steer=3, throttle=3, fire=2) on
diverse 2P + 4P + 8P + domain-shifted (dense_obstacles, slippery_fast) on-policy DAgger rollouts.
Warm-starts the student from `best_vec_ppo_v2.pt` so it inherits 1v1 sharpness while absorbing
Ensemble_VH's multi-kart FFA & shift robustness — then evaluates the distilled single checkpoint
head-to-head against Ensemble_VH, VecPPO_v2_raw, FFA_v2_raw, 8P_raw, and Guided+ARv2!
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

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic, predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def load_fac(path: Path) -> FactoredActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FactoredActorCritic(obs_dim=30, hidden=512)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


@torch.no_grad()
def teacher_probs(models: list[FactoredActorCritic], weights: tuple[float, ...], x_t: torch.Tensor):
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
    teachers = [m_vec, m_ffa, m_8p]
    w_vh = (0.50, 0.25, 0.25)

    # Warm-start student from best_vec_ppo_v2.pt
    student = FactoredActorCritic(obs_dim=30, hidden=512)
    student.load_state_dict(m_vec.state_dict())
    student.train()

    # Collect diverse on-policy trajectories across 2P, 4P, 8P, dense_obstacles, slippery_fast
    rng = np.random.default_rng(2026)
    xs_list: list[np.ndarray] = []
    # (mode, n_agents, n_obs, slippery, episodes, max_steps)
    scenarios = [
        ("2p_vs_champs", 2, 6, False, 120, 450),
        ("2p_dense", 2, 12, False, 40, 450),
        ("2p_slippery", 2, 6, True, 40, 450),
        ("4p_ffa", 4, 6, False, 60, 450),
        ("8p_ffa", 8, 6, False, 40, 450),
    ]
    print("[DISTILL] Collecting diverse 2P/4P/8P/shift observations...")
    for name, n_ag, n_obs, slip, eps, msteps in scenarios:
        n_before = len(xs_list)
        for ep in range(eps):
            seed = int(rng.integers(200000, 900000))
            env = KartEnvironment(num_agents=n_ag, num_obstacles=n_obs, num_pickups=8 if n_ag == 8 else 4, max_steps=msteps, seed=seed)
            obs = env.reset(seed=seed)
            if slip:
                env.max_speed = 31.0
                env.drag = 0.97
                env.turn_rate = 2.2
            pols = {}
            for i in range(n_ag):
                # Mix all 3 specialists + Guided+ARv2 + Expert+ARv2 + Random for broad state coverage
                r_pick = int(rng.integers(0, 10))
                if r_pick < 3:
                    pols[i] = lambda o16, aid=i, mm=m_vec: predict_v2(mm, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif r_pick < 5:
                    pols[i] = lambda o16, aid=i, mm=m_ffa: predict_v2(mm, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif r_pick < 7:
                    pols[i] = lambda o16, aid=i, mm=m_8p: predict_v2(mm, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif r_pick < 9:
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=i).act
                else:
                    pols[i] = RandomBot(seed=seed * 10 + i).act
            for step in range(msteps):
                # Sample ego observations every 2 steps (plus 50% of other alive karts in 4P/8P)
                if step % 2 == 0:
                    for i in range(n_ag):
                        if env.karts[i].alive and (i == 0 or rng.random() < 0.5):
                            xs_list.append(featurize_ego(obs[i], compute_lidar_8(env, i)))
                obs, _, d, _ = env.step({i: pols[i](obs[i]) for i in range(n_ag)})
                if d[0]:
                    break
        print(f"  {name:14s} +{len(xs_list)-n_before:,} states (total={len(xs_list):,})")

    X = np.stack(xs_list, axis=0).astype(np.float32)
    del xs_list
    print(f"[DISTILL] Labeling {X.shape[0]:,} states with Ensemble_VH soft probabilities...")
    X_t = torch.from_numpy(X)
    bs_lbl = 4096
    ps_all, pt_all, pf_all = [], [], []
    with torch.no_grad():
        for s in range(0, X_t.shape[0], bs_lbl):
            ps, pt, pf = teacher_probs(teachers, w_vh, X_t[s : s + bs_lbl])
            ps_all.append(ps)
            pt_all.append(pt)
            pf_all.append(pf)
    PS = torch.cat(ps_all, dim=0)
    PT = torch.cat(pt_all, dim=0)
    PF = torch.cat(pf_all, dim=0)

    # Hold out 10% for KL/agreement check
    n = X_t.shape[0]
    perm = torch.randperm(n)
    n_val = n // 10
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = 6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mb = 1024
    best_kl = 1e9
    best_sd = None
    hist = []
    print(f"[DISTILL] Training student ({tr_idx.numel():,} train / {n_val:,} val, {epochs} epochs)...")
    for ep in range(1, epochs + 1):
        student.train()
        p_tr = tr_idx[torch.randperm(tr_idx.numel())]
        tr_loss = 0.0
        nb = 0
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
            tr_loss += float(loss.item())
            nb += 1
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
        row = {"ep": ep, "tr_kl": round(tr_loss / max(1, nb), 5), "val_kl": round(vkl, 5), "s_agr": round(sa, 4), "t_agr": round(ta, 4), "f_agr": round(fa, 4)}
        hist.append(row)
        print(f"  ep={ep} tr_kl={row['tr_kl']:.5f} val_kl={row['val_kl']:.5f} agr=(s={sa:.3f}, t={ta:.3f}, f={fa:.3f})")
        if vkl < best_kl:
            best_kl = vkl
            best_sd = {k: v.detach().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_sd)
    student.eval()
    ckpt_out = Path("experiments/distilled_vh_eval/best_distilled_vh.pt")
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_sd, "obs_dim": 30, "hidden": 512, "factored": True, "source": "distill_Ensemble_VH", "best_val_kl": round(best_kl, 5)}, ckpt_out)

    # Canonical evaluation on 1 CPU thread for fair latency + paired locked-test benchmarks
    torch.set_num_threads(1)
    def ens_act(env, aid, o16):
        x30 = featurize_ego(o16, compute_lidar_8(env, aid))
        with torch.no_grad():
            ps, pt, pf = teacher_probs(teachers, w_vh, torch.from_numpy(x30).unsqueeze(0))
        st = int(ps.argmax(-1).item()); th = int(pt.argmax(-1).item())
        fr = 1 if float(pf[0, 1].item()) >= 0.45 else 0
        return (st * 3 + th) * 2 + fr

    env_l = KartEnvironment(num_agents=8, num_obstacles=6, max_steps=100, seed=42)
    obs_l = env_l.reset(seed=42)
    for _ in range(20):
        _ = predict_v2(student, featurize_ego(obs_l[0], compute_lidar_8(env_l, 0)))
    lats = []
    for _ in range(1000):
        ts = time.perf_counter()
        _ = predict_v2(student, featurize_ego(obs_l[0], compute_lidar_8(env_l, 0)))
        lats.append((time.perf_counter() - ts) * 1000.0)
    lat = {"p50_ms": round(float(np.percentile(lats, 50)), 4), "p95_ms": round(float(np.percentile(lats, 95)), 4)}
    print(f"\n[LATENCY] Distilled single p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms")

    print("\n[B3] Distilled_VH locked-test duels (100 paired games, seeds 70000..70049):")
    duels = []
    for opp in ("Ensemble_VH", "VecPPO_v2_raw", "FFA_v2_raw", "8P_raw", "Guided+ARv2"):
        rew_sc, cbt_sc, stuck_l = [], [], []
        ea = eb = 0
        for p in range(50):
            seed = 70000 + p
            for swap in (0, 1):
                env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
                obs = env.reset(seed=seed)
                sa, sb = (0, 1) if swap == 0 else (1, 0)
                pa = lambda o16: predict_v2(student, featurize_ego(o16, compute_lidar_8(env, sa)))
                if opp == "Ensemble_VH":
                    pb = lambda o16: ens_act(env, sb, o16)
                elif opp == "VecPPO_v2_raw":
                    pb = lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
                elif opp == "FFA_v2_raw":
                    pb = lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, sb)))
                elif opp == "8P_raw":
                    pb = lambda o16: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, sb)))
                else:
                    pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
                tr = {0: 0.0, 1: 0.0}; st = 0
                for _ in range(450):
                    obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                    tr[0] += r[0]; tr[1] += r[1]
                    if env.karts[sa].alive and math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0:
                        st += 1
                    if d[0]:
                        break
                ka, kb = env.karts[sa], env.karts[sb]
                ea += ka.eliminations; eb += kb.eliminations; stuck_l.append(st / 450)
                rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
                ta = (ka.eliminations, ka.hits, ka.pickups_collected)
                tb = (kb.eliminations, kb.hits, kb.pickups_collected)
                cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
        pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(50)]
        pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(50)]
        row = {"matchup": f"Distilled_VH vs {opp}", "games": 100, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "stuck_pct": round(float(np.mean(stuck_l)) * 100, 2)}
        duels.append(row)
        print(f"  {row['matchup']:32s} rew={row['reward_wr']['mean']*100:5.1f}% [{row['reward_wr']['ci95_low']*100:4.1f},{row['reward_wr']['ci95_high']*100:4.1f}] cbt={row['combat_wr']['mean']*100:5.1f}% E={row['elims']:7s} stuck={row['stuck_pct']:4.1f}%")

    print("\n[B4-8P] 8-Player FFA Showdown (80 rotated games):")
    l8 = ["Distilled_VH", "Ensemble_VH", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2", "Expert+ARv2", "RandomBot"]
    s8 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in l8}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            order = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "Distilled_VH":
                    pols[i] = lambda o16, aid=i: predict_v2(student, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Ensemble_VH":
                    pols[i] = lambda o16, aid=i: ens_act(env, aid, o16)
                elif nm == "8P_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "FFA_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "VecPPO_v2_raw":
                    pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                elif nm == "Expert+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 20 + i).act).act, eg, agent_id=i).act
                else:
                    pols[i] = RandomBot(seed=seed * 20 + i).act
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
                s8[nm]["wins"] += int(pl == 1); s8[nm]["rews"].append(tr[i]); s8[nm]["places"].append(pl)
                s8[nm]["elims"] += env.karts[i].eliminations; s8[nm]["deaths"] += env.karts[i].deaths; s8[nm]["stuck"].append(st[i] / 450)
    f8 = {k: {"win_rate": round(v["wins"] / 80, 4), "mean_placement": round(float(np.mean(v["places"])), 2), "avg_reward": round(float(np.mean(v["rews"])), 3), "elims": v["elims"], "deaths": v["deaths"], "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2)} for k, v in s8.items()}
    for k, r in f8.items():
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    out = Path("experiments/distilled_vh_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "dataset_size": int(n), "train_history": hist, "best_val_kl": round(best_kl, 5), "latency": lat, "duels_b3": duels, "ffa_8p_b4": f8}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
