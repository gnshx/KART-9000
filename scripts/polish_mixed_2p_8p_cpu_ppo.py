"""Mixed 2P + 8P + Guided CPU League-PPO Polish starting from `best_distilled_vh.pt`.

Fixes the catastrophic forgetting observed in 1v1-only `polished_vh_eval.json` (which jumped to
57% cbt vs VecPPO_v2 & 69% vs Distilled_VH in 1v1, but dropped 32.5% -> 8.8% in 8P FFA and
3.5% -> 15.2% stuck because it trained 0% in 8P and 0% vs Guided!).
Alternates 2P league updates (vs VecPPO_v2/FFA_v2/8P/Guided/self) and 8P FFA league updates
(vs 8P/FFA_v2/Distilled_VH/Guided/Random) + low lr=1.5e-5, then evaluates BOTH 1v1, 8P, and B5-HARD!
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
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from notebooks.kart_gpu_vec_8p_ffa.train_vec_ppo_8p_ffa import (
    ACTION_SPACE_SIZE,
    FactoredActorCritic,
    GPUVecKartEnv,
    featurize_ego_gpu,
    scripted_guided_actions,
)
from scripts.eval_champs_b5_and_endurance import run_paired_series
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def load_fac(path: Path) -> FactoredActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FactoredActorCritic(obs_dim=30, hidden=512)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def ppo_rollout_update(model, opt, env, obs, T, B, A, upd, opp_fn, ent_coef=0.002):
    obs_buf = torch.zeros(T, B, 30)
    st_buf = torch.zeros(T, B, dtype=torch.long)
    th_buf = torch.zeros(T, B, dtype=torch.long)
    fr_buf = torch.zeros(T, B, dtype=torch.long)
    logp_buf = torch.zeros(T, B)
    rew_buf = torch.zeros(T, B)
    done_buf = torch.zeros(T, B)
    val_buf = torch.zeros(T, B)
    for t in range(T):
        x0 = featurize_ego_gpu(obs[:, 0, :])
        obs_buf[t] = x0
        with torch.no_grad():
            a0, st, th, fr, lp, _, val = model.act_sample(x0)
            st_buf[t], th_buf[t], fr_buf[t] = st, th, fr
            logp_buf[t], val_buf[t] = lp, val
            acts = opp_fn(env, obs, a0, upd)
        obs, rew, done, _ = env.step(acts)
        rew_buf[t] = rew[:, 0]
        done_buf[t] = done.float()
    with torch.no_grad():
        _, _, _, last_val = model(featurize_ego_gpu(obs[:, 0, :]))
    adv = torch.zeros(T, B); gae = torch.zeros(B)
    for t in reversed(range(T)):
        nv = last_val if t == T - 1 else val_buf[t + 1]
        nt = 1.0 - done_buf[t]
        delta = rew_buf[t] + 0.99 * nv * nt - val_buf[t]
        gae = delta + 0.99 * 0.95 * nt * gae
        adv[t] = gae
    ret = adv + val_buf
    fo = obs_buf.reshape(-1, 30)
    fst, fth, ffr = st_buf.reshape(-1), th_buf.reshape(-1), fr_buf.reshape(-1)
    flp = logp_buf.reshape(-1)
    fadv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
    fret = ret.reshape(-1)
    n = fo.shape[0]; mb = 2048
    last_ent = 0.0
    for _ in range(2):
        perm = torch.randperm(n)
        for s in range(0, n, mb):
            idx = perm[s : s + mb]
            ls, lt, lf, val = model(fo[idx])
            ds, dt, df = Categorical(logits=ls), Categorical(logits=lt), Categorical(logits=lf)
            nlp = ds.log_prob(fst[idx]) + dt.log_prob(fth[idx]) + df.log_prob(ffr[idx])
            ratio = (nlp - flp[idx]).exp()
            p_loss = -torch.min(ratio * fadv[idx], ratio.clamp(0.85, 1.15) * fadv[idx]).mean()
            v_loss = 0.5 * (val - fret[idx]).pow(2).mean()
            ent = (ds.entropy() + dt.entropy() + df.entropy()).mean()
            loss = p_loss + 0.5 * v_loss - ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            last_ent = ent.item()
    return obs, last_ent


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    model = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    model.train()
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    m_dis0 = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))

    B2, B8, T = 128, 64, 64
    env2 = GPUVecKartEnv(num_envs=B2, num_agents=2, max_steps=300, use_lidar=True, domain_randomize=True, device="cpu", seed=1111)
    env8 = GPUVecKartEnv(num_envs=B8, num_agents=8, max_steps=300, use_lidar=True, domain_randomize=True, device="cpu", seed=2222)
    obs2 = env2.reset()
    obs8 = env8.reset()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, eps=1e-5)

    def opp2_fn(env, obs, a0, upd):
        x1 = featurize_ego_gpu(obs[:, 1, :])
        sel = (torch.arange(B2) + upd) % 20
        a_v = m_vec.act_greedy(x1)
        a_f = m_ffa.act_greedy(x1)
        a_8 = m_8p.act_greedy(x1)
        a_g = scripted_guided_actions(env, obs, 1)
        a_d = m_dis0.act_greedy(x1)
        a1 = torch.where(sel < 6, a_v, torch.where(sel < 10, a_g, torch.where(sel < 14, a_f, torch.where(sel < 17, a_8, a_d))))
        return torch.stack([a0, a1], dim=-1)

    def opp8_fn(env, obs, a0, upd):
        acts = [a0]
        sel_base = (torch.arange(B8) + upd) % 20
        for ai in range(1, 8):
            xi = featurize_ego_gpu(obs[:, ai, :])
            sel = (sel_base + ai * 3) % 20
            a_g = scripted_guided_actions(env, obs, ai)
            a_d = m_dis0.act_greedy(xi)
            a_8 = m_8p.act_greedy(xi)
            a_f = m_ffa.act_greedy(xi)
            a_v = m_vec.act_greedy(xi)
            acts.append(torch.where(sel < 5, a_g, torch.where(sel < 9, a_d, torch.where(sel < 13, a_8, torch.where(sel < 17, a_f, a_v)))))
        return torch.stack(acts, dim=-1)

    total_rounds = 60  # 60 x (8192 + 4096) = 737,280 mixed 2P+8P league steps
    steps_done = 0
    hist = []
    print(f"[MIXED-POLISH] Starting {total_rounds} alternating 2P+8P+Guided PPO rounds from best_distilled_vh.pt...")
    for rnd in range(1, total_rounds + 1):
        obs2, e2 = ppo_rollout_update(model, opt, env2, obs2, T, B2, 2, rnd, opp2_fn, ent_coef=0.002)
        obs8, e8 = ppo_rollout_update(model, opt, env8, obs8, T, B8, 8, rnd, opp8_fn, ent_coef=0.002)
        steps_done += (B2 + B8) * T
        if rnd % 15 == 0:
            row = {"round": rnd, "steps": steps_done, "ent_2p": round(e2, 3), "ent_8p": round(e8, 3), "elapsed_s": round(time.perf_counter() - t0, 1)}
            hist.append(row)
            print(f"  rnd={rnd:02d}/{total_rounds} steps={steps_done:,} ent=(2p={e2:.3f},8p={e8:.3f}) ({row['elapsed_s']}s)")

    model.eval()
    ckpt_p = Path("experiments/mixed_polish_eval/best_mixed_polish.pt")
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "obs_dim": 30, "hidden": 512, "factored": True, "source": "mixed_2p_8p_guided_polish"}, ckpt_p)

    # Evaluate on 1 CPU thread
    torch.set_num_threads(1)
    print("\n[B3] Mixed_Polish locked-test duels (100 paired games):")
    duels = []
    for opp in ("Distilled_VH", "VecPPO_v2_raw", "FFA_v2_raw", "8P_raw", "Guided+ARv2"):
        def make_pb(env, sb, seed, sw, o=opp):
            if o == "Distilled_VH":
                return lambda o16: predict_v2(m_dis0, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "VecPPO_v2_raw":
                return lambda o16: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "FFA_v2_raw":
                return lambda o16: predict_v2(m_ffa, featurize_ego(o16, compute_lidar_8(env, sb)))
            if o == "8P_raw":
                return lambda o16: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, sb)))
            return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
        r = run_paired_series(
            lambda env, sa, seed, sw: (lambda o16: predict_v2(model, featurize_ego(o16, compute_lidar_8(env, sa)))),
            make_pb, n_pairs=50, seed_base=70000, max_steps=450, shift="nominal",
        )
        r["matchup"] = f"Mixed_Polish vs {opp}"
        duels.append(r)
        print(f"  {r['matchup']:32s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    print("\n[B4-8P] 8-Player FFA Showdown (80 rotated games):")
    l8 = ["Mixed_Polish", "Distilled_VH", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2", "Guided+ARv2", "Guided+ARv2"]
    s8 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in ["Mixed_Polish", "Distilled_VH", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2_avg"]}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            order = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "Mixed_Polish":
                    pols[i] = lambda o16, aid=i: predict_v2(model, featurize_ego(o16, compute_lidar_8(env, aid)))
                elif nm == "Distilled_VH":
                    pols[i] = lambda o16, aid=i: predict_v2(m_dis0, featurize_ego(o16, compute_lidar_8(env, aid)))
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

    print("\n[B5-HARD] Mixed_Polish vs Guided+ARv2 (60 paired games/cell):")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        r = run_paired_series(
            lambda env, sa, seed, sw: (lambda o16: predict_v2(model, featurize_ego(o16, compute_lidar_8(env, sa)))),
            lambda env, sb, seed, sw: ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act,
            n_pairs=30, seed_base=130000, max_steps=450, shift=sh,
        )
        if sh == "nominal":
            nom = max(1e-6, r["combat_wr"]["mean"])
        r["shift"] = sh; r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3)
        b5.append(r)
        print(f"  {sh:15s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    out = Path("experiments/mixed_polish_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "steps": steps_done, "train_history": hist, "duels_b3": duels, "ffa_8p_b4": f8, "b5_vs_guided_arv2": b5}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
