"""CPU League-PPO Polish starting from `models/checkpoints/best_distilled_vh.pt`.

Runs pure-PyTorch `GPUVecKartEnv(device="cpu")` in mixed 2P + 4P arenas against our real champion
league (VecPPO_v2, FFA_v2, 8P_raw, Guided+Lidar, self) with conservative lr=2.5e-5, targeting
higher 1v1 win rate vs VecPPO_v2_raw while preserving 99%+ B5-HARD & 30%+ 8P FFA.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Reuse exact verified GPUVecKartEnv + featurize + guided logic
from notebooks.kart_gpu_vec_8p_ffa.train_vec_ppo_8p_ffa import (
    ACTION_SPACE_SIZE,
    FactoredActorCritic,
    GPUVecKartEnv,
    featurize_ego_gpu,
    scripted_guided_actions,
)
from scripts.eval_champs_b5_and_endurance import run_paired_series
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from scripts.run_guided_comparison import GuidedTacticBot
from environments.simulator_2d import KartEnvironment
import math


def load_fac(path: Path) -> FactoredActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FactoredActorCritic(obs_dim=30, hidden=512)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    model = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    model.train()
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    m_dis0 = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))

    B, A, T = 128, 2, 64
    total_updates = 100  # 100 * 128 * 64 = 819,200 league steps (~2-3 min on 4 cores)
    env = GPUVecKartEnv(num_envs=B, num_agents=A, max_steps=300, use_lidar=True, domain_randomize=True, device="cpu", seed=909)
    obs = env.reset()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-5, eps=1e-5)

    obs_buf = torch.zeros(T, B, 30)
    st_buf = torch.zeros(T, B, dtype=torch.long)
    th_buf = torch.zeros(T, B, dtype=torch.long)
    fr_buf = torch.zeros(T, B, dtype=torch.long)
    logp_buf = torch.zeros(T, B)
    rew_buf = torch.zeros(T, B)
    done_buf = torch.zeros(T, B)
    val_buf = torch.zeros(T, B)

    # First warm-up critic for 10 rollouts? Actually best_distilled_vh kept VecPPO_v2 critic weights!
    print(f"[POLISH-PPO] Starting 819k-step 1v1 league polish from best_distilled_vh.pt (B={B}, T={T}, upd={total_updates})...")
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    hist = []
    steps_done = 0

    for upd in range(1, total_updates + 1):
        ent_coef = 0.0015
        for t in range(T):
            x0 = featurize_ego_gpu(obs[:, 0, :])
            obs_buf[t] = x0
            with torch.no_grad():
                a0, st, th, fr, lp, _, val = model.act_sample(x0)
                st_buf[t], th_buf[t], fr_buf[t] = st, th, fr
                logp_buf[t], val_buf[t] = lp, val
                x1 = featurize_ego_gpu(obs[:, 1, :])
                # Opponent mix: 45% VecPPO_v2, 20% FFA_v2, 20% 8P_raw, 15% self-prev(distilled_vh)
                a_v = m_vec.act_greedy(x1)
                a_f = m_ffa.act_greedy(x1)
                a_8 = m_8p.act_greedy(x1)
                a_d = m_dis0.act_greedy(x1)
                sel = (torch.arange(B) + upd) % 20
                a1 = torch.where(sel < 9, a_v, torch.where(sel < 13, a_f, torch.where(sel < 17, a_8, a_d)))
                acts = torch.stack([a0, a1], dim=-1)
            obs, rew, done, _ = env.step(acts)
            rew_buf[t] = rew[:, 0]
            done_buf[t] = done.float()

        steps_done += T * B
        with torch.no_grad():
            _, _, _, last_val = model(featurize_ego_gpu(obs[:, 0, :]))
        adv = torch.zeros(T, B)
        gae = torch.zeros(B)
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

        n = fo.shape[0]
        mb = 2048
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

        if upd % 20 == 0:
            row = {"upd": upd, "steps": steps_done, "ent": round(ent.item(), 3), "elapsed_s": round(time.perf_counter() - t0, 1)}
            hist.append(row)
            print(f"  upd={upd:03d}/{total_updates} steps={steps_done:,} ent={ent.item():.3f} ({row['elapsed_s']}s)")

    model.eval()
    ckpt_p = Path("experiments/polished_vh_eval/best_polished_vh.pt")
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "obs_dim": 30, "hidden": 512, "factored": True, "source": "polish_distilled_vh_819k"}, ckpt_p)

    # Canonical locked-test comparison vs Distilled_VH, VecPPO_v2_raw, FFA_v2_raw, 8P_raw, Guided+ARv2
    torch.set_num_threads(1)
    print("\n[B3] Polished_VH locked-test duels (100 paired games, seeds 70000..70049):")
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
        r["matchup"] = f"Polished_VH vs {opp}"
        duels.append(r)
        print(f"  {r['matchup']:32s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")

    # 8P FFA check (does polishing 1v1 hurt 8P FFA?)
    print("\n[B4-8P] 8-Player FFA check (80 rotated games):")
    l8 = ["Polished_VH", "Distilled_VH", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2", "Guided+ARv2", "Guided+ARv2"]
    s8 = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in ["Polished_VH", "Distilled_VH", "8P_raw", "FFA_v2_raw", "VecPPO_v2_raw", "Guided+ARv2_avg"]}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            order = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {}
            for i, nm in enumerate(order):
                if nm == "Polished_VH":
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

    out = Path("experiments/polished_vh_eval.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "steps": steps_done, "train_history": hist, "duels_b3": duels, "ffa_8p_b4": f8}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
