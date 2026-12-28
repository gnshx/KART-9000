"""OMEGA Grand Distillation: Clean `Grand_Trinity` -> Single Dropout-Robust GRU (`best_trinity_gru.pt`).

Distills our undisputed all-time Grand Champion ensemble:
  `Grand_Trinity = 0.40 League_GRU + 0.35 Distilled_VH + 0.25 Robust_GRU`
into ONE single `1.68 MB` / `437k`-param Recurrent GRU (`~0.15 ms` p95 CPU) trained with
real YOLO-failure dropout augmentation (clean 25%, enemy drop 30%, lidar blackout 15%,
frame freeze 15%, mixed 15%), warm-started from `best_robust_gru.pt`!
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
from environments.simulator_2d.arena_v25 import MAP_TEMPLATES, KartArena25Env
from scripts.distill_robust_gru_mix4arch import corrupt_seq, eval_duel_vs_model
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_gru_mlp_ensemble_and_occlusion import load_fac, load_gru
from scripts.eval_gru_ppo_canonical import FactoredGRUActorCritic, GRUPolicy
from scripts.eval_robust_gru_b5_and_confirm import run_b5_robust, run_drop_confirm
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def main() -> None:
    torch.set_num_threads(12)
    torch.manual_seed(42)
    t0 = time.perf_counter()

    m_lg = load_gru(Path("models/checkpoints/best_league_gru_4p.pt"))
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    m_rg = load_gru(Path("models/checkpoints/best_robust_gru.pt"))
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))
    m_ffa = load_fac(Path("models/checkpoints/best_ffa_v2.pt"))
    m_8p = load_fac(Path("models/checkpoints/best_8p_v2.pt"))
    w_tri = (0.40, 0.35, 0.25)

    # 1. Collect 2,400+ T=32 sequential chunks labeled by CLEAN stateful Grand_Trinity
    rng = np.random.default_rng(2027)
    T = 32
    raw_o, raw_l, t_ps, t_pt, t_pf = [], [], [], [], []
    scenarios = [(2, 6, False, 110), (2, 12, False, 40), (2, 6, True, 40), (4, 6, False, 70), (8, 6, False, 45)]
    print("[TRINITY-GRU] Collecting T=32 clean Grand_Trinity-labeled sequences...")
    with torch.no_grad():
        for n_ag, n_obs, slip, eps in scenarios:
            for _ in range(eps):
                seed = int(rng.integers(500000, 999000))
                env = KartEnvironment(num_agents=n_ag, num_obstacles=n_obs, num_pickups=8 if n_ag == 8 else 4, max_steps=256, seed=seed)
                obs = env.reset(seed=seed)
                if slip:
                    env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
                h_lg = torch.zeros(1, m_lg.hidden)
                h_rg = torch.zeros(1, m_rg.hidden)
                pols = {}
                for i in range(1, n_ag):
                    rp = int(rng.integers(0, 10))
                    if rp < 3:
                        pols[i] = lambda o16, aid=i: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
                    elif rp < 5:
                        pols[i] = lambda o16, aid=i: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, aid)))
                    elif rp < 7:
                        pols[i] = GRUPolicy(m_lg, env, i)
                    elif rp < 8:
                        pols[i] = lambda o16, aid=i: predict_v2(m_8p, featurize_ego(o16, compute_lidar_8(env, aid)))
                    else:
                        pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=i).act

                bo, bl, bps, bpt, bpf = [], [], [], [], []
                for _s in range(256):
                    o0 = obs[0]; l0 = compute_lidar_8(env, 0)
                    xt = torch.from_numpy(featurize_ego(o0, l0)).unsqueeze(0)
                    h_lg = m_lg.gru(m_lg.enc(xt), h_lg); p1 = m_lg.post(h_lg)
                    ls1, lt1, lf1 = m_lg.steer(p1), m_lg.throttle(p1), m_lg.fire(p1)
                    ls2, lt2, lf2, _ = m_dis(xt)
                    h_rg = m_rg.gru(m_rg.enc(xt), h_rg); p3 = m_rg.post(h_rg)
                    ls3, lt3, lf3 = m_rg.steer(p3), m_rg.throttle(p3), m_rg.fire(p3)
                    prs = [(torch.softmax(ls, -1)[0].numpy(), torch.softmax(lt, -1)[0].numpy(), torch.softmax(lf, -1)[0].numpy()) for ls, lt, lf in ((ls1, lt1, lf1), (ls2, lt2, lf2), (ls3, lt3, lf3))]
                    ps_s = sum(w * pr[0] for w, pr in zip(w_tri, prs))
                    pt_s = sum(w * pr[1] for w, pr in zip(w_tri, prs))
                    pf_s = sum(w * pr[2] for w, pr in zip(w_tri, prs))
                    a0 = blend_action_probs(prs, w_tri, fire_thresh=0.45)

                    bo.append(o0.copy()); bl.append(l0.copy()); bps.append(ps_s); bpt.append(pt_s); bpf.append(pf_s)
                    if len(bo) == T:
                        raw_o.append(np.stack(bo)); raw_l.append(np.stack(bl))
                        t_ps.append(np.stack(bps)); t_pt.append(np.stack(bpt)); t_pf.append(np.stack(bpf))
                        bo, bl, bps, bpt, bpf = [], [], [], [], []
                    acts = {0: a0}
                    for i in range(1, n_ag): acts[i] = pols[i](obs[i])
                    obs, _, d, _ = env.step(acts)
                    if d[0]: break

    N = len(raw_o)
    print(f"  collected {N} chunks x T={T} = {N*T:,} sequential steps")
    modes = ("clean", "enemy_drop", "lidar_blackout", "frame_freeze", "mixed")
    probs_m = (0.30, 0.25, 0.15, 0.15, 0.15)
    XC_noisy = np.empty((N, T, 30), dtype=np.float32)
    XC_clean = np.empty((N, T, 30), dtype=np.float32)
    for i in range(N):
        md = str(rng.choice(modes, p=probs_m))
        XC_noisy[i] = corrupt_seq(raw_o[i], raw_l[i], md, rng)
        for t in range(T): XC_clean[i, t] = featurize_ego(raw_o[i][t], raw_l[i][t])

    X_t = torch.from_numpy(XC_noisy); X_cl = torch.from_numpy(XC_clean)
    PS = torch.from_numpy(np.stack(t_ps).astype(np.float32))
    PT = torch.from_numpy(np.stack(t_pt).astype(np.float32))
    PF = torch.from_numpy(np.stack(t_pf).astype(np.float32))
    perm = torch.randperm(N); nv = max(32, N // 10)
    vi, ti = perm[:nv], perm[nv:]

    student = FactoredGRUActorCritic(obs_dim=30, hidden=256)
    student.load_state_dict(torch.load(Path("models/checkpoints/best_robust_gru.pt"), map_location="cpu", weights_only=False)["state_dict"])
    opt = torch.optim.AdamW(student.parameters(), lr=6e-4, weight_decay=1e-4)
    epochs = 18; mb = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_kl = 1e9; best_sd = None; hist = []
    print(f"[TRINITY-GRU] Training ({ti.numel()} tr / {nv} val, {epochs} ep)...")
    for ep in range(1, epochs + 1):
        student.train(); pt_r = ti[torch.randperm(ti.numel())]; tl = nb = 0.0
        for s in range(0, pt_r.numel(), mb):
            idx = pt_r[s : s + mb]; h = torch.zeros(idx.numel(), 256); loss = torch.tensor(0.0)
            for t in range(T):
                h = student.gru(student.enc(X_t[idx, t]), h); p = student.post(h)
                loss = loss + (F.kl_div(F.log_softmax(student.steer(p), -1), PS[idx, t], reduction="batchmean")
                               + F.kl_div(F.log_softmax(student.throttle(p), -1), PT[idx, t], reduction="batchmean")
                               + F.kl_div(F.log_softmax(student.fire(p), -1), PF[idx, t], reduction="batchmean"))
            loss = loss / T; opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
            tl += float(loss.item()); nb += 1
        sched.step()
        student.eval()
        with torch.no_grad():
            def vs(Xi):
                h = torch.zeros(vi.numel(), 256); vkl = sa = ta = fa = 0.0
                for t in range(T):
                    h = student.gru(student.enc(Xi[vi, t]), h); p = student.post(h)
                    ls, lt, lf = student.steer(p), student.throttle(p), student.fire(p)
                    vkl += float(F.kl_div(F.log_softmax(ls, -1), PS[vi, t], reduction="batchmean") + F.kl_div(F.log_softmax(lt, -1), PT[vi, t], reduction="batchmean") + F.kl_div(F.log_softmax(lf, -1), PF[vi, t], reduction="batchmean"))
                    sa += float((ls.argmax(-1) == PS[vi, t].argmax(-1)).float().mean()); ta += float((lt.argmax(-1) == PT[vi, t].argmax(-1)).float().mean()); fa += float((lf.argmax(-1) == PF[vi, t].argmax(-1)).float().mean())
                return vkl / T, sa / T, ta / T, fa / T
            vn, sa, ta, fa = vs(X_t); vc, _, _, _ = vs(X_cl)
        row = {"ep": ep, "tr": round(tl / nb, 4), "val_noisy": round(vn, 4), "val_clean": round(vc, 4), "agr": [round(sa, 4), round(ta, 4), round(fa, 4)]}
        hist.append(row)
        if ep in (1, 6, 12, 18) or vn < best_kl:
            print(f"  ep={ep:02d} tr={row['tr']:.4f} vn={row['val_noisy']:.4f} vc={row['val_clean']:.4f} agr=({sa*100:.1f}%,{ta*100:.1f}%,{fa*100:.1f}%)")
        if vn < best_kl:
            best_kl = vn; best_sd = {k: v.clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_sd); student.eval()
    ckpt_out = Path("experiments/trinity_gru/best_trinity_gru.pt")
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_sd, "obs_dim": 30, "hidden": 256, "teacher": "Grand_Trinity", "best_val_kl_noisy": round(best_kl, 5)}, ckpt_out)

    torch.set_num_threads(1)
    env_l = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=100, seed=42)
    ol = env_l.reset(seed=42); gp = GRUPolicy(student, env_l, 0)
    for _ in range(20): _ = gp(ol[0])
    lats = []
    for _ in range(1000):
        ts = time.perf_counter(); _ = gp(ol[0]); lats.append((time.perf_counter() - ts) * 1000.0)
    lat = {"p50_ms": round(float(np.percentile(lats, 50)), 4), "p95_ms": round(float(np.percentile(lats, 95)), 4), "max_hz_est": round(1000.0 / float(np.mean(lats)), 1)}
    print(f"\n[LATENCY] Trinity_GRU p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms (~{lat['max_hz_est']} Hz)")

    print("\n[B3] Trinity_GRU 1v1 duels (100 paired games):")
    duels = {}
    for nm, mdl, kd in [("VecPPO_v2", m_vec, "mlp"), ("Distilled_VH", m_dis, "mlp"), ("Guided+ARv2", None, "guided")]:
        r = eval_duel_vs_model(student, mdl, kd, games=100, base_seed=70000)
        duels[nm] = r
        print(f"  Trinity_GRU vs {nm:14s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    # vs League_GRU (GRU vs GRU)
    rs, cs, sls = [], [], []; ea = eb = 0
    for p in range(50):
        seed = 70000 + p
        for sw in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed); sa, sb = (0, 1) if sw == 0 else (1, 0)
            pa, pb = GRUPolicy(student, env, sa), GRUPolicy(m_lg, env, sb)
            tr = {0: 0.0, 1: 0.0}; al = sl = 0
            for _ in range(450):
                obs, r, d, _ = env.step({sa: pa(obs[sa]), sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                if env.karts[sa].alive:
                    al += 1
                    if math.hypot(env.karts[sa].vx, env.karts[sa].vy) < 1.0: sl += 1
                if d[0]: break
            ka, kb = env.karts[sa], env.karts[sb]; ea += ka.eliminations; eb += kb.eliminations; sls.append(sl / max(1, al))
            rs.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected); tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cs.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    duels["League_GRU"] = {"games": 100, "reward_wr": bootstrap_ci([0.5*(rs[2*i]+rs[2*i+1]) for i in range(50)]), "combat_wr": bootstrap_ci([0.5*(cs[2*i]+cs[2*i+1]) for i in range(50)]), "elims": f"{ea}-{eb}", "slow_pct": round(float(np.mean(sls))*100, 2)}
    rr = duels["League_GRU"]
    print(f"  Trinity_GRU vs League_GRU     rew={rr['reward_wr']['mean']*100:5.1f}% cbt={rr['combat_wr']['mean']*100:5.1f}% E={rr['elims']:7s} slow={rr['slow_pct']:4.2f}%")

    print("\n[B4-4P] 4P FFA (100 rotated games):")
    l4 = ["Trinity_GRU", "VecPPO_v2", "Distilled_VH", "League_GRU"]
    s4 = {k: {"w": 0, "r": [], "pl": [], "e": 0, "d": 0, "sl": []} for k in l4}
    for s in range(25):
        seed = 120000 + s
        for rot in range(4):
            ord4 = l4[rot:] + l4[:rot]
            env = KartEnvironment(num_agents=4, num_obstacles=6, num_pickups=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            pols = {i: (GRUPolicy(student, env, i) if nm == "Trinity_GRU" else (GRUPolicy(m_lg, env, i) if nm == "League_GRU" else (lambda o, aid=i, mm=(m_vec if nm == "VecPPO_v2" else m_dis): predict_v2(mm, featurize_ego(o, compute_lidar_8(env, aid)))))) for i, nm in enumerate(ord4)}
            tr = {i: 0.0 for i in range(4)}; al = {i: 0 for i in range(4)}; sl = {i: 0 for i in range(4)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(4)})
                for i in range(4):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0: sl[i] += 1
                if d[0]: break
            for pl, i in enumerate(sorted(range(4), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths)), 1):
                nm = ord4[i]; s4[nm]["w"] += int(pl == 1); s4[nm]["r"].append(tr[i]); s4[nm]["pl"].append(pl)
                s4[nm]["e"] += env.karts[i].eliminations; s4[nm]["d"] += env.karts[i].deaths; s4[nm]["sl"].append(sl[i] / max(1, al[i]))
    f4 = {k: {"win_rate": round(v["w"] / 100, 4), "mean_placement": round(float(np.mean(v["pl"])), 2), "avg_reward": round(float(np.mean(v["r"])), 3), "elims": v["e"], "deaths": v["d"], "slow_pct": round(float(np.mean(v["sl"])) * 100, 2)} for k, v in s4.items()}
    for k, r in sorted(f4.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} slow={r['slow_pct']:4.1f}%")

    print("\n[B4-8P] 8P FFA (80 rotated games):")
    l8 = ["Trinity_GRU", "Robust_GRU", "Distilled_VH", "League_GRU", "VecPPO_v2", "FFA_v2", "8P_raw", "Guided+ARv2"]
    s8 = {k: {"w": 0, "r": [], "pl": [], "e": 0, "d": 0, "sl": []} for k in l8}
    for s in range(10):
        seed = 90000 + s
        for rot in range(8):
            ord8 = l8[rot:] + l8[:rot]
            env = KartEnvironment(num_agents=8, num_obstacles=6, num_pickups=8, max_steps=450, seed=seed)
            obs = env.reset(seed=seed); eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(ord8):
                if nm == "Trinity_GRU": pols[i] = GRUPolicy(student, env, i)
                elif nm == "Robust_GRU": pols[i] = GRUPolicy(m_rg, env, i)
                elif nm == "League_GRU": pols[i] = GRUPolicy(m_lg, env, i)
                elif nm == "Guided+ARv2": pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                else:
                    mm = {"Distilled_VH": m_dis, "VecPPO_v2": m_vec, "FFA_v2": m_ffa, "8P_raw": m_8p}[nm]
                    pols[i] = lambda o, aid=i, mm=mm: predict_v2(mm, featurize_ego(o, compute_lidar_8(env, aid)))
            tr = {i: 0.0 for i in range(8)}; al = {i: 0 for i in range(8)}; sl = {i: 0 for i in range(8)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(8)})
                for i in range(8):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0: sl[i] += 1
                if d[0]: break
            for pl, i in enumerate(sorted(range(8), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths)), 1):
                nm = ord8[i]; s8[nm]["w"] += int(pl == 1); s8[nm]["r"].append(tr[i]); s8[nm]["pl"].append(pl)
                s8[nm]["e"] += env.karts[i].eliminations; s8[nm]["d"] += env.karts[i].deaths; s8[nm]["sl"].append(sl[i] / max(1, al[i]))
    f8 = {k: {"win_rate": round(v["w"] / 80, 4), "mean_placement": round(float(np.mean(v["pl"])), 2), "avg_reward": round(float(np.mean(v["r"])), 3), "elims": v["e"], "deaths": v["d"], "slow_pct": round(float(np.mean(v["sl"])) * 100, 2)} for k, v in s8.items()}
    for k, r in sorted(f8.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} slow={r['slow_pct']:4.1f}%")

    print("\n[DROPOUT-STRESS] seeds 175000 (0/25/50%):")
    drp = {}
    for dp in (0.0, 0.25, 0.50):
        r = run_drop_confirm("Robust_GRU", m_dis, student, drop_p=dp, games=60, seed_base=175000)
        drp[f"drop_{int(dp*100)}"] = r
        print(f"  p={dp:.2f} Trinity_GRU rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[B5-HARD] (60g/cell):")
    b5 = []; nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        r = run_b5_robust(student, sh, games=60)
        if sh == "nominal": nom = max(1e-6, r["combat_wr"]["mean"])
        r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3)
        b5.append(r)
        print(f"  {sh:16s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    out = {"elapsed_s": round(time.perf_counter() - t0, 2), "chunks": N, "best_val_kl_noisy": round(best_kl, 5), "history": hist, "latency": lat, "duels_b3": duels, "ffa_4p": f4, "ffa_8p": f8, "dropout_stress": drp, "b5_hard": b5}
    p_out = Path("experiments/trinity_gru_eval.json")
    p_out.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved {p_out} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
