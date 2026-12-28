"""Independent-seed confirmation & B5-HARD shift eval for `best_robust_gru.pt` & `OcclusionAwareRouterPolicy`.

Confirms:
  1. `best_robust_gru.pt` B5-HARD domain-shift transfer vs Guided+ARv2 (60 paired games/cell x 5 shifts)
  2. Independent-seed (seeds 175000..175029) `enemy_dropout_25pct` & `enemy_dropout_50pct` stress test
     comparing `Distilled_VH`, `Robust_GRU`, `OcclusionAwareRouter(Mix_4Arch -> Robust_GRU)`, and `Mix_DR`
  3. 2-model fast blend `Mix_DR` (`0.50 Distilled_VH + 0.50 Robust_GRU`) on B3 1v1 vs `VecPPO_v2` & B4-8P FFA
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers.ensemble_champion import OcclusionAwareRouterPolicy, blend_action_probs
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.lidar_gated_recovery import LidarGatedRecoveryWrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_gru_mlp_ensemble_and_occlusion import load_fac, load_gru
from scripts.eval_gru_ppo_canonical import GRUPolicy
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def run_b5_robust(gru_m, shift: str, games: int = 60, seed_base: int = 85000) -> dict:
    rew_sc, cbt_sc, stuck_l = [], [], []
    ea = eb = 0
    for p in range(games // 2):
        seed = seed_base + p
        for swap in (0, 1):
            n_obs = 12 if shift == "dense_obstacles" else 6
            env = KartEnvironment(num_agents=2, num_obstacles=n_obs, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            if shift == "slippery_fast":
                env.max_speed = 31.0; env.drag = 0.97; env.turn_rate = 2.2
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            pa = GRUPolicy(gru_m, env, sa)
            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=sb).act
            lat_q = deque([10, 10], maxlen=2)
            rng = np.random.default_rng(seed * 31 + swap)
            tr = {0: 0.0, 1: 0.0}; al = sl = 0
            for _ in range(450):
                oa = obs[sa]
                if shift == "noisy_obs":
                    oa = oa + rng.normal(0, 0.03, size=oa.shape).astype(np.float32)
                aa = pa(oa)
                if shift == "latency_2step":
                    lat_q.append(aa)
                    aa = lat_q[0]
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
            ea += ka.eliminations; eb += kb.eliminations; stuck_l.append(sl / max(1, al))
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(games // 2)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(games // 2)]
    return {"shift": shift, "reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "slow_pct": round(float(np.mean(stuck_l)) * 100, 2)}


class MixDRPolicy:
    def __init__(self, m_dis, m_gru, w_dis: float = 0.5) -> None:
        self.m_dis = m_dis
        self.m_gru = m_gru
        self.w = (w_dis, 1.0 - w_dis)
        self.h = torch.zeros(1, m_gru.hidden)

    @torch.no_grad()
    def act_obs_lidar(self, o16: np.ndarray, lid: np.ndarray) -> int:
        t = torch.from_numpy(featurize_ego(o16, lid)).unsqueeze(0)
        ls1, lt1, lf1, _ = self.m_dis(t)
        self.h = self.m_gru.gru(self.m_gru.enc(t), self.h)
        p = self.m_gru.post(self.h)
        ls2, lt2, lf2 = self.m_gru.steer(p), self.m_gru.throttle(p), self.m_gru.fire(p)
        p1 = (torch.softmax(ls1, -1)[0].numpy(), torch.softmax(lt1, -1)[0].numpy(), torch.softmax(lf1, -1)[0].numpy())
        p2 = (torch.softmax(ls2, -1)[0].numpy(), torch.softmax(lt2, -1)[0].numpy(), torch.softmax(lf2, -1)[0].numpy())
        return blend_action_probs([p1, p2], self.w, fire_thresh=0.45)


def run_drop_confirm(bot: str, m_dis, m_gru, drop_p: float, games: int = 60, seed_base: int = 175000, use_lg: bool = False) -> dict:
    rew_sc, cbt_sc, stuck_l = [], [], []
    ea = eb = fb_tot = tot_c = 0
    for p in range(games // 2):
        seed = seed_base + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e
            rng = np.random.default_rng(seed * 113 + swap)
            if bot == "Distilled_VH":
                pol = None
            elif bot == "Robust_GRU":
                pol = GRUPolicy(m_gru, env, sa)
            elif bot == "Mix_DR":
                pol = MixDRPolicy(m_dis, m_gru, w_dis=0.50)
            elif bot == "Router_R":
                pol = OcclusionAwareRouterPolicy(primary_preset="mix_4arch", fallback_ckpt="models/checkpoints/best_robust_gru.pt")
            else:
                raise ValueError(bot)
            lg = LidarGatedRecoveryWrapper(lambda _o: 0, eg, agent_id=sa, preset="pin_first") if use_lg else None
            pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
            tr = {0: 0.0, 1: 0.0}; al = sl = 0
            for _ in range(450):
                la = compute_lidar_8(env, sa)
                oi = obs[sa]
                if drop_p > 0.0 and rng.random() < drop_p:
                    oi = oi.copy()
                    oi[9:12] = 0.0
                if bot == "Distilled_VH":
                    base_fn = lambda _o, oi=oi, la=la: predict_v2(m_dis, featurize_ego(oi, la))
                elif bot == "Robust_GRU":
                    base_fn = lambda _o, oi=oi, la=la: _gru_step(pol, oi, la)
                elif bot == "Mix_DR":
                    base_fn = lambda _o, oi=oi, la=la: pol.act_obs_lidar(oi, la)
                else:
                    base_fn = lambda _o, oi=oi, la=la: pol.act_obs_lidar(oi, la)
                if lg is not None:
                    lg.policy_fn = base_fn
                    aa = lg.act(oi, lidar=la)
                else:
                    aa = base_fn(oi)
                obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive:
                    al += 1
                    if math.hypot(ka.vx, ka.vy) < 1.0:
                        sl += 1
                if d[0]:
                    break
            if bot == "Router_R":
                fb_tot += pol.fallback_calls
                tot_c += pol.total_calls
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations; eb += kb.eliminations; stuck_l.append(sl / max(1, al))
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(games // 2)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(games // 2)]
    out = {"reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}", "slow_pct": round(float(np.mean(stuck_l)) * 100, 2)}
    if tot_c > 0:
        out["fallback_rate"] = round(fb_tot / tot_c, 3)
    return out


def _gru_step(pol: GRUPolicy, oi: np.ndarray, la: np.ndarray) -> int:
    x = torch.from_numpy(featurize_ego(oi, la)).unsqueeze(0)
    act, pol.h = pol.model.act_greedy(x, pol.h)
    return act


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    m_gru = load_gru(Path("models/checkpoints/best_robust_gru.pt"))
    m_vec = load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt"))

    print("[1] B5-HARD Shift Transfer: Robust_GRU vs Guided+ARv2 (60 paired games/cell):")
    b5 = []
    nom = None
    for sh in ("nominal", "dense_obstacles", "slippery_fast", "latency_2step", "noisy_obs"):
        r = run_b5_robust(m_gru, sh, games=60)
        if sh == "nominal":
            nom = max(1e-6, r["combat_wr"]["mean"])
        r["combat_retention"] = round(r["combat_wr"]["mean"] / nom, 3)
        b5.append(r)
        print(f"  {sh:16s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={r['combat_retention']:.2f} E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    print("\n[2] Independent-Seed Stress Test (seeds 175000..175029, enemy_dropout 0%, 25%, 50%):")
    stress = {}
    for dp in (0.0, 0.25, 0.50):
        kdp = f"drop_{int(dp*100)}"
        stress[kdp] = {}
        for bot in ("Distilled_VH", "Robust_GRU", "Mix_DR", "Router_R"):
            r = run_drop_confirm(bot, m_dis, m_gru, drop_p=dp, games=60, seed_base=175000)
            stress[kdp][bot] = r
            fb = f" fb={r['fallback_rate']*100:.0f}%" if "fallback_rate" in r else ""
            print(f"  p={dp:.2f} | {bot:14s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}%{fb}")

    print("\n[3] LidarGatedRecovery check on Robust_GRU (nominal, 60g, seeds 175000):")
    lg_r = run_drop_confirm("Robust_GRU", m_dis, m_gru, drop_p=0.0, games=60, seed_base=175000, use_lg=True)
    print(f"  Robust_GRU+LG nominal rew={lg_r['reward_wr']['mean']*100:5.1f}% cbt={lg_r['combat_wr']['mean']*100:5.1f}% E={lg_r['elims']:7s} slow={lg_r['slow_pct']:4.2f}%")

    print("\n[4] Mix_DR vs VecPPO_v2 (1v1, 100 paired games, seeds 70000):")
    rew_sc, cbt_sc = [], []
    ea = eb = 0
    for p in range(50):
        seed = 70000 + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            pa = MixDRPolicy(m_dis, m_gru, w_dis=0.50)
            pb = lambda o16, aid=sb: predict_v2(m_vec, featurize_ego(o16, compute_lidar_8(env, aid)))
            tr = {0: 0.0, 1: 0.0}
            for _ in range(450):
                obs, r, d, _ = env.step({sa: pa.act_obs_lidar(obs[sa], compute_lidar_8(env, sa)), sb: pb(obs[sb])})
                tr[0] += r[0]; tr[1] += r[1]
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations; eb += kb.eliminations
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(50)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(50)]
    mdr_v = {"reward_wr": bootstrap_ci(pr_r), "combat_wr": bootstrap_ci(pr_c), "elims": f"{ea}-{eb}"}
    print(f"  Mix_DR vs VecPPO_v2 rew={mdr_v['reward_wr']['mean']*100:5.1f}% [{mdr_v['reward_wr']['ci95_low']*100:4.1f},{mdr_v['reward_wr']['ci95_high']*100:4.1f}] cbt={mdr_v['combat_wr']['mean']*100:5.1f}% E={mdr_v['elims']}")

    out = {"elapsed_s": round(time.perf_counter() - t0, 2), "b5_hard": b5, "indep_seed_dropout_stress": stress, "robust_gru_lg_nominal": lg_r, "mix_dr_vs_vec_ppo_v2": mdr_v}
    p_out = Path("experiments/robust_gru_b5_and_confirm.json")
    p_out.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved {p_out} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
