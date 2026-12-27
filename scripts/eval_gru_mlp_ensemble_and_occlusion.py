"""Cross-architecture MLP + GRU Ensemble and Partial-Observability (Occlusion) Eval.

Tests two OMEGA roadmap hypotheses on the 24-core eval host (zero GPU needed):
  A) Cross-Architecture Ensemble: Does blending Recurrent GRU (`best_gru_8p.pt`, 28.7% 8P WR #2)
     with our MLP champions (`best_distilled_vh.pt`, `best_vec_ppo_v2.pt`, `best_ffa_v2.pt`,
     `best_8p_v2.pt`) break the 4P (31-40%) or 8P (32.5-40%) ceiling?
  B) Partial Observability / Vision Occlusion Robustness: Under realistic YOLO-failure modes
     (`lidar_blackout_3step`, `enemy_dropout_25pct`, `frame_freeze_30pct`), does Recurrent
     `best_gru_8p.pt` retain performance better than memoryless MLPs?
  C) `LidarGatedRecoveryWrapper` integration check on the best cross-arch candidate.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.baseline import ExpertBot, RandomBot
from controllers.ensemble_champion import blend_action_probs
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.lidar_gated_recovery import LidarGatedRecoveryWrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_benchmark_suite import bootstrap_ci
from scripts.eval_dagger_b5_and_8p import load_dagger
from scripts.eval_gru_ppo_canonical import FactoredGRUActorCritic
from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic, predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


def load_fac(path: Path) -> FactoredActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FactoredActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 512)))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def load_gru(path: Path) -> FactoredGRUActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FactoredGRUActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 256)))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


class MixedArchPolicy:
    """Factored probability blend across arbitrary MLP and GRU checkpoints."""

    def __init__(self, specs: list[tuple[str, object, float]], fire_thresh: float = 0.45) -> None:
        # specs: [(kind 'mlp'|'gru', model, weight), ...]
        self.specs = specs
        self.weights = [w for _, _, w in specs]
        self.fire_thresh = fire_thresh
        self.h: dict[int, torch.Tensor] = {}
        for idx, (kind, m, _) in enumerate(specs):
            if kind == "gru":
                self.h[idx] = torch.zeros(1, m.hidden)

    def reset(self) -> None:
        for idx, (kind, m, _) in enumerate(self.specs):
            if kind == "gru":
                self.h[idx] = torch.zeros(1, m.hidden)

    @torch.no_grad()
    def act_features(self, x30: np.ndarray) -> int:
        t = torch.from_numpy(np.asarray(x30, dtype=np.float32)).unsqueeze(0)
        probs = []
        for idx, (kind, m, _) in enumerate(self.specs):
            if kind == "gru":
                hn = m.gru(m.enc(t), self.h[idx])
                self.h[idx] = hn
                p = m.post(hn)
                ls, lt, lf = m.steer(p), m.throttle(p), m.fire(p)
            else:
                ls, lt, lf, _ = m(t)
            probs.append((
                torch.softmax(ls, dim=-1)[0].numpy(),
                torch.softmax(lt, dim=-1)[0].numpy(),
                torch.softmax(lf, dim=-1)[0].numpy(),
            ))
        return blend_action_probs(probs, self.weights, fire_thresh=self.fire_thresh)


def make_specs(name: str, models: dict) -> list[tuple[str, object, float]]:
    if name == "GRU_8P":
        return [("gru", models["gru"], 1.0)]
    if name == "Distilled_VH":
        return [("mlp", models["dis"], 1.0)]
    if name == "VecPPO_v2":
        return [("mlp", models["vec"], 1.0)]
    if name == "8P_raw":
        return [("mlp", models["8p"], 1.0)]
    if name == "FFA_v2":
        return [("mlp", models["ffa"], 1.0)]
    if name == "Ensemble_VH":
        return [("mlp", models["vec"], 0.50), ("mlp", models["ffa"], 0.25), ("mlp", models["8p"], 0.25)]
    if name == "Mix_DG":
        return [("mlp", models["dis"], 0.70), ("gru", models["gru"], 0.30)]
    if name == "Mix_8P_GRU":
        return [("mlp", models["8p"], 0.50), ("gru", models["gru"], 0.50)]
    if name == "Mix_4Arch":
        return [("mlp", models["vec"], 0.35), ("mlp", models["ffa"], 0.20), ("mlp", models["8p"], 0.20), ("gru", models["gru"], 0.25)]
    if name == "Mix_Eq4":
        return [("mlp", models["vec"], 0.25), ("mlp", models["ffa"], 0.25), ("mlp", models["8p"], 0.25), ("gru", models["gru"], 0.25)]
    raise ValueError(name)


def bench_latency(name: str, models: dict) -> dict:
    pol = MixedArchPolicy(make_specs(name, models))
    env = KartEnvironment(num_agents=8, num_obstacles=6, max_steps=100, seed=42)
    obs = env.reset(seed=42)
    for _ in range(20):
        _ = pol.act_features(featurize_ego(obs[0], compute_lidar_8(env, 0)))
    lats = []
    for _ in range(1000):
        ts = time.perf_counter()
        _ = pol.act_features(featurize_ego(obs[0], compute_lidar_8(env, 0)))
        lats.append((time.perf_counter() - ts) * 1000.0)
    return {
        "p50_ms": round(float(np.percentile(lats, 50)), 4),
        "p95_ms": round(float(np.percentile(lats, 95)), 4),
        "p99_ms": round(float(np.percentile(lats, 99)), 4),
        "max_hz_est": round(1000.0 / float(np.mean(lats)), 1),
    }


def apply_occlusion(
    o16: np.ndarray,
    lidar: np.ndarray,
    mode: str,
    step: int,
    rng: np.random.Generator,
    prev_state: dict,
) -> tuple[np.ndarray, np.ndarray]:
    if mode == "nominal":
        return o16, lidar
    if mode == "lidar_blackout_3step":
        # Simulate 3-frame wall/obstacle detector dropout every 10 frames
        if (step % 10) in (3, 4, 5):
            return o16, np.zeros_like(lidar)
        return o16, lidar
    if mode == "enemy_dropout_25pct":
        # Simulate missed YOLO enemy detection on 25% of frames
        if rng.random() < 0.25:
            oo = o16.copy()
            oo[9:12] = 0.0
            return oo, lidar
        return o16, lidar
    if mode == "frame_freeze_30pct":
        # Simulate stale/dropped frame (hold previous observation) with 30% probability
        if "o16" in prev_state and rng.random() < 0.30:
            return prev_state["o16"], prev_state["lidar"]
        prev_state["o16"] = o16.copy()
        prev_state["lidar"] = lidar.copy()
        return o16, lidar
    raise ValueError(mode)


def eval_duel(name_a: str, name_b: str, models: dict, games: int = 100, base_seed: int = 70000, occ_mode_a: str = "nominal", use_lidar_gate: bool = False) -> dict:
    rew_sc, cbt_sc, stuck_l, pin_l = [], [], [], []
    ea = eb = trig_tot = 0
    for p in range(games // 2):
        seed = base_seed + p
        for swap in (0, 1):
            env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            sa, sb = (0, 1) if swap == 0 else (1, 0)
            eg = lambda e=env: e
            pa_core = MixedArchPolicy(make_specs(name_a, models))
            rng = np.random.default_rng(seed * 97 + swap)
            prev_st: dict = {}

            def _make_pa():
                if use_lidar_gate:
                    lg = LidarGatedRecoveryWrapper(
                        lambda o: pa_core.act_features(o), eg, agent_id=sa, preset="pin_first"
                    )
                    return lg
                return None

            lg = _make_pa()
            if name_b == "Guided+ARv2":
                pb = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=sb).act
            else:
                pb_core = MixedArchPolicy(make_specs(name_b, models))
                pb = lambda o16, aid=sb, pc=pb_core: pc.act_features(featurize_ego(o16, compute_lidar_8(env, aid)))

            tr = {0: 0.0, 1: 0.0}
            alive_st = slow_st = pin_st = 0
            grace = 5
            was_dead = False
            for step in range(450):
                ka = env.karts[sa]
                if not ka.alive:
                    was_dead = True
                elif was_dead:
                    was_dead = False
                    grace = 5
                lidar_a = compute_lidar_8(env, sa)
                oa_in, la_in = apply_occlusion(obs[sa], lidar_a, occ_mode_a, step, rng, prev_st)
                x30 = featurize_ego(oa_in, la_in)
                if lg is not None:
                    aa = lg.act(x30, lidar=la_in)
                else:
                    aa = pa_core.act_features(x30)
                obs, r, d, _ = env.step({sa: aa, sb: pb(obs[sb])})
                tr[0] += r[0]
                tr[1] += r[1]
                ka = env.karts[sa]
                if ka.alive:
                    alive_st += 1
                    if math.hypot(ka.vx, ka.vy) < 1.0:
                        slow_st += 1
                        nw = ka.x < 4.5 or ka.x > 95.5 or ka.y < 4.5 or ka.y > 95.5
                        no = any(math.hypot(ka.x - o.x, ka.y - o.y) < o.radius + 3.5 for o in env.obstacles)
                        if grace == 0 and (nw or no):
                            pin_st += 1
                if grace > 0:
                    grace -= 1
                if d[0]:
                    break
            ka, kb = env.karts[sa], env.karts[sb]
            ea += ka.eliminations
            eb += kb.eliminations
            if lg is not None:
                trig_tot += lg.triggers
            stuck_l.append(slow_st / max(1, alive_st))
            pin_l.append(pin_st / max(1, alive_st))
            rew_sc.append(1.0 if tr[sa] > tr[sb] + 1e-9 else (0.0 if tr[sb] > tr[sa] + 1e-9 else 0.5))
            ta = (ka.eliminations, ka.hits, ka.pickups_collected)
            tb = (kb.eliminations, kb.hits, kb.pickups_collected)
            cbt_sc.append(1.0 if ta > tb else (0.0 if tb > ta else 0.5))
    pr_r = [0.5 * (rew_sc[2 * i] + rew_sc[2 * i + 1]) for i in range(games // 2)]
    pr_c = [0.5 * (cbt_sc[2 * i] + cbt_sc[2 * i + 1]) for i in range(games // 2)]
    return {
        "matchup": f"{name_a}{'+LG' if use_lidar_gate else ''} vs {name_b}",
        "occ_mode": occ_mode_a,
        "games": games,
        "reward_wr": bootstrap_ci(pr_r),
        "combat_wr": bootstrap_ci(pr_c),
        "elims": f"{ea}-{eb}",
        "slow_pct": round(float(np.mean(stuck_l)) * 100, 2),
        "true_pin_pct": round(float(np.mean(pin_l)) * 100, 2),
        "lg_triggers": trig_tot,
    }


def eval_ffa_lineup(lineup: list[str], models: dict, dagger, seed_sets: int, base_seed: int, num_pickups: int = 6) -> dict:
    n = len(lineup)
    stats = {k: {"wins": 0, "rews": [], "places": [], "elims": 0, "deaths": 0, "stuck": []} for k in lineup}
    tot_games = seed_sets * n
    for s in range(seed_sets):
        seed = base_seed + s
        for rot in range(n):
            order = lineup[rot:] + lineup[:rot]
            env = KartEnvironment(num_agents=n, num_obstacles=6, num_pickups=num_pickups, max_steps=450, seed=seed)
            obs = env.reset(seed=seed)
            eg = lambda e=env: e
            pols = {}
            for i, nm in enumerate(order):
                if nm == "DAggerR2":
                    pols[i] = StuckRecoveryV2Wrapper(lambda o16, aid=i: dagger.predict(featurize_ego(o16, compute_lidar_8(env, aid)))).act
                elif nm == "Guided+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=i).act
                elif nm == "Expert+ARv2":
                    pols[i] = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 20 + i).act).act, eg, agent_id=i).act
                elif nm == "RandomBot":
                    pols[i] = RandomBot(seed=seed * 20 + i).act
                else:
                    pc = MixedArchPolicy(make_specs(nm, models))
                    pols[i] = lambda o16, aid=i, pc=pc: pc.act_features(featurize_ego(o16, compute_lidar_8(env, aid)))
            tr = {i: 0.0 for i in range(n)}
            st = {i: 0 for i in range(n)}
            al = {i: 0 for i in range(n)}
            for _ in range(450):
                obs, r, d, _ = env.step({i: pols[i](obs[i]) for i in range(n)})
                for i in range(n):
                    tr[i] += r[i]
                    if env.karts[i].alive:
                        al[i] += 1
                        if math.hypot(env.karts[i].vx, env.karts[i].vy) < 1.0:
                            st[i] += 1
                if d[0]:
                    break
            ranked = sorted(range(n), key=lambda i: (-tr[i], -env.karts[i].eliminations, env.karts[i].deaths))
            for pl, i in enumerate(ranked, start=1):
                nm = order[i]
                stats[nm]["wins"] += int(pl == 1)
                stats[nm]["rews"].append(tr[i])
                stats[nm]["places"].append(pl)
                stats[nm]["elims"] += env.karts[i].eliminations
                stats[nm]["deaths"] += env.karts[i].deaths
                stats[nm]["stuck"].append(st[i] / max(1, al[i]))
    return {
        k: {
            "win_rate": round(v["wins"] / tot_games, 4),
            "mean_placement": round(float(np.mean(v["places"])), 2),
            "avg_reward": round(float(np.mean(v["rews"])), 3),
            "elims": v["elims"],
            "deaths": v["deaths"],
            "stuck_pct": round(float(np.mean(v["stuck"])) * 100, 2),
        }
        for k, v in stats.items()
    }


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    models = {
        "vec": load_fac(Path("models/checkpoints/best_vec_ppo_v2.pt")),
        "ffa": load_fac(Path("models/checkpoints/best_ffa_v2.pt")),
        "8p": load_fac(Path("models/checkpoints/best_8p_v2.pt")),
        "dis": load_fac(Path("models/checkpoints/best_distilled_vh.pt")),
        "gru": load_gru(Path("models/checkpoints/best_gru_8p.pt")),
    }
    dagger = load_dagger(Path("models/dagger_lidar30_r2.npz"))

    print("[LATENCY] 1-thread CPU (1,000 calls):")
    latency = {}
    for nm in ("Distilled_VH", "GRU_8P", "Ensemble_VH", "Mix_DG", "Mix_4Arch"):
        latency[nm] = bench_latency(nm, models)
        l = latency[nm]
        print(f"  {nm:14s} p50={l['p50_ms']:.3f}ms p95={l['p95_ms']:.3f}ms p99={l['p99_ms']:.3f}ms (~{l['max_hz_est']:.0f} Hz)")

    print("\n[A1] 8P FFA Showdown (80 rotated games — cross-architecture MLP + GRU):")
    l8 = ["Mix_4Arch", "Mix_Eq4", "Mix_DG", "Mix_8P_GRU", "Ensemble_VH", "Distilled_VH", "GRU_8P", "8P_raw"]
    ffa_8p_all = eval_ffa_lineup(l8, models, dagger, seed_sets=10, base_seed=90000, num_pickups=8)
    for k, r in sorted(ffa_8p_all.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    print("\n[A2] 4P FFA Showdown (100 rotated games — Mix_4Arch vs Mix_DG vs Ensemble_VH vs VecPPO_v2):")
    l4 = ["Mix_4Arch", "Mix_DG", "Ensemble_VH", "VecPPO_v2"]
    ffa_4p_all = eval_ffa_lineup(l4, models, dagger, seed_sets=25, base_seed=120000, num_pickups=6)
    for k, r in sorted(ffa_4p_all.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {k:14s} WR={r['win_rate']*100:5.1f}% pl={r['mean_placement']:.2f} rew={r['avg_reward']:+6.2f} E={r['elims']:3d} D={r['deaths']:3d} stuck={r['stuck_pct']:4.1f}%")

    print("\n[A3] B3 Locked-Test 1v1 Duels (100 paired games/matchup):")
    duels = []
    for a, b, lg in [
        ("Mix_4Arch", "VecPPO_v2", False),
        ("Mix_DG", "VecPPO_v2", False),
        ("Mix_4Arch", "Guided+ARv2", False),
        ("Mix_4Arch", "Guided+ARv2", True),
        ("Mix_DG", "Guided+ARv2", True),
        ("GRU_8P", "Guided+ARv2", True),
    ]:
        r = eval_duel(a, b, models, games=100, base_seed=70000, use_lidar_gate=lg)
        duels.append(r)
        print(f"  {r['matchup']:30s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} slow={r['slow_pct']:4.2f}% pin={r['true_pin_pct']:4.2f}%")

    print("\n[B] Partial-Observability / Vision-Occlusion Robustness (60 paired games/cell vs Guided+ARv2):")
    occ_modes = ["nominal", "lidar_blackout_3step", "enemy_dropout_25pct", "frame_freeze_30pct"]
    occ_bots = ["GRU_8P", "Distilled_VH", "VecPPO_v2", "8P_raw", "Mix_DG", "Mix_4Arch"]
    occlusion = {}
    for bot in occ_bots:
        occlusion[bot] = {}
        nom_cbt = None
        for mode in occ_modes:
            r = eval_duel(bot, "Guided+ARv2", models, games=60, base_seed=75000, occ_mode_a=mode)
            if mode == "nominal":
                nom_cbt = max(1e-6, r["combat_wr"]["mean"])
            ret = round(r["combat_wr"]["mean"] / nom_cbt, 3)
            r["combat_retention"] = ret
            occlusion[bot][mode] = r
            print(f"  {bot:14s} | {mode:20s} rew={r['reward_wr']['mean']*100:5.1f}% cbt={r['combat_wr']['mean']*100:5.1f}% ret={ret:.2f} E={r['elims']:7s} slow={r['slow_pct']:4.2f}%")

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "elapsed_s": elapsed,
        "latency": latency,
        "ffa_8p_cross_arch": ffa_8p_all,
        "ffa_4p_cross_arch": ffa_4p_all,
        "duels_b3": duels,
        "occlusion_vs_guided": occlusion,
    }
    p_out = Path("experiments/gru_mlp_ensemble_and_occlusion.json")
    p_out.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved {p_out} in {elapsed}s")


if __name__ == "__main__":
    main()
