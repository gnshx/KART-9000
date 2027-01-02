"""1,024-game/cell locked-seed TPU v5e shootout comparing ALL JAX & MLP champions + ProPlaybookBot."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/content")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_jax_8p_proleague as tj


def load_npz_as_jax(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    def g(k, tr=False):
        a = z[k].astype(np.float32)
        return jnp.asarray(a.T if tr else a)
    return {
        "w0": g("trunk.0.weight", True), "b0": g("trunk.0.bias"),
        "ln0_g": g("trunk.1.weight"), "ln0_b": g("trunk.1.bias"),
        "w1": g("trunk.3.weight", True), "b1": g("trunk.3.bias"),
        "ln1_g": g("trunk.4.weight"), "ln1_b": g("trunk.4.bias"),
        "w2": g("trunk.6.weight", True), "b2": g("trunk.6.bias"),
        "ws": g("steer.weight", True), "bs": g("steer.bias"),
        "wt": g("throttle.weight", True), "bt": g("throttle.bias"),
        "wf": g("fire.weight", True), "bf": g("fire.bias"),
        "wc": g("critic.weight", True), "bc": g("critic.bias"),
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"[TPU-SHOOTOUT-1024] backend={jax.default_backend()} devs={[str(d) for d in jax.devices()]}")
    reg = {
        "TPU_8P_Pro_200M": load_npz_as_jax("/content/out_jax_8p_200m/best_jax_ctde_8p_proleague_200m.npz"),
        "TPU_8P_Pro_80M": load_npz_as_jax("/content/out_jax_8p_proleague/best_jax_ctde_8p_proleague.npz"),
        "JAX_8P_120M_old": load_npz_as_jax("/content/best_jax_ctde_8p_120m.npz"),
        "JAX_8P_80M_old": load_npz_as_jax("/content/best_jax_ctde_8p_league.npz"),
        "JAX_CTDE_100M": tj.load_pt_as_jax("/content/best_jax_ctde_league_100m.pt"),
        "MAPPO_8P": tj.load_pt_as_jax("/content/best_m17_mappo_8p.pt"),
        "MAPPO_s202": tj.load_pt_as_jax("/content/best_m17_mappo_s202.pt"),
        "MAPPO_s303": tj.load_pt_as_jax("/content/best_m17_mappo_s303.pt"),
        "VecPPO_v2": tj.load_pt_as_jax("/content/best_vec_ppo_v2.pt"),
    }
    N = 1024
    MS = 300

    @jax.jit
    def ev_2p(pa, pb, key, drop_p):
        st = tj.reset_all(key, N, 2, dr=False)
        def body(carry, _):
            s, rw, k = carry; k, kd = jax.random.split(k)
            o = tj.observe_30(s, max_steps=MS)
            x0 = o[:, 0]
            dm = jax.random.uniform(kd, (N,)) < drop_p
            x0 = jnp.where(dm[:, None], x0.at[:, 9:12].set(0.0).at[:, 24:26].set(0.0), x0)
            acts = jnp.stack([tj.act_greedy(pa, x0), tj.act_greedy(pb, o[:, 1])], axis=-1)
            ns, r, _, _, _ = tj.env_step(s, acts, max_steps=MS, dr=False)
            return (ns, rw + r, k), None
        (_, rw, _), _ = jax.lax.scan(body, (st, jnp.zeros((N, 2)), key), None, length=MS)
        wr = jnp.mean((rw[:, 0] > rw[:, 1]).astype(jnp.float32) + 0.5 * (rw[:, 0] == rw[:, 1]).astype(jnp.float32))
        return wr, jnp.mean(rw[:, 0]), jnp.mean(rw[:, 1])

    @jax.jit
    def ev_2p_rule(pa, rule_id, key, drop_p):
        st = tj.reset_all(key, N, 2, dr=False)
        def body(carry, _):
            s, rw, k = carry; k, kd = jax.random.split(k)
            o = tj.observe_30(s, max_steps=MS)
            x0 = o[:, 0]
            dm = jax.random.uniform(kd, (N,)) < drop_p
            x0 = jnp.where(dm[:, None], x0.at[:, 9:12].set(0.0).at[:, 24:26].set(0.0), x0)
            a_opp = jnp.where(rule_id == 0, tj.pro_playbook_actions(o[:, 1], s.step_count), tj.guided_actions(o[:, 1]))
            acts = jnp.stack([tj.act_greedy(pa, x0), a_opp], axis=-1)
            ns, r, _, _, _ = tj.env_step(s, acts, max_steps=MS, dr=False)
            return (ns, rw + r, k), None
        (_, rw, _), _ = jax.lax.scan(body, (st, jnp.zeros((N, 2)), key), None, length=MS)
        wr = jnp.mean((rw[:, 0] > rw[:, 1]).astype(jnp.float32) + 0.5 * (rw[:, 0] == rw[:, 1]).astype(jnp.float32))
        return wr, jnp.mean(rw[:, 0]), jnp.mean(rw[:, 1])

    @jax.jit
    def ev_8p(ps_tuple, key):
        st = tj.reset_all(key, N, 8, dr=False)
        def body(carry, _):
            s, rw = carry; o = tj.observe_30(s, max_steps=MS)
            al = [tj.act_greedy(p, o[:, i]) for i, p in enumerate(ps_tuple)]
            ns, r, _, _, _ = tj.env_step(s, jnp.stack(al, axis=-1), max_steps=MS, dr=False)
            return (ns, rw + r), None
        (_, rw), _ = jax.lax.scan(body, (st, jnp.zeros((N, 8))), None, length=MS)
        wrs = [jnp.mean((rw[:, i] > jnp.max(jnp.concatenate([rw[:, :i], rw[:, i+1:]], axis=-1), axis=-1)).astype(jnp.float32)) for i in range(8)]
        pls = [jnp.mean(1.0 + jnp.sum((rw > rw[:, i:i+1]).astype(jnp.float32), axis=-1)) for i in range(8)]
        return wrs, pls, [jnp.mean(rw[:, i]) for i in range(8)]

    rng = jax.random.PRNGKey(99001)
    duels = {}
    pairs = [
        ("TPU_8P_Pro_200M", "TPU_8P_Pro_80M"),
        ("TPU_8P_Pro_200M", "JAX_8P_80M_old"),
        ("TPU_8P_Pro_200M", "JAX_8P_120M_old"),
        ("TPU_8P_Pro_200M", "JAX_CTDE_100M"),
        ("TPU_8P_Pro_200M", "MAPPO_s202"),
        ("TPU_8P_Pro_200M", "VecPPO_v2"),
        ("TPU_8P_Pro_80M", "JAX_8P_80M_old"),
        ("TPU_8P_Pro_80M", "JAX_CTDE_100M"),
        ("TPU_8P_Pro_80M", "MAPPO_s202"),
        ("TPU_8P_Pro_80M", "VecPPO_v2"),
        ("JAX_CTDE_100M", "JAX_8P_80M_old"),
        ("JAX_CTDE_100M", "MAPPO_s202"),
    ]
    print("=== 2P Head-to-Head (1,024 games/pair, seed=99001) ===")
    for a, b in pairs:
        rng, k = jax.random.split(rng)
        w, ra, rb = ev_2p(reg[a], reg[b], k, 0.0)
        duels[f"{a} vs {b}"] = {"games": N, "rew_wr": round(float(w), 4), "rew_a": round(float(ra), 2), "rew_b": round(float(rb), 2)}
        print(f"  {a:16s} vs {b:16s}: {float(w)*100:5.1f}%  ({float(ra):+.2f} vs {float(rb):+.2f})")

    rules = {}
    print("=== vs ProPlaybookBot / Guided+Lidar / Drop50 (1,024 games each) ===")
    for a in ("TPU_8P_Pro_200M", "TPU_8P_Pro_80M", "JAX_8P_80M_old", "JAX_8P_120M_old", "JAX_CTDE_100M", "MAPPO_8P", "VecPPO_v2"):
        rng, k1, k2, k3 = jax.random.split(rng, 4)
        wp, _, _ = ev_2p_rule(reg[a], 0, k1, 0.0)
        wg, _, _ = ev_2p_rule(reg[a], 1, k2, 0.0)
        wd, _, _ = ev_2p_rule(reg[a], 1, k3, 0.5)
        rules[a] = {"vs_pro": round(float(wp), 4), "vs_guided": round(float(wg), 4), "drop50_vs_guided": round(float(wd), 4)}
        print(f"  {a:16s}: Pro={float(wp)*100:5.1f}%  Guided={float(wg)*100:5.1f}%  Drop50={float(wd)*100:5.1f}%")

    names8 = ["TPU_8P_Pro_200M", "TPU_8P_Pro_80M", "JAX_8P_80M_old", "JAX_8P_120M_old", "JAX_CTDE_100M", "MAPPO_8P", "MAPPO_s202", "VecPPO_v2"]
    rng, k8 = jax.random.split(rng)
    wrs, pls, rws = ev_8p(tuple(reg[n] for n in names8), k8)
    ffa8 = {n: {"win_rate": round(float(w), 4), "mean_placement": round(float(p), 3), "avg_rew": round(float(r), 2)} for n, w, p, r in zip(names8, wrs, pls, rws)}
    print("=== 8P ALL-CHAMPION GRAND FFA (1,024 games!) ===")
    for n, v in sorted(ffa8.items(), key=lambda kv: (-kv[1]["win_rate"], kv[1]["mean_placement"])):
        print(f"  {n:16s}: WR={v['win_rate']*100:5.1f}%  pl={v['mean_placement']:.3f}  avg_rew={v['avg_rew']:+.2f}")

    out = {"elapsed_s": round(time.perf_counter() - t0, 2), "games_per_cell": N, "duels": duels, "rules_and_drop50": rules, "ffa_8p_grand_1024": ffa8}
    Path("/content/tpu_shootout_1024.json").write_text(json.dumps(out, indent=2))
    print(f"[TPU-SHOOTOUT-1024] DONE in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
