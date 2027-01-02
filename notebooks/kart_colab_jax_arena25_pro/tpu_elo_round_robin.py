"""23,040-game TPU v5e Round-Robin Elo Championship (10 champions, 45 pairs x 512 games)."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/content")
import train_jax_8p_proleague as tj


def load_npz(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    def g(k, tr=False):
        a = z[k].astype(np.float32)
        return jnp.asarray(a.T if tr else a)
    return {
        "w0": g("trunk.0.weight", True), "b0": g("trunk.0.bias"), "ln0_g": g("trunk.1.weight"), "ln0_b": g("trunk.1.bias"),
        "w1": g("trunk.3.weight", True), "b1": g("trunk.3.bias"), "ln1_g": g("trunk.4.weight"), "ln1_b": g("trunk.4.bias"),
        "w2": g("trunk.6.weight", True), "b2": g("trunk.6.bias"),
        "ws": g("steer.weight", True), "bs": g("steer.bias"), "wt": g("throttle.weight", True), "bt": g("throttle.bias"),
        "wf": g("fire.weight", True), "bf": g("fire.bias"), "wc": g("critic.weight", True), "bc": g("critic.bias"),
    }


def compute_elo(names: list[str], mat: dict[str, dict[str, float]], passes: int = 20, k: float = 24.0) -> dict[str, float]:
    rng = random.Random(42)
    totals = {n: 0.0 for n in names}
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    for _ in range(passes):
        elo = {n: 1500.0 for n in names}
        sh = list(pairs)
        rng.shuffle(sh)
        for i, j in sh:
            a, b = names[i], names[j]
            s = mat[a][b]
            ea = 1.0 / (1.0 + 10.0 ** ((elo[b] - elo[a]) / 400.0))
            delta = k * (s - ea)
            elo[a] += delta
            elo[b] -= delta
        for n in names:
            totals[n] += elo[n]
    return {n: round(totals[n] / passes, 1) for n in names}


def main() -> None:
    t0 = time.perf_counter()
    print(f"[TPU-ELO-RR] backend={jax.default_backend()} devs={[str(d) for d in jax.devices()]}")
    reg = {
        "Apex_Drop50_150M": load_npz("/content/best_jax_ctde_apex_drop50_150m.npz"),
        "TPU_8P_Pro_200M": load_npz("/content/best_jax_ctde_8p_proleague_200m.npz"),
        "TPU_8P_Pro_80M": load_npz("/content/best_jax_ctde_8p_proleague.npz"),
        "JAX_8P_80M_old": load_npz("/content/best_jax_ctde_8p_league.npz"),
        "JAX_8P_120M_old": load_npz("/content/best_jax_ctde_8p_120m.npz"),
        "JAX_CTDE_100M": tj.load_pt_as_jax("/content/best_jax_ctde_league_100m.pt"),
        "MAPPO_8P": tj.load_pt_as_jax("/content/best_m17_mappo_8p.pt"),
        "MAPPO_s202": tj.load_pt_as_jax("/content/best_m17_mappo_s202.pt"),
        "MAPPO_s303": tj.load_pt_as_jax("/content/best_m17_mappo_s303.pt"),
        "VecPPO_v2": tj.load_pt_as_jax("/content/best_vec_ppo_v2.pt"),
    }
    names = list(reg.keys())
    N, MS = 512, 300

    @jax.jit
    def duel(pa, pb, key):
        st = tj.reset_all(key, N, 2, dr=False)
        def body(c, _):
            s, rw = c; o = tj.observe_30(s, max_steps=MS)
            ns, r, _, _, _ = tj.env_step(s, jnp.stack([tj.act_greedy(pa, o[:, 0]), tj.act_greedy(pb, o[:, 1])], -1), max_steps=MS, dr=False)
            return (ns, rw + r), None
        (_, rw), _ = jax.lax.scan(body, (st, jnp.zeros((N, 2))), None, length=MS)
        return jnp.mean((rw[:, 0] > rw[:, 1]).astype(jnp.float32) + 0.5 * (rw[:, 0] == rw[:, 1]).astype(jnp.float32))

    rng = jax.random.PRNGKey(20270102)
    mat = {a: {b: 0.5 for b in names} for a in names}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            rng, k = jax.random.split(rng)
            w = float(duel(reg[a], reg[b], k))
            mat[a][b] = round(w, 4)
            mat[b][a] = round(1.0 - w, 4)
    elos = compute_elo(names, mat)
    avg_wr = {n: round(sum(mat[n][o] for o in names if o != n) / (len(names) - 1), 4) for n in names}
    ranked = sorted(names, key=lambda n: (-elos[n], -avg_wr[n]))
    print("=== 10-Champion TPU Round-Robin Elo (45 pairs x 512 = 23,040 duels) ===")
    for r, n in enumerate(ranked, 1):
        print(f"  #{r:2d} {n:18s} Elo={elos[n]:6.1f}  avg_WR={avg_wr[n]*100:5.1f}%")
    out = {"elapsed_s": round(time.perf_counter() - t0, 2), "games_per_pair": N, "total_duels": 45 * N, "elo": elos, "avg_wr": avg_wr, "ranking": ranked, "matrix": mat}
    Path("/content/tpu_elo_10champ_23040g.json").write_text(json.dumps(out, indent=2))
    print("[TPU-ELO-RR] DONE in", out["elapsed_s"], "s")


if __name__ == "__main__":
    main()
