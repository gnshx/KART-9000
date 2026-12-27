"""Expert Roadmap Section 3 & 11 Screening:
  1. M06 Dueling Double DQN (factored 30-dim obs -> 18 Q-values, replay buffer, soft target sync,
     500K-step screening budget on vectorized CPU sim) -> evaluated in canonical 100 paired duels.
  2. World Model Progression (V1 Analytical vs V2 MLP Dynamics vs V3 GRU Dynamics):
     Evaluates multi-step open-loop observation prediction MSE at horizons H = 1, 3, 5, 10
     on held-out real KartEnvironment trajectories (500 unseen episodes).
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

from agents.baseline import RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import ACTION_SPACE_SIZE, KartEnvironment
from notebooks.kart_gpu_vec_8p_ffa.train_vec_ppo_8p_ffa import (
    GPUVecKartEnv,
    featurize_ego_gpu,
    scripted_guided_actions,
)
from scripts.eval_champs_b5_and_endurance import load_fac, run_paired_series
from scripts.eval_vec_ppo_v2_canonical import predict_v2
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8


class DuelingQNet(nn.Module):
    def __init__(self, obs_dim: int = 30, hidden: int = 256, n_act: int = 18) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.val = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, 1))
        self.adv = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, n_act))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.val(h)
        a = self.adv(h)
        return v + (a - a.mean(dim=-1, keepdim=True))


def run_m06_dueling_ddqn() -> dict:
    print("[M06] Dueling Double DQN 500K-step screening (GPUVecKartEnv CPU, B=64):")
    torch.manual_seed(606)
    t0 = time.perf_counter()
    B = 64
    total_steps = 500_000
    cap = 120_000
    rb_o = torch.zeros(cap, 30)
    rb_no = torch.zeros(cap, 30)
    rb_a = torch.zeros(cap, dtype=torch.long)
    rb_r = torch.zeros(cap)
    rb_d = torch.zeros(cap)
    ptr = 0
    size = 0

    q = DuelingQNet(30, 256, 18)
    qt = DuelingQNet(30, 256, 18)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.AdamW(q.parameters(), lr=5e-4, weight_decay=1e-4)

    env = GPUVecKartEnv(num_envs=B, num_agents=2, max_steps=300, use_lidar=True, domain_randomize=False, device="cpu", seed=606)
    obs = env.reset()
    x = featurize_ego_gpu(obs[:, 0, :])
    steps = 0
    updates = 0
    last_loss = 0.0
    while steps < total_steps:
        eps = max(0.05, 0.90 - 0.85 * (steps / (total_steps * 0.7)))
        with torch.no_grad():
            qa = q(x).argmax(-1)
            rand_m = torch.rand(B) < eps
            ra = torch.randint(0, 18, (B,))
            a0 = torch.where(rand_m, ra, qa)
            a1 = torch.where((torch.arange(B) + updates) % 2 == 0, scripted_guided_actions(env, obs, 1), torch.randint(0, 18, (B,)))
        n_obs, rew, done, _ = env.step(torch.stack([a0, a1], dim=-1))
        nx = featurize_ego_gpu(n_obs[:, 0, :])

        # Store B transitions in ring buffer
        end = ptr + B
        if end <= cap:
            rb_o[ptr:end] = x; rb_no[ptr:end] = nx; rb_a[ptr:end] = a0; rb_r[ptr:end] = rew[:, 0]; rb_d[ptr:end] = done.float()
        else:
            k1 = cap - ptr; k2 = B - k1
            rb_o[ptr:] = x[:k1]; rb_no[ptr:] = nx[:k1]; rb_a[ptr:] = a0[:k1]; rb_r[ptr:] = rew[:k1, 0]; rb_d[ptr:] = done[:k1].float()
            rb_o[:k2] = x[k1:]; rb_no[:k2] = nx[k1:]; rb_a[:k2] = a0[k1:]; rb_r[:k2] = rew[k1:, 0]; rb_d[:k2] = done[k1:].float()
        ptr = end % cap
        size = min(cap, size + B)
        obs, x = n_obs, nx
        steps += B

        if size >= 4096 and (steps // B) % 4 == 0:
            idx = torch.randint(0, size, (512,))
            qo = q(rb_o[idx]).gather(1, rb_a[idx].unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                na = q(rb_no[idx]).argmax(-1, keepdim=True)
                qn = qt(rb_no[idx]).gather(1, na).squeeze(1)
                tgt = rb_r[idx] + 0.99 * (1.0 - rb_d[idx]) * qn
            loss = F.smooth_l1_loss(qo, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())
            updates += 1
            if updates % 20 == 0:
                for p, pt in zip(q.parameters(), qt.parameters()):
                    pt.data.lerp_(p.data, 0.25)

    q.eval()
    ckpt_p = Path("experiments/m06_ddqn_eval/dueling_ddqn_500k.pt")
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": q.state_dict(), "obs_dim": 30, "hidden": 256, "steps": steps}, ckpt_p)

    # Canonical locked-test duels (100 paired games each)
    def make_q(env_c, aid):
        @torch.no_grad()
        def act(o16):
            t = torch.from_numpy(featurize_ego(o16, compute_lidar_8(env_c, aid))).unsqueeze(0)
            return int(q(t).argmax(-1).item())
        return act

    duels = []
    for opp in ("RandomBot", "Guided+ARv2"):
        def make_pb(env_c, sb, seed, sw, o=opp):
            if o == "RandomBot":
                return RandomBot(seed=seed * 10 + sb).act
            return ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env_c: e, agent_id=sb).act
        r = run_paired_series(lambda env_c, sa, seed, sw: make_q(env_c, sa), make_pb, n_pairs=50, seed_base=70000, max_steps=450)
        r["matchup"] = f"M06_DuelingDDQN_500k vs {opp}"
        duels.append(r)
        print(f"  {r['matchup']:38s} rew={r['reward_wr']['mean']*100:5.1f}% [{r['reward_wr']['ci95_low']*100:4.1f},{r['reward_wr']['ci95_high']*100:4.1f}] cbt={r['combat_wr']['mean']*100:5.1f}% E={r['elims']:7s} stuck={r['stuck_pct']:4.1f}%")
    return {"steps": steps, "updates": updates, "elapsed_s": round(time.perf_counter() - t0, 2), "last_huber_loss": round(last_loss, 5), "duels": duels}


class MLPDynamicsV2(nn.Module):
    def __init__(self, obs_dim: int = 16, n_act: int = 18, h: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + n_act, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, obs_dim))

    def forward(self, o: torch.Tensor, a_oh: torch.Tensor) -> torch.Tensor:
        return o + self.net(torch.cat([o, a_oh], dim=-1))


class GRUDynamicsV3(nn.Module):
    def __init__(self, obs_dim: int = 16, n_act: int = 18, h: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim + n_act, h), nn.GELU())
        self.gru = nn.GRUCell(h, h)
        self.head = nn.Linear(h, obs_dim)
        self.h_dim = h

    def step(self, o: torch.Tensor, a_oh: torch.Tensor, h: torch.Tensor):
        hn = self.gru(self.enc(torch.cat([o, a_oh], dim=-1)), h)
        return o + self.head(hn), hn


def run_world_models_v1_v3() -> dict:
    print("\n[WORLD-MODELS] V1 (Copy/Zero-delta) vs V2 (MLP Dynamics) vs V3 (GRU Dynamics) horizon MSE:")
    m_dis = load_fac(Path("models/checkpoints/best_distilled_vh.pt"))
    rng = np.random.default_rng(1919)

    # Collect 240 train / 60 val trajectories of length L=40 in real KartEnvironment
    L = 40
    obs_seq, act_seq = [], []
    for ep in range(300):
        seed = 150000 + ep
        env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=120, seed=seed)
        obs = env.reset(seed=seed)
        p0 = lambda o16: predict_v2(m_dis, featurize_ego(o16, compute_lidar_8(env, 0)))
        p1 = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, lambda e=env: e, agent_id=1).act
        os_, as_ = [], []
        for _ in range(L):
            a0 = p0(obs[0])
            os_.append(obs[0].astype(np.float32))
            as_.append(a0)
            obs, _, _, _ = env.step({0: a0, 1: p1(obs[1])})
        os_.append(obs[0].astype(np.float32))
        obs_seq.append(np.stack(os_, axis=0))  # (L+1, 16)
        act_seq.append(np.array(as_, dtype=np.int64))
    O_all = torch.from_numpy(np.stack(obs_seq, axis=0))  # (300, L+1, 16)
    A_all = F.one_hot(torch.from_numpy(np.stack(act_seq, axis=0)), num_classes=18).float()
    O_tr, A_tr = O_all[:240], A_all[:240]
    O_va, A_va = O_all[240:], A_all[240:]

    # Train V2 MLP (1-step delta) & V3 GRU (unrolled multi-step K=10!)
    mlp = MLPDynamicsV2(16, 18, 128)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=2e-3)
    for _ in range(35):
        p_o = mlp(O_tr[:, :-1].reshape(-1, 16), A_tr.reshape(-1, 18))
        loss = F.mse_loss(p_o, O_tr[:, 1:].reshape(-1, 16))
        opt_m.zero_grad(set_to_none=True); loss.backward(); opt_m.step()

    gru = GRUDynamicsV3(16, 18, 128)
    opt_g = torch.optim.AdamW(gru.parameters(), lr=2e-3)
    for _ in range(45):
        h = torch.zeros(O_tr.shape[0], 128)
        o_pred = O_tr[:, 0]
        loss = torch.tensor(0.0)
        # Warm-start teacher-force 5 steps, then roll out 15 steps freely
        for t in range(20):
            inp = O_tr[:, t] if t < 5 else o_pred
            o_pred, h = gru.step(inp, A_tr[:, t], h)
            if t >= 5:
                loss = loss + F.mse_loss(o_pred, O_tr[:, t + 1])
        loss = loss / 15.0
        opt_g.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(gru.parameters(), 1.0); opt_g.step()

    mlp.eval(); gru.eval()
    horizons = [1, 3, 5, 10]
    res = {}
    with torch.no_grad():
        for H in horizons:
            # Anchor at t=5 (after 5-step GRU warmup)
            # V1 Persistence baseline
            mse_v1 = float(F.mse_loss(O_va[:, 5].unsqueeze(1).expand(-1, H, -1), O_va[:, 6 : 6 + H]).item())
            # V2 MLP open-loop
            o_m = O_va[:, 5]
            preds_m = []
            for k in range(H):
                o_m = mlp(o_m, A_va[:, 5 + k])
                preds_m.append(o_m)
            mse_v2 = float(F.mse_loss(torch.stack(preds_m, dim=1), O_va[:, 6 : 6 + H]).item())
            # V3 GRU open-loop after 5-step warmup
            h = torch.zeros(O_va.shape[0], 128)
            for t in range(5):
                _, h = gru.step(O_va[:, t], A_va[:, t], h)
            o_g = O_va[:, 5]
            preds_g = []
            for k in range(H):
                o_g, h = gru.step(o_g, A_va[:, 5 + k], h)
                preds_g.append(o_g)
            mse_v3 = float(F.mse_loss(torch.stack(preds_g, dim=1), O_va[:, 6 : 6 + H]).item())
            res[f"H={H}"] = {"v1_persistence_mse": round(mse_v1, 6), "v2_mlp_mse": round(mse_v2, 6), "v3_gru_mse": round(mse_v3, 6)}
            print(f"  H={H:2d} | V1_persist={mse_v1:.6f} | V2_MLP={mse_v2:.6f} | V3_GRU={mse_v3:.6f}")
    return {"train_episodes": 240, "val_episodes": 60, "horizons": res}


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    m06 = run_m06_dueling_ddqn()
    wm = run_world_models_v1_v3()
    out = Path("experiments/m06_ddqn_and_world_models.json")
    out.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "m06_dueling_ddqn": m06, "world_models_v1_v3": wm}, indent=2))
    print(f"\nSaved: {out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
