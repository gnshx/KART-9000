"""Train GPU-vectorized PPO + Domain Randomization + League Opponents on CUDA (KART-RL-VEC).

Runs B=512 parallel 2D Kart Arenas directly on GPU tensors with 8-ray obstacle/wall lidar.
Benchmarks periodically against GuidedTactic+Lidar and RandomBot, saving best checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environments.gpu_vec_env import ACTION_SPACE_SIZE, GPUVecKartEnv, scripted_guided_actions


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 24, action_dim: int = ACTION_SPACE_SIZE, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        self.actor = nn.Linear(hidden // 2, action_dim)
        self.critic = nn.Linear(hidden // 2, 1)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.actor(h), self.critic(h).squeeze(-1)


@torch.no_grad()
def evaluate_vs(model: ActorCritic, opponent_mode: str, device: torch.device, num_envs: int = 128, max_steps: int = 250) -> dict:
    env = GPUVecKartEnv(num_envs=num_envs, num_agents=2, max_steps=max_steps, use_lidar=True, device=str(device), seed=9999)
    obs = env.reset()
    r0 = torch.zeros(num_envs, device=device)
    r1 = torch.zeros(num_envs, device=device)
    hits_t = torch.tensor(0.0, device=device)
    elims_t = torch.tensor(0.0, device=device)
    for _ in range(max_steps):
        logits, _ = model(obs[:, 0, :])
        a0 = logits.argmax(dim=-1)
        if opponent_mode == "guided":
            a1 = scripted_guided_actions(env, obs, 1)
        else:
            a1 = torch.randint(0, ACTION_SPACE_SIZE, (num_envs,), device=device)
        acts = torch.stack([a0, a1], dim=-1)
        obs, rew, done, info = env.step(acts)
        r0 += rew[:, 0]
        r1 += rew[:, 1]
        hits_t += info["hits"]
        elims_t += info["elims"]
    wins = (r0 > r1).float().mean().item()
    return {
        "opponent": opponent_mode,
        "games": num_envs,
        "win_rate": round(wins, 4),
        "avg_rew_p0": round(r0.mean().item(), 3),
        "avg_rew_p1": round(r1.mean().item(), 3),
        "total_hits": int(hits_t.item()),
        "total_elims": int(elims_t.item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-vectorized PPO + League trainer")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument("--total-steps", type=int, default=20_000_000, help="Aggregate env steps across B envs")
    parser.add_argument("--rollout-len", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/gpu_vec_ppo"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = GPUVecKartEnv(
        num_envs=args.num_envs,
        num_agents=args.num_agents,
        max_steps=300,
        use_lidar=True,
        domain_randomize=True,
        device=str(device),
        seed=args.seed,
    )
    obs = env.reset()
    model = ActorCritic(obs_dim=env.obs_dim, action_dim=ACTION_SPACE_SIZE, hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5)

    # Frozen snapshot opponent for league diversity
    snap = ActorCritic(obs_dim=env.obs_dim, action_dim=ACTION_SPACE_SIZE, hidden=args.hidden).to(device)
    snap.load_state_dict(model.state_dict())
    snap.eval()

    T, B = args.rollout_len, args.num_envs
    obs_buf = torch.zeros(T, B, env.obs_dim, device=device)
    act_buf = torch.zeros(T, B, dtype=torch.long, device=device)
    logp_buf = torch.zeros(T, B, device=device)
    rew_buf = torch.zeros(T, B, device=device)
    done_buf = torch.zeros(T, B, device=device)
    val_buf = torch.zeros(T, B, device=device)

    total_updates = max(1, args.total_steps // (T * B))
    steps_done = 0
    best_wr = -1.0
    history = []
    t0 = time.perf_counter()

    print(f"[GPU-VEC-PPO] device={device} B={B} A={args.num_agents} T={T} updates={total_updates} total_steps={total_updates * T * B:,}")

    for upd in range(1, total_updates + 1):
        ep_hits = torch.tensor(0.0, device=device)
        ep_elims = torch.tensor(0.0, device=device)
        ep_colls = torch.tensor(0.0, device=device)
        for t in range(T):
            obs_buf[t] = obs[:, 0, :]
            with torch.no_grad():
                logits, val = model(obs_buf[t])
                dist = Categorical(logits=logits)
                a0 = dist.sample()
                logp_buf[t] = dist.log_prob(a0)
                val_buf[t] = val

                # Mixed league opponent across envs: 40% GuidedTactic, 35% snapshot self-play, 25% Random
                acts_list = [a0]
                for ai in range(1, args.num_agents):
                    a_guided = scripted_guided_actions(env, obs, ai)
                    a_snap = snap(obs[:, ai, :])[0].argmax(dim=-1)
                    a_rand = torch.randint(0, ACTION_SPACE_SIZE, (B,), device=device)
                    sel = torch.arange(B, device=device) % 20
                    a_opp = torch.where(sel < 8, a_guided, torch.where(sel < 15, a_snap, a_rand))
                    acts_list.append(a_opp)
                acts = torch.stack(acts_list, dim=-1)

            obs, rew, done, info = env.step(acts)
            act_buf[t] = a0
            rew_buf[t] = rew[:, 0]
            done_buf[t] = done.float()
            ep_hits += info["hits"]
            ep_elims += info["elims"]
            ep_colls += info["colls"]

        steps_done += T * B

        # GAE(lambda=0.95, gamma=0.99)
        with torch.no_grad():
            _, last_val = model(obs[:, 0, :])
        adv = torch.zeros(T, B, device=device)
        gae = torch.zeros(B, device=device)
        for t in reversed(range(T)):
            next_v = last_val if t == T - 1 else val_buf[t + 1]
            non_term = 1.0 - done_buf[t]
            delta = rew_buf[t] + 0.99 * next_v * non_term - val_buf[t]
            gae = delta + 0.99 * 0.95 * non_term * gae
            adv[t] = gae
        ret = adv + val_buf

        flat_obs = obs_buf.reshape(-1, env.obs_dim)
        flat_act = act_buf.reshape(-1)
        flat_logp = logp_buf.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        flat_ret = ret.reshape(-1)

        n_samples = flat_obs.shape[0]
        mb = min(4096, n_samples)
        for _ in range(4):
            perm = torch.randperm(n_samples, device=device)
            for s in range(0, n_samples, mb):
                idx = perm[s : s + mb]
                logits, val = model(flat_obs[idx])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(flat_act[idx])
                ratio = (new_logp - flat_logp[idx]).exp()
                surr1 = ratio * flat_adv[idx]
                surr2 = ratio.clamp(0.8, 1.2) * flat_adv[idx]
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * (val - flat_ret[idx]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = p_loss + 0.5 * v_loss - 0.015 * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        if upd % 25 == 0 or upd == total_updates:
            snap.load_state_dict(model.state_dict())

        if upd % 50 == 0 or upd == total_updates:
            dt = time.perf_counter() - t0
            sps = steps_done / max(1e-6, dt)
            eg = evaluate_vs(model, "guided", device)
            er = evaluate_vs(model, "random", device)
            comb = 0.5 * (eg["win_rate"] + er["win_rate"])
            row = {
                "update": upd,
                "steps": steps_done,
                "sps": round(sps, 0),
                "mean_step_rew": round(rew_buf.mean().item(), 4),
                "p_loss": round(p_loss.item(), 4),
                "v_loss": round(v_loss.item(), 4),
                "ent": round(ent.item(), 3),
                "vs_guided_wr": eg["win_rate"],
                "vs_guided_rew": eg["avg_rew_p0"],
                "vs_random_wr": er["win_rate"],
                "vs_random_rew": er["avg_rew_p0"],
                "elapsed_s": round(dt, 1),
            }
            history.append(row)
            print(
                f"upd={upd:04d} steps={steps_done:,} ({sps:,.0f}/s) | "
                f"vs_guided={eg['win_rate']*100:5.1f}% (rew={eg['avg_rew_p0']:+.2f}, E={eg['total_elims']}) | "
                f"vs_rand={er['win_rate']*100:5.1f}% (rew={er['avg_rew_p0']:+.2f}, E={er['total_elims']}) | ent={ent.item():.2f}"
            )
            if comb > best_wr:
                best_wr = comb
                torch.save(
                    {"state_dict": model.state_dict(), "obs_dim": env.obs_dim, "hidden": args.hidden, "metrics": row},
                    args.out_dir / "best_vec_ppo.pt",
                )

    summary = {
        "device": str(device),
        "num_envs": B,
        "num_agents": args.num_agents,
        "total_steps": steps_done,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "avg_sps": round(steps_done / max(1e-6, time.perf_counter() - t0), 0),
        "best_combined_wr": round(best_wr, 4),
        "final_vs_guided": history[-1]["vs_guided_wr"] if history else 0.0,
        "final_vs_random": history[-1]["vs_random_wr"] if history else 0.0,
        "history": history,
    }
    (args.out_dir / "vec_ppo_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[GPU-VEC-PPO] Done: {steps_done:,} steps in {summary['elapsed_s']}s ({summary['avg_sps']:,.0f} steps/s) | best_comb_wr={best_wr*100:.1f}%")


if __name__ == "__main__":
    main()
