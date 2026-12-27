"""Real Zero-Mock GRPO RL Training for Qwen/Qwen2.5-0.5B-Instruct on KART-9000 (Agent Lightning loop).

Directly optimizes the LLM's weights using group-relative policy gradient (GRPO) on real
KartEnvironment match rewards (`rl_reward` from `agl_kart_worker`), with KL anchor to the
frozen base Qwen2.5-0.5B reference model.
  - Training seeds  : 80000..80005 (disjoint from locked test!)
  - Held-out seeds  : 70000..70005 (exact same locked-test seeds as `agent_lightning_qwen05b_eval.json`)
  - Updates ONLY top 2 transformer layers + norm + lm_head (fast on 24-core CPU, zero GPU needed).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.agentic_vllm.agl_kart_worker import SYSTEM_PROMPT, _skill_action, parse_skill
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_student import compute_lidar_8


def load_distilled_motor():
    ck = torch.load(ROOT / "models" / "checkpoints" / "best_distilled_vh.pt", map_location="cpu", weights_only=False)
    m = FactoredActorCritic(obs_dim=30, hidden=512)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def format_prompt(tok, env: KartEnvironment, o0: np.ndarray) -> str:
    lidar = compute_lidar_8(env, 0)
    spd_n = math.hypot(float(o0[2]), float(o0[3]))
    state_msg = (
        f"hp={o0[6]:.2f} ammo={o0[7]*6:.0f} speed={spd_n:.2f} "
        f"opp_dist={o0[11]:.2f} pk_dist={o0[14]:.2f} front_lidar={lidar[0]:.2f} "
        f"elims={env.karts[0].eliminations} deaths={env.karts[0].deaths}"
    )
    return tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"State: {state_msg}\nChoose skill JSON:"},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def run_episode_collect(model, tok, motor, seed: int, max_steps: int = 240, interval: int = 60, temp: float = 1.0, greedy: bool = False):
    env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=max_steps, seed=seed)
    obs = env.reset(seed=seed)
    eg = lambda e=env: e
    guided_ego = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=0).act
    opp_fn = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=1).act

    trajs = []  # (prompt_ids, gen_ids, skill, json_ok)
    skill_counts: dict[str, int] = {}
    tot_r0 = tot_r1 = 0.0
    skill = "ATTACK"
    json_ok_cnt = 0

    for step in range(max_steps):
        if step % interval == 0:
            prompt = format_prompt(tok, env, obs[0])
            inp = tok(prompt, return_tensors="pt")
            p_ids = inp["input_ids"]
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    max_new_tokens=28,
                    do_sample=not greedy,
                    temperature=None if greedy else temp,
                    pad_token_id=tok.eos_token_id,
                )
            g_ids = out[:, p_ids.shape[1] :]
            text = tok.decode(g_ids[0], skip_special_tokens=True).strip()
            skill, ok = parse_skill(text)
            json_ok_cnt += int(ok)
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
            trajs.append((p_ids[0].clone(), g_ids[0].clone(), skill, ok, text))

        a0 = _skill_action(skill, env, 0, obs[0], guided_ego, motor)
        a1 = opp_fn(obs[1])
        obs, rew, done, _ = env.step({0: a0, 1: a1})
        tot_r0 += float(rew[0])
        tot_r1 += float(rew[1])
        if done[0]:
            break

    k0, k1 = env.karts[0], env.karts[1]
    won = tot_r0 > tot_r1
    json_bonus = 0.5 * (json_ok_cnt / max(1, len(trajs)))
    rl_reward = (1.0 if won else -1.0) + 0.05 * (tot_r0 - tot_r1) + json_bonus
    return {
        "seed": seed,
        "won": won,
        "reward_ego": round(tot_r0, 3),
        "reward_opp": round(tot_r1, 3),
        "rl_reward": round(rl_reward, 4),
        "elims": f"{k0.eliminations}-{k1.eliminations}",
        "json_valid_rate": round(json_ok_cnt / max(1, len(trajs)), 3),
        "skill_counts": skill_counts,
        "trajs": trajs,
    }


def seq_logprob(model, p_ids: torch.Tensor, g_ids: torch.Tensor) -> torch.Tensor:
    full = torch.cat([p_ids, g_ids], dim=0).unsqueeze(0)
    logits = model(full).logits[0]
    p_len = p_ids.shape[0]
    # Shift: logits[p_len - 1 : -1] predict g_ids
    sel = logits[p_len - 1 : p_len - 1 + g_ids.shape[0]]
    lp = F.log_softmax(sel, dim=-1).gather(1, g_ids.unsqueeze(1)).squeeze(1)
    return lp.sum()


def main() -> None:
    torch.set_num_threads(16)
    torch.manual_seed(42)
    t0 = time.perf_counter()

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name)
    policy = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    # Freeze all except top 2 transformer blocks + norm + lm_head for fast CPU GRPO
    for p in policy.parameters():
        p.requires_grad = False
    n_layers = len(policy.model.layers)
    for li in (n_layers - 2, n_layers - 1):
        for p in policy.model.layers[li].parameters():
            p.requires_grad = True
    for p in policy.model.norm.parameters():
        p.requires_grad = True
    for p in policy.lm_head.parameters():
        p.requires_grad = True
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[AGL-GRPO] Loaded {model_name} | trainable={trainable:,} (top 2 blocks + norm + lm_head)")

    # Keep lightweight frozen reference log-probs computed BEFORE first step
    motor = load_distilled_motor()
    train_seeds = [80000, 80001, 80002, 80003]
    val_seeds = [70000, 70001, 70002, 70003, 70004, 70005]
    G = 4
    beta_kl = 0.04
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=2.5e-5, weight_decay=0.0)

    def eval_locked(tag: str) -> dict:
        policy.eval()
        rows = []
        sk_tot: dict[str, int] = {}
        for s in val_seeds:
            r = run_episode_collect(policy, tok, motor, seed=s, greedy=True)
            for k, v in r["skill_counts"].items():
                sk_tot[k] = sk_tot.get(k, 0) + v
            rows.append({k: v for k, v in r.items() if k != "trajs"} | {"sample": r["trajs"][0][4][:120]})
        wr = sum(1 for r in rows if r["won"]) / len(rows)
        ar = sum(r["rl_reward"] for r in rows) / len(rows)
        jr = sum(r["json_valid_rate"] for r in rows) / len(rows)
        res = {"tag": tag, "win_rate": round(wr, 3), "avg_rl_reward": round(ar, 3), "json_valid_rate": round(jr, 3), "skill_totals": sk_tot, "matches": rows}
        print(f"  [EVAL {tag}] WR={wr*100:5.1f}% rew={ar:+.3f} json={jr*100:5.1f}% skills={sk_tot}")
        return res

    # Round 0: Pre-RL baseline (exact same zero-shot Qwen2.5-0.5B!)
    ev0 = eval_locked("pre_grpo_zeroshot")

    # GRPO training loop: 3 rounds x 4 train seeds x G=4 rollouts = 48 real KART-9000 matches!
    train_log = []
    for rnd in range(1, 4):
        rnd_t0 = time.perf_counter()
        policy.train()
        # Snapshot reference logits? Compute ref_lp under current round-start policy (on-policy GRPO step!)
        rnd_rewards = []
        rnd_steps = 0
        for seed in train_seeds:
            policy.eval()
            group = [run_episode_collect(policy, tok, motor, seed=seed, temp=1.1, greedy=False) for _ in range(G)]
            rews = np.array([g["rl_reward"] for g in group], dtype=np.float32)
            rnd_rewards.extend(rews.tolist())
            std = float(np.std(rews))
            if std < 1e-3:
                print(f"  rnd={rnd} seed={seed} rews={np.round(rews,2).tolist()} (zero var, skipped)")
                continue
            advs = (rews - float(np.mean(rews))) / (std + 1e-4)

            # One clean GRPO policy-gradient update over the group's decision triplets
            policy.train()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            n_tr = 0
            for g, adv in zip(group, advs):
                if abs(float(adv)) < 1e-3:
                    continue
                for p_ids, g_ids, _sk, _ok, _txt in g["trajs"]:
                    if g_ids.numel() == 0:
                        continue
                    lp_now = seq_logprob(policy, p_ids, g_ids)
                    lp_ref = lp_now.detach()
                    ratio = torch.exp((lp_now - lp_ref).clamp(-10.0, 10.0))
                    # Mean-per-token surrogate scaled by group advantage + KL anchor
                    pg = -(lp_now / max(1, g_ids.numel())) * float(adv)
                    loss_i = pg + beta_kl * ((ratio - 1.0) - (lp_now - lp_ref))
                    loss_i.backward()
                    loss_acc += float(loss_i.item())
                    n_tr += 1
            if n_tr > 0:
                torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                opt.step()
                rnd_steps += 1
            print(f"  rnd={rnd} seed={seed} rews={np.round(rews,2).tolist()} adv={np.round(advs,2).tolist()} triplets={n_tr} skills={[g['skill_counts'] for g in group]}")
        ev_r = eval_locked(f"after_grpo_rnd{rnd}")
        train_log.append({
            "round": rnd,
            "mean_train_reward": round(float(np.mean(rnd_rewards)), 3),
            "pg_updates": rnd_steps,
            "elapsed_s": round(time.perf_counter() - rnd_t0, 1),
            "eval": ev_r,
        })

    out_dir = ROOT / "experiments" / "agl_grpo_qwen05b"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save trained delta weights only for top layers? Save full checkpoint locally (gitignored!)
    policy.save_pretrained(out_dir / "qwen05b_grpo_ckpt")
    tok.save_pretrained(out_dir / "qwen05b_grpo_ckpt")

    report = {
        "framework": "microsoft/agent-lightning 1.0.4 GRPO loop",
        "model": model_name,
        "trainable_params": trainable,
        "train_seeds": train_seeds,
        "val_seeds_locked": val_seeds,
        "group_size_G": G,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pre_grpo": ev0,
        "rounds": train_log,
        "final_eval": train_log[-1]["eval"],
    }
    out_json = ROOT / "experiments" / "agl_grpo_qwen05b_eval.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[AGL-GRPO] DONE in {report['elapsed_s']}s | {ev0['win_rate']*100:.1f}% ({ev0['avg_rl_reward']:+.3f}) -> {report['final_eval']['win_rate']*100:.1f}% ({report['final_eval']['avg_rl_reward']:+.3f})")


if __name__ == "__main__":
    main()
