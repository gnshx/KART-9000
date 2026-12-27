"""Multi-Objective Microsoft Agent Lightning / GRPO Study for Qwen2.5-0.5B-Instruct.

Addresses the single-regime reward-hacking finding from `agl_sft_grpo_qwen05b_eval.json`
(where `ALWAYS ATTACK` won 83.3% of symmetric duels, collapsing GRPO to `{'ATTACK': 24}`).

First measures the TRUE 4x4 physics payoff matrix inside real `KartEnvironment` matches across
4 distinct starting regimes (`healthy_armed`, `empty_ammo`, `low_hp_danger`, `pinned_corner`)
and 4 skills (`ATTACK`, `COLLECT`, `EVADE`, `RECOVER`), then compares:
  - Fixed baselines (`ALWAYS_ATTACK`, `ALWAYS_COLLECT`, `ALWAYS_EVADE`, `ALWAYS_RECOVER`)
  - Rule oracle
  - Zero-shot Qwen2.5-0.5B-Instruct
  - Stage 1: Balanced SFT cold-start (disjoint synthetic telemetry)
  - Stage 2: On-policy GRPO across ALL 4 regimes (disjoint seeds 80000..80003)
Evaluated strictly on held-out locked seeds (70000..70005 x 4 regimes = 24 matches per stage).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.agentic_vllm.agl_kart_worker import SYSTEM_PROMPT, VALID_SKILLS, _skill_action, parse_skill
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment
from scripts.train_agl_grpo_qwen05b import load_distilled_motor, seq_logprob
from scripts.train_agl_sft_then_grpo_qwen05b import make_sft_examples, run_probe
from scripts.train_bc_lidar_student import compute_lidar_8

REGIMES = ("healthy_armed", "empty_ammo", "low_hp_danger", "pinned_corner")


def setup_regime_env(regime: str, seed: int, max_steps: int = 90) -> tuple[KartEnvironment, dict]:
    """Create a real KartEnvironment initialized into a physically distinct tactical regime."""
    env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=max_steps, seed=seed)
    obs = env.reset(seed=seed)
    k0, k1 = env.karts[0], env.karts[1]

    if regime == "healthy_armed":
        k0.hp, k0.ammo = 100.0, 5
        k1.hp, k1.ammo = 100.0, 4
    elif regime == "empty_ammo":
        # Out of ammo with a live pickup right ahead and opponent across arena
        k0.hp, k0.ammo = 100.0, 0
        k0.x, k0.y, k0.vx, k0.vy, k0.heading = 22.0, 50.0, 0.0, 0.0, 0.0
        k1.x, k1.y, k1.vx, k1.vy, k1.heading = 82.0, 50.0, 0.0, 0.0, math.pi
        k1.hp, k1.ammo = 100.0, 5
        env.pickups[0].x, env.pickups[0].y, env.pickups[0].active = 38.0, 50.0, True
    elif regime == "low_hp_danger":
        # Critical HP (one shot = death) with armed enemy bearing down at close range
        k0.hp, k0.ammo = 20.0, 2
        k0.x, k0.y, k0.vx, k0.vy, k0.heading = 42.0, 50.0, 0.0, 0.0, 0.0
        k1.x, k1.y, k1.vx, k1.vy, k1.heading = 64.0, 50.0, -8.0, 0.0, math.pi
        k1.hp, k1.ammo = 100.0, 5
    elif regime == "pinned_corner":
        # Nose-first against the west wall, zero velocity, obstacle right beside
        k0.hp, k0.ammo = 85.0, 3
        k0.x, k0.y, k0.vx, k0.vy, k0.heading = 3.2, 50.0, 0.0, 0.0, math.pi
        k1.x, k1.y, k1.vx, k1.vy, k1.heading = 55.0, 50.0, 0.0, 0.0, math.pi
        k1.hp, k1.ammo = 100.0, 4
    else:
        raise ValueError(regime)

    obs = {i: env.observe(i) for i in (0, 1)}
    return env, obs


def format_regime_prompt(tok, env: KartEnvironment, o0: np.ndarray) -> str:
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


def oracle_skill(env: KartEnvironment, o0: np.ndarray) -> str:
    lidar = compute_lidar_8(env, 0)
    spd_n = math.hypot(float(o0[2]), float(o0[3]))
    if lidar[0] < 0.16 and spd_n < 0.10:
        return "RECOVER"
    if o0[6] < 0.45 and o0[11] < 0.35:
        return "EVADE"
    if (o0[7] * 6.0) <= 0.01 or (o0[7] < 0.5 and o0[14] < 0.30):
        return "COLLECT"
    return "ATTACK"


def run_regime_episode(
    regime: str,
    seed: int,
    motor,
    model=None,
    tok=None,
    fixed_skill: str | None = None,
    use_oracle: bool = False,
    max_steps: int = 90,
    interval: int = 30,
    temp: float = 0.9,
    greedy: bool = True,
) -> dict:
    env, obs = setup_regime_env(regime, seed, max_steps=max_steps)
    eg = lambda e=env: e
    guided_ego = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(lambda o: 10).act, eg, agent_id=0).act
    opp_fn = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(lambda o: _opp_guided(o)).act, eg, agent_id=1).act

    trajs = []
    skills = []
    skill = "ATTACK"
    json_ok_cnt = 0
    tot_r0 = tot_r1 = 0.0
    start_deaths = env.karts[0].deaths
    start_pickups = env.karts[0].pickups_collected
    escaped_wall = False

    for step in range(max_steps):
        if step % interval == 0:
            if fixed_skill is not None:
                skill = fixed_skill
            elif use_oracle:
                skill = oracle_skill(env, obs[0])
            else:
                prompt = format_regime_prompt(tok, env, obs[0])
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
                txt = tok.decode(g_ids[0], skip_special_tokens=True).strip()
                skill, ok = parse_skill(txt)
                json_ok_cnt += int(ok)
                trajs.append((p_ids[0].clone(), g_ids[0].clone(), skill, ok, txt))
            skills.append(skill)

        a0 = _skill_action(skill, env, 0, obs[0], guided_ego, motor)
        a1 = opp_fn(obs[1])
        obs, rew, done, _ = env.step({0: a0, 1: a1})
        tot_r0 += float(rew[0])
        tot_r1 += float(rew[1])
        if step < 15 and env.karts[0].x > 8.0:
            escaped_wall = True
        if done[0]:
            break

    k0, k1 = env.karts[0], env.karts[1]
    won = tot_r0 > tot_r1
    # Pure outcome reward + regime-appropriate survival/objective signals (no skill-ID label leak!)
    deaths_delta = k0.deaths - start_deaths
    pickups_delta = k0.pickups_collected - start_pickups
    obj_bonus = 0.0
    if regime == "empty_ammo":
        obj_bonus = 1.0 if pickups_delta > 0 else -0.5
    elif regime == "low_hp_danger":
        obj_bonus = 1.0 if deaths_delta == 0 else -1.0
    elif regime == "pinned_corner":
        obj_bonus = 1.0 if escaped_wall else -0.8
    else:
        obj_bonus = 0.8 * (k0.eliminations - k1.eliminations)
    json_bonus = 0.4 * (json_ok_cnt / max(1, len(trajs))) if trajs else 0.0
    rl_reward = (0.5 if won else -0.5) + 0.03 * (tot_r0 - tot_r1) + obj_bonus + json_bonus
    return {
        "regime": regime,
        "seed": seed,
        "won": won,
        "rl_reward": round(rl_reward, 4),
        "reward_ego": round(tot_r0, 3),
        "reward_opp": round(tot_r1, 3),
        "deaths": deaths_delta,
        "pickups": pickups_delta,
        "escaped_wall": escaped_wall,
        "json_valid_rate": round(json_ok_cnt / max(1, len(trajs)), 3) if trajs else None,
        "skills": skills,
        "trajs": trajs,
    }


def _opp_guided(o16: np.ndarray) -> int:
    from scripts.run_guided_comparison import GuidedTacticBot
    return _GUIDED_OPP.act(o16)


def main() -> None:
    from scripts.run_guided_comparison import GuidedTacticBot
    global _GUIDED_OPP
    _GUIDED_OPP = GuidedTacticBot()

    torch.set_num_threads(16)
    torch.manual_seed(42)
    t0 = time.perf_counter()

    motor = load_distilled_motor()
    val_seeds = [70000, 70001, 70002, 70003, 70004, 70005]
    train_seeds = [80000, 80001, 80002, 80003]

    # 1. Measure TRUE 4x4 physics payoff matrix (fixed skill x regime) on locked seeds
    print("[STEP 1] Measuring true 4x4 real-sim payoff matrix (4 skills x 4 regimes x 6 seeds):")
    payoff = {}
    fixed_totals = {}
    for sk in VALID_SKILLS:
        payoff[sk] = {}
        all_r = []
        for reg in REGIMES:
            ep_rs = [run_regime_episode(reg, s, motor, fixed_skill=sk)["rl_reward"] for s in val_seeds]
            payoff[sk][reg] = round(float(np.mean(ep_rs)), 3)
            all_r.extend(ep_rs)
        fixed_totals[sk] = round(float(np.mean(all_r)), 3)
        print(f"  FIXED {sk:8s} | healthy={payoff[sk]['healthy_armed']:+.2f} empty={payoff[sk]['empty_ammo']:+.2f} lowhp={payoff[sk]['low_hp_danger']:+.2f} pinned={payoff[sk]['pinned_corner']:+.2f} | AVG={fixed_totals[sk]:+.3f}")

    # Oracle baseline
    oracle_by_reg = {}
    or_all = []
    for reg in REGIMES:
        ep_rs = [run_regime_episode(reg, s, motor, use_oracle=True)["rl_reward"] for s in val_seeds]
        oracle_by_reg[reg] = round(float(np.mean(ep_rs)), 3)
        or_all.extend(ep_rs)
    oracle_avg = round(float(np.mean(or_all)), 3)
    print(f"  ORACLE         | healthy={oracle_by_reg['healthy_armed']:+.2f} empty={oracle_by_reg['empty_ammo']:+.2f} lowhp={oracle_by_reg['low_hp_danger']:+.2f} pinned={oracle_by_reg['pinned_corner']:+.2f} | AVG={oracle_avg:+.3f}")

    # 2. Load Qwen2.5-0.5B-Instruct (top 2 blocks + norm + lm_head)
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name)
    policy = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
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

    def eval_stage(tag: str) -> dict:
        policy.eval()
        probe = run_probe(policy, tok)
        by_reg = {}
        all_r, all_j, sk_tot = [], [], {}
        first_correct = 0
        expected_first = {"healthy_armed": "ATTACK", "empty_ammo": "COLLECT", "low_hp_danger": "EVADE", "pinned_corner": "RECOVER"}
        for reg in REGIMES:
            rows = [run_regime_episode(reg, s, motor, model=policy, tok=tok, greedy=True) for s in val_seeds]
            by_reg[reg] = {
                "avg_rl_reward": round(float(np.mean([r["rl_reward"] for r in rows])), 3),
                "first_skills": [r["skills"][0] for r in rows],
            }
            first_correct += sum(1 for r in rows if r["skills"][0] == expected_first[reg])
            all_r.extend([r["rl_reward"] for r in rows])
            all_j.extend([r["json_valid_rate"] for r in rows])
            for r in rows:
                for sk in r["skills"]:
                    sk_tot[sk] = sk_tot.get(sk, 0) + 1
        res = {
            "tag": tag,
            "probe": f"{probe['passed']}/{probe['total']}",
            "probe_detail": probe["traces"],
            "avg_rl_reward": round(float(np.mean(all_r)), 3),
            "json_valid_rate": round(float(np.mean(all_j)), 3),
            "regime_first_acc": round(first_correct / (len(REGIMES) * len(val_seeds)), 3),
            "by_regime": by_reg,
            "skill_totals": sk_tot,
        }
        print(f"  [EVAL {tag:18s}] probe={res['probe']} reg_acc={res['regime_first_acc']*100:5.1f}% rew={res['avg_rl_reward']:+.3f} json={res['json_valid_rate']*100:5.1f}% skills={sk_tot}")
        return res

    ev0 = eval_stage("pre_sft_zeroshot")

    # Stage 1: Balanced SFT cold-start (96 examples x 2 epochs)
    print("\n[STEP 2] SFT Cold-Start (96 balanced examples x 2 epochs)...")
    exs = make_sft_examples(tok, n_per_class=24)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=4e-5, weight_decay=0.01)
    policy.train()
    for ep in range(1, 3):
        opt.zero_grad(set_to_none=True)
        tot_l = 0.0
        for i, (pr, ans, _) in enumerate(exs, start=1):
            p_ids = tok(pr, return_tensors="pt")["input_ids"][0]
            g_ids = tok(ans, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            lp = seq_logprob(policy, p_ids, g_ids)
            loss = -(lp / max(1, g_ids.numel())) / 8.0
            loss.backward()
            tot_l += float(loss.item()) * 8.0
            if i % 8 == 0 or i == len(exs):
                torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"  sft_ep={ep} mean_ce={tot_l/len(exs):.4f}")
    ev_sft = eval_stage("after_sft")

    # Stage 2: Multi-regime On-Policy GRPO (2 rounds x 4 regimes x 2 train seeds x G=4)
    print("\n[STEP 3] Multi-Regime On-Policy GRPO (all 4 regimes, disjoint train seeds)...")
    opt_rl = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1.5e-5)
    grpo_rounds = []
    for rnd in range(1, 3):
        pg_updates = 0
        for reg in REGIMES:
            for seed in train_seeds[:2]:
                policy.eval()
                group = [
                    run_regime_episode(reg, seed, motor, model=policy, tok=tok, temp=0.9, greedy=False)
                    for _ in range(4)
                ]
                rews = np.array([g["rl_reward"] for g in group], dtype=np.float32)
                std = float(np.std(rews))
                if std < 1e-3:
                    continue
                advs = (rews - float(np.mean(rews))) / (std + 1e-4)
                policy.train()
                opt_rl.zero_grad(set_to_none=True)
                for g, adv in zip(group, advs):
                    if abs(float(adv)) < 1e-3:
                        continue
                    for p_ids, g_ids, _sk, _ok, _txt in g["trajs"]:
                        if g_ids.numel() == 0:
                            continue
                        lp_now = seq_logprob(policy, p_ids, g_ids)
                        loss_i = -(lp_now / max(1, g_ids.numel())) * float(adv)
                        loss_i.backward()
                torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                opt_rl.step()
                pg_updates += 1
        print(f"  grpo_rnd={rnd} pg_updates={pg_updates}")
        grpo_rounds.append(eval_stage(f"after_grpo_r{rnd}"))

    rep = {
        "framework": "microsoft/agent-lightning 1.0.4 Multi-Objective SFT+GRPO",
        "model": model_name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "regimes": list(REGIMES),
        "payoff_matrix_4x4": payoff,
        "fixed_totals": fixed_totals,
        "oracle_by_regime": oracle_by_reg,
        "oracle_avg": oracle_avg,
        "pre_sft_zeroshot": ev0,
        "after_sft": ev_sft,
        "after_grpo_rounds": grpo_rounds,
    }
    p_out = ROOT / "experiments" / "agl_multiobj_qwen05b_eval.json"
    p_out.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Saved {p_out} in {rep['elapsed_s']}s")


if __name__ == "__main__":
    main()
