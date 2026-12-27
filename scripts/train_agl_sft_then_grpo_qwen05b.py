"""DeepSeek-R1-style SFT Cold-Start -> GRPO RL for Qwen2.5-0.5B on KART-9000 (Agent Lightning loop).

Directly fixes the pure-GRPO Zero-Advantage Mode Collapse discovered in `agl_grpo_qwen05b_eval.json`
(where zero-shot 0.5B sampled 100% COLLECT/EVADE and 0% ATTACK -> std==0 -> 0.0% WR forever!):
  1. Stage 1 (SFT Cold-Start): Generates 160 balanced synthetic telemetry states matching the exact
     tactical rule spec (ATTACK, COLLECT, EVADE, RECOVER) and fine-tunes top 2 blocks + norm + lm_head.
  2. Stage 2 (On-Policy GRPO): Runs real KartEnvironment groups (disjoint seeds 80000..80003, G=4)
     and updates weights with group-relative advantages on real match outcomes.
  3. Locked-Test Eval (seeds 70000..70005): Measures BEFORE (0.0%) vs AFTER SFT vs AFTER GRPO
     plus a 4-case numeric tactical probe (identical to our Qwen 1.5B/3B/7B probe!).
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

from agents.agentic_vllm.agl_kart_worker import SYSTEM_PROMPT, parse_skill
from scripts.train_agl_grpo_qwen05b import load_distilled_motor, run_episode_collect, seq_logprob


def make_sft_examples(tok, n_per_class: int = 24):
    rng = np.random.default_rng(123)
    exs = []
    for cls in ("ATTACK", "COLLECT", "EVADE", "RECOVER"):
        for _ in range(n_per_class):
            if cls == "RECOVER":
                hp = rng.uniform(0.3, 1.0); ammo = int(rng.integers(0, 6))
                spd = rng.uniform(0.0, 0.09); fl = rng.uniform(0.02, 0.15)
                od = rng.uniform(0.15, 0.90); pd = rng.uniform(0.15, 0.90)
                reason = "pinned near obstacle"
            elif cls == "EVADE":
                hp = rng.uniform(0.10, 0.44); ammo = int(rng.integers(0, 6))
                spd = rng.uniform(0.15, 0.95); fl = rng.uniform(0.25, 1.00)
                od = rng.uniform(0.08, 0.34); pd = rng.uniform(0.10, 0.85)
                reason = "low hp enemy close"
            elif cls == "COLLECT":
                hp = rng.uniform(0.45, 1.0); fl = rng.uniform(0.25, 1.00)
                spd = rng.uniform(0.10, 0.95); od = rng.uniform(0.20, 0.90)
                if rng.random() < 0.5:
                    ammo = 0; pd = rng.uniform(0.08, 0.85); reason = "ammo empty"
                else:
                    ammo = int(rng.integers(1, 3)); pd = rng.uniform(0.05, 0.29); reason = "low ammo pickup near"
            else:
                hp = rng.uniform(0.45, 1.0); ammo = int(rng.integers(3, 7))
                spd = rng.uniform(0.0, 0.95); fl = rng.uniform(0.22, 1.00)
                od = rng.uniform(0.10, 0.85); pd = rng.uniform(0.15, 0.90)
                reason = "healthy and armed"
            state_msg = (
                f"hp={hp:.2f} ammo={ammo} speed={spd:.2f} "
                f"opp_dist={od:.2f} pk_dist={pd:.2f} front_lidar={fl:.2f} "
                f"elims={int(rng.integers(0,3))} deaths={int(rng.integers(0,2))}"
            )
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"State: {state_msg}\nChoose skill JSON:"}],
                tokenize=False, add_generation_prompt=True,
            )
            ans = json.dumps({"skill": cls, "reason": reason}) + tok.eos_token
            exs.append((prompt, ans, cls))
    rng.shuffle(exs)
    return exs


def run_probe(model, tok) -> dict:
    cases = [
        ("pinned_wall", "hp=0.90 ammo=4 speed=0.02 opp_dist=0.50 pk_dist=0.40 front_lidar=0.09 elims=0 deaths=0", ["RECOVER"]),
        ("low_hp_danger", "hp=0.25 ammo=3 speed=0.60 opp_dist=0.20 pk_dist=0.50 front_lidar=0.80 elims=0 deaths=1", ["EVADE"]),
        ("empty_ammo", "hp=0.90 ammo=0 speed=0.50 opp_dist=0.55 pk_dist=0.18 front_lidar=0.75 elims=1 deaths=0", ["COLLECT"]),
        ("healthy_armed", "hp=1.00 ammo=5 speed=0.40 opp_dist=0.35 pk_dist=0.30 front_lidar=0.90 elims=1 deaths=0", ["ATTACK"]),
    ]
    passed = 0
    traces = []
    model.eval()
    for cid, smsg, exp in cases:
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"State: {smsg}\nChoose skill JSON:"}],
            tokenize=False, add_generation_prompt=True,
        )
        inp = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=28, do_sample=False, pad_token_id=tok.eos_token_id)
        txt = tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        sk, ok_j = parse_skill(txt)
        ok = sk in exp
        passed += int(ok)
        traces.append({"id": cid, "got": sk, "expected": exp, "ok": ok, "json_ok": ok_j, "raw": txt[:120]})
    return {"passed": passed, "total": len(cases), "traces": traces}


def main() -> None:
    torch.set_num_threads(16)
    torch.manual_seed(42)
    t0 = time.perf_counter()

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

    motor = load_distilled_motor()
    val_seeds = [70000, 70001, 70002, 70003, 70004, 70005]
    train_seeds = [80000, 80001, 80002, 80003]

    def eval_locked(tag: str) -> dict:
        policy.eval()
        probe = run_probe(policy, tok)
        rows = []
        sk_tot: dict[str, int] = {}
        for s in val_seeds:
            r = run_episode_collect(policy, tok, motor, seed=s, greedy=True)
            for k, v in r["skill_counts"].items():
                sk_tot[k] = sk_tot.get(k, 0) + v
            rows.append({k: v for k, v in r.items() if k != "trajs"})
        wr = sum(1 for r in rows if r["won"]) / len(rows)
        ar = sum(r["rl_reward"] for r in rows) / len(rows)
        jr = sum(r["json_valid_rate"] for r in rows) / len(rows)
        res = {"tag": tag, "probe": f"{probe['passed']}/{probe['total']}", "probe_detail": probe["traces"], "win_rate": round(wr, 3), "avg_rl_reward": round(ar, 3), "json_valid_rate": round(jr, 3), "skill_totals": sk_tot, "matches": rows}
        print(f"  [EVAL {tag}] probe={probe['passed']}/{probe['total']} WR={wr*100:5.1f}% rew={ar:+.3f} json={jr*100:5.1f}% skills={sk_tot}")
        return res

    # Pre-SFT baseline (re-use exact fast eval)
    ev0 = eval_locked("pre_sft_zeroshot")

    # Stage 1: SFT Cold-Start (96 balanced examples, 2 epochs, grad accum=8)
    print("\n[STAGE 1] SFT Cold-Start (96 balanced examples x 2 epochs)...")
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
    ev_sft = eval_locked("after_sft_coldstart")

    # Stage 2: On-policy GRPO RL refinement (2 rounds x 4 train seeds x G=4)
    print("\n[STAGE 2] On-policy GRPO RL refinement...")
    opt_rl = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1.5e-5)
    grpo_rounds = []
    for rnd in range(1, 3):
        for seed in train_seeds:
            policy.eval()
            group = [run_episode_collect(policy, tok, motor, seed=seed, temp=0.9, greedy=False) for _ in range(4)]
            rews = np.array([g["rl_reward"] for g in group], dtype=np.float32)
            std = float(np.std(rews))
            print(f"  grpo_r={rnd} seed={seed} rews={np.round(rews,2).tolist()} skills={[g['skill_counts'] for g in group]}")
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
        ev_r = eval_locked(f"after_sft_grpo_r{rnd}")
        grpo_rounds.append(ev_r)

    out_dir = ROOT / "experiments" / "agl_sft_grpo_qwen05b"
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out_dir / "ckpt")
    tok.save_pretrained(out_dir / "ckpt")

    rep = {
        "framework": "microsoft/agent-lightning 1.0.4 (SFT cold-start + GRPO RL)",
        "model": model_name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pre_sft_zeroshot": ev0,
        "after_sft_coldstart": ev_sft,
        "after_grpo_rounds": grpo_rounds,
    }
    p_out = ROOT / "experiments" / "agl_sft_grpo_qwen05b_eval.json"
    p_out.write_text(json.dumps(rep, indent=2))
    print(f"\n[AGL-SFT-GRPO] DONE in {rep['elapsed_s']}s | {ev0['win_rate']*100:.1f}% ({ev0['probe']}) -> SFT {ev_sft['win_rate']*100:.1f}% ({ev_sft['probe']}) -> GRPO {grpo_rounds[-1]['win_rate']*100:.1f}% ({grpo_rounds[-1]['probe']})")


if __name__ == "__main__":
    main()
