"""Live multi-model Qwen LLM benchmark for KART-9000 (zero mock!).

Loads locally cached HuggingFace models (e.g., Qwen2.5-1.5B/3B/7B-Instruct)
and evaluates:
  1. Game-understanding diagnostic probe (JSON validity + skill accuracy)
  2. Average inference latency (ms/decision)
  3. Live 2D gameplay match vs RandomBot (hierarchical_skill & reflexion_memory)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.agentic_vllm.runner import SYSTEM_PROMPT, obs_to_prompt
from agents.baseline import AggressiveBot, CollectorBot, ExpertBot, RandomBot, WanderBot
from agents.instruction.tactical_planner import VALID_SKILLS
from environments.simulator_2d import KartEnvironment
from scripts.probe_vllm_understanding import PROBE_CASES


def extract_json_skill(raw: str) -> tuple[str, bool]:
    """Extract skill JSON robustly from LLM output."""
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            skill = str(obj.get("skill", "")).upper().strip()
            if skill in VALID_SKILLS:
                return skill, True
        except Exception:
            pass
    for sk in VALID_SKILLS:
        if sk in text.upper():
            return sk, False
    return "ATTACK", False


def load_hf_model(model_id: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        torch_dtype=dtype if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    model.eval()
    return tok, model


@torch.no_grad()
def generate_skill(tok, model, user_prompt: str, max_new_tokens: int = 40) -> tuple[str, float, str]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    gen = out[0][inputs["input_ids"].shape[1] :]
    raw = tok.decode(gen, skip_special_tokens=True)
    return raw, ms, text


def benchmark_model(model_id: str, games: int = 2, max_steps: int = 90, replan_every: int = 15, device: str = "cuda") -> dict:
    print(f"\n[LIVE-LLM] Loading {model_id} ...")
    tok, model = load_hf_model(model_id, device=device)

    # 1. Probe cases
    probe_passed = 0
    probe_json_ok = 0
    probe_lats = []
    probe_traces = []
    for case in PROBE_CASES:
        prompt = f"{case['state']}\navailable_skills={list(VALID_SKILLS)}\nRespond JSON only: {{\"skill\": \"<SKILL>\", \"reason\": \"<short>\"}}"
        raw, ms, _ = generate_skill(tok, model, prompt)
        skill, json_ok = extract_json_skill(raw)
        ok = skill in case["expected_skills"]
        probe_passed += int(ok)
        probe_json_ok += int(json_ok)
        probe_lats.append(ms)
        probe_traces.append({"id": case["id"], "got": skill, "expected": case["expected_skills"], "json_ok": json_ok, "ok": ok, "ms": round(ms, 1), "raw": raw[:180]})
        print(f"  PROBE {case['id']:18s} -> {skill:8s} json={json_ok} ok={ok} ({ms:.0f}ms)")

    # 2. Live gameplay matches vs RandomBot (hierarchical_skill & reflexion_memory)
    controllers = {
        "COLLECT": CollectorBot(seed=1),
        "ATTACK": ExpertBot(seed=2),
        "CHASE": AggressiveBot(seed=3),
        "EVADE": WanderBot(seed=4),
        "EXPLORE": WanderBot(seed=5),
        "RECOVER": WanderBot(seed=6),
        "REPOSITION": CollectorBot(seed=7),
    }
    arch_results = {}
    for arch in ("hierarchical_skill", "reflexion_memory"):
        wins = elims = hits = calls = 0
        total_r = 0.0
        call_lats = []
        for g in range(games):
            env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=800 + g)
            obs = env.reset(seed=800 + g)
            opp = RandomBot(seed=99 + g)
            memory: list[str] = []
            cur_skill = "ATTACK"
            ep_r = [0.0, 0.0]
            for step in range(max_steps):
                if step % replan_every == 0:
                    p = obs_to_prompt(obs[0], memory if arch == "reflexion_memory" else None)
                    raw, ms, _ = generate_skill(tok, model, p)
                    cur_skill, _ = extract_json_skill(raw)
                    call_lats.append(ms)
                    calls += 1
                a0 = controllers[cur_skill].act(obs[0])
                a1 = opp.act(obs[1])
                obs, r, d, _ = env.step({0: a0, 1: a1})
                ep_r[0] += r[0]
                ep_r[1] += r[1]
                if r[0] >= 10.0:
                    memory.append("elim:+10")
                elif r[0] >= 1.0:
                    memory.append("hit:+1")
                elif float(obs[0][6]) < 0.4:
                    memory.append("low_hp")
                if all(d.values()):
                    break
            total_r += ep_r[0]
            wins += int(ep_r[0] > ep_r[1])
            elims += env.karts[0].eliminations
            hits += env.karts[0].hits
        arch_results[arch] = {
            "games": games,
            "win_rate": round(wins / games, 3),
            "avg_reward": round(total_r / games, 3),
            "elims": elims,
            "hits": hits,
            "llm_calls": calls,
            "avg_latency_ms": round(sum(call_lats) / max(1, len(call_lats)), 1),
        }
        print(f"  PLAY {arch:20s}: WR={wins/games*100:.0f}% avg_rew={total_r/games:+.2f} elims={elims} hits={hits} lat={arch_results[arch]['avg_latency_ms']}ms")

    # Free VRAM before loading next model
    del model, tok
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_id,
        "probe_passed": probe_passed,
        "probe_total": len(PROBE_CASES),
        "probe_json_valid": probe_json_ok,
        "probe_avg_ms": round(sum(probe_lats) / max(1, len(probe_lats)), 1),
        "probe_traces": probe_traces,
        "architectures": arch_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live multi-model Qwen agentic benchmark")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"],
    )
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("experiments/live_qwen_agents_eval.json"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    for mid in args.models:
        results.append(benchmark_model(mid, games=args.games, max_steps=args.max_steps, device=device))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"device": device, "results": results}, indent=2))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
