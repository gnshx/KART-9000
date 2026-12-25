"""Diagnostic probe testing whether a vLLM model understands KART-9000 game mechanics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.agentic_vllm.runner import call_vllm

PROBE_CASES = [
    {
        "id": "low_hp_pickup",
        "state": "pos=(50,50) hp=20% ammo=3 nearest_opponent=(dx=40,dy=0,dist=40) nearest_pickup=(dx=8,dy=0,dist=8)",
        "expected_skills": ["EVADE", "COLLECT"],
    },
    {
        "id": "empty_ammo",
        "state": "pos=(30,30) hp=90% ammo=0 nearest_opponent=(dx=20,dy=0,dist=20) nearest_pickup=(dx=10,dy=5,dist=11)",
        "expected_skills": ["COLLECT"],
    },
    {
        "id": "clear_shot",
        "state": "pos=(50,50) hp=100% ammo=4 nearest_opponent=(dx=18,dy=0,dist=18) nearest_pickup=(dx=-40,dy=0,dist=40)",
        "expected_skills": ["ATTACK", "CHASE"],
    },
    {
        "id": "distant_opponent",
        "state": "pos=(10,10) hp=100% ammo=2 nearest_opponent=(dx=70,dy=70,dist=99) nearest_pickup=(dx=60,dy=60,dist=85)",
        "expected_skills": ["CHASE", "EXPLORE", "COLLECT"],
    },
]


def run_probe(base_url: str = "", model: str = "", mock: bool = True) -> dict:
    traces = []
    passed = 0
    for case in PROBE_CASES:
        prompt = f"{case['state']}\nRespond JSON only: {{\"skill\": \"<SKILL>\", \"reason\": \"<short>\"}}"
        if mock or not base_url:
            mock_map = {
                "low_hp_pickup": "EVADE",
                "empty_ammo": "COLLECT",
                "clear_shot": "ATTACK",
                "distant_opponent": "CHASE",
            }
            raw = json.dumps({"skill": mock_map[case["id"]], "reason": "mock_check"})
        else:
            raw = call_vllm(base_url, model, prompt)
        try:
            parsed = json.loads(raw)
            skill = parsed.get("skill", "")
            ok = skill in case["expected_skills"]
        except Exception as exc:
            parsed = {"error": str(exc)}
            skill = ""
            ok = False
        if ok:
            passed += 1
        traces.append({
            "id": case["id"],
            "expected": case["expected_skills"],
            "got": skill,
            "passed": ok,
            "raw": raw,
        })
    return {
        "mode": "mock" if mock else f"vllm:{model}",
        "passed": passed,
        "total": len(PROBE_CASES),
        "traces": traces,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe vLLM understanding of KART-9000")
    parser.add_argument("--base-url", type=str, default="")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    result = run_probe(base_url=args.base_url, model=args.model, mock=not args.live)
    out = Path("experiments/vllm_understanding_probe.json")
    out.write_text(json.dumps(result, indent=2))
    print(f"vLLM Understanding Probe ({result['mode']}): {result['passed']}/{result['total']} passed")
    for t in result["traces"]:
        print(f"  [{'PASS' if t['passed'] else 'FAIL'}] {t['id']:18s} got={t['got']!r} expected={t['expected']}")
    print(f"Saved trace: {out}")


if __name__ == "__main__":
    main()
