"""Agentic + vLLM controller architectures for KART-9000 (zero ML training).

Supports three architectures over any OpenAI-compatible vLLM endpoint:
1. direct_cot         - LLM directly selects discrete action (0..17)
2. hierarchical_skill - LLM picks high-level skill; fast controllers execute motor commands
3. reflexion_memory   - Hierarchical skill + rolling outcome memory fed into the prompt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from agents.baseline import AggressiveBot, CollectorBot, ExpertBot, RandomBot, WanderBot
from agents.instruction.tactical_planner import VALID_SKILLS, rule_based_tactical_planner
from environments.simulator_2d import KartEnvironment

SYSTEM_PROMPT = (
    "You are KART-9000, an autonomous kart-combat agent. "
    "Arena is 100x100. Weapons fire straight ahead along your heading. "
    "Pickups restore HP (+20) and ammo (+2). Eliminating an opponent gives +10 reward; "
    "hitting gives +1; wall/obstacle collision gives -0.02; dying gives -5. "
    "Reply with valid JSON only."
)


def obs_to_prompt(obs, memory: List[str] | None = None) -> str:
    hp, ammo = float(obs[6]), float(obs[7])
    opp_dx, opp_dy, opp_dist = float(obs[9]), float(obs[10]), float(obs[11])
    pk_dx, pk_dy, pk_dist = float(obs[12]), float(obs[13]), float(obs[14])
    lines = [
        f"pos=({obs[0]*100:.1f},{obs[1]*100:.1f}) hp={hp*100:.0f}% ammo={round(ammo*6)}",
        f"nearest_opponent=(dx={opp_dx*100:.1f}, dy={opp_dy*100:.1f}, dist={opp_dist*100:.1f})",
        f"nearest_pickup=(dx={pk_dx*100:.1f}, dy={pk_dy*100:.1f}, dist={pk_dist*100:.1f})",
        f"available_skills={list(VALID_SKILLS)}",
    ]
    if memory:
        lines.append("recent_events=" + " | ".join(memory[-4:]))
    lines.append('Respond JSON: {"skill": "<SKILL>", "reason": "<short>"}')
    return "\n".join(lines)


def call_vllm(base_url: str, model: str, prompt: str, timeout: float = 5.0) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 64,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


class AgenticVLLMAgent:
    def __init__(self, arch: str, base_url: str = "", model: str = "", mock: bool = True, replan_every: int = 5) -> None:
        self.arch = arch
        self.base_url = base_url
        self.model = model
        self.mock = mock
        self.replan_every = replan_every
        self.memory: List[str] = []
        self.current_skill = "ATTACK"
        self.controllers = {
            "COLLECT": CollectorBot(seed=1),
            "ATTACK": ExpertBot(seed=2),
            "CHASE": AggressiveBot(seed=3),
            "EVADE": WanderBot(seed=4),
            "EXPLORE": WanderBot(seed=5),
            "RECOVER": WanderBot(seed=6),
            "REPOSITION": CollectorBot(seed=7),
        }

    def _choose_skill(self, obs) -> str:
        if self.mock or not self.base_url:
            inst = rule_based_tactical_planner(obs)
            if self.arch == "reflexion_memory" and any("low_hp" in m for m in self.memory[-2:]):
                return "COLLECT"
            return inst.skill
        prompt = obs_to_prompt(obs, self.memory if self.arch == "reflexion_memory" else None)
        try:
            raw = call_vllm(self.base_url, self.model, prompt)
            skill = json.loads(raw).get("skill", "ATTACK")
            return skill if skill in VALID_SKILLS else "ATTACK"
        except Exception:
            return rule_based_tactical_planner(obs).skill

    def act(self, obs, step: int) -> int:
        if self.arch == "direct_cot":
            skill = self._choose_skill(obs)
            return self.controllers[skill].act(obs)
        if step % self.replan_every == 0:
            self.current_skill = self._choose_skill(obs)
        return self.controllers[self.current_skill].act(obs)

    def record_outcome(self, reward: float, obs) -> None:
        if float(obs[6]) < 0.4:
            self.memory.append("low_hp")
        if reward >= 10.0:
            self.memory.append("elim:+10")
        elif reward >= 1.0:
            self.memory.append("hit:+1")
        elif reward <= -5.0:
            self.memory.append("died:-5")


def evaluate_arch(arch: str, games: int = 5, max_steps: int = 200, base_url: str = "", model: str = "", mock: bool = True) -> dict:
    opp = RandomBot(seed=99)
    total_r, wins, elims, hits = 0.0, 0, 0, 0
    t0 = time.perf_counter()
    for g in range(games):
        agent = AgenticVLLMAgent(arch=arch, base_url=base_url, model=model, mock=mock)
        env = KartEnvironment(num_agents=2, max_steps=max_steps, seed=800 + g)
        obs = env.reset(seed=800 + g)
        ep_r = [0.0, 0.0]
        step = 0
        while True:
            a0 = agent.act(obs[0], step)
            a1 = opp.act(obs[1])
            obs, rewards, dones, _ = env.step({0: a0, 1: a1})
            agent.record_outcome(rewards[0], obs[0])
            ep_r[0] += rewards[0]
            ep_r[1] += rewards[1]
            step += 1
            if all(dones.values()):
                break
        total_r += ep_r[0]
        if ep_r[0] > ep_r[1]:
            wins += 1
        elims += env.karts[0].eliminations
        hits += env.karts[0].hits
    return {
        "architecture": arch,
        "mode": "mock" if mock else f"vllm:{model}",
        "games": games,
        "win_rate": round(wins / games, 3),
        "avg_reward": round(total_r / games, 3),
        "elims": elims,
        "hits": hits,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KART-9000 Agentic + vLLM runner")
    parser.add_argument("--base-url", type=str, default="", help="OpenAI-compatible vLLM base URL")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--live", action="store_true", help="Call live vLLM endpoint instead of mock")
    args = parser.parse_args()

    mock = not args.live
    results = [
        evaluate_arch(arch, games=args.games, base_url=args.base_url, model=args.model, mock=mock)
        for arch in ("direct_cot", "hierarchical_skill", "reflexion_memory")
    ]
    out = Path("experiments/agentic_vllm_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results}, indent=2))
    print(f"{'Architecture':20s} {'Mode':10s} {'WinRate':>8s} {'AvgRew':>8s} {'Elims':>6s} {'Hits':>6s}")
    print("-" * 64)
    for r in results:
        print(f"{r['architecture']:20s} {r['mode']:10s} {r['win_rate']*100:7.1f}% {r['avg_reward']:8.3f} {r['elims']:6d} {r['hits']:6d}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
