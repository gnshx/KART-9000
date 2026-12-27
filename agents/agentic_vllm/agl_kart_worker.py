"""Microsoft Agent Lightning v1.0.4 local rollout worker for KART-9000.

Launched as a short-lived subprocess by `agl-controller` (`LocalReconciler`), which injects:
  - AGL_OPENAI_BASE_URL : OpenAI-compatible gateway reverse proxy (captures model_request events)
  - AGL_EVENT_URL       : Rollout event ingestion endpoint (captures reward & custom events)
  - AGL_KEY             : Optional bearer key

Drives a real KartEnvironment match using a 0.25 Hz strategic LLM skill planner routed through
the Agent Lightning proxy, controlling a 15 Hz motor layer (`ATTACK`, `COLLECT`, `EVADE`, `RECOVER`),
then reports scalar match reward back to Agent Lightning for GRPO / PPO / RFT optimization.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.baseline import ExpertBot, RandomBot
from controllers.navigation.obstacle_avoidance_v2 import ObstacleAvoidanceV2Wrapper
from controllers.recovery.stuck_recovery_v2 import StuckRecoveryV2Wrapper
from environments.simulator_2d import KartEnvironment, encode_action
from scripts.run_guided_comparison import GuidedTacticBot
from scripts.train_bc_lidar_factored import featurize_ego
from scripts.train_bc_lidar_student import compute_lidar_8

VALID_SKILLS = ("ATTACK", "COLLECT", "EVADE", "RECOVER")

SYSTEM_PROMPT = (
    "You are a tactical commander for a kart-combat battle bot. "
    "Pick the single best skill from: ATTACK, COLLECT, EVADE, RECOVER. "
    "Rules: "
    "- If front_lidar < 0.16 and speed < 0.10 -> RECOVER. "
    "- If hp < 0.45 and opp_dist < 0.35 -> EVADE. "
    "- If ammo == 0 or (ammo < 0.5 and pk_dist < 0.30) -> COLLECT. "
    "- Otherwise -> ATTACK. "
    'Respond ONLY with compact JSON: {"skill": "ATTACK", "reason": "short"}.'
)


def parse_skill(text: str) -> tuple[str, bool]:
    """Parse JSON skill response, returning (skill, json_ok)."""
    m = re.search(r"\{[^{}]*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            sk = str(obj.get("skill", "")).upper().strip()
            if sk in VALID_SKILLS:
                return sk, True
        except Exception:
            pass
    up = text.upper()
    for sk in VALID_SKILLS:
        if sk in up:
            return sk, False
    return "ATTACK", False


def _skill_action(
    skill: str,
    env: KartEnvironment,
    aid: int,
    o16: np.ndarray,
    guided_fn,
    distilled_model=None,
) -> int:
    lidar = compute_lidar_8(env, aid)
    if skill == "RECOVER":
        rec_dir = 2 if (lidar[1] + lidar[2]) >= (lidar[7] + lidar[6]) else 0
        return encode_action(rec_dir, throttle=0, fire=0)
    if skill == "EVADE":
        # Steer away from nearest opponent while avoiding obstacles
        hd = math.atan2(float(o16[5]), float(o16[4]))
        away = math.atan2(-float(o16[10]), -float(o16[9]))
        diff = ((away - hd + math.pi) % (2.0 * math.pi)) - math.pi
        st = 2 if diff > 0.2 else (0 if diff < -0.2 else 1)
        if lidar[0] < 0.28:
            st = 2 if lidar[1] >= lidar[7] else 0
        return encode_action(st, throttle=2, fire=0)
    if skill == "COLLECT":
        # Drive toward nearest active pickup with lidar avoidance
        hd = math.atan2(float(o16[5]), float(o16[4]))
        pk = math.atan2(float(o16[13]), float(o16[12]))
        diff = ((pk - hd + math.pi) % (2.0 * math.pi)) - math.pi
        st = 2 if diff > 0.2 else (0 if diff < -0.2 else 1)
        if lidar[0] < 0.28:
            st = 2 if lidar[1] >= lidar[7] else 0
        return encode_action(st, throttle=2, fire=0)
    # ATTACK: use promoted best_distilled_vh.pt if available, else GuidedTactic+ARv2
    if distilled_model is not None:
        from scripts.eval_vec_ppo_v2_canonical import predict_v2
        return predict_v2(distilled_model, featurize_ego(o16, lidar))
    return guided_fn(o16)


def run_kart_match_with_proxy(
    *,
    openai_base_url: str,
    event_url: Optional[str],
    api_key: str,
    model_name: str,
    seed: int,
    opponent: str = "Guided+ARv2",
    max_steps: int = 240,
    decision_interval: int = 60,
    use_fixed_skill: Optional[str] = None,
) -> dict:
    """Execute one real KartEnvironment duel, routing LLM calls through Agent Lightning proxy."""
    distilled_model = None
    ckpt = ROOT / "models" / "checkpoints" / "best_distilled_vh.pt"
    if ckpt.exists():
        try:
            import torch
            from scripts.eval_vec_ppo_v2_canonical import FactoredActorCritic

            torch.set_num_threads(1)
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            m = FactoredActorCritic(obs_dim=30, hidden=512)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            distilled_model = m
        except Exception:
            distilled_model = None

    env = KartEnvironment(num_agents=2, num_obstacles=6, max_steps=max_steps, seed=seed)
    obs = env.reset(seed=seed)
    eg = lambda e=env: e
    guided_ego = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=0).act

    if opponent == "Expert+ARv2":
        opp_fn = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(ExpertBot(seed=seed * 10 + 1).act).act, eg, agent_id=1).act
    elif opponent == "RandomBot":
        opp_fn = RandomBot(seed=seed * 10 + 1).act
    else:
        opp_fn = ObstacleAvoidanceV2Wrapper(StuckRecoveryV2Wrapper(GuidedTacticBot().act).act, eg, agent_id=1).act

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    current_skill = "ATTACK"
    skill_counts: dict[str, int] = {}
    llm_calls = 0
    json_ok_cnt = 0
    lat_ms: list[float] = []
    tot_r0 = 0.0
    tot_r1 = 0.0

    with httpx.Client(timeout=120.0, headers=headers) as client:
        for step in range(max_steps):
            if step % decision_interval == 0:
                if use_fixed_skill is not None:
                    current_skill = use_fixed_skill
                else:
                    o0 = obs[0]
                    lidar = compute_lidar_8(env, 0)
                    spd_n = round(math.hypot(float(o0[2]), float(o0[3])), 2)
                    state_msg = (
                        f"hp={o0[6]:.2f} ammo={o0[7]*6:.0f} speed={spd_n:.2f} "
                        f"opp_dist={o0[11]:.2f} pk_dist={o0[14]:.2f} front_lidar={lidar[0]:.2f} "
                        f"elims={env.karts[0].eliminations} deaths={env.karts[0].deaths}"
                    )
                    payload = {
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"State: {state_msg}\nChoose skill JSON:"},
                        ],
                        "max_tokens": 36,
                        "temperature": 0.2,
                    }
                    t0 = time.perf_counter()
                    resp = client.post(f"{openai_base_url.rstrip('/')}/chat/completions", json=payload)
                    resp.raise_for_status()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    lat_ms.append(dt_ms)
                    text = resp.json()["choices"][0]["message"]["content"]
                    sk, ok = parse_skill(text)
                    current_skill = sk
                    llm_calls += 1
                    json_ok_cnt += int(ok)
                skill_counts[current_skill] = skill_counts.get(current_skill, 0) + 1

            a0 = _skill_action(current_skill, env, 0, obs[0], guided_ego, distilled_model)
            a1 = opp_fn(obs[1])
            obs, rew, done, _ = env.step({0: a0, 1: a1})
            tot_r0 += float(rew[0])
            tot_r1 += float(rew[1])
            if done[0]:
                break

        k0, k1 = env.karts[0], env.karts[1]
        won = tot_r0 > tot_r1
        # Scalar RL reward shaped for GRPO/PPO optimization in Agent Lightning
        json_bonus = 0.5 * (json_ok_cnt / max(1, llm_calls)) if llm_calls else 0.0
        rl_reward = round((1.0 if won else -1.0) + 0.05 * (tot_r0 - tot_r1) + json_bonus, 4)

        summary = {
            "seed": seed,
            "opponent": opponent,
            "mode": f"fixed_{use_fixed_skill}" if use_fixed_skill else "agl_proxy_llm",
            "won": won,
            "reward_ego": round(tot_r0, 3),
            "reward_opp": round(tot_r1, 3),
            "rl_reward": rl_reward,
            "elims": f"{k0.eliminations}-{k1.eliminations}",
            "hits": f"{k0.hits}-{k1.hits}",
            "pickups": k0.pickups_collected,
            "llm_calls": llm_calls,
            "json_valid_rate": round(json_ok_cnt / max(1, llm_calls), 3) if llm_calls else None,
            "avg_llm_ms": round(sum(lat_ms) / max(1, len(lat_ms)), 1) if lat_ms else 0.0,
            "skill_counts": skill_counts,
        }

        if event_url:
            client.post(
                event_url,
                json={
                    "event_type": "reward",
                    "data": {
                        "value": rl_reward,
                        "source": "kart_env",
                        "message": f"seed={seed} vs {opponent} won={won} E={k0.eliminations}-{k1.eliminations}",
                        "summary": summary,
                    },
                },
            ).raise_for_status()
        return summary


class KartAgentLightningWorker:
    """Entrypoint class discovered by `agentlightning.controller.local_reconciler`."""

    def run(self) -> None:
        base_url = os.environ["AGL_OPENAI_BASE_URL"]
        event_url = os.environ.get("AGL_EVENT_URL")
        api_key = os.environ.get("AGL_KEY", "")
        model_name = os.environ.get("KART_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        seed = int(os.environ.get("KART_SEED", "70000"))
        opponent = os.environ.get("KART_OPPONENT", "Guided+ARv2")
        max_steps = int(os.environ.get("KART_MAX_STEPS", "240"))
        interval = int(os.environ.get("KART_DECISION_INTERVAL", "60"))
        res = run_kart_match_with_proxy(
            openai_base_url=base_url,
            event_url=event_url,
            api_key=api_key,
            model_name=model_name,
            seed=seed,
            opponent=opponent,
            max_steps=max_steps,
            decision_interval=interval,
        )
        print("[AGL-KART-WORKER]", json.dumps(res))
