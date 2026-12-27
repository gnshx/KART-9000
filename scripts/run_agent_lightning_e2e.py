"""End-to-End Microsoft Agent Lightning v1.0.4 x KART-9000 Runner (zero mocks).

Spawns the real 3-process Agent Lightning stack:
  1. Local real LLM backend (Qwen/Qwen2.5-0.5B-Instruct OpenAI-compatible HTTP server, OR external vLLM!)
  2. `agl-server` Gateway + Reverse Proxy + Rollout Store (`:8080`)
  3. `agl-controller` (`runner_type=local`) launching `KartAgentLightningWorker` subprocesses

Enqueues real KART-9000 locked-test duels, waits for completion, exports full trajectory triplets
(`model_request` + `reward` events) from `agl-server`, and compares against a no-LLM fixed-ATTACK
baseline on the exact same seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.agentic_vllm.agl_kart_worker import run_kart_match_with_proxy


def wait_http(url: str, timeout_s: float = 180.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"Service did not become healthy at {url} within {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agl-bin", default=str(Path.home() / "venvs" / "agl" / "bin"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--llm-endpoint", default="", help="Use an external vLLM/OpenAI server URL instead of spawning local Qwen")
    ap.add_argument("--llm-port", type=int, default=8001)
    ap.add_argument("--agl-port", type=int, default=8080)
    ap.add_argument("--num-rollouts", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--opponent", default="Guided+ARv2")
    ap.add_argument("--out", type=Path, default=Path("experiments/agent_lightning_qwen05b_eval.json"))
    args = ap.parse_args()

    agl_bin = Path(args.agl_bin)
    procs: list[subprocess.Popen] = []
    t_start = time.perf_counter()
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "")

    try:
        llm_url = args.llm_endpoint.rstrip("/")
        if not llm_url:
            llm_url = f"http://127.0.0.1:{args.llm_port}"
            print(f"[AGL-E2E] Starting local zero-mock Qwen server ({args.model}) on {llm_url} ...")
            procs.append(
                subprocess.Popen(
                    [sys.executable, str(ROOT / "scripts" / "serve_local_qwen_openai.py"), "--model", args.model, "--port", str(args.llm_port), "--device", "cpu", "--threads", "16"],
                    env=env,
                )
            )
            wait_http(f"{llm_url}/healthz", timeout_s=240.0)
            print("[AGL-E2E] Local Qwen server healthy!")

        agl_url = f"http://127.0.0.1:{args.agl_port}"
        print(f"[AGL-E2E] Starting agl-server on {agl_url} ...")
        procs.append(
            subprocess.Popen(
                [
                    str(agl_bin / "agl-server"),
                    f"port={args.agl_port}",
                    "host=127.0.0.1",
                    f"default_proxy.model_name={args.model}",
                    "default_proxy.include_log_probs=false",
                ],
                env=env,
            )
        )
        wait_http(f"{agl_url}/healthz", timeout_s=30.0)

        # Register model backend in agl-server Gateway
        reg = httpx.post(
            f"{agl_url}/api/models",
            json=[{"model": args.model, "endpoint": llm_url, "version": 0}],
            timeout=10.0,
        )
        reg.raise_for_status()
        print("[AGL-E2E] Registered model endpoint with agl-server:", reg.json())

        print("[AGL-E2E] Starting agl-controller (runner_type=local) ...")
        procs.append(
            subprocess.Popen(
                [
                    str(agl_bin / "agl-controller"),
                    "runner_type=local",
                    f"agl_server.url={agl_url}",
                    "local_runner.poll_interval=1",
                    "local_runner.maximum_size=2",
                ],
                env=env,
            )
        )
        time.sleep(2.0)

        # Enqueue KART-9000 rollouts
        rids = []
        seeds = [70000 + i for i in range(args.num_rollouts)]
        for seed in seeds:
            payload = {
                "input": {
                    "seed": seed,
                    "opponent": args.opponent,
                    "max_steps": args.max_steps,
                    "model": args.model,
                    "decision_interval": 60,
                },
                "is_train": True,
                "config": {
                    "timeout_seconds": 300,
                    "local": {
                        "agent_class": "agents.agentic_vllm.agl_kart_worker:KartAgentLightningWorker",
                        "env_map": {
                            "KART_SEED": "input.seed",
                            "KART_OPPONENT": "input.opponent",
                            "KART_MAX_STEPS": "input.max_steps",
                            "KART_MODEL": "input.model",
                            "KART_DECISION_INTERVAL": "input.decision_interval",
                        },
                    },
                },
            }
            resp = httpx.post(f"{agl_url}/api/rollouts", json=[payload], timeout=10.0)
            resp.raise_for_status()
            rid = resp.json()[0]["rollout_id"]
            rids.append((seed, rid))
            print(f"[AGL-E2E] Enqueued rollout seed={seed} -> {rid}")

        # Poll until terminal states
        pending = {rid for _, rid in rids}
        rollout_results = []
        deadline = time.perf_counter() + 480.0
        while pending and time.perf_counter() < deadline:
            for seed, rid in list(rids):
                if rid not in pending:
                    continue
                st = httpx.get(f"{agl_url}/api/rollouts/{rid}", timeout=10.0).json()
                state = st["rollout"]["status"]["state"]
                if state in ("succeeded", "failed"):
                    pending.discard(rid)
                    ev = httpx.get(f"{agl_url}/api/rollouts/{rid}/events", timeout=10.0).json()
                    mr_events = [e for e in ev if e["event_type"] == "model_request"]
                    rw_events = [e for e in ev if e["event_type"] == "reward"]
                    rollout_results.append({
                        "seed": seed,
                        "rollout_id": rid,
                        "state": state,
                        "error": st["rollout"]["status"].get("error_message"),
                        "num_model_requests": len(mr_events),
                        "reward": rw_events[-1]["data"]["value"] if rw_events else None,
                        "summary": rw_events[-1]["data"].get("summary") if rw_events else None,
                        "sample_traces": [
                            {
                                "latency_ms": e["data"].get("latency_ms"),
                                "status": e["data"].get("status"),
                                "user_msg": e["data"].get("request", {}).get("messages", [{}])[-1].get("content", "")[:160],
                                "assistant_msg": (e["data"].get("response", {}).get("choices") or [{}])[0].get("message", {}).get("content", "")[:160],
                            }
                            for e in mr_events
                        ],
                    })
                    print(f"[AGL-E2E] Finished {rid} state={state} reqs={len(mr_events)} reward={rollout_results[-1]['reward']}")
            if pending:
                time.sleep(2.0)

        # Matched-seed no-LLM baseline (fixed ATTACK skill using exact same motor stack)
        baseline_results = [
            run_kart_match_with_proxy(
                openai_base_url=llm_url,
                event_url=None,
                api_key="",
                model_name=args.model,
                seed=seed,
                opponent=args.opponent,
                max_steps=args.max_steps,
                decision_interval=60,
                use_fixed_skill="ATTACK",
            )
            for seed in seeds
        ]

        agl_ok = [r for r in rollout_results if r["summary"] is not None]
        report = {
            "framework": "microsoft/agent-lightning 1.0.4",
            "model": args.model,
            "backend": "external_vllm" if args.llm_endpoint else "local_cpu_transformers",
            "opponent": args.opponent,
            "num_rollouts": args.num_rollouts,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "agl_metrics": {
                "succeeded": sum(1 for r in rollout_results if r["state"] == "succeeded"),
                "total_model_requests_logged": sum(r["num_model_requests"] for r in rollout_results),
                "win_rate": round(sum(1 for r in agl_ok if r["summary"]["won"]) / max(1, len(agl_ok)), 3),
                "avg_rl_reward": round(sum(r["reward"] for r in agl_ok if r["reward"] is not None) / max(1, len(agl_ok)), 3),
                "avg_json_valid_rate": round(sum(r["summary"]["json_valid_rate"] or 0.0 for r in agl_ok) / max(1, len(agl_ok)), 3),
                "avg_llm_ms": round(sum(r["summary"]["avg_llm_ms"] for r in agl_ok) / max(1, len(agl_ok)), 1),
            },
            "fixed_attack_baseline": {
                "win_rate": round(sum(1 for r in baseline_results if r["won"]) / max(1, len(baseline_results)), 3),
                "avg_rl_reward": round(sum(r["rl_reward"] for r in baseline_results) / max(1, len(baseline_results)), 3),
            },
            "rollouts": rollout_results,
            "baseline_matches": baseline_results,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\n[AGL-E2E] SAVED {args.out} ({report['elapsed_s']}s)")
        print("[AGL-E2E] SUMMARY:", json.dumps(report["agl_metrics"]))
        print("[AGL-E2E] BASELINE:", json.dumps(report["fixed_attack_baseline"]))
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    main()
