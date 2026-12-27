# KART-9000

[OMEGA research roadmap](docs/OMEGA_ROADMAP.md) — 12-week plan for comparing imitation, video learning, reinforcement learning, self-play and hybrid agents.

**Learning to Drive, Fight, Adapt and Win.**

Multi-agent reinforcement learning, imitation learning, world models, and competitive self-play (`KART-ALPHA`) for autonomous kart combat.

## Quickstart

```bash
# Run headless simulator + baseline tournament smoke test
python3 scripts/smoke_test.py

# Run KART-ALPHA self-play engine (MCTS + Policy/Value network)
python3 scripts/run_alpha_selfplay.py --games 2 --mcts-sims 16 --device auto
```

## Compute Profiles

- `configs/compute/cpu.yaml` — Local CPU simulation & debugging (default on this machine)
- `configs/compute/gpu_nahiwin.yaml` — NVIDIA GPU / CUDA (mixed precision, batched self-play)
- `configs/compute/tpu.yaml` — TPU / XLA (Kaggle TPU / Colab TPU / JAX)

## Structure

- `environments/simulator_2d/` — Deterministic 60 Hz 2D kart-combat arena, physics, weapons, pickups
- `environments/wrappers/` — Gymnasium-compatible single-agent wrapper
- `agents/baseline/` — `RandomBot`, `WanderBot`, `CollectorBot`, `AggressiveBot`, `ExpertBot`
- `agents/selfplay/` — `KART-ALPHA`: AlphaZero-inspired MCTS + Policy/Value network + self-play loop
- `agents/agentic_vllm/` — `AgenticVLLMAgent`: zero-ML multi-architecture runner (`direct_cot`, `hierarchical_skill`, `reflexion_memory`)
- `controllers/recovery/` — `StuckRecoveryWrapper` (-50% to -79% stuck/collision frames)
- `agents/world_model/` — `AnalyticalMPCPlanner` (V1) & `LearnedDynamicsModel` (V2)
- `configs/` — Environment, agent, reward, and compute configurations
- `scripts/` — CLI runners for smoke tests, self-play, tournaments, diagnostics, and continual loops
- `tests/` — Pytest unit tests

## Extended Roadmap Tracks

- **`KART-ALPHA` (Self-Play)** — PUCT MCTS + Policy/Value network with Dirichlet noise, league opponent mixing, and BC warm-start (`95%` vs `ExpertBot` with `StuckRecoveryWrapper`).
- **`KART-AGENTIC` (Multi-Architecture vLLM)** — `direct_cot`, `hierarchical_skill`, and `reflexion_memory` architectures over any OpenAI-compatible vLLM endpoint plus `scripts/probe_vllm_understanding.py`.
- **Direct-Reasoning vLLM-in-the-Loop** — live gameplay trace analysis and JSON strategic decisions driving rule-gated controllers (`GuidedTacticBot`, `80%` vs unrecovered `KartAlphaV3`).
