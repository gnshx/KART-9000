# KART-9000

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
- `configs/` — Environment, agent, reward, and compute configurations
- `scripts/` — CLI runners for smoke tests and self-play
- `tests/` — Pytest unit tests
