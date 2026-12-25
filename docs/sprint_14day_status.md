# KART-9000 14-Day Sprint Status

**Updated:** 2026-12-25

## Completed & In-Progress Day 1–14 Components

| Days | Track | Owner | Scope |
|------|-------|-------|-------|
| 1–9 | Environment, wrapper, tests | `local-sim-worker` | `environments/wrappers/gym_wrapper.py`, `tests/test_env_and_bots.py` (deterministic reset/step, `clone()`, action encoding/decoding, pickups/projectiles, ExpertBot vs RandomBot sanity checks, steps/sec benchmark) |
| 10–12 | PPO / RL + Kaggle GPU | `gpu-ppo-worker` | `configs/agents/ppo.yaml` (`lr=0.0003`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `hidden_size=256`), `agents/reinforcement/ppo_agent.py` (PyTorch CUDA/XLA/CPU auto-detect), `scripts/train_ppo.py` |
| 13–14 | KART-ALPHA self-play + TPU / tournament | `tpu-alpha-worker` | `evaluation/tournaments/elo.py`, `scripts/run_tournament.py`, `experiments/baseline_tournament.json` (round-robin Elo across baseline bots and `KartAlphaEngine`) |
| Ops | Monitoring & docs | `eval-docs-worker` | Remote/Kaggle status checks and this status summary |

## Active Compute Tracks

| Track | Target | Status | Notes |
|-------|--------|--------|-------|
| Tailnet CPU | `cse@100.72.40.1:~/KART-9000/alpha_run.log` | **Failed** | `ModuleNotFoundError: No module named 'numpy'` in `agents/selfplay/alpha_engine.py` (line 7) |
| Kaggle TPU | `nukaladevisaiganesh/kart-9000-alpha-self-play-tpu` | **QUEUED** | `KernelWorkerStatus.QUEUED` (checked via default `kaggle` CLI 2.2.5) |
| Kaggle GPU | `nahiwin/kart-9000-alpha-self-play-gpu` | **Pushed (unchecked)** | `KAGGLE_API_TOKEN` not set in environment; kernel was previously pushed |

## Next Steps

1. **Fix Tailnet CPU environment:** Install `numpy` (and required dependencies from `pyproject.toml`) in the Python environment on `cse@100.72.40.1` (or activate the project venv) and relaunch `scripts/run_alpha_selfplay.py`.
2. **Monitor Kaggle TPU & GPU runs:** Re-check `nukaladevisaiganesh/kart-9000-alpha-self-play-tpu` once it leaves `QUEUED`, and check `nahiwin/kart-9000-alpha-self-play-gpu` when `KAGGLE_API_TOKEN` is available.
3. **Consolidate Day 1–14 outputs:** Integrate worker test/benchmark results, PPO CLI verification, and `experiments/baseline_tournament.json` Elo table once peer workers finish.
