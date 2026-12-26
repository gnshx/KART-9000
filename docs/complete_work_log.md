# KART-9000 Complete Work & Experiment Log

## 1. Repository & Sync
- **GitHub:** `git@github.com:gnshx/KART-9000.git` (`main`)
- **Tests:** `pytest -q` → **14/14 passing** (~21,000 steps/sec headless 2D simulator)

## 2. Core Platform Modules
- **Phase 0–1 (Sim & Wrapper):** `environments/simulator_2d/env.py`, `environments/wrappers/gym_wrapper.py`
- **Phase 2 (Baselines & Recovery):** `agents/baseline/bots.py`, `controllers/recovery/stuck_recovery.py` (`-50%` to `-79%` stuck/collision frames)
- **Phase 3 (Vision):** `perception/state_estimation/world_state.py`, `scripts/generate_synthetic_vision.py`, `scripts/train_yolo_roboflow.py`, `notebooks/kart_vision_yolo_gpu/`
- **Phase 4 (Imitation & Video):** `agents/observation_learning/idm.py`, `scripts/train_imitator_v3.py`, `scripts/extract_video_frames.py`
- **Phase 5 (Instruction / Agentic vLLM):** `agents/instruction/tactical_planner.py`, `agents/agentic_vllm/runner.py`, `scripts/probe_vllm_understanding.py`
- **Phase 6 (RL / PPO):** `agents/reinforcement/ppo_agent.py`, `scripts/train_ppo.py`, `notebooks/kart_ppo_gpu/`, `training/curriculum/manager.py`
- **Phase 7 (Self-Play):** `agents/selfplay/alpha_engine.py`, `notebooks/kart_alpha_pytorch_gpu/`, `notebooks/kart_alpha_gpu/`, `notebooks/kart_alpha_tpu/`, `notebooks/kart_alpha_tpu_nahiwin/`
- **Phase 8 (World Models):** `agents/world_model/mpc_planner.py`, `agents/world_model/learned_dynamics.py` (`obs` MSE `-77%`)
- **Phase 9 (Evolutionary):** `agents/evolutionary/map_elites.py`, `scripts/plateau_evo.py` (`fitness=10.4467`, `36%` coverage)
- **Phase 10 (Adaptation):** `agents/adaptive/domain_randomizer.py`, `memory/episodic/replay_buffer.py`, `scripts/run_continual_loop.py`
- **Phase 11 (Hybrid):** `agents/fusion/router.py`
- **Offline Arena & Dashboard:** `environments/game_adapter/offline_arena.html`, `dashboard/index.html`, `dashboard/data.json`

## 3. External Datasets Recorded & Downloaded
- **Roboflow Universe (`smashkart/smash-kart` v5, CC BY 4.0):** 432 images (`train=316`, `valid=77`, `test=39`), classes `box` (262) / `karts` (170). Uploaded to `nahiwin/kart-9000-roboflow-smashkart`.
- **Hugging Face (`amsminn/smash-karts-multiplayer-trajectory`):** 385 JSONL records (6.2 MB) saved locally at `datasets/hf_smash_karts_trajectory/traces/rollout.jsonl`.

## 4. Key Benchmark Results
| Experiment | Best Result |
|---|---|
| `KartAlphaV3+Rec` vs `KartAlphaV3` (1v1, 20g) | **100.0% win rate (20-0-0)**, `+3.838` avg reward |
| `KartAlphaV3+Rec` vs `ExpertBot` (1v1, 20g) | **95.0% win rate (19-0-1)**, `+3.589` avg reward, 10 elims, 31 hits |
| `GuidedTactic+Rec` in 4P FFA (30g) | **56.7% wins (17/30)**, `+6.259` avg reward, 16 elims, 73 hits, **0 deaths** |
| `ExpertBot+Rec` randomized physics (20g) | **65.0% win rate (13-0-7)**, `+0.005` avg reward |
| `KART-WATCH` IDM plateau loop | **70.83% val accuracy** (epoch 5) |
| `KART-EVO` MAP-Elites plateau loop | **Fitness 10.4467**, **36.0% coverage** (`9/25` cells) |
| `KART-DREAM` Dynamics V2 (continual loop) | `obs` MSE: `0.00224 -> 0.00051` (**-77%**) |

## 5. Cloud GPU / TPU Runs (`nahiwin` & `nukaladevisaiganesh`)
- `nahiwin/kart-9000-alpha-self-play-gpu` (v1–v3, Tesla T4, up to 1,000g): **`COMPLETE`** (`p_loss: 2.7603 -> 0.447`)
- `nahiwin/kart-9000-alpha-self-play-tpu` (1,000g): **`COMPLETE`** (`p_loss: 2.7603 -> 0.447`)
- `nahiwin/kart-9000-alphazero-pytorch-gpu` (500g AMP): **`COMPLETE`** (`p_loss=0.62`, `v_loss=0.0159`)
- `nahiwin/kart-9000-ffa-gpu-v2` (500g AMP): **`COMPLETE`** (`p_loss=0.62`, `v_loss=0.0159`)
- `nahiwin/kart-9000-ppo-gpu` (v1 & v2): **`COMPLETE`** (`65,536` steps, `final_r10=-1.786`)
- `nahiwin/kart-9000-yolo-vision-gpu` (v1, YOLOv8n 50 epochs): **Running**
- `nukaladevisaiganesh/kart-9000-alpha-self-play-tpu`: **`QUEUED`**
