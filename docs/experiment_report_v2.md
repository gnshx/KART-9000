# KART-9000 Experiment Report (v2)

## Cloud GPU & TPU Runs (`nahiwin`)

| Run | Hardware | Scale | Time | Key Metric |
|---|---|---|---:|---|
| `kart-9000-ppo-gpu` | `cuda` (Tesla T4) | 65,536 steps (261 eps) | 83.38s | `final_mean_ep_reward_10 = -1.786` |
| `kart-9000-alphazero-pytorch-gpu` | `cuda` (AMP=True) | 500 league games | 63.15s | `policy_loss = 0.62`, `value_loss = 0.0159`, `win_rate_25 = 44%` |
| `kart-9000-alpha-self-play-gpu` v3 | `cuda` (Tesla T4) | 1,000 games | 38.02s | `policy_loss: 2.7603 -> 0.447`, `value_loss: 0.0` |
| `kart-9000-alpha-self-play-tpu` | `cpu` fallback | 1,000 games | 44.08s | `policy_loss: 2.7603 -> 0.447`, `value_loss: 0.0` |

*Note:* `nukaladevisaiganesh/kart-9000-alpha-self-play-tpu` remains `KernelWorkerStatus.QUEUED`.

## Best Local Head-to-Head & Loop Results

| Method | Benchmark | Result |
|---|---|---|
| **`KartAlphaV3+Rec`** | vs `KartAlphaV3` (20g) | **100.0% win rate (20-0-0)**, `+3.838` avg reward |
| **`KartAlphaV3+Rec`** | vs `ExpertBot` (20g) | **95.0% win rate (19-0-1)**, `+3.589` avg reward, 10 elims, 31 hits |
| **`GuidedTactic+Rec`** | vs `GuidedTacticBot` (20g) | **85.0% win rate (17-0-3)**, `+1.230` avg reward |
| **`GuidedTacticBot`** | vs unrecovered `KartAlphaV3` (20g) | **80.0% win rate (16-0-4)**, `+2.161` avg reward |
| **`KART-WATCH` IDM** | val accuracy (600 transitions) | **70.83%** (epoch 5, early stopped at epoch 7) |
| **`KART-EVO` MAP-Elites** | 5x5 archive evolution | **fitness 10.4467**, **36.0% coverage** (`9/25` cells) |
| **`KART-DREAM` Dynamics V2** | continual loop (`1,500` steps) | `obs` MSE: `0.00224 -> 0.00051` (**-77%**) |

## Synthetic Vision Starter Dataset (`datasets/synthetic_vision/`)
- **500** frames, **7,778** normalized YOLO boxes (`kart=2000`, `obstacle=3000`, `pickup=2193`, `projectile=585`).

## Key Takeaway
Combining learned policies (`KartAlphaV3`) with classical safety/recovery (`StuckRecoveryWrapper`) produced the strongest agent by a wide margin (`95%` vs `ExpertBot`, `100%` vs raw `KartAlphaV3`), validating the hybrid `KART-FUSION` architecture.
