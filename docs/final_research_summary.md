# KART-9000 Final Research Summary

## Overview
- **Simulator:** Deterministic 60 Hz 2D kart-combat arena (~21k steps/s on CPU), Gymnasium wrapper, `14/14` pytest passing.
- **Offline Sandbox:** Playable HTML5 arena (`environments/game_adapter/offline_arena.html`).
- **Dashboard:** `dashboard/index.html` + `dashboard/data.json` (16 bundled experiment JSONs).

## Key Verified Results

### 1. Frame-Level Bug Fix (`StuckRecoveryWrapper`)
- Reduced stuck frames by **50%–79%** across all 7 agent/ML families.
- `KartAlphaV3+Rec` vs raw `KartAlphaV3`: **100.0% win rate (20-0-0)**, `+3.838` avg reward.
- `KartAlphaV3+Rec` vs `ExpertBot`: **95.0% win rate (19-0-1)**, `+3.589` avg reward, 10 elims, 31 hits.

### 2. Generalization Under Unseen Randomized Physics (`DomainRandomizer`)
| Agent | Win Rate | W-D-L | Avg Reward |
|---|---:|---:|---:|
| **`ExpertBot+Rec`** | **65.0%** | 13-0-7 | **+0.005** |
| **`KartAlphaV3+Rec`** | **60.0%** | 12-0-8 | -1.114 |
| `GuidedTactic+Rec` | 50.0% | 10-0-10 | -0.972 |
| `ExpertBot` (raw) | 40.0% | 8-0-12 | -4.311 |

### 3. 4-Player Free-For-All (FFA) Benchmark (30 matches, 300 steps)
| Agent | Wins | Win Rate | Avg Reward | Elims | Hits | Deaths |
|---|---:|---:|---:|---:|---:|---:|
| **`GuidedTactic+Rec`** | **17** | **56.7%** | **+6.259** | **16** | **73** | **0** |
| `RandomBot` | 10 | 33.3% | -2.176 | 0 | 11 | 14 |
| `ExpertBot+Rec` | 3 | 10.0% | +1.225 | 8 | 38 | 3 |
| `KartAlphaFFA+Rec` | 0 | 0.0% | -5.799 | 0 | 0 | 7 |

*Finding:* Direct reasoning rules + range-gated firing + stuck recovery dominated 4P FFA (`0` deaths), while 4P training cut `KartAlpha`'s deaths from `18 → 7`.

### 4. Cloud Compute Runs (`nahiwin` Kaggle GPU / TPU)
- `kart-9000-ppo-gpu` (`cuda`, Tesla T4): 65,536 steps / 261 episodes in **83.38s** (`final_mean_ep_reward_10 = -1.786`).
- `kart-9000-alphazero-pytorch-gpu` (`cuda`, AMP): 500 league games in **63.15s** (`policy_loss = 0.62`, `value_loss = 0.0159`).
- `kart-9000-alpha-self-play-gpu` v3 (`cuda`, Tesla T4): 1,000 games in **38.02s** (`policy_loss: 2.7603 -> 0.447`).
- `kart-9000-alpha-self-play-tpu` (`cpu` fallback): 1,000 games in **44.08s** (`policy_loss: 2.7603 -> 0.447`).
