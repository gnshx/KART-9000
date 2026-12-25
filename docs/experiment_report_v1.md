# KART-9000 Experiment Report (v1)

## Summary of Measured Runs

### 1. Local 2D Simulator & Tests
- **Throughput:** 18,868–21,740.7 steps/sec (CPU, 4 agents)
- **Unit tests:** `pytest -v` → **14 passed in 0.22s**

### 2. Baseline Round-Robin Elo Tournament (`experiments/baseline_tournament.json`)
| Rank | Agent | Elo | W-D-L | Win Rate | Elims | Avg Reward |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `RandomBot` | 1061.28 | 7-0-3 | 70.0% | 0 | -2.524 |
| 2 | `ExpertBot` | 1053.04 | 7-0-3 | 70.0% | 6 | -0.368 |
| 3 | `CollectorBot` | 1004.22 | 5-0-5 | 50.0% | 0 | -9.070 |
| 4 | `AggressiveBot` | 995.99 | 5-0-5 | 50.0% | 3 | -9.932 |
| 5 | `KartAlpha` | 973.49 | 4-0-6 | 40.0% | 0 | -4.396 |
| 6 | `WanderBot` | 911.98 | 2-0-8 | 20.0% | 0 | -15.596 |

### 3. Kaggle Tesla T4 GPU (`nahiwin/kart-9000-alpha-self-play-gpu`)
- **v1 (20 games):** 0.7s, `cuda (Tesla T4)`
- **v2 (200 games):** 7.46s, `policy_loss`: `2.7603 → 0.6727`, `value_loss`: `0.005 → 0.0`

### 4. Local `KART-ALPHA` Self-Play Progression (v1 → v2)
| Opponent | v1 Win Rate | v2 Win Rate | v1 Avg Reward | v2 Avg Reward |
|---|---:|---:|---:|---:|
| `RandomBot` | 20.0% | **40.0%** | -8.640 | **+0.060** |
| `ExpertBot` | 20.0% | **60.0%** | -9.096 | **-1.980** |

## Key Findings & Next Phase
1. **Self-play v1 collapsed** (`p_loss: 1.791 → 0.001`) against its own greedy policy.
2. **Adding Dirichlet noise (`0.25`) + league opponents in v2** lifted win rate vs `ExpertBot` from **20% → 60%** and avg reward vs `RandomBot` from **`-8.640` → `+0.060`**.
3. **Next phase (`KART-IMITATOR` + `KART-ALPHA v3`):** warm-start the policy with behavioral cloning from `ExpertBot` trajectories, then fine-tune with league self-play to retain combat hits/eliminations alongside survival.
