# KART-9000

[OMEGA research roadmap](docs/OMEGA_ROADMAP.md) — 12-week plan comparing imitation, video learning, multi-agent GPU-vectorized RL, self-play, vision, and LLM agents for autonomous kart combat.

**Learning to Drive, Fight, Adapt and Win.**

## Current Champions (Locked-Test Paired Seeds, 95% Bootstrap CIs)

| Tier / Role | Model | Key Measured Results | CPU Latency |
| --- | --- | --- | --- |
| **#1 ALL-TIME CHAMPION (`M17` CTDE `MAPPO`, 3 seeds)** | **`MAPPO_Ens3`** (`s101/s202/s303`) & **`best_m17_mappo_s202.pt`** (`1.59 MB` unprivileged actor, `120-dim` centralized critic) | **3-seed T4:** `4P 46.4%±3.6%`, `2P_Vec 74.7%±3.5%`. **Canonical:** `Ens3` **`79.0% [72,86]`** vs `VecPPO_v2` (`4.9%` slow), **`67.5%`** vs `Trinity_GRU` (**`4.1%` slow**), **`#1` 4P Apex (`38.0%`, `421 E`)**; **`s202`**: **`51.0%` 4P Finals (`pl=1.84`, `4.9%` slow)**, **`97.0%`** vs `Guided+ARv2`, **`96.9%` Arena 2.5D** (`100%` pillar/`gauntlet`!), **`100%` `slippery_fast`** | **`0.13 ms` (`s202`) / `0.34 ms` (`Ens3`)** |
| **#1 OCCLUSION-PROOF SINGLE MODEL (LIVE DEFAULT)** | **`models/checkpoints/best_trinity_gru.pt`** (`1.68 MB` `437k` GRU, dropout-distilled from `Grand_Trinity`, `val_clean KL=0.0191`) | **`5–0` 1v1 sweep**: **`60.5% [51,69.5]`** vs `VecPPO_v2`, **`72.0%`** vs `Distilled_VH`, **`50.5%`** vs `League_GRU`, **`83.0%`** vs `Robust_GRU`, **`90.5%/95%`** vs `Guided+ARv2`; **`100.0%` cbt at 50% enemy drop (`129–17` E)**; **4P `31.0%` (`pl=2.27`)**; **8P `#2 18.8%`**; **`97.0%` B5-HARD** | **`0.153 ms` p95 (~6,775 Hz)** |
| **#1 ALL-TIME ENSEMBLE TEACHER** | **`Grand_Trinity`** (`0.40 League_GRU + 0.35 Distilled_VH + 0.25 Robust_GRU`) via [`controllers/ensemble_champion.py`](controllers/ensemble_champion.py) | **`64.0% [54,73]`** vs `VecPPO_v2`, **`77.5%`** vs `Distilled_VH`, **`55.0%` cbt** vs `League_GRU`; **`#1` 4P FFA (`34.0%`, `pl=2.21`, `367 E`)**; **`#2` 8P (`20.0%`, `pl=3.52`)**; **`91.7%` cbt at 50% enemy drop**; `93%/95%` vs `Guided+ARv2` | `~0.43 ms` p95 |
| **#1 1v1 Undefeated Champion (`M16`)** | `models/checkpoints/best_league_gru_4p.pt` (1.68 MB `437k` GRU, 20M T4 Hall-of-Fame league + occlusion aug) | **`10–0` undefeated 1v1 sweep**: **`56.0%`** vs `VecPPO_v2`, **`64.0%`** vs `Duel_Polish`, **`69.0%`** vs `Distilled_VH`, **`75.0%`** vs `Robust_GRU`/`8P_raw`, **`77.0%`** vs `FFA_v2` *(tradeoff: `12–14%` slow turret style → `10–11%` crowds)* | **`0.138 ms` p95 (~7,526 Hz)** |
| **#1 Single-Model Grand Champion (Clean)** | `models/checkpoints/best_distilled_vh.pt` (1.59 MB soft-KL distilled from `Ensemble_VH` on 123k 2P/4P/8P/shift states) | **`99.3%` avg B5-HARD cbt** (`100%` dense `108–0`, `100%` latency, `100%` noisy); **`31.0–39.0%` 4P Finals WR (#1 single)**; **`95.6%`** zero-shot Arena 2.5D; **`98%`** vs Random, **`96%`** vs `Expert+ARv2` | **`0.126 ms` p95 (~7,918 Hz)** |
| **#1 Occlusion-Proof Single Model & 8P Champ** | `models/checkpoints/best_robust_gru.pt` (1.68 MB `437k` GRU, dropout-distilled from clean `Mix_4Arch`) | **`#1` 8P All-Neural (`20.0%`, `pl=3.75`, `372 E`)**; **`98.6%` avg B5-HARD cbt**; **50% enemy-drop stress: `96.7%` cbt (`130–13` E) vs `43.3%` (`18–37` E) MLP (+53.4pp!)**; `+LG`: `100%` cbt, `4.7%` slow | **`0.173 ms` p95 (~6,449 Hz)** |
| **#1 Real-Screen Dynamic Router** | `OcclusionAwareRouterPolicy` (`Mix_4Arch` visible → warm `Robust_GRU` occluded) via [`controllers/ensemble_champion.py`](controllers/ensemble_champion.py) | **Independent-seed stress:** **`98.3%` cbt at 25% drop (`148–17` E, `3.9%` slow)** AND **`98.3%` cbt at 50% drop (`135–17` E, `+55pp` vs MLP!)**; **`96.3%` avg occlusion cbt** | `~0.52 ms` p95 |
| **1v1 Duel Specialist** | `models/checkpoints/best_duel_polish.pt` (819k-step 1v1 PPO polish on top of `best_distilled_vh.pt`) | **`47.0% [39,55]` rew / `57.0%` cbt** vs `VecPPO_v2_raw` (`288–283` E); **`69.0%`** vs `Distilled_VH` *(tradeoff: forgot 8P FFA → `8.8%` WR)* | `0.13 ms` p95 |
| **Grand Generalist (3-Model Teacher)** | `Ensemble_VH` (`0.50 VecPPO_v2 + 0.25 FFA_v2 + 0.25 8P_raw`) via [`controllers/ensemble_champion.py`](controllers/ensemble_champion.py) | `97.0% [94,100]` rew / **`99.0%` cbt** vs `Guided+ARv2` (`3.2%` stuck); **`+39.41` rew, `352 E`, `5.0%` stuck** (#1) in 8P showdown; **`41.0% [31,51]`** vs 1v1 Duel King | `0.34 ms` p95 (~2,930 Hz) |
| **1v1 Duel King** | `models/checkpoints/best_vec_ppo_v2.pt` (2P, 49.9M GPU steps, factored 30-dim + BC warm-start) | **`100%`** vs Random (`249–2` E); **`93.3%`** vs `FFA_v2` & **`85.0%`** vs `8P_raw` (900s endurance); `100%` cbt on `noisy_obs` | `0.174 ms` p95 (~5,914 Hz) |
| **4P/8P Reliability Co-Champ** | `models/checkpoints/best_ffa_v2.pt` (4P, 29.95M GPU steps) | **`37.0%`** 4P Finals WR; **`37.5%`** 8P Finals WR (`pl=2.00`, `5.1%` stuck) | `0.17 ms` p95 |
| **8P Chaos Scorer & Shift Co-Champ** | `models/checkpoints/best_8p_v2.pt` (8P, 20M GPU steps) | **`98.0% [95,100]`** vs `Guided+ARv2`; **`+42.82` rew, `310 E`, `pl=1.96`** in 8P Finals; **`98.3%`** on `slippery_fast` | `0.17 ms` p95 |
| **Shift-Proof Blend** | `Ensemble_Eq` (`1/3, 1/3, 1/3`) | **`96.7–100.0%` cbt** across all 5 B5-HARD shifts vs `Guided+ARv2` (`0.97–1.00` retention); **`40.0%`** WR in 8P vs single specialists | `0.34 ms` p95 |
| **Multi-Map Vision Detector** | `YOLO11s` v3 (`smashkart_9k_yolo11s_best.pt`, `19.15 MB`, 40 ep leak-free split) | **`mAP@50-95 = 71.04%`** (+1.00pp vs `YOLOv8s`), `mAP@50 = 85.68%`, **`R = 78.5%`** | `46.6 ms` p95 (4-thread CPU) |
| **Cross-Arch `MLP+GRU` Champion** | `Mix_4Arch` (`0.35 Vec + 0.20 FFA + 0.20 8P + 0.25 GRU_8P`) via [`controllers/ensemble_champion.py`](controllers/ensemble_champion.py) | **`#1` All-Neural 8P (`18.8%` WR, `+39.65`, `368 E`)**; `27.0%` 4P (`5.1%` stuck); **occlusion-proof** (`98.3%` lidar blackout, `122–27` E #1 on 25% enemy drop, `96.7%` frame freeze) | `0.515 ms` p95 (~2,000 Hz) |
| **Fast 2-Model `MLP+GRU` Blend** | `Mix_DG` (`0.70 Distilled_VH + 0.30 GRU_8P`) via [`controllers/ensemble_champion.py`](controllers/ensemble_champion.py) | **`#2` All-Neural 8P (`17.5%`, `313 D` lowest, `6.3%` stuck lowest)**; `97%/99%` vs `Guided+ARv2` + `LidarGatedRecovery` (`2.52%` pin); `39.5% [30.5,49.0]` vs Duel King | `0.297 ms` p95 (~3,412 Hz) |
| **Recurrent GRU PPO (`M05`)** | `models/checkpoints/best_gru_8p.pt` (`437k` params, 20M T4 steps, exact BPTT) | **`28.7%` 8P FFA WR (#2, beats `FFA_v2` `17.5%` & `VecPPO_v2` `15.0%`!)**, `6.3%` stuck; **`99%` retention under 25% enemy-detection dropout** (vs `82%` memoryless MLP!) | `0.152 ms` p95 (~6,743 Hz) |
| **Native 3D Pixel Policy** | `models/checkpoints/kart_pixel_cnn_v2.pt` (3-seed native RGB CNN) | **`macro-F1 = 0.6090 ± 0.0067`**, `acc = 0.6920 ± 0.0235` (seed 43: `0.6184`, `steer=64.6%`) | `< 10 ms` |
| **Live Zero-Mock LLM Agents** | `Qwen2.5-1.5B/3B/7B-Instruct` (zero-shot vs few-shot) | Few-shot `3B`: `3/4` probe, `75%` WR (`1,859 ms`); `7B` 4-bit: **`4/4` probe, `100%` JSON** (`3,848 ms`) | `1.2–4.1 s` |

Honest negative / non-promoted results recorded under `experiments/`:
- `evo_dagger_lidar30_eval.json` — noisy 24-seed ES perturbation (`43.0%` vs `DAggerR2`, rejected).
- `mpc_plus_ppo_pilot.json` — `MPC4+VecPPO_v2` (`privileged_sim_clone`, constant-opponent cruise assumption) crashed to `5.0%` vs `VecPPO_v2_raw` (rejected).
- `distilled_gru_eval.json` — `437k` GRU student (`94/97%` vs `Guided+ARv2`) trailed MLP `best_distilled_vh.pt` (`38%` H2H, 4.7× slower on Markovian 30-dim obs).
- `pixel_bc_v3/pixel_bc_v3_metrics.json` — 9-ch 2-frame motion CNN improved acc `69.2% → 70.6%` (`±0.54%`), retained `v2` on macro-F1 (`0.6090` vs `0.5982`); pseudo-label ceiling reached.
- `mixed_polish_eval.json` & `super4_vh_eval.json` — improved 1v1 vs `Distilled_VH` (`60.5–62.0%`), but traded away 8P WR & B5-HARD (`99.3% → 95.2–96.3%`); `best_distilled_vh.pt` retained as #1 all-around.
- `agl_multiobj_qwen05b_eval.json` — 4-regime real-sim payoff matrix showed PPO `ATTACK` (`best_distilled_vh.pt`, `+0.374`) outperformed handcrafted macro-skills (`COLLECT -0.543`, `EVADE -0.985`, `RECOVER -1.097`) and rule `ORACLE` (`+0.040`), while 2-block CPU SFT collapsed to `RECOVER` (starving GRPO: `pg_updates=1 → 0`); motivating learned-specialist switching + GPU LoRA/VERL instead of rule macros.

## Quickstart

```bash
# Run test suite (contracts, controllers, ensemble blending)
pytest -q

# Rebuild dashboard/data.json from experiments/*.json
python3 scripts/build_dashboard_data.py

# Run live screen / native pixel bots (dry_run=True by default; add --live only in authorized private rooms, Esc stops)
python3 scripts/run_live_screen_bot.py --device cpu
python3 scripts/run_live_pixel_bot.py --device cpu

# Record synchronized real human (screen, WASD+Space) sessions
python3 scripts/record_human_session.py --dry-check
```

## Key Structure

- `environments/` — Canonical 60 Hz 2D kart-combat sim (`kart-v1`) + `contracts.py` legacy adapters
- `controllers/` — `recovery/` (`StuckRecoveryV2`, `LidarGatedRecoveryWrapper`), `navigation/` (`ObstacleAvoidanceV2`), `ensemble_champion.py` (`ChampionEnsemblePolicy`, `MixedArchChampionPolicy`)
- `models/` — Promoted checkpoints (`best_vec_ppo_v2.pt`, `best_ffa_v2.pt`, `best_8p_v2.pt`, `kart_pixel_cnn_v2.pt`, `dagger_lidar30_r2.npz`)
- `notebooks/` — Reproducible Kaggle GPU training scripts (`vec_ppo_50m_v2`, `vec_ppo_ffa_v2`, `vec_ppo_8p_ffa`, `gru_ppo_8p`, `multimap_yolo_v3`, `pixel_bc_v2`, `pixel_bc_v3`)
- `experiments/` — JSON benchmark logs with paired seeds & 95% bootstrap CIs
- `dashboard/` — Live static HTML dashboard (`index.html` + `data.json`)
- `scripts/` — Evaluators, trainers, recorders, and live runners
- `tests/` — Pytest suite
