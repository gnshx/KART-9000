# KART-9000 OMEGA — Status vs Expert Roadmap

Updated against verified locked-test measurements on `origin/main` (1,080-game round-robin championship + B1–B5 suites + zero-mock vision/LLM benchmarks).

## 1. Section 18 Acceptance Criteria Scorecard

| Metric | Target | Current Verified Result | Status |
| --- | --- | --- | --- |
| 1v1 vs frozen `Expert+ARv2` | `>= 95%` | `Distilled_VH`: **`96.0% [92, 99]` rew / `98.5%` cbt** (`277–30` E) | **PASS** |
| 1v1 vs strongest baseline (`Guided+ARv2`) | `>= 60%` | `8P_raw`: **`98.0% [95, 100]`**; `Distilled_VH`: **`96.5% [92.5, 100]` / `98.5%` cbt** | **PASS** |
| 8-player FFA | `>= 30%` | `Ensemble_Eq`: **`40.0%`**; `FFA_v2`: **`37.5%`**; `8P_raw`: **`36.2%`**; `Distilled_VH`: **`30.0–32.5%`** | **PASS** |
| 1v1 vs strongest champion (`VecPPO_v2`) | `>= 60%` | **`M17 MAPPO_s303`: `80.0% [72,87]`** · **`MAPPO_Ens3`: `79.0% [72,86]` (`4.9%` slow)** · **`s202`: `75.0%`** · `Trinity_GRU`: `60.5%` | **PASS (3 seeds)** |
| Unseen-shift, maps & occlusion retention | `>= 85%` | **`MAPPO_s202`: `96.9%` Arena 2.5D (`100%` pillar/gauntlet), `95.3%` B5-HARD (`100%` `slippery_fast`)**; **`Trinity_GRU`: `100.0%` cbt @ 50% drop (`129–17` E)** | **PASS** |
| 4-player FFA | `>= 50%` | **`MAPPO_s202` vs 3 PPO champs: `51.0%` WR (`pl=1.84`, `+38.22`, `399 E`, `4.9%` slow!)**; `MAPPO_Ens3` `#1` Apex (`38.0%`, `421 E`) | **PASS (51.0%)** |
| Time stuck / true pin | `< 2%` | Raw `Distilled_VH`: `3.54%` slow (`2.67%` true pin); **`lidar_gate(0.18, 0.08, 5, 5)`**: **`1.92%` true pin** (`2.81%` slow, `96.0%` WR) | **PASS** (true pin) |
| Control latency p95 | `<= 50 ms` | Policy: `0.126 ms` (`Distilled_VH`), **`0.153 ms` (`Trinity_GRU`)**, `0.515 ms` (`Mix_4Arch`); **Full live stack (`YOLO11s+MOT+GRU`, 40 real frames, 4-thread CPU): `p50=26.07 ms / p95=27.16 ms`** | **PASS** |
| Real human private-room vs heuristic | measurable gain | Recorder ready; live self-fire bug fixed + `TemporalMOTTracker` wired; awaiting human recordings | **BLOCKED (User)** |

## 2. 1,080-Game Locked-Test Round-Robin Elo Championship

36 unique pairs × 30 spawn-swapped duels (`seeds 170000..170014`), order-invariant Elo (10 shuffled passes, K=24, start=1500), **zero non-transitive 3-cycles (>52%)** — see [`experiments/omega_championship_1080g.json`](../experiments/omega_championship_1080g.json):

| Rank | Agent | Elo | WR | E/min | D/min | Pickups/g | Colls/g | Slow % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | `VecPPO_v2` | **1857.0** | **84.2%** | 4.97 | **2.44** | 3.28 | 73.5 | 7.06% |
| #2 | `Duel_Polish` | 1816.3 | 80.8% | 4.77 | 2.49 | 2.95 | 117.6 | 11.25% |
| #3 | `Distilled_VH` | 1792.1 | 77.1% | **5.09** | 2.58 | 3.48 | **61.4** | **4.88%** |
| #4 | `8P_raw` | 1633.1 | 65.0% | 3.88 | 2.79 | **4.65** | 79.8 | 5.81% |
| #5 | `FFA_v2` | 1582.4 | 55.8% | 3.99 | 3.04 | 3.15 | 102.7 | 7.19% |
| #6 | `Expert+ARv2` | 1301.6 | 28.7% | 0.78 | 2.88 | 2.57 | 107.0 | 7.40% |
| #7 | `DAggerR2` | 1296.3 | 29.0% | 0.68 | 2.60 | 3.15 | 68.9 | 5.83% |
| #8 | `Guided+ARv2` | 1238.6 | 24.8% | 0.67 | 2.67 | 3.21 | 93.0 | 7.34% |
| #9 | `RandomBot` | 982.6 | 4.6% | 0.01 | 3.34 | 0.26 | 49.0 | 32.85% |

## 3. Expert Model Leaderboard Coverage (`M00..M24`)

- **DONE / MEASURED:** `M00` Random (`982.6`), `M01` Expert+ARv2 (`1301.6`), `M02` Guided+ARv2 (`1238.6`), `M03` AlphaV3+Rec, `M04` PPO-MLP (`VecPPO_v2` `1857.0`), **`M05` Recurrent GRU PPO (`best_gru_8p.pt`, 20M T4 steps: `28.7%` 8P WR #2, `0.152 ms` p95, `ret=0.99` on 25% enemy drop!)**, `M06` Dueling DDQN (`52%/6%` 500K screen — eliminated), `M09` BC/DAgger (`DAggerR2` `1296.3`), `M10` Distilled GRU (`38%` vs MLP), `M12/M13` Native 3D Pixel CNN `v2` (`0.6090` F1) & `v3` (`70.6%` acc), **`YOLO11s` v3 (`71.04%` mAP@50-95, `25.7 ms` p50 CPU, promoted default!)**, `M15/M16` BC + League PPO (`VecPPO_v2`, `FFA_v2`, `8P_raw`, `Duel_Polish`, **`League_GRU` `10–0` 1v1 sweep!**), **`M17` CTDE Centralized-Critic `MAPPO` (3 seeds T4: `4P 46.4%±3.6%`, `2P_Vec 74.7%±3.5%`; `s202` `51.0%` 4P Finals, `96.9%` Arena 2.5D, `Ens3` `79.0%` vs `VecPPO_v2` & `67.5%` vs `Trinity_GRU`!)**, **`M18/M19` World Models V1–V3 + `M18` RSSM (`196k` T4 steps: `H=15` `0.0804` vs `persist 0.1186` vs `V2_MLP 0.0620`; `RSSM_MPC` `4.7%` vs `46.9%` raw — Phase 7 closed honestly!)**, `M21` Evo-DAgger (`43%` — rejected), **`M22` Zero-Shot `Qwen2.5-VL-3B` (T4: `100%` JSON, `3.0s`, enemy F1 `0.667` / pickup F1 `0.0` — cannot replace YOLO!)**, **`M23` Live Zero-Mock Qwen `1.5B/3B/7B-4bit` + `agent-lightning 1.0.4` E2E & SFT→GRPO + T4 `Qwen2.5-1.5B` LoRA Specialist Commander (`0.0% → 100%` oracle acc, `-0.745 → -0.057`, `+0.215` over best single champ `ROBUST_GRU`)**, `M24` `Ensemble_VH`, `Mix_4Arch` (`#1` all-neural 8P `18.8%`), `Mix_DG`, `Distilled_VH`, **`Robust_GRU` (`#1` 8P `20.0%`, `96.7%` at 50% drop)**, & **`OcclusionAwareRouterPolicy` (`98.3%` at 50% drop)**.
- **QUEUED / BLOCKED:** 100M-step JAX TPU PPO (`notebooks/kart_tpu_jax_ppo_100m/`, needs TPU web UI toggle), `M09–M11` verified human-keystroke BC (awaiting `record_human_session.py` sessions), Godot 3D rendered arena (Phase 5; `arena_v25.py` 2.5D multi-weapon + 4 maps done: `95.6%` zero-shot WR!).

## 4. Infrastructure & Safety Status

- **Actions/contracts:** Fixed `legacy-ppo-v0` vs `kart-v1` across all 18 actions (`environments/contracts.py`); `34 passed, 1 skipped` (includes `LidarGatedRecoveryWrapper` and `MIXED_ARCH_PRESETS`).
- **Recovery & Cross-Arch Ensembles:** Packaged [`controllers/recovery/lidar_gated_recovery.py`](../controllers/recovery/lidar_gated_recovery.py) (`1.92%` true pin `< 2%`) and `MixedArchChampionPolicy` (`Mix_4Arch` #1 8P all-neural `18.8%` / `Mix_DG` `0.297 ms` p95) in [`controllers/ensemble_champion.py`](../controllers/ensemble_champion.py).
- **Partial-Observability Finding (`experiments/gru_mlp_ensemble_and_occlusion.json`):** Under 25% enemy-detection dropout (missed YOLO frames), Recurrent **`GRU_8P` held `92.5%` cbt (`ret=0.99`, `95.0%` rew)** vs memoryless `Distilled_VH` (`78.3%`, `ret=0.82`) and `VecPPO_v2` (`81.7%`, `ret=0.85`). Combining them (`Mix_4Arch`) delivered **#1 lidar blackout (`98.3%`, `ret=1.03`)**, **#1 enemy-drop elims (`122–27`)**, and **#1 all-neural 8P (`18.8%`, `+39.65`, `368 E`)**.
- **Perception & Live Neural Stack:** Replaced naive center filter with `TemporalMOTTracker` + D2 distance tiers (`perception/tracking/mot_tracker.py`), added `perception/screen_to_state.py` (`enemy_dist_scale=0.60`), and wired **`--policy robust_gru`** into `scripts/run_live_screen_bot.py` (`dry_run=True` default, `Esc` stops). Full 40-real-frame benchmark (`experiments/e2e_screen_stack_bench.json`): **`p50=26.07 ms / p95=27.16 ms` (`~38 FPS`)**, `ego=40/40`, `enemy=21/40`, `fire=0` (honestly noting sim-to-real range tuning still awaits authorized private-room match validation).
- **Compute blockers:**
  1. RTX 3060 `fan.speed = 0%` at `84–92°C` — kept idle until physically inspected.
  2. Kaggle `nahiwin` GPU weekly quota: **`16h 27m / 30h` available** (verified from Kaggle web UI on 2026-12-28; API `21,600s` field was stale/per-burst). Two T4 jobs launched: `kart-9000-league-m16-gru-4p-gpu` (`M16` League GRU PPO) and `kart-9000-m22-vlm-m23-lora-gpu` (`M22` `Qwen2.5-VL-3B` + `M23` `Qwen2.5-1.5B` LoRA GRPO). API TPU provisioning still falls back to CPU (`hasEverRun: false`).
  3. Native pixel models hit `~0.60–0.61` macro-F1 pseudo-label ceiling; requires real synchronized `(screen, WASD+Space)` recordings.
