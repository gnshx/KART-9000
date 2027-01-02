# KART-9000 OMEGA — Status vs Expert Roadmap

Updated against verified locked-test measurements on `origin/main` (1,024-game/cell **Google Cloud `TPU v5e`** Grand Shootouts + 1,080-game round-robin championship + B1–B5 suites + canonical CPU evals + internal T4 evals + zero-mock vision/LLM benchmarks).

## 1. Section 18 Acceptance Criteria Scorecard

| Metric | Target | Current Verified Result | Status |
| --- | --- | --- | --- |
| 1v1 vs frozen `Expert+ARv2` | `>= 95%` | `Distilled_VH`: **`96.0% [92, 99]` rew / `98.5%` cbt** (`277–30` E) | **PASS** |
| 1v1 vs strongest baseline (`Guided+ARv2`) | `>= 60%` | **`JAX_CTDE_100M`: `98.5%` rew / `99.0%` cbt**; **`Apex_Drop50_150M` (TPU): `96.6%` (`1,024`g)**; `TPU_8P_Pro_80M`: `97.6%` | **PASS** |
| 1v1 vs new #1 scripted (`ProPlaybookBot`) | `>= 60%` | **`Apex_Drop50_150M` (TPU): `92.9%` (`1,024`g, `96.9%` peak)**; `TPU_8P_Pro_80M`: `91.7%`; `JAX_CTDE_100M`: `90.6%` | **PASS** |
| 8-player FFA (baseline mix) | `>= 30%` | `Ensemble_Eq`: **`40.0%`**; `FFA_v2`: **`37.5%`**; `8P_raw`: **`36.2%`**; `Distilled_VH`: **`30.0–32.5%`** | **PASS** |
| 8-player FFA (All-Champion Grand FFA) | Track | **TPU `1,024`g (`8` champs): `TPU_8P_Pro_200M` `18.1%` / `pl=4.003` (`+33.60`), `TPU_8P_Pro_80M` `17.3%` / `pl=4.049`, `Apex_Drop50_150M` `15.4%` (`pl=4.226`, `+31.87`), `VecPPO_v2` `4.0–4.4%`** · Training peak vs fixed 7: **`TPU_8P_Pro_200M` `27.0%` (`pl=3.32`)** | **NEW #1** |
| 1v1 vs strongest legacy champion (`VecPPO_v2`) | `>= 60%` | **`TPU_Apex_Ens3`: `88.7%` (`slow=3.57%`)** · **`Apex_Drop50_150M`: `88.5%` (`1,024`g)** · `TPU_8P_Pro_80M`: `81.1%` · `OMEGA_v4_GRU`: `79.7%` · `MAPPO_Ens4`: `80.0%` | **PASS (`88.7%`)** |
| Unseen-shift, maps & occlusion retention | `>= 85%` | **`Apex_SafeRouter_v3` (`tpu_apex_ens` + warm `OMEGA_v4_GRU`)** · **`Apex_Drop50_150M`: `95.5%` `Drop50` (`1,024`g)** · **`OMEGA_v4_GRU`: `94.9%` `Drop50`** · **`JAX_Arena25_Pro_64M`: `89.5%` vs `Guided`, `80.8%` `Drop50`, `65.1%` vs `A25v2` (all 4 maps!)** | **PASS** |
| 4-player FFA | `>= 50%` | **`TPU_8P_Pro_200M`: `55.5%` (`upd=6103`)** · **`TPU_8P_Pro_80M`: `55.1%`** · `Apex_Drop50_150M`: `53.5%` (`55.9%` peak) · `JAX_CTDE_100M` (canon): **`52.0%`** (`pl=1.74`) | **PASS (`55.5%`)** |
| Time stuck / true pin | `< 2%` | Raw `Distilled_VH`: `3.54%` slow (`2.67%` true pin); **`lidar_gate(0.18, 0.08, 5, 5)`**: **`1.92%` true pin** (`2.81%` slow, `96.0%` WR) | **PASS** (true pin) |
| Control latency p95 | `<= 50 ms` | Policy: `0.126 ms` (`Distilled_VH`), **`0.153 ms` (`Trinity_GRU`)**; Full live stack (`40` real frames, CPU): `Apex_SafeRouter_v2` `p50=27.33 ms / p95=41.73 ms` (`fires=9`, `gru_fallback=19/40`) | **PASS** |
| Real human private-room vs heuristic | measurable gain | Owner plays on phone (no laptop WASD); [`PRO_PLAYBOOK.md`](PRO_PLAYBOOK.md) + `ProPlaybookBot` (**`58.8%` 4P FFA**) + [`perception/hud.py`](../perception/hud.py) built; awaiting full-res phone/desktop screenshots or authorized room validation | **BLOCKED (User)** |

## 2. Google Cloud `TPU v5e` Breakthroughs (`360K–511K SPS`!)

Saved under [`experiments/colab_jax_8p_proleague/`](../experiments/colab_jax_8p_proleague/) (all `1,024`-game/cell locked-seed TPU evaluations):

- **`JAX_CTDE_Apex_Drop50_150M`** (`511,331 SPS`, `294.1s`, `A=4, B=512`, warm-start `JAX_CTDE_100M`, live `40%` enemy-drop + `15%` lidar blackout, `TPU_8P_Pro_200M` + `ProPlaybookBot` league) — **#1 overall single 1v1 + occlusion MLP**:
  - `1,024`g 1v1 sweep (`seed=123456`): **`88.5%`** vs `VecPPO_v2` · **`78.8%`** vs `MAPPO_s202` · **`74.3%`** vs `TPU_8P_Pro_80M` · **`72.3%`** vs `TPU_8P_Pro_200M` · **`68.6%`** vs `JAX_8P_80M_old` · **`67.6%`** vs `JAX_CTDE_100M` · **`65.7%`** vs `MAPPO_8P` · **`92.9%`** vs `ProPlaybookBot` · **`96.6%`** vs `Guided+Lidar`.
  - **`Drop50` vs `Guided+Lidar`:** **`95.5%`** (vs `JAX_CTDE_100M` **`67.8%`**, **`+27.7pp`!**). *Honest limit:* `Drop50` vs full-vision `TPU_8P_Pro_200M` is `37.7%`, so pairing with a warm GRU fallback remains valuable.
  - `8P` Grand FFA (`1,024`g): `15.4%` WR · `pl=4.226` · `+31.87`.
- **`TPU_8P_Pro_200M`** (`471,749 SPS`, `424.7s`, `A=8, B=512`, `ProPlaybookBot` league + anti-pin/pickup shaping) — **#1 8P crowd & 4P peak**:
  - Training eval peaks: **`8P=27.0%` (`pl=3.32` best at `upd=2700`)**, **`4P=55.5%`**, `2P_Pro=93.0%`, `sc=41.8%`.
  - `1,024`g All-Champion 8P Grand FFA (`seed=99001`): **#1 `18.1%` WR · `pl=4.003` · `+33.60`** (beats `JAX_8P_80M_old` `14.4%` by `+3.7pp` and `VecPPO_v2` `4.4%` by `4.1×`).
- **`TPU_8P_Pro_80M`** (`360,133 SPS`, `222.7s`, `A=8, B=256`, `ProPlaybookBot` league):
  - `1,024`g All-Champion 8P Grand FFA: **#2 `17.3%` WR · `pl=4.049` · `+33.33`**; `81.1%` vs `VecPPO_v2`; `91.7%` vs `ProPlaybookBot`.
- **23,040-Game 10-Champion Round-Robin Elo** ([`tpu_elo_10champ_23040g.json`](../experiments/colab_jax_8p_proleague/tpu_elo_10champ_23040g.json), `45` pairs × `512`, `17.43s` T4):
  - **#1 `Apex_Drop50_150M` `Elo=1542.1` (`72.4%` avg WR!)** · #2 `JAX_CTDE_100M` `1512.4` (`56.5%`) · #3 `JAX_8P_80M_old` `1509.0` (`54.9%`) · #4 `TPU_8P_Pro_80M` `1506.1` (`53.1%`) · #5 `MAPPO_s303` `1505.8` (`53.1%`) · #10 `VecPPO_v2` `1450.0` (`23.4%`).
- **Ultimate Showdown (`256`g/pair CUDA)** ([`ultimate_showdown.json`](../experiments/canonical_eval_latest/ultimate_showdown.json)):
  - **`TPU_Apex_Ens3` (`0.50 Apex_Drop50_150M + 0.30 TPU_8P_Pro_200M + 0.20 JAX_CTDE_100M`)** beats `OMEGA_v4_GRU` **`59.4%`** (`slow=3.75%`) & `VecPPO_v2` **`88.7%`** (`slow=3.57%`); `Apex_Drop50_150M` beats `OMEGA_v4_GRU` **`58.0%`** & wins 4P Ultimate Clash (**`31.6%` WR, `pl=2.297`, `+41.13`**; `TPU_Apex_Ens3` **`30.5%`, `pl=2.309`, `+42.11`**).
  - Under `Drop50`, `TPU_Apex_Ens3` falls to `18.0%` vs full-vision `OMEGA_v4_GRU` -> **`build_apex_safe_router()` (`Apex_SafeRouter_v3`)** now pairs clean `tpu_apex_ens` with warm **`best_omega_v4_mappo_gru.pt`** fallback!
- **`JAX_Arena25_Pro_64M` (`38-dim`, 5 weapons, 4 maps, `95,891 SPS` T4, `669.1s`)** ([`arena25_pro_64m_h2h.json`](../experiments/colab_jax_arena25_pro/arena25_pro_64m_h2h.json)) — **#1 multi-weapon 4-map champion**:
  - `512`g/map (`2,048` duels) vs `best_arena25_v2_mappo.pt`: **`65.1%` avg** (`open_ring 65.9%`, `corridors 66.5%`, `central_pillar 66.5%`, `gauntlet 61.6%`); **`89.5%`** vs `Guided+Lidar`; **`80.8%`** `Drop50` (`corridors 81.3%`, `central_pillar 83.8%`); `4P` mixed **`60.2%`** (`+10.2pp` over `A25v2`).
- **Latest PyTorch CUDA Canonical Eval (`256`g/pair)** ([`canonical_eval_latest.json`](../experiments/canonical_eval_latest/canonical_eval_latest.json)):
  - **`OMEGA_v4_GRU` verified #1 recurrent GRU:** **`60.4%`** vs `JAX_CTDE_100M`, **`56.8%`** vs `OMEGA_v3_GRU`, **`53.1%`** vs `MAPPO_Ens5`, **`79.7%`** vs `VecPPO_v2`, **`94.9%`** `Drop50`, `91.4%` vs `ProPlaybookBot`.
  - `8P Grand FFA`: `JAX_CTDE_8P_120M` `19.5%` (`pl=3.70`), `MAPPO_Ens5` `19.1%` (`pl=3.73`), `JAX_CTDE_100M` `19.1%` (`pl=3.76`), `OMEGA_v4_GRU` `10.9%`, `OMEGA_8P_GRU` `8.2%`, `VecPPO_v2` `3.9%`. *(Honest note: stateless GPU `ProPlaybookBot` had `62.06%` slow without `StuckRecoveryV2Wrapper`, confirming recovery is mandatory.)*

## 3. Model Hierarchy Snapshot (Canonical CPU Eval vs Internal T4)

### Canonical Locked-Test CPU Evals
- **`JAX_CTDE_100M`** ([`jax_ctde_league_100m_canonical_eval.json`](../experiments/jax_ctde_league_100m_canonical_eval.json), `#1` single MLP/4P/Arena 2.5D): `98.5%` rew / `99.0%` cbt vs `Guided+ARv2`, `78.0%` vs `VecPPO_v2` (`3.17%` slow), `66.0%` vs `MAPPO_8P`, `62.0%` vs `MAPPO_s202`, `59.0%` vs `OMEGA_v2_GRU`, `51.5%` vs `MAPPO_Ens4`, **`52.0%` 4P Finals (`pl=1.74`, `+41.49`, `425 E`)**, **`97.5%` on all 4 Arena 2.5D maps**.
- **`MAPPO_Ens5`** (`#1` canonical 8P crowd): **`21.25%` WR (`pl=3.69`, `+42.31`, `391 E`)**, `79.0%` vs `VecPPO_v2`, `65.5%` vs `OMEGA_v2_GRU`, `60.0%` vs `MAPPO_s202`, `97.0%` rew / `99.0%` cbt vs `Guided+ARv2`.
- **`Apex_SafeRouter_v2`** ([`apex_saferouter_v2_eval.json`](../experiments/apex_saferouter_v2_eval.json)): **`98.3% [95, 100]` cbt / `95.0% [90, 100]` rew @ `50%` drop** (`121–11` E, `4.45%` slow), `79.0%` vs `VecPPO_v2`, `70.0%` vs `Trinity_GRU`, `61.0%` vs `OMEGA_v2_GRU`, `30.0%` 4P Apex (`pl=2.27`, `+35.07`, `399 E`), `40`-frame CPU E2E `p50=27.33 ms / p95=41.73 ms`.
- **`OMEGA_v3_GRU`** ([`omega_v3_rtx3060_canonical_eval.json`](../experiments/omega_v3_rtx3060_canonical_eval.json)): **`61.0%`** vs `OMEGA_v2_GRU`, **`58.0%`** vs `MAPPO_Ens5`, `49.0%` rew / `52.5%` cbt (`314–304` E) vs `JAX_CTDE_100M`, `71.5%` vs `VecPPO_v2`, `93.3% [86.7, 98.3]` cbt @ `50%` drop, `89.4%` avg Arena 2.5D.
- **`OMEGA_v2_GRU`** ([`omega_v2_mappo_gru_canonical_eval.json`](../experiments/omega_v2_mappo_gru_canonical_eval.json)): **`97.5% [93.3, 100]` cbt / `95.8% [90.8, 100]` rew @ `50%` drop** (`105–15` E), `59.5%` vs `Trinity_GRU`, `52.0%` vs `MAPPO_8P`, `90.6%` avg Arena 2.5D.
- **`MAPPO_8P` / `MAPPO_Ens4`** ([`m17_mappo_8p_canonical_eval.json`](../experiments/m17_mappo_8p_canonical_eval.json)): `MAPPO_8P` `17.5%` 8P Apex (`47.0%` 4P), `MAPPO_Ens4` `80.0%` vs `VecPPO_v2`, `12.5%` WR / `pl=3.90` / `+42.02` 8P.
- **`M23 v2` (`Qwen2.5-3B-Instruct` LoRA SFT→GRPO)** ([`m23_v2_summary.json`](../experiments/kaggle_m23_v2_continuous_lora/m23_v2/m23_v2_summary.json), `16` unseen continuous scenarios): `pre_sft` `0.0%` (`-1.176`) → `L06_TinyMLP` `25.0%` (`-0.480`, regret `0.282`) → `after_sft` **`50.0%` (`-0.314`, regret `0.116`, `+0.023` over best fixed `TRINITY_GRU`, `100%` valid JSON, `p50=2,100.6 ms`)**; GRPO r1–r2 stayed flat vs SFT.

### Internal Kaggle T4 Evals (Canonical CPU Eval Pending)
- **`OMEGA_v4_GRU`** (`best_omega_v4_mappo_gru.pt`, `16M` steps, `3,363.6s`): best **`score=0.7250`** (upd=80; final `0.7172`), **`2P_JAX100=64.8%`**, **`2P_M202=72.7%`**, **`2P_Drop50=93.0%`**, `2P_Guided=91.4%` (`95.3%` final), `2P_Vec=71.1%` (`77.3%` final), `4P=36.7%` (`43.0%` final).
- **`JAX_CTDE_8P` (`240-dim` critic)**: `80M` (`1,983.6s`, `40,307 SPS`): **`8P=25.8% (pl=3.62)`**, **`4P=54.3%`**, `2P_M202=60.9%`, `2P_Vec=82.0%`; `120M` (`2,957.8s`, `40,174 SPS`): `8P=24.2% (pl=3.60)`, `4P=52.0%`, `2P_M202=60.6%`, `2P_Vec=76.2%`.
- **`OMEGA_8P_GRU_CTDE`** (`16M`, `240-dim` critic, `8,057.4s`): `8P` lifted `11.7% (pl=4.61) →` **`21.1% (pl=4.18)`** (`+9.4pp`), `4P=30.5%`, `2P_Vec=68.8%`, `2P_M202=57.0%`, `2P_JAX100=50.8%`, `Drop50=85.9%` (`89.8%` final). MLP CTDE (`24.2–25.8%`, `pl=3.60–3.62`) still leads 8P.
- **`Arena25 v1–v3` (`38-dim` multi-weapon):** `v1` MAPPO (`avg_2p=86.7%`, `4p=46.9%`, `score=0.6879`); `v2` MAPPO (`gauntlet=82.8%`, `avg_2p=84.4%`, `score=0.6867`); **`v3` GRU** (`Drop50 corridors=81.2%`, `4p=45.3%`, `min_map=75.0%`, **`score=0.7006`**).

## 3. 1,080-Game Locked-Test Round-Robin Elo Championship (Legacy Pre-MAPPO Baseline)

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

## 4. Expert Model Leaderboard Coverage (`M00..M24`)

- **DONE / MEASURED:** `M00` Random (`982.6`), `M01` Expert+ARv2 (`1301.6`), `M02` Guided+ARv2 (`1238.6`), `M03` AlphaV3+Rec, `M04` PPO-MLP (`VecPPO_v2` `1857.0`), **`M05` Recurrent GRU PPO (`best_gru_8p.pt`, `best_omega_v2/v3/v4_mappo_gru.pt`, `best_arena25_v3_gru.pt`, `best_omega_8p_gru_ctde.pt`)**, `M06` Dueling DDQN (`52%/6%` 500K screen — eliminated), `M09` BC/DAgger (`DAggerR2` `1296.3`), `M10` Distilled GRU (`38%` vs MLP), `M12/M13` Native 3D Pixel CNN `v2` (`0.6090` F1) & `v3` (`70.6%` acc), **`YOLO11s` v3 (`71.04%` mAP@50-95, `25.7 ms` p50 CPU)**, `M15/M16` BC + League PPO (`VecPPO_v2`, `FFA_v2`, `8P_raw`, `Duel_Polish`, `League_GRU`), **`M17` CTDE `MAPPO` (`s101/s202/s303`, `MAPPO_8P`, `JAX_CTDE_100M`, `JAX_CTDE_8P_80M/120M`, `Arena25 v1–v3`)**, **`M18/M19` World Models V1–V3 + RSSM (Phase 7 closed honestly)**, `M21` Evo-DAgger (`43%` — rejected), **`M22` Zero-Shot `Qwen2.5-VL-3B` (cannot replace YOLO)**, **`M23` Live Zero-Mock Qwen `1.5B/3B/7B-4bit` + `M23 v2` `Qwen2.5-3B` LoRA SFT→GRPO (`50.0%` unseen oracle acc, `+0.023` over best fixed)**, `M24` `MAPPO_Ens5`, `Apex_SafeRouter_v2` (`98.3%` cbt @ `50%` drop), `Robust_GRU`, `OcclusionAwareRouterPolicy`.
- **BLOCKED / PENDING:** `M09–M11` verified human-keystroke BC (awaiting Xorg `record_human_session.py` sessions), 6-class manual vision annotation seed (`artifacts/annotation_seed_v1/`: `196` train / `77` locked val across `39` videos), HUD reader (`perception/hud.py`, awaiting `artifacts/hud_samples/`), canonical CPU evals for `OMEGA_v4_GRU`, `OMEGA_8P_GRU_CTDE`, `JAX_CTDE_8P_80M/120M`, `Arena25 v1–v3`, and Godot 3D rendered arena (Phase 5; `arena_v25.py` 2.5D done).

## 5. Infrastructure, Active Blockers & Unblock Checklist

- **Actions/contracts:** Fixed `legacy-ppo-v0` vs `kart-v1` across all 18 actions (`environments/contracts.py`); `40 passed, 1 skipped` on last full suite run.
- **Local recorder & Wayland blocker:** `.venv` (CPython `3.12.3 --system-site-packages` with `mss`, `pynput`, `cv2`, `numpy`, `PIL`) verified. **GNOME Wayland session returns blank frames (`mean_px=0.00, std_px=0.00`) under `mss`.** Added `--check-capture` and frame-0 blank-frame abort guard to [`scripts/record_human_session.py`](../scripts/record_human_session.py); `ubuntu-xorg.desktop` is available at login.
- **Annotation seed & HUD staging:** [`scripts/build_annotation_seed.py`](../scripts/build_annotation_seed.py) generated ignored `artifacts/annotation_seed_v1/` (`196` train / `77` locked val frames, video-disjoint, 7 classes: `ego_kart`, `enemy_kart`, `pickup`, `projectile`, `mine`, `wall_obstacle`, `explosion`) and created `artifacts/hud_samples/`.
- **Compute status:** First RTX 3060 host had `fan.speed = 0%` at `86°C` — kept idle until physically inspected. **Kaggle T4 (`nahiwin`):** `kart-9000-canonical-eval-latest-gpu` (already superseded by Colab T4 CUDA run) and `kart-9000-omega-v5-proleague-gpu` remain **`QUEUED`**; `champions-v1/v2` + `tpu-champions-v3` backed up. **Colab sessions:** `0` active (all stopped cleanly after `TPU v5e` + `T4` suites). Native pixel models remain at `~0.60–0.61` macro-F1 pseudo-label ceiling until verified human recordings/full-res frames arrive.
