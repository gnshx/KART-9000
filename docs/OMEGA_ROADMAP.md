# KART-9000 OMEGA research roadmap

**Status — proposed 12-week research plan.** Source review based on [aa87d36](https://github.com/gnshx/KART-9000/tree/aa87d36). Timelines, hardware assignments, budgets and acceptance targets are estimates. No live job status is implied.

## Research question

Which combination of human demonstrations, gameplay video, simulation, reinforcement learning and planning wins most consistently on unfamiliar maps against unfamiliar opponents under a real-time control budget?

Start with a video-pretrained encoder, human behavioral cloning (BC), recurrent PPO, league self-play, randomized physics and recovery. Test each component separately. Add predictive planning and strategic agents only when their gains justify the cost.

```mermaid
flowchart TD
  Video[Permitted gameplay videos] --> Encoder[Visual encoder]
  Human[Timestamped human controls] --> BC[Imitation policy]
  Encoder --> BC
  BC --> PPO[Recurrent PPO]
  Arena[2D and 3D simulation] --> PPO
  PPO --> League[Self-play league]
  League --> Teacher[Teacher ensemble]
  Planner[World model and tactical skills] --> Teacher
  Teacher --> Student[Distilled visual policy]
  Screen[Recorded or authorized screen] --> Tracking[Tracking and HUD]
  Tracking --> Student
  Student --> Control[Recovery and controls]
  Control --> Review[Failure review]
  Review --> Human
```

## First checkpoint — make comparisons trustworthy

- [ ] Reconcile the [standalone trainer](../scripts/train_ppo_10m_rtx3060.py) and [main simulator](../environments/simulator_2d/env.py). The trainer decodes throttle first and the simulator encodes steering first. Action 14 yields steer 1, throttle 2 in training and steer 2, throttle 1 in the main simulator. Both have fire off. Preserve legacy weights and translate through named controls. Test all 18 actions in both directions and verify resulting motion and firing.
- [ ] Version observation order, units, normalization, missing values, action mapping, reward and termination rules. Audit the trainer's 16 features against deployment inputs. Matching dimensions alone cannot guarantee compatibility.
- [ ] Load the 10M checkpoint if available. Record its identifier and evaluate it both in its training arena and through the validated adapter. Preserve separate rankings for privileged state and screen-only policies.
- [ ] Give all agents a common reset, observe, act, update, save and load interface. Freeze evaluation policies. Record seeds, opponents, map, spawn, controls, recovery interventions, outcomes and latency.
- [ ] Reproduce the [recovery tournament](../scripts/eval_recovery_tournament.py) with recovery enabled and disabled on both sides. Keep the [screen heuristic](../scripts/run_screen_agent.py) as the screen baseline.
- [ ] Build the vectorized runner, recurrent PPO, demonstration recorder and experiment registry before committing to large training runs.

Historical reports give AlphaV3 with recovery 20/20 wins against unwrapped AlphaV3 and 19/20 against ExpertBot. GuidedTactic with recovery reportedly won 17/30 four-player matches. The reported detector score was 98.24% mAP@50 on Roboflow v5. Reproduce these measurements and evaluate unseen footage separately. Peak PPO training reward cannot establish a tournament ranking.

## Benchmark and promotion rules

| Suite | Scenarios | Main measurements |
|---|---|---|
| B1 Navigation | Corners, walls, blocked routes, respawns | Progress, collisions, stuck time, recovery |
| B2 Combat | Moving targets, dodging, weapon timing | Accuracy, damage, eliminations and deaths per minute |
| B3 Duel | Frozen bots and previous champions | Paired win rate, draws, matchup matrix, Elo |
| B4 Free-for-all | Four and eight players | Win rate, mean placement, survival, pickup efficiency |
| B5 Transfer | Held-out maps, physics, latency, occlusion, authorized play | Performance retention, interventions, screen latency |

Use identical scenario seeds and rotate spawn positions. Freeze train, validation and final test pools before tuning. Run 20 smoke matches, 100 matched screening scenarios, 500 for selection and at least 1,000 for championship evaluation. Use at least three independent training seeds for finalists. Report per-seed scores and paired 95% bootstrap intervals clustered by scenario. Report ties, timeouts and crashes explicitly.

Compare equal environment steps and equal wall time separately. Log steps/s, training hours, peak VRAM, CPU/GPU utilization and capture-to-control p50/p95/p99. Promote a challenger when its paired win-rate improvement over the frozen incumbent has a positive lower confidence bound and it meets latency and transfer requirements. If inconclusive, keep the incumbent. Preserve the final test pool for a single locked comparison.

## Candidate registry

| IDs | Candidates in ID order | Experiment |
|---|---|---|
| M00–M03 | Random, ExpertBot, GuidedTactic + recovery, AlphaV3 + recovery | Establish controls |
| M04–M08 | PPO-MLP, recurrent PPO, dueling Double DQN, Rainbow DQN, discrete SAC | Compare on-policy and replay-based learning |
| M09–M11 | BC-MLP, BC-GRU, BC-Transformer | Measure the value of action history |
| M12–M14 | Video pretraining, inverse dynamics + BC, GAIL | Measure gains from unlabeled video and imitation |
| M15–M17 | BC + PPO, league PPO, MAPPO | Test initialization, opponent diversity and centralized training |
| M18–M21 | Dreamer-style agent, MPC + RL, AlphaZero-style search, evolutionary agent | Compare prediction, search and population methods |
| M22–M24 | Vision-language agent, LLM + skills, OMEGA | Measure the value of tactical reasoning and combination |

First tournament — ExpertBot, GuidedTactic and AlphaV3 with matched recovery, legacy PPO if compatible, unified PPO, recurrent PPO, BC-GRU, BC + PPO, league PPO and BC + recurrent league PPO. Screen other families at small budgets before scaling.

## Weeks 1–2 — correctness, throughput and memory

Complete the first checkpoint. Compare synchronous, multiprocessing and NumPy-batched arenas with a fixed 2,048 transitions per update.

| Environments | 1 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| Steps per environment | 2048 | 512 | 256 | 128 | 64 | 32 |

Profile simulation, host/device transfers, inference and optimization separately. Seed each arena independently. Verify one-environment parity, asynchronous resets, per-arena advantage estimates and timeout bootstrapping. Preserve contiguous recurrent sequences and reset memory on episode boundaries. Shorter rollout horizons can affect returns, so compare learning curves alongside speed.

Proposed starting configuration for the unified runner

```yaml
algorithm: recurrent_ppo
num_envs: 16
rollout_steps: 128
hidden_sizes: [256, 256]
memory: GRU
memory_size: 128
action_dim: 18
learning_rate: 0.0003
gamma: 0.99
gae_lambda: 0.95
clip_range: 0.2
entropy_coef: 0.01
value_coef: 0.5
max_grad_norm: 0.5
batch_size: 256
epochs: 4
eval_interval_steps: 100000
eval_matches: 100
```

Budget steps per candidate at 50K for debugging, 500K for screening, 1M for comparison, 10M for competitive runs, 50M for league training and 100M+ only for proven contenders. The reported 440 seconds per million lightweight steps implies about 12.2 hours for 100M at constant speed. Reprofile each multiplayer, recurrent and visual configuration.

## Weeks 3–4 — human and video learning

1. Capture only the authorized game window and relevant WASD/Space transitions while recording is enabled. Use one monotonic clock for frames and key events. Save gameplay.mp4, actions.parquet, events.jsonl, metadata.json and calibration.json under an ignored session directory. Include frame ID, timestamp, held controls, map, session, resolution and dropped-frame flags.
2. Start with two hours at 30 FPS, about 216,000 frames. Cover cornering, drifting, escaping walls, dodging, close and ranged combat, pickups, low health and multiple opponents. Expand toward 5–10 hours based on failures. Split entire sessions before extracting clips.
3. Validate reaction offsets from 0 to 250 ms in 50 ms increments. Compare BC-MLP, GRU and Transformer using per-control precision/recall and closed-loop games. Collect human corrections on failure states using a DAgger-style loop.
4. Audit the reported 39 videos, 9,737 frames and 13,950 auto-labels (4,344 boxes and 9,606 karts). Use permitted sources, retain provenance and isolate entire videos and maps across splits. Re-extract contiguous clips for motion learning. Hold out manually reviewed labels.
5. Compare frozen ResNet-18, MobileNetV3, DINOv2-small and small ViT features with lightweight temporal heads. Test VideoMAE-style pretraining, future embedding prediction, object correspondence and collision risk. Train value heads on reviewed outcomes.
6. Train an inverse dynamics model on verified frame transitions and actions. Calibrate confidence per control on unseen human sessions. Exclude cuts, respawns and ambiguous transitions. Use future frames only for offline labeling. Keep inferred labels separate and down-weight them.

Run Y01 human-only, Y02 human + video encoder, Y03 human + confident inferred labels, Y04 human + simulator demonstrations and Y05 combined. Retain pseudo-labels only if held-out action prediction and gameplay both improve.

## Week 5 — perception and world state

- Compare YOLOv8n/s, YOLO11n/s and an RT-DETR variant on the same manually labeled videos. Measure small-projectile recall, false positives, track identity switches and latency. Label ego, enemies, pickups, obstacles, walls, ramps, mines, projectiles and explosions.
- Replace center-only exclusion with lower-screen position, size, appearance and track continuity. Include centered enemies and overlapping karts in regression tests.
- Compare box area, calibrated height and ground contact, monocular depth, optical flow and learned fusion. Use engine ground truth for calibration. Evaluate near/medium/far and time to collision on real clips before claiming metric distance.
- Segment drivable space and estimate left, forward and right clearance. Compare template matching and classifiers on weapon, ammo, health, cooldown and respawn regions. Use OCR for numeric scores, timers and placement where visible.
- Feed recurrent memory with ego state, track ID, bearing, relative velocity, distance, confidence, age and missing-data masks. Test dropped detections and stale HUD readings in offline playback.

## Week 6 — original simulation and curriculum

Keep a fast 2D arena, add a physics-rich intermediate arena and build an original Godot 4 environment with headless and rendered modes. Share the action contract, scenario generator and Python bridge. Test acceleration, braking, traction, drift, steering at speed, knockback, collisions, respawns and temporary invulnerability.

Progress from navigation to stationary targets, moving targets, weapon collection, duels, 2v2 and four/eight-player free-for-all. Model rockets, grenades, mines, rapid fire, area damage, shields and cooldowns separately. Include open areas, corridors, tight turns, alternate routes, obstacle fields and procedural layouts. Validate each mechanic with deterministic scenarios before adding it to training.

## Week 7 — league and self-play

Start with 30% recent snapshots, 20% historical champions, 15% expert bots, 15% specialists, 10% exploiters and 10% randomized opponents. Include aggressive, defensive, evasive, pickup-focused and human-imitation policies. Save frozen snapshots, identify difficult matchups, train exploiters and maintain historical replay to detect forgetting.

Compare fixed bots, latest-self play, historical league, BC warm starts, MAPPO, search and population-based training. Keep pairwise results alongside ratings to reveal strategy cycles. Reserve opponents outside the training pool for promotion.

## Week 8 — rendered training and transfer

Export synchronized RGB, depth, segmentation, track IDs, velocity, true state, controls and future state from the 3D engine. Train a privileged teacher and a screen-only student. Randomize lighting, shadows, textures, vehicle appearance, camera height, field of view, shake, acceleration, steering, projectile speed, latency, frame rate, detector noise and occlusions. Keep unseen combinations for B5.

Validate offline replay first, then shadow decisions without input injection, then authorized private matches using the [live adapter](../scripts/run_live_screen_bot.py). Compare with the original heuristic in each setting. Keep dry-run as the default.

## Week 9 — predictive planning

Compare analytical dynamics, MLP next-state prediction, recurrent GRU dynamics, a recurrent state-space model and Dreamer-style imagined rollouts. Begin with structured observations. Predict ego and enemy positions, collision, damage, pickup availability, reward and termination. Measure multistep error and uncertainty by horizon.

Use model predictive control (MPC) to compare accelerate, turn, brake, shoot and disengage sequences. Cap planning time and fall back to the recurrent policy when uncertain. Measure paired win-rate gain and tail latency before adding visual world models.

## Week 10 — live strategic reasoning

Test L01 rules, L02 direct LLM controls, L03 hierarchical skills, L04 episodic memory, L05 predicted futures, L06 distilled tactical network and L07 screenshot-based vision-language reasoning. Use the existing [vLLM probe](../scripts/probe_vllm_understanding.py) as a starting point. Record model revision, quantization, context length, serving configuration and GPU memory. Separate mock and live results.

Screen Qwen2.5 Instruct 1.5B, 3B and quantized 7B, Qwen2.5-VL 3B and a small tactical transformer as capacity allows. Have the planner return objective, target ID, skill, preferred distance, expiry and confidence. Validate outputs, discard late responses and continue local control during inference. Measure invalid or stale responses, latency, tactical accuracy and match outcomes.

| Proposed loop | Frequency |
|---|---:|
| Perception and tracking | 30–60 Hz |
| Driving and combat | 20–30 Hz |
| Predictive planning | 5–10 Hz |
| Tactical selection | 1–5 Hz |
| LLM strategy | 0.2–1 Hz |

## Week 11 — OMEGA integration

Run cumulative experiments O01 PPO, O02 memory, O03 human BC initialization, O04 video pretraining, O05 league, O06 randomization, O07 recovery, O08 planning, O09 tactical reasoning and O10 distillation. Repeat with each component removed from the full model to measure interactions.

Use the strongest teachers to label difficult states. Train a compact recurrent student with only pixels, HUD and past observations available at deployment. Compare student, teacher and best single policy under matched latency budgets. Inspect failure clips and feed corrections into the next training cycle.

## Week 12 — championship and release criteria

| Proposed target | Threshold |
|---|---:|
| Duel against frozen ExpertBot | ≥95% wins |
| Duel against strongest frozen baseline | ≥60% wins |
| Four-player / eight-player FFA | ≥50% / ≥30% wins |
| Stuck time / recovery success | <2% / ≥95% |
| End-to-end p95 latency | ≤50 ms |
| Unseen-map retention relative to familiar-map win rate | ≥85% |
| Stability | 2 hours without failure |
| Authorized private play | Paired improvement over screen heuristic |

Publish the matchup matrix, per-map results, uncertainty, failure cases, latency profile and a recommendation for the best deployable model. Report simulator and real-game evidence separately. Extend engine and world-model milestones if validation takes longer.

## Compute and reproducibility

Use the CSE desktop for development, orchestration, CPU simulation, evaluation, gameplay recording and authorized testing. Reach the RTX 3060 12 GB workstation through CSE for PPO, BC, perception, video learning, compact dynamics and inference benchmarks. Check active jobs and memory before scheduling training or vLLM. Keep SSH addresses and credentials outside the repository.

Suggested effort split is 30% RL and league, 20% imitation and video, 20% perception, 15% simulation, 10% world models and 5% LLM/VLM experiments.

Extend existing agents, environments and training modules. Group new work under perception, data recording, evaluation and versioned configs. Keep raw videos, weights, downloads and outputs in ignored `artifacts/`. Track summaries under `experiments/` with commit, command, config, dataset split IDs, artifact identifiers, checkpoint, seeds, opponent pool, hardware, wall time, steps, metrics, uncertainty and promotion decision. Verify published commits and a clean synchronized checkout at each checkpoint.
