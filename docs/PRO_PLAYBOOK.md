# KART-9000 Pro Playbook (Living Interview Spec)

Source: Direct scenario interview with the project owner (pro Smash Karts player) + inspection of channel gameplay frames (`160x96`).
Scope locked in Round 1: **Nail box collection, attacking enemies, dodging, and escaping danger FIRST; add weapon-specific mechanics later.**

## Confirmed Rules

### Round 1 — Movement, Firing & Box Priority
- **Throttle & movement:** Always hold forward and swerve/turn hard to dodge or circle enemies (do not coast/stop mid-fight).
- **Default firing rule:** Fire as soon as an enemy is roughly in front, including medium/far range *(wider than `ExpertBot`'s `opp_dist < 0.60, steer == 1` and wider than `perception/screen_to_state.py`'s `enemy_dist_scale=0.60` cutoff)*.
- **Box vs fight priority:** Grab the surprise box first when unarmed or near a box, unless an enemy is right in front / 1-shot.
- **Scope:** Prioritize core loop (**collect boxes + attack enemies + survive/escape**); weapon-specific usage comes in a later pass.

### Round 2 — Danger, Survival & Recovery
- **Nose-first wall/obstacle hit:** Reverse briefly (`0.3–0.6s`) + turn hard toward open space, then floor forward (matches `StuckRecoveryV2Wrapper`).
- **Unarmed & chased:** Zig-zag / hard S-turns while heading toward the nearest box or corner cover.
- **Low HP (1 hit left):** Keep attacking/grabbing boxes aggressively rather than hiding passively until respawn.
- **Incoming enemy fire ahead:** Turn sharply sideways (~90°) away from the line of fire while keeping forward speed.

### Round 3 — Visual Channel Frames (`grill_round3.md`)
- **Scene 2 (Smash Island, unarmed, box ahead, 2 enemies right):** Drive straight for the box, ignoring enemies ahead-right.
- **Scene 4 (Orange arena, armed, enemy close behind-right + enemy & box ahead):** Drive forward and fire at the enemy ahead (do not stop to chase behind).
- **Scene 5 (SkyArena / ShowDown, corner pillar trap):** Reverse + turn hard left away from pillar into open road.
- **Scene 6 (Graveyard, close brawl + explosion right, box far left):** Push forward out of the tight choke toward open space & far box.

### Round 4 — FFA Strategy, Targeting & Mistakes
- **Target selection (4P/8P FFA):** Target whoever has a clear line in front; don't waste time turning around for enemies behind.
- **Crowd positioning (8P FFA):** Favor outer edge / safer lanes and third-party fighting opponents instead of diving into 3+ armed enemies.
- **#1 bot/beginner mistake:** Getting stuck driving in circles / scraping walls instead of reversing cleanly.
- **Unarmed rule:** Prioritize grabbing a box over charging armed enemies empty-handed.

> **Honest verification note:** In Rounds 2–4, every response selected Option 1. Before promoting any playbook rule into reward shaping or live defaults, we validate each rule experimentally in locked-seed simulator matchups (see `agents/baseline/pro_playbook_bot.py` benchmarks).

## Visual HUD Landmarks Observed From Channel Frames
- **Respawn screen (`3/2/1` countdown):** Detect dead/respawn state so policies stop spamming controls or corrupting recurrent state.
- **Top-center:** Heart + white HP bar, clock + match timer.
- **Top-left:** Leaderboard (player row highlighted orange).
- **Right side:** Blue circular weapon button (empty = unarmed, colored icon = armed).
- **Mobile UI note:** Left/right steer arrows + pedals + right weapon circle (no WASD).

## Verified Pure-NumPy Benchmark (`ProPlaybookBot`)

Implementation: [`agents/baseline/pro_playbook_bot.py`](../agents/baseline/pro_playbook_bot.py) (`4/4` unit tests passing in [`tests/test_pro_playbook_bot.py`](../tests/test_pro_playbook_bot.py), elapsed `11.86s` CPU).

### 2D Canonical Duels (`100` spawn-swapped games each, `seeds 91000..91049`, `600` steps)
| Matchup | Reward WR | Combat WR | Elims | Pickups |
| --- | --- | --- | --- | --- |
| `ProPlaybookBot` vs `ExpertBot` | **`75.0%`** | `50.3%` | `80–79` | `553–546` |
| `ProPlaybookBot` vs `ExpertBot+ARv2` | **`65.0%`** | **`71.4%`** | **`90–36`** | **`600–452`** |
| `ProPlaybookBot` vs `AggressiveBot` | **`94.0%`** | `67.2%` | `78–38` | `516–97` |
| `ProPlaybookBot` vs `CollectorBot` | **`95.0%`** | `100.0%` | `58–0` | `582–709` |
| `ProPlaybookBot` vs `ProPlaybook_NoRec` | **`80.0%`** | `45.4%` | `59–71` | `578–673` |

*(Honest note: `StuckRecoveryV2Wrapper` added `+30pp` reward WR by eliminating wall pinning, though raw `ProPlaybook_NoRec` got slightly more eliminations `71 vs 59`.)*

### Arena 2.5D vs `ExpertBot+ARv2` (`60` spawn-swapped games/map, `seeds 92000..92029`)
| Map | Reward WR | Combat WR | Elims | Pickups |
| --- | --- | --- | --- | --- |
| `open_ring` | **`80.0%`** | `70.8%` | `51–21` | `428–200` |
| `corridors` | **`51.7%`** | `50.6%` | `44–43` | `307–295` |
| `central_pillar` | **`68.3%`** | `72.1%` | `44–17` | `406–314` |
| `gauntlet` | **`75.0%`** | `67.6%` | `23–11` | `375–178` |

### 4P FFA (`80` games, rotated slots, `seeds 93000..93079`, `600` steps)
| Bot | Win Rate | Avg Reward | Elims | Pickups |
| --- | --- | --- | --- | --- |
| **`ProPlaybookBot`** | **`58.8%`** | **`+12.23`** | **`98`** | `395` |
| `ExpertBot+ARv2` | `27.5%` | `+2.21` | `47` | `332` |
| `AggressiveBot` | `11.3%` | `-14.72` | `43` | `109` |
| `CollectorBot` | `2.5%` | `-24.78` | `0` | `529` |

`ProPlaybookBot` is now the strongest unprivileged scripted baseline in the repo (more than **2×** `ExpertBot+ARv2`'s 4P FFA win rate and elims), ready to enter future Kaggle T4 league pools.
