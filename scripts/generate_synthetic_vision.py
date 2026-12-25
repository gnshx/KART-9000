from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.baseline.bots import ExpertBot, RandomBot
from environments.simulator_2d import KartEnvironment

CLASS_NAMES = {
    0: "kart",
    1: "obstacle",
    2: "pickup",
    3: "projectile",
}


def _yolo_box(
    x: float,
    y: float,
    radius: float,
    arena_w: float,
    arena_h: float,
) -> Tuple[float, float, float, float]:
    """Convert world circle (x, y, r) into clamped normalized YOLO (cx, cy, w, h)."""
    x0 = max(0.0, min(arena_w, x - radius))
    y0 = max(0.0, min(arena_h, y - radius))
    x1 = max(0.0, min(arena_w, x + radius))
    y1 = max(0.0, min(arena_h, y + radius))
    w = max(0.0, (x1 - x0) / arena_w)
    h = max(0.0, (y1 - y0) / arena_h)
    cx = (x0 + x1) * 0.5 / arena_w
    cy = (y0 + y1) * 0.5 / arena_h
    return cx, cy, w, h


def generate_dataset(
    out_dir: Path,
    num_frames: int = 500,
    seed: int = 42,
    episode_max_steps: int = 125,
) -> Dict[str, object]:
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"

    class_counts: Dict[str, int] = {name: 0 for name in CLASS_NAMES.values()}
    total_boxes = 0

    env = KartEnvironment(num_agents=4, max_steps=episode_max_steps, seed=seed)
    obs = env.reset(seed=seed)
    episode = 0
    bots = {
        0: ExpertBot(seed=seed * 10 + 0),
        1: ExpertBot(seed=seed * 10 + 1),
        2: RandomBot(seed=seed * 10 + 2),
        3: RandomBot(seed=seed * 10 + 3),
    }

    with meta_path.open("w", encoding="utf-8") as mf:
        for frame_idx in range(num_frames):
            actions = {aid: bot.act(obs[aid]) for aid, bot in bots.items()}
            obs, _, dones, _ = env.step(actions)

            lines: List[str] = []
            frame_counts = {name: 0 for name in CLASS_NAMES.values()}

            # 0: kart
            for k in env.karts:
                if not k.alive:
                    continue
                cx, cy, w, h = _yolo_box(k.x, k.y, env.kart_radius, env.arena_width, env.arena_height)
                lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                frame_counts["kart"] += 1

            # 1: obstacle
            for o in env.obstacles:
                cx, cy, w, h = _yolo_box(o.x, o.y, o.radius, env.arena_width, env.arena_height)
                lines.append(f"1 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                frame_counts["obstacle"] += 1

            # 2: pickup
            for p in env.pickups:
                if not p.active:
                    continue
                cx, cy, w, h = _yolo_box(p.x, p.y, p.radius, env.arena_width, env.arena_height)
                lines.append(f"2 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                frame_counts["pickup"] += 1

            # 3: projectile
            for pr in env.projectiles:
                cx, cy, w, h = _yolo_box(pr.x, pr.y, pr.radius, env.arena_width, env.arena_height)
                lines.append(f"3 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                frame_counts["projectile"] += 1

            label_path = labels_dir / f"frame_{frame_idx:06d}.txt"
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            for name, count in frame_counts.items():
                class_counts[name] += count
                total_boxes += count

            meta = {
                "frame_id": frame_idx,
                "episode": episode,
                "step": env.step_count,
                "label_file": f"labels/frame_{frame_idx:06d}.txt",
                "num_boxes": len(lines),
                "counts": frame_counts,
            }
            mf.write(json.dumps(meta) + "\n")

            if dones[0]:
                episode += 1
                ep_seed = seed + episode
                obs = env.reset(seed=ep_seed)
                bots = {
                    0: ExpertBot(seed=ep_seed * 10 + 0),
                    1: ExpertBot(seed=ep_seed * 10 + 1),
                    2: RandomBot(seed=ep_seed * 10 + 2),
                    3: RandomBot(seed=ep_seed * 10 + 3),
                }

    # Minimal YOLO dataset yaml
    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {out_dir}\n"
        "train: labels\n"
        "val: labels\n"
        "names:\n"
        "  0: kart\n"
        "  1: obstacle\n"
        "  2: pickup\n"
        "  3: projectile\n",
        encoding="utf-8",
    )

    summary = {
        "out_dir": str(out_dir),
        "num_frames": num_frames,
        "episodes": episode + 1,
        "total_boxes": total_boxes,
        "class_counts": class_counts,
        "metadata_file": str(meta_path),
        "dataset_yaml": str(yaml_path),
        "images_rendered": False,
        "note": "labels + metadata only (lightweight starter dataset)",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    out_dir = ROOT / "datasets" / "synthetic_vision"
    summary = generate_dataset(out_dir=out_dir, num_frames=500, seed=42)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
