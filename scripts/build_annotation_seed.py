"""Build a video-split annotation seed kit from extracted Smash Karts frames.

Samples sharp, non-trivial frames evenly across each source video directory under
`datasets/human_gameplay/action_frames/`, keeps source videos strictly disjoint
between `train/` and locked `val/`, and writes YOLO-ready `classes.txt`,
`manifest.json`, and `README.md` under `artifacts/annotation_seed_v1/`.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

CLASSES = [
    "ego_kart",
    "enemy_kart",
    "pickup",
    "projectile",
    "mine",
    "wall_obstacle",
    "explosion",
]


def _frame_score(path: Path) -> tuple[bool, float]:
    img = cv2.imread(str(path))
    if img is None:
        return False, 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    std = float(gray.std())
    if std < 18.0:
        return False, 0.0
    # Slight preference for crisp action frames over motion blur / fades.
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return True, lap_var


def _pick_from_video(video_dir: Path, k: int) -> list[Path]:
    files = sorted(list(video_dir.glob("*.jpg")) + list(video_dir.glob("*.png")))
    if not files:
        return []
    # Divide video timeline into k equal bins and choose sharpest frame in each bin.
    bins = np.array_split(np.arange(len(files)), min(k, len(files)))
    picked: list[Path] = []
    for idxs in bins:
        candidates = [files[int(i)] for i in idxs]
        # Sample up to 8 evenly spaced candidates per bin for speed.
        if len(candidates) > 8:
            sub = np.linspace(0, len(candidates) - 1, 8, dtype=int)
            candidates = [candidates[int(s)] for s in sub]
        best_path: Path | None = None
        best_score = -1.0
        for p in candidates:
            ok, score = _frame_score(p)
            if ok and score > best_score:
                best_score = score
                best_path = p
        if best_path is not None:
            picked.append(best_path)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Build video-split YOLO annotation seed kit")
    parser.add_argument("--src", type=Path, default=Path("datasets/human_gameplay/action_frames"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/annotation_seed_v1"))
    parser.add_argument("--train-per-video", type=int, default=7)
    parser.add_argument("--val-per-video", type=int, default=7)
    parser.add_argument("--val-videos", type=int, default=11)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    video_dirs = sorted(d for d in args.src.iterdir() if d.is_dir())
    if not video_dirs:
        raise SystemExit(f"No video directories found under {args.src}")

    rng = random.Random(args.seed)
    shuffled = list(video_dirs)
    rng.shuffle(shuffled)
    val_set = {d.name for d in shuffled[: min(args.val_videos, max(1, len(shuffled) // 3))]}

    for split in ("train", "val"):
        (args.out / split / "images").mkdir(parents=True, exist_ok=True)
        (args.out / split / "labels").mkdir(parents=True, exist_ok=True)

    manifest = {"seed": args.seed, "classes": CLASSES, "splits": {"train": [], "val": []}, "videos": {"train": [], "val": []}}

    for vdir in video_dirs:
        split = "val" if vdir.name in val_set else "train"
        k = args.val_per_video if split == "val" else args.train_per_video
        picked = _pick_from_video(vdir, k)
        if not picked:
            continue
        manifest["videos"][split].append(vdir.name)
        for p in picked:
            dst_name = f"{vdir.name}__{p.name}"
            dst_img = args.out / split / "images" / dst_name
            shutil.copy2(p, dst_img)
            manifest["splits"][split].append(
                {
                    "video_id": vdir.name,
                    "source": str(p),
                    "image": f"{split}/images/{dst_name}",
                    "label": f"{split}/labels/{Path(dst_name).stem}.txt",
                }
            )

    (args.out / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    readme = f"""# KART-9000 Annotation Seed v1

Video-disjoint seed set sampled from `{args.src}` (no source video appears in both splits).

- `train/images/`: {len(manifest['splits']['train'])} frames from {len(manifest['videos']['train'])} videos
- `val/images/`: {len(manifest['splits']['val'])} frames from {len(manifest['videos']['val'])} **LOCKED** videos (never train on these)
- Classes (`classes.txt`): {', '.join(f'{i}:{c}' for i, c in enumerate(CLASSES))}

## Quick Import
- **Label Studio:** Create Object Detection project with labels from `classes.txt`, upload `train/images/` (and `val/images/` separately), export **YOLO**.
- **CVAT / Roboflow:** Upload `train/images/` and `val/images/` preserving splits, import `classes.txt` order exactly, export **YOLOv8 / YOLO11 TXT** into `train/labels/` and `val/labels/`.

## Labeling Notes
- Label **every visible** `ego_kart` (player kart), `enemy_kart`, `pickup`, `projectile`, `mine`, `wall_obstacle` (major solid walls/pillars/barriers in frame), and `explosion`.
- Keep box order aligned to `classes.txt` (0..6). Skip frames that are pure loading/menu screens by leaving an empty `.txt` (or delete and note).
- Once labeled, drop the exported folders back here and run our detector/eval pipeline!
"""
    (args.out / "README.md").write_text(readme)
    print(
        f"[SEED BUILT] out={args.out} "
        f"train={len(manifest['splits']['train'])} ({len(manifest['videos']['train'])} vids) "
        f"val={len(manifest['splits']['val'])} ({len(manifest['videos']['val'])} vids)"
    )


if __name__ == "__main__":
    main()
