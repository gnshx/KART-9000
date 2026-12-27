"""Generate visual pseudo-action labels for extracted Smash Karts video frames.

Uses Farneback dense optical flow + frame-center brightness flash delta to infer:
  - steer:    0=left, 1=straight, 2=right (from horizontal camera/scene flow)
  - throttle: 0=reverse, 1=coast, 2=forward (from radial expansion / flow magnitude)
  - fire:     0=no, 1=yes (from high-frequency muzzle/explosion flash spike)
  - confidence: [0..1]
Saves JSONL manifest to datasets/human_gameplay/action_labels.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def infer_transition_action(prev_gray: np.ndarray, curr_gray: np.ndarray, yolo_boxes: list[tuple[int, float, float, float, float]]) -> dict:
    """Infer pseudo-action (steer, throttle, fire, confidence) between consecutive frames."""
    h, w = prev_gray.shape[:2]
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
    )
    fx, fy = flow[..., 0], flow[..., 1]

    # Sample background / peripheral motion (ignore HUD top bar and center kart)
    mask = np.ones((h, w), dtype=bool)
    mask[: int(h * 0.15), :] = False
    mask[int(h * 0.65) :, int(w * 0.35) : int(w * 0.65)] = False
    mean_fx = float(np.median(fx[mask]))
    mag = float(np.median(np.hypot(fx[mask], fy[mask])))

    # Scene shifting RIGHT (+fx) means the kart turned LEFT; shifting LEFT (-fx) means RIGHT
    if mean_fx > 1.2:
        steer = 0  # left
    elif mean_fx < -1.2:
        steer = 2  # right
    else:
        steer = 1  # straight

    # Radial divergence (left pushes left, right pushes right) indicates forward motion
    left_fx = float(np.median(fx[int(h * 0.25) : int(h * 0.75), : int(w * 0.35)]))
    right_fx = float(np.median(fx[int(h * 0.25) : int(h * 0.75), int(w * 0.65) :]))
    div = right_fx - left_fx
    if div > 0.6 or mag > 2.2:
        throttle = 2  # forward
    elif div < -1.0:
        throttle = 0  # reverse
    else:
        throttle = 1  # coast

    # Weapon flash heuristic in upper-center firing corridor
    roi_p = prev_gray[int(h * 0.25) : int(h * 0.65), int(w * 0.35) : int(w * 0.65)].astype(np.float32)
    roi_c = curr_gray[int(h * 0.25) : int(h * 0.65), int(w * 0.35) : int(w * 0.65)].astype(np.float32)
    flash = float(np.mean(np.maximum(0.0, roi_c - roi_p)))
    fire = 1 if flash > 10.0 else 0

    # Confidence higher when flow signal is strong and unambiguous
    steer_conf = min(1.0, abs(mean_fx) / 4.0) if steer != 1 else 0.7
    mot_conf = min(1.0, mag / 5.0)
    confidence = float(np.clip(0.5 * steer_conf + 0.5 * mot_conf, 0.15, 0.98))

    action = (steer * 3 + throttle) * 2 + fire
    return {
        "steer": steer,
        "throttle": throttle,
        "fire": fire,
        "action": action,
        "confidence": round(confidence, 3),
        "mean_fx": round(mean_fx, 3),
        "flow_div": round(div, 3),
        "flow_mag": round(mag, 3),
        "flash": round(flash, 2),
        "num_boxes": len(yolo_boxes),
    }


def _load_yolo_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Pseudo-action label Smash Karts video frames")
    parser.add_argument("--frames-dir", type=Path, default=Path("datasets/human_gameplay/frames"))
    parser.add_argument("--labels-dir", type=Path, default=Path("datasets/human_gameplay/yolo_autolabel/labels"))
    parser.add_argument("--out", type=Path, default=Path("datasets/human_gameplay/action_labels.jsonl"))
    parser.add_argument("--max-videos", type=int, default=999)
    args = parser.parse_args()

    t0 = time.perf_counter()
    vid_dirs = sorted(p for p in args.frames_dir.iterdir() if p.is_dir())[: args.max_videos]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    steer_hist = {0: 0, 1: 0, 2: 0}
    th_hist = {0: 0, 1: 0, 2: 0}
    fire_count = 0

    with args.out.open("w") as f:
        for vd in vid_dirs:
            frames = sorted(vd.glob("*.jpg"))
            prev_gray = None
            for fp in frames:
                img = cv2.imread(str(fp))
                if img is None:
                    prev_gray = None
                    continue
                small = cv2.resize(img, (160, 96), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    lbl_path = args.labels_dir / f"{vd.name}_{fp.stem}.txt"
                    boxes = _load_yolo_boxes(lbl_path)
                    rec = infer_transition_action(prev_gray, gray, boxes)
                    rec["video"] = vd.name
                    rec["frame"] = str(fp)
                    f.write(json.dumps(rec) + "\n")
                    count += 1
                    steer_hist[rec["steer"]] += 1
                    th_hist[rec["throttle"]] += 1
                    fire_count += rec["fire"]
                prev_gray = gray

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "videos": len(vid_dirs),
        "labeled_transitions": count,
        "steer_hist": steer_hist,
        "throttle_hist": th_hist,
        "fire_positives": fire_count,
        "elapsed_s": elapsed,
        "output": str(args.out),
    }
    summary_path = args.out.parent / "action_labels_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
