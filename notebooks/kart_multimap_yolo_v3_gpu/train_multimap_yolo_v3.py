"""Retrain YOLO11s (40 ep, leak-free split) on 9.7k @smashkart dataset (Kaggle Tesla T4 GPU).

Stages extracted/symlinked images+labels under /tmp/multimap so /kaggle/working stays tiny
(only best.pt, results.csv, summary JSON, and diagnostic curves are saved as kernel output).
Uses the exact same video-ID split as multimap-yolo-gpu v2 (yolov8s, mAP@50=86.07%) for fair comparison.
"""
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

import pandas as pd
from ultralytics import YOLO

t0 = time.perf_counter()
input_root = Path("/kaggle/input")
src = input_root / "kart-9000-smashkart-autolabeled"
if not src.exists():
    matches = sorted(input_root.glob("*smashkart*"))
    src = matches[0] if matches else input_root

print("Top-level input layout:", [str(p) for p in sorted(src.iterdir())][:30])

# Stage everything under /tmp to keep /kaggle/working free of 9k+ label .txt files
work = Path("/tmp/multimap_v3")
if work.exists():
    shutil.rmtree(work)
raw_frames = work / "raw_frames"
raw_labels = work / "raw_labels"
raw_frames.mkdir(parents=True, exist_ok=True)
raw_labels.mkdir(parents=True, exist_ok=True)

frames_tar = src / "frames.tar.gz"
labels_tar = src / "labels.tar.gz"
if frames_tar.exists():
    with tarfile.open(frames_tar, "r:gz") as tf:
        tf.extractall(raw_frames)
    frames_root = raw_frames
else:
    frames_root = src

if labels_tar.exists():
    with tarfile.open(labels_tar, "r:gz") as tf:
        tf.extractall(raw_labels)
    labels_root = raw_labels
else:
    labels_root = src

label_index = {lp.stem: lp for lp in labels_root.rglob("*.txt")}
print(f"Found {len(label_index)} label files under {labels_root}")

for split in ("train", "val"):
    (work / split / "images").mkdir(parents=True, exist_ok=True)
    (work / split / "labels").mkdir(parents=True, exist_ok=True)

frames = sorted(frames_root.rglob("*.jpg"))
print(f"Found {len(frames)} .jpg frames under {frames_root}")

paired = []
for fp in frames:
    cand_key = f"{fp.parent.name}_{fp.stem}"
    lbl = label_index.get(cand_key) or label_index.get(fp.stem)
    if lbl is not None and lbl.stat().st_size > 0:
        paired.append((fp, lbl, cand_key))

if not paired:
    print("Sample frame paths:", [str(p) for p in frames[:10]])
    print("Sample label keys:", list(label_index.keys())[:10])
    raise RuntimeError("No frame/label pairs matched!")


def vid_of(key: str) -> str:
    return key.split("_frame_")[0]


vids = sorted({vid_of(k) for _, _, k in paired})
val_vids = set(vids[max(1, int(len(vids) * 0.85)) :])
train_n = val_n = 0
for fp, lbl, key in paired:
    split = "val" if vid_of(key) in val_vids else "train"
    # Symlink images to avoid copying GBs; copy labels so Ultralytics cache sits next to /tmp
    (work / split / "images" / f"{key}.jpg").symlink_to(fp)
    shutil.copy2(lbl, work / split / "labels" / f"{key}.txt")
    if split == "train":
        train_n += 1
    else:
        val_n += 1

data_yaml = work / "data.yaml"
data_yaml.write_text(
    f"path: {work}\n"
    "train: train/images\n"
    "val: val/images\n"
    "nc: 2\n"
    "names: ['box', 'karts']\n"
)
print(f"Prepared {len(paired)} labeled frames in /tmp (train={train_n}, val={val_n}, val_videos={len(val_vids)})")

out_root = Path("/kaggle/working/yolo_v3")
out_root.mkdir(parents=True, exist_ok=True)

model = YOLO("yolo11s.pt")
model.train(
    data=str(data_yaml),
    epochs=40,
    imgsz=640,
    batch=32,
    workers=4,
    amp=True,
    patience=12,
    close_mosaic=8,
    cos_lr=True,
    device=0,
    project=str(out_root),
    name="smashkart_9k_yolo11s",
    plots=True,
    seed=42,
)

run_dir = out_root / "smashkart_9k_yolo11s"
csv_path = run_dir / "results.csv"
elapsed = round(time.perf_counter() - t0, 1)

summary = {
    "model": "yolo11s",
    "dataset": "nahiwin/kart-9000-smashkart-autolabeled (39 videos, leak-free video-ID split)",
    "train_images": train_n,
    "val_images": val_n,
    "val_videos": len(val_vids),
    "val_video_ids": sorted(val_vids),
    "epochs_cfg": 40,
    "elapsed_s": elapsed,
}
if csv_path.exists():
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    best_idx = df["metrics/mAP50(B)"].idxmax()
    last = df.iloc[-1]
    best = df.iloc[best_idx]
    summary.update(
        {
            "epochs_ran": int(len(df)),
            "final_precision": round(float(last["metrics/precision(B)"]), 4),
            "final_recall": round(float(last["metrics/recall(B)"]), 4),
            "final_mAP50": round(float(last["metrics/mAP50(B)"]), 4),
            "final_mAP50_95": round(float(last["metrics/mAP50-95(B)"]), 4),
            "best_epoch": int(best["epoch"]),
            "best_mAP50": round(float(best["metrics/mAP50(B)"]), 4),
            "best_mAP50_95": round(float(best["metrics/mAP50-95(B)"]), 4),
            "best_precision": round(float(best["metrics/precision(B)"]), 4),
            "best_recall": round(float(best["metrics/recall(B)"]), 4),
            "history": df.to_dict(orient="records"),
        }
    )

(out_root / "multimap_yolo_v3_summary.json").write_text(json.dumps(summary, indent=2))
print(f"[YOLO11s-v3] DONE in {elapsed}s | best_ep={summary.get('best_epoch')} mAP@50={summary.get('best_mAP50')} mAP@50-95={summary.get('best_mAP50_95')}")
