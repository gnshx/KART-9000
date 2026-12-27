"""Retrain YOLOv8n on the 9,737-frame auto-labeled @smashkart dataset (Kaggle Tesla T4 GPU)."""
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

from ultralytics import YOLO

src = Path("/kaggle/input/kart-9000-smashkart-autolabeled")
work = Path("/kaggle/working/multimap")
raw_frames = work / "raw_frames"
raw_labels = work / "raw_labels"
raw_frames.mkdir(parents=True, exist_ok=True)
raw_labels.mkdir(parents=True, exist_ok=True)

with tarfile.open(src / "frames.tar.gz", "r:gz") as tf:
    tf.extractall(raw_frames)
with tarfile.open(src / "labels.tar.gz", "r:gz") as tf:
    tf.extractall(raw_labels)

# Build 90/10 train/val YOLO layout using symlinks (fast, zero extra disk)
for split in ("train", "val"):
    (work / split / "images").mkdir(parents=True, exist_ok=True)
    (work / split / "labels").mkdir(parents=True, exist_ok=True)

frames = sorted(raw_frames.rglob("*.jpg"))
paired = []
for fp in frames:
    lbl = raw_labels / "labels" / f"{fp.parent.name}_{fp.stem}.txt"
    if lbl.exists() and lbl.stat().st_size > 0:
        paired.append((fp, lbl))

split_idx = int(len(paired) * 0.9)
for i, (fp, lbl) in enumerate(paired):
    split = "train" if i < split_idx else "val"
    name = f"{fp.parent.name}_{fp.stem}"
    (work / split / "images" / f"{name}.jpg").symlink_to(fp)
    shutil.copy2(lbl, work / split / "labels" / f"{name}.txt")

data_yaml = work / "data.yaml"
data_yaml.write_text(
    f"path: {work}\n"
    "train: train/images\n"
    "val: val/images\n"
    "nc: 2\n"
    "names: ['box', 'karts']\n"
)
print(f"Prepared {len(paired)} labeled frames (train={split_idx}, val={len(paired)-split_idx})")

model = YOLO("yolov8n.pt")
model.train(
    data=str(data_yaml),
    epochs=20,
    imgsz=640,
    batch=32,
    device=0,
    project="/kaggle/working/yolo_multimap",
    name="smashkart_9k_yolov8n",
)
print("Multi-map YOLOv8n training complete!")
