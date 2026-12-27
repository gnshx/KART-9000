"""Retrain YOLOv8s on the 9,737-frame auto-labeled @smashkart dataset (Kaggle Tesla T4 GPU)."""
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

from ultralytics import YOLO

input_root = Path("/kaggle/input")
src = input_root / "kart-9000-smashkart-autolabeled"
if not src.exists():
    # Fallback: pick first matching dataset dir under /kaggle/input
    matches = sorted(input_root.glob("*smashkart*"))
    src = matches[0] if matches else input_root

print("Top-level input layout:", [str(p) for p in sorted(src.iterdir())][:30])

work = Path("/kaggle/working/multimap")
raw_frames = work / "raw_frames"
raw_labels = work / "raw_labels"
raw_frames.mkdir(parents=True, exist_ok=True)
raw_labels.mkdir(parents=True, exist_ok=True)

# Support both packed .tar.gz and Kaggle auto-extracted directories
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

# Index all label .txt files by stem for layout-independent matching
label_index = {}
for lp in labels_root.rglob("*.txt"):
    label_index[lp.stem] = lp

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

# Split by video ID prefix to prevent frame leakage across train/val
def vid_of(key: str) -> str:
    return key.split("_frame_")[0]

vids = sorted({vid_of(k) for _, _, k in paired})
val_vids = set(vids[max(1, int(len(vids) * 0.85)) :])
train_n = val_n = 0
for fp, lbl, key in paired:
    split = "val" if vid_of(key) in val_vids else "train"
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
print(f"Prepared {len(paired)} labeled frames (train={train_n}, val={val_n}, val_videos={len(val_vids)})")

model = YOLO("yolov8s.pt")
model.train(
    data=str(data_yaml),
    epochs=25,
    imgsz=640,
    batch=32,
    device=0,
    project="/kaggle/working/yolo_multimap",
    name="smashkart_9k_yolov8s",
)
print("Multi-map YOLOv8s training complete!")
