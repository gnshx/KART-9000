"""Train YOLOv8n on KART-9000 Roboflow SmashKart v5 dataset (Kaggle Tesla T4 GPU)."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

from ultralytics import YOLO

src = Path("/kaggle/input/kart-9000-roboflow-smashkart")
work = Path("/kaggle/working/smashkart")
work.mkdir(parents=True, exist_ok=True)

for split in ("train", "valid", "test"):
    zf = src / f"{split}.zip"
    if zf.exists():
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(work / split)

data_yaml = work / "data.yaml"
data_yaml.write_text(
    f"path: {work}\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n"
    "nc: 2\n"
    "names: ['box', 'karts']\n"
)

model = YOLO("yolov8n.pt")
model.train(
    data=str(data_yaml),
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    project="/kaggle/working/yolo_runs",
    name="smashkart_yolov8n",
)
print("YOLOv8n training complete!")
