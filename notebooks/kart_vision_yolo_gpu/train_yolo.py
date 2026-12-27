"""Train YOLOv8n on KART-9000 Roboflow SmashKart v5 dataset (Kaggle Tesla T4 GPU)."""
import subprocess
import sys
import zipfile
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

from ultralytics import YOLO

src = Path("/kaggle/input/kart-9000-roboflow-smashkart")
work = Path("/kaggle/working/smashkart")
work.mkdir(parents=True, exist_ok=True)

# Use auto-extracted dataset directory if present, otherwise unzip
if (src / "valid" / "images").exists():
    data_root = src
elif (src / "valid.zip").exists():
    for split in ("train", "valid", "test"):
        zf = src / f"{split}.zip"
        if zf.exists():
            with zipfile.ZipFile(zf, "r") as z:
                z.extractall(work / split)
    data_root = work
else:
    # Debug listing
    print("Dataset layout:", [str(p) for p in src.rglob("*")][:40])
    data_root = src

data_yaml = work / "data.yaml"
data_yaml.write_text(
    f"path: {data_root}\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n"
    "nc: 2\n"
    "names: ['box', 'karts']\n"
)
print(f"Using data_root={data_root}")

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
