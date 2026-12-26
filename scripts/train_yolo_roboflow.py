"""Download Roboflow CC BY 4.0 `smashkart/smash-kart` dataset and train YOLOv8n (KART-VISION)."""
from __future__ import annotations

import os
import sys


def main() -> None:
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        print(
            "Missing ROBOFLOW_API_KEY.\n"
            "Set it in your environment (or Kaggle Secrets) and re-run:\n"
            "  export ROBOFLOW_API_KEY=<your_roboflow_key>\n"
            "  python3 scripts/train_yolo_roboflow.py\n"
            "Dataset: https://universe.roboflow.com/smashkart/smash-kart (CC BY 4.0, 198 images, classes: box, karts)"
        )
        sys.exit(1)

    try:
        from roboflow import Roboflow
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"Missing dependency: {exc}\nInstall with: pip install roboflow ultralytics")
        sys.exit(1)

    rf = Roboflow(api_key=api_key)
    project = rf.workspace("smashkart").project("smash-kart")
    dataset = project.version(5).download("yolov8")

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=os.path.join(dataset.location, "data.yaml"),
        epochs=50,
        imgsz=640,
        batch=16,
        device=0 if os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu",
        project="experiments/yolo_smashkart",
        name="yolov8n_v1",
    )
    print("Training complete:", results)


if __name__ == "__main__":
    main()
