"""Auto-label extracted Smash Karts frames using trained YOLOv8n best.pt."""
from __future__ import annotations

import json
import time
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    model = YOLO("experiments/kaggle_yolo_gpu_v2/yolo_runs/smashkart_yolov8n/weights/best.pt")
    out_lbl = Path("datasets/human_gameplay/yolo_autolabel/labels")
    out_lbl.mkdir(parents=True, exist_ok=True)
    frames = sorted(Path("datasets/human_gameplay/frames").rglob("*.jpg"))
    t0 = time.perf_counter()
    total_boxes = 0
    cls_counts: dict[int, int] = {0: 0, 1: 0}

    for i in range(0, len(frames), 32):
        batch = frames[i : i + 32]
        preds = model.predict(batch, conf=0.35, verbose=False, device=0)
        for fp, res in zip(batch, preds):
            lines = []
            if res.boxes is not None and len(res.boxes) > 0:
                for cls_id, xywhn in zip(res.boxes.cls.tolist(), res.boxes.xywhn.tolist()):
                    cid = int(cls_id)
                    cls_counts[cid] = cls_counts.get(cid, 0) + 1
                    total_boxes += 1
                    lines.append(f"{cid} {xywhn[0]:.6f} {xywhn[1]:.6f} {xywhn[2]:.6f} {xywhn[3]:.6f}")
            name = f"{fp.parent.name}_{fp.stem}.txt"
            (out_lbl / name).write_text("\n".join(lines))

    dt = time.perf_counter() - t0
    summary = {
        "frames": len(frames),
        "total_boxes": total_boxes,
        "class_counts": cls_counts,
        "elapsed_s": round(dt, 2),
        "ms_per_frame": round((dt * 1000.0) / max(1, len(frames)), 2),
    }
    Path("datasets/human_gameplay/yolo_autolabel/summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
