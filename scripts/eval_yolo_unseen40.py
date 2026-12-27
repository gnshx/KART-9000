"""Compare single-map Roboflow yolov8n vs multi-map yolov8s_9k on 40 unseen real frames."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def main() -> None:
    imgs = sorted(Path("artifacts/unseen40").glob("*.jpg"))
    out: dict = {"frames": len(imgs), "models": {}}
    for label, wpath in [
        ("yolov8n_roboflow", "experiments/kaggle_yolo_gpu_v2/yolo_runs/smashkart_yolov8n/weights/best.pt"),
        ("yolov8s_9k_multimap", "models/vision/smashkart_9k_yolov8s_best.pt"),
    ]:
        m = YOLO(wpath)
        m.predict(str(imgs[0]), conf=0.35, device="cpu", verbose=False)
        lats, boxes_cnt, karts_cnt, confs = [], 0, 0, []
        for im in imgs:
            t0 = time.perf_counter()
            res = m.predict(str(im), conf=0.35, device="cpu", verbose=False)[0]
            lats.append((time.perf_counter() - t0) * 1000.0)
            if res.boxes is not None and len(res.boxes):
                for c, cf in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                    confs.append(float(cf))
                    if int(c) == 1:
                        karts_cnt += 1
                    else:
                        boxes_cnt += 1
        row = {
            "weights": wpath,
            "detections_total": karts_cnt + boxes_cnt,
            "karts": karts_cnt,
            "boxes": boxes_cnt,
            "mean_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
            "p50_ms_cpu": round(float(np.percentile(lats, 50)), 1),
            "p95_ms_cpu": round(float(np.percentile(lats, 95)), 1),
        }
        out["models"][label] = row
        print(
            f"  {label:20s}: dets={row['detections_total']:3d} "
            f"(k={karts_cnt}, b={boxes_cnt}) conf={row['mean_conf']:.3f} "
            f"p50={row['p50_ms_cpu']}ms p95={row['p95_ms_cpu']}ms"
        )
    Path("experiments/yolo_n_vs_s_unseen40.json").write_text(json.dumps(out, indent=2))
    print("Saved: experiments/yolo_n_vs_s_unseen40.json")


if __name__ == "__main__":
    main()
