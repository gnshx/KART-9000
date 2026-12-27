"""Real-time vision-to-action pipeline for KART-9000 (Stage F/G).

Connects video/screen frames -> YoloPerceptionBridge (best.pt) ->
screen-bbox steering heuristic -> SafeBrowserAdapter (dry_run by default).
Use only on recorded gameplay videos or authorized private matches.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environments.game_adapter.browser_adapter import (
    COAST_ACTION,
    SafeBrowserAdapter,
    YoloPerceptionBridge,
)
from environments.simulator_2d import encode_action


def decide_action_from_world_state(world_state, frame_width: float = 640.0) -> tuple[int, float]:
    """Convert YOLO-detected screen boxes (karts / box pickups) into action [0..17].

    Filters out the ego kart (centered largest kart box in 3rd-person view).
    """
    center_x = frame_width * 0.5
    # Skip ego kart near screen center (|dx| < 12% of half-width)
    enemies = [
        k for k in (world_state.opponents or [])
        if abs((float(k.get("cx", center_x)) - center_x) / max(1.0, center_x)) > 0.12
    ]
    targeting_enemy = bool(enemies)
    targets = enemies or world_state.pickups
    if not targets:
        return encode_action(1, throttle=2, fire=0), 0.0  # drive forward to explore

    # Prefer nearest/largest bounding box
    best = max(targets, key=lambda t: t.get("area", 0.0))
    tx = float(best.get("cx", center_x))
    conf = float(best.get("confidence", world_state.confidence))
    dx = (tx - center_x) / max(1.0, center_x)

    if dx < -0.12:
        steer = 0  # left
    elif dx > 0.12:
        steer = 2  # right
    else:
        steer = 1  # straight

    # Fire only when targeting a filtered non-ego enemy near aim cone (never shoot pickup boxes or self)
    fire = 1 if (targeting_enemy and abs(dx) < 0.18 and conf >= 0.45) else 0
    return encode_action(steer, throttle=2, fire=fire), conf


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KART-9000 YOLO vision agent (dry-run by default)")
    parser.add_argument(
        "--weights",
        type=str,
        default="experiments/kaggle_yolo_gpu_v2/yolo_runs/smashkart_yolov8n/weights/best.pt",
    )
    parser.add_argument("--source", type=str, default="", help="Local .mp4 video path for Stage F offline test")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--live", action="store_true", help="Disable dry_run (authorized private matches only)")
    parser.add_argument("--max-frames", type=int, default=100)
    args = parser.parse_args()

    adapter = SafeBrowserAdapter(confidence_threshold=args.confidence, dry_run=not args.live)
    bridge = YoloPerceptionBridge(model_path=args.weights)

    if not args.source:
        print(
            "No --source video provided. Pipeline ready.\n"
            f"  weights   : {args.weights}\n"
            f"  dry_run   : {adapter.dry_run}\n"
            "Run Stage F offline video test:\n"
            "  python3 scripts/run_screen_agent.py --source datasets/human_gameplay/videos/<clip>.mp4"
        )
        return

    try:
        import cv2
    except ImportError:
        raise SystemExit("OpenCV required for video input: pip install opencv-python")

    bridge.load()
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    latencies = []
    for i in range(args.max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        ws = bridge.predict(frame)
        action, conf = decide_action_from_world_state(ws, frame_width=float(frame.shape[1]))
        adapter.send_action(action, confidence=conf)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    cap.release()
    adapter.stop()

    if latencies:
        avg_ms = sum(latencies) / len(latencies)
        print(f"Processed {len(latencies)} frames | avg_latency={avg_ms:.1f} ms | dry_run={adapter.dry_run}")


if __name__ == "__main__":
    main()
