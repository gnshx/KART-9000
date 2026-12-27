"""Live screen-capture YOLOv8n bot for authorized private Smash Karts rooms.

Defaults to --dry-run (prints detected boxes & planned keys without pressing keys).
Pass --live to send WASD/Space via pynput. Press Esc at any time to stop immediately.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environments.game_adapter.browser_adapter import ACTION_TO_KEYS
from scripts.run_screen_agent import decide_action_from_world_state
from perception.state_estimation.world_state import WorldState


def main() -> None:
    parser = argparse.ArgumentParser(description="Live screen YOLOv8n bot (dry-run default)")
    parser.add_argument(
        "--weights",
        type=str,
        default="models/vision/smashkart_9k_yolov8s_best.pt"
        if Path("models/vision/smashkart_9k_yolov8s_best.pt").exists()
        else "experiments/kaggle_yolo_gpu_v2/yolo_runs/smashkart_yolov8n/weights/best.pt",
    )
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--live", action="store_true", help="Enable keyboard control (private rooms only)")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--max-steps", type=int, default=500)
    args = parser.parse_args()

    import mss
    import numpy as np
    from ultralytics import YOLO

    stop_flag = {"stop": False}
    kb = None
    Key = None
    held: set[str] = set()

    if args.live:
        from pynput import keyboard as pynput_kb

        kb = pynput_kb.Controller()
        Key = pynput_kb.Key

        def on_press(key):
            if key == Key.esc:
                stop_flag["stop"] = True
                return False

        pynput_kb.Listener(on_press=on_press).start()

    def apply_keys(wanted: frozenset[str]) -> None:
        if not args.live or kb is None:
            return
        for k in list(held - wanted):
            kb.release(Key.space if k == "space" else k)
            held.discard(k)
        for k in wanted - held:
            kb.press(Key.space if k == "space" else k)
            held.add(k)

    model = YOLO(args.weights)
    print(f"[KART-9000] Live bot started | weights={args.weights} | dry_run={not args.live} | Esc to stop")
    prev_thumb = None
    still_count = 0
    recover_left = 0
    recover_dir = 0
    try:
        sct_cls = getattr(mss, "MSS", mss.mss)
        with sct_cls() as sct:
            mon = sct.monitors[1]
            for step in range(args.max_steps):
                if stop_flag["stop"]:
                    break
                t0 = time.perf_counter()
                frame = np.array(sct.grab(mon))[:, :, :3]
                # Lightweight visual stuck detection (pixel-diff on 32x18 luma thumbnail)
                thumb = frame[:: max(1, frame.shape[0] // 18), :: max(1, frame.shape[1] // 32), :].mean(axis=2)
                if prev_thumb is not None and thumb.shape == prev_thumb.shape:
                    if float(np.mean(np.abs(thumb - prev_thumb))) < 1.8:
                        still_count += 1
                    else:
                        still_count = 0
                prev_thumb = thumb
                if still_count >= 12 and recover_left == 0:
                    recover_left = 8
                    recover_dir = 2 if recover_dir == 0 else 0  # alternate right / left reverse arc
                    still_count = 0

                res = model.predict(frame, conf=args.conf, device=args.device, verbose=False)[0]

                opponents, pickups = [], []
                if res.boxes is not None and len(res.boxes) > 0:
                    for cls_id, conf, xyxy in zip(
                        res.boxes.cls.tolist(),
                        res.boxes.conf.tolist(),
                        res.boxes.xyxy.tolist(),
                    ):
                        x1, y1, x2, y2 = xyxy
                        item = {
                            "cx": (x1 + x2) * 0.5,
                            "cy": (y1 + y2) * 0.5,
                            "area": (x2 - x1) * (y2 - y1),
                            "confidence": float(conf),
                        }
                        if int(cls_id) == 1:
                            opponents.append(item)
                        else:
                            pickups.append(item)

                if recover_left > 0:
                    action = (recover_dir * 3 + 0) * 2 + 0  # reverse + alternating turn
                    recover_left -= 1
                else:
                    ws = WorldState(timestamp=time.time(), opponents=opponents, pickups=pickups, confidence=1.0)
                    action, conf = decide_action_from_world_state(ws, frame_width=float(frame.shape[1]))
                keys = ACTION_TO_KEYS[action]
                apply_keys(keys)
                if step % 15 == 0:
                    ms = (time.perf_counter() - t0) * 1000.0
                    tag = " RECOVER" if recover_left > 0 else ""
                    print(f"step={step:04d} karts={len(opponents)} boxes={len(pickups)} keys={sorted(keys)}{tag} {ms:.1f}ms")
    finally:
        apply_keys(frozenset())
        print("[KART-9000] Stopped cleanly, all keys released.")


if __name__ == "__main__":
    main()
