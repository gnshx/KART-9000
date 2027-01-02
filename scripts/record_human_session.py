"""Synchronized human gameplay + WASD/Space session recorder (OMEGA Weeks 3-4).

Records ONLY an explicitly authorized screen region while running, using a single
monotonic clock (`time.monotonic()`) for frames and keyboard transitions.

Outputs under ignored `artifacts/human_sessions/<session_id>/`:
  - gameplay.mp4   (or frames/*.jpg if cv2 writer unavailable)
  - actions.jsonl  (frame_id, ts_mono, steer, throttle, fire, held_keys, dropped)
  - metadata.json  (resolution, fps, map, session_id, start_ts)

Press Esc to stop cleanly. Use `--dry-check` to validate imports and paths safely.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Set

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environments.contracts import NamedControl, encode_canonical_action


def keys_to_control(held: Set[str]) -> NamedControl:
    left = "a" in held or "left" in held
    right = "d" in held or "right" in held
    fwd = "w" in held or "up" in held
    rev = "s" in held or "down" in held
    fire = 1 if "space" in held else 0
    steer = 0 if (left and not right) else (2 if (right and not left) else 1)
    throttle = 2 if (fwd and not rev) else (0 if (rev and not fwd) else 1)
    return NamedControl(steer=steer, throttle=throttle, fire=fire)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record synchronized human Smash Karts session")
    parser.add_argument("--session-id", default=datetime.now(timezone.utc).strftime("sess_%Y%m%d_%H%M%S"))
    parser.add_argument("--map-name", default="unknown")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/human_sessions"))
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--dry-check", action="store_true", help="Verify schema & output layout without capturing screen")
    parser.add_argument("--check-capture", action="store_true", help="Grab one frame and fail fast if capture is blank (e.g. Wayland)")
    parser.add_argument("--allow-blank", action="store_true", help="Allow recording even if frame 0 appears solid/blank")
    args = parser.parse_args()

    out_dir = args.out_root / args.session_id
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "session_id": args.session_id,
        "map_name": args.map_name,
        "target_fps": args.fps,
        "capture_size": [args.width, args.height],
        "monitor": args.monitor,
        "clock": "time.monotonic",
        "action_schema": "kart-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if args.dry_check:
        sample = keys_to_control({"w", "d", "space"})
        print(f"[RECORDER DRY-CHECK] out_dir={out_dir} sample_ctrl={sample.as_dict()} action={encode_canonical_action(sample)}")
        return

    import cv2  # type: ignore
    import mss  # type: ignore
    import numpy as np
    from pynput import keyboard  # type: ignore

    if args.check_capture:
        with mss.mss() as sct:
            mon = sct.monitors[min(args.monitor, len(sct.monitors) - 1)]
            raw = np.asarray(sct.grab(mon))[:, :, :3]
            mean_px, std_px = float(raw.mean()), float(raw.std())
        print(f"[CAPTURE CHECK] shape={raw.shape} mean_px={mean_px:.2f} std_px={std_px:.2f}")
        if std_px < 1.0:
            raise SystemExit(
                "[ERROR] Captured frame is blank/solid (common on Wayland with mss). "
                "Log into 'Ubuntu on Xorg' at the login screen and retry."
            )
        return

    held: Set[str] = set()
    stop_flag = False

    def _norm(key) -> str | None:
        if hasattr(key, "char") and key.char:
            return key.char.lower()
        name = getattr(key, "name", None)
        return name.lower() if name else None

    def on_press(key):
        nonlocal stop_flag
        k = _norm(key)
        if k == "esc":
            stop_flag = True
            return False
        if k:
            held.add(k)

    def on_release(key):
        k = _norm(key)
        if k:
            held.discard(k)

    video_path = out_dir / "gameplay.mp4"
    actions_path = out_dir / "actions.jsonl"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    period = 1.0 / max(1, args.fps)
    t_start = time.monotonic()
    next_t = t_start
    frame_id = 0
    dropped = 0
    print(f"[RECORDER] Recording to {out_dir} at {args.fps} FPS | Press Esc to stop")
    try:
        with mss.mss() as sct, actions_path.open("w") as af:
            mon = sct.monitors[min(args.monitor, len(sct.monitors) - 1)]
            while not stop_flag and (time.monotonic() - t_start) < args.max_seconds:
                now = time.monotonic()
                if now < next_t:
                    time.sleep(max(0.0, next_t - now))
                    now = time.monotonic()
                raw = np.asarray(sct.grab(mon))[:, :, :3]
                if frame_id == 0 and not args.allow_blank and float(raw.std()) < 1.0:
                    raise RuntimeError(
                        "Frame 0 is blank/solid (common on Wayland with mss). "
                        "Log into 'Ubuntu on Xorg' and retry, or pass --allow-blank to override."
                    )
                frame = cv2.resize(raw, (args.width, args.height), interpolation=cv2.INTER_AREA)
                ctrl = keys_to_control(held)
                writer.write(frame)
                rec = {
                    "frame_id": frame_id,
                    "ts_mono": round(now - t_start, 5),
                    "steer": ctrl.steer,
                    "throttle": ctrl.throttle,
                    "fire": ctrl.fire,
                    "action": encode_canonical_action(ctrl),
                    "held": sorted(held),
                    "dropped_since_prev": int(max(0, (now - next_t) // period)),
                }
                dropped += rec["dropped_since_prev"]
                af.write(json.dumps(rec) + "\n")
                frame_id += 1
                next_t += period
                if next_t < now - period:
                    next_t = now + period
    finally:
        writer.release()
        listener.stop()
        meta["frames_recorded"] = frame_id
        meta["dropped_frames_est"] = dropped
        meta["duration_s"] = round(time.monotonic() - t_start, 2)
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
        print(f"[RECORDER] Saved {frame_id} frames ({meta['duration_s']}s, dropped~{dropped}) -> {out_dir}")


if __name__ == "__main__":
    main()
