"""Native 3D pixel-based live bot (KART-PIXEL) — zero 3D->2D conversion.

Reads raw screen frames via mss, feeds resized RGB (3, 96, 160) straight into
KartPixelCNN (models/checkpoints/kart_pixel_cnn.pt), and maps (steer, throttle, fire)
heads directly to WASD + Space. Defaults to dry-run; press Esc to stop immediately.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environments.game_adapter.browser_adapter import ACTION_TO_KEYS
from environments.simulator_2d import encode_action


def main() -> None:
    parser = argparse.ArgumentParser(description="KART-PIXEL native RGB live bot (dry-run default)")
    parser.add_argument(
        "--weights",
        type=str,
        default="models/checkpoints/kart_pixel_cnn_v2.pt"
        if Path("models/checkpoints/kart_pixel_cnn_v2.pt").exists()
        else "models/checkpoints/kart_pixel_cnn.pt",
    )
    parser.add_argument("--live", action="store_true", help="Enable keyboard control (authorized private rooms only)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-steps", type=int, default=600)
    args = parser.parse_args()

    import cv2
    import mss
    import numpy as np
    import torch

    from scripts.train_pixel_bc_gpu import KartPixelCNN

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    model = KartPixelCNN().to(dev)
    model.load_state_dict(torch.load(args.weights, map_location=dev))
    model.eval()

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

    print(f"[KART-PIXEL] Started | device={dev} | dry_run={not args.live} | Esc to stop")
    try:
        with mss.mss() as sct, torch.no_grad():
            mon = sct.monitors[1]
            for step in range(args.max_steps):
                if stop_flag["stop"]:
                    break
                t0 = time.perf_counter()
                bgra = np.array(sct.grab(mon))[:, :, :3]
                rgb = cv2.cvtColor(cv2.resize(bgra, (160, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
                ls, lt, lf = model(x)
                steer = int(ls.argmax(-1).item())
                throttle = int(lt.argmax(-1).item())
                fire = int(lf.argmax(-1).item())
                action = encode_action(steer, throttle, fire)
                keys = ACTION_TO_KEYS[action]
                apply_keys(keys)
                if step % 15 == 0:
                    ms = (time.perf_counter() - t0) * 1000.0
                    print(f"step={step:04d} st={steer} th={throttle} fi={fire} keys={sorted(keys)} {ms:.1f}ms")
    finally:
        apply_keys(frozenset())
        print("[KART-PIXEL] Stopped cleanly, all keys released.")


if __name__ == "__main__":
    main()
