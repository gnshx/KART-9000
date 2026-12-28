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
from perception.freespace import estimate_freespace_lidar8
from perception.screen_to_state import mot_state_to_obs_lidar
from perception.state_estimation.world_state import WorldState
from perception.tracking.mot_tracker import TemporalMOTTracker
from scripts.run_screen_agent import decide_action_from_world_state
from scripts.train_bc_lidar_factored import featurize_ego


def main() -> None:
    parser = argparse.ArgumentParser(description="Live screen YOLOv8n bot (dry-run default)")
    parser.add_argument(
        "--weights",
        type=str,
        default="models/vision/smashkart_9k_yolo11s_best.pt"
        if Path("models/vision/smashkart_9k_yolo11s_best.pt").exists()
        else (
            "models/vision/smashkart_9k_yolov8s_best.pt"
            if Path("models/vision/smashkart_9k_yolov8s_best.pt").exists()
            else "experiments/kaggle_yolo_gpu_v2/yolo_runs/smashkart_yolov8n/weights/best.pt"
        ),
    )
    parser.add_argument("--conf", type=float, default=0.4)
    has_apex_safe = all(
        Path(p).exists()
        for p in (
            "models/checkpoints/best_m17_mappo_s101.pt",
            "models/checkpoints/best_m17_mappo_s202.pt",
            "models/checkpoints/best_m17_mappo_s303.pt",
            "models/checkpoints/best_trinity_gru.pt",
        )
    )
    parser.add_argument(
        "--policy",
        choices=("apex_safe", "robust_gru", "heuristic"),
        default="apex_safe" if has_apex_safe else ("robust_gru" if Path("models/checkpoints/best_robust_gru.pt").exists() else "heuristic"),
        help="Action policy behind YOLO11s + TemporalMOTTracker",
    )
    parser.add_argument(
        "--policy-ckpt",
        type=str,
        default="models/checkpoints/best_trinity_gru.pt"
        if Path("models/checkpoints/best_trinity_gru.pt").exists()
        else "models/checkpoints/best_robust_gru.pt",
    )
    parser.add_argument("--freespace", action="store_true", help="Estimate forward 8-ray wall clearance from frame pixels")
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
    tracker = TemporalMOTTracker()
    apex_router = None
    gru_policy = None
    gru_h = None
    torch_mod = None
    if args.policy == "apex_safe" and has_apex_safe:
        import torch
        from controllers.ensemble_champion import build_apex_safe_router

        torch_mod = torch
        torch.set_num_threads(1)
        apex_router = build_apex_safe_router(device="cpu")
    elif args.policy in ("apex_safe", "robust_gru") and Path(args.policy_ckpt).exists():
        import torch
        from scripts.eval_gru_ppo_canonical import FactoredGRUActorCritic

        torch_mod = torch
        torch.set_num_threads(1)
        ck = torch.load(Path(args.policy_ckpt), map_location="cpu", weights_only=False)
        gru_policy = FactoredGRUActorCritic(obs_dim=int(ck.get("obs_dim", 30)), hidden=int(ck.get("hidden", 256)))
        gru_policy.load_state_dict(ck["state_dict"])
        gru_policy.eval()
        gru_h = torch.zeros(1, gru_policy.hidden)
    active_policy = "apex_safe" if apex_router is not None else ("robust_gru" if gru_policy is not None else "heuristic")
    print(f"[KART-9000] Live bot started | weights={args.weights} | policy={active_policy} | mot_ego=True | dry_run={not args.live} | Esc to stop")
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

                dets = []
                if res.boxes is not None and len(res.boxes) > 0:
                    for cls_id, conf, xyxy in zip(
                        res.boxes.cls.tolist(),
                        res.boxes.conf.tolist(),
                        res.boxes.xyxy.tolist(),
                    ):
                        x1, y1, x2, y2 = xyxy
                        dets.append({
                            "cls": "kart" if int(cls_id) == 1 else "pickup",
                            "cx": (x1 + x2) * 0.5,
                            "cy": (y1 + y2) * 0.5,
                            "w": max(1.0, x2 - x1),
                            "h": max(1.0, y2 - y1),
                            "confidence": float(conf),
                        })

                tws = tracker.update(dets, timestamp=time.time(), frame_w=float(frame.shape[1]), frame_h=float(frame.shape[0]))
                opponents = tws["enemies"]
                pickups = tws["pickups"]
                if recover_left > 0:
                    action = (recover_dir * 3 + 0) * 2 + 0  # reverse + alternating turn
                    recover_left -= 1
                elif apex_router is not None:
                    lid_ov = estimate_freespace_lidar8(frame) if args.freespace else None
                    o16, lid8 = mot_state_to_obs_lidar(tws, step_frac=step / max(1, args.max_steps), lidar_override=lid_ov)
                    action = apex_router.act_obs_lidar(o16, lid8)
                elif gru_policy is not None and torch_mod is not None:
                    lid_ov = estimate_freespace_lidar8(frame) if args.freespace else None
                    o16, lid8 = mot_state_to_obs_lidar(tws, step_frac=step / max(1, args.max_steps), lidar_override=lid_ov)
                    x_t = torch_mod.from_numpy(featurize_ego(o16, lid8)).unsqueeze(0)
                    action, gru_h = gru_policy.act_greedy(x_t, gru_h)
                else:
                    # MOT already removed ego kart while preserving centered enemies ahead
                    ws = WorldState(timestamp=tws["timestamp"], opponents=opponents, pickups=pickups, confidence=1.0)
                    # Pass frame_width=0 sentinel? Call direct bearing selector so centered enemy stays valid!
                    if opponents:
                        best = max(opponents, key=lambda t: t.get("area", 0.0))
                        br = float(best["bearing"])
                        st = 0 if br < -0.10 else (2 if br > 0.10 else 1)
                        fr = 1 if (abs(br) < 0.18 and float(best["confidence"]) >= 0.45) else 0
                        action = (st * 3 + 2) * 2 + fr
                    elif pickups:
                        best = max(pickups, key=lambda t: t.get("area", 0.0))
                        br = float(best["bearing"])
                        st = 0 if br < -0.10 else (2 if br > 0.10 else 1)
                        action = (st * 3 + 2) * 2 + 0
                    else:
                        action = (1 * 3 + 2) * 2 + 0
                keys = ACTION_TO_KEYS[action]
                apply_keys(keys)
                if step % 15 == 0:
                    ms = (time.perf_counter() - t0) * 1000.0
                    tag = " RECOVER" if recover_left > 0 else ""
                    print(f"step={step:04d} enemies={len(opponents)} boxes={len(pickups)} ego={tws['masks']['has_ego']} keys={sorted(keys)}{tag} {ms:.1f}ms")
    finally:
        apply_keys(frozenset())
        print("[KART-9000] Stopped cleanly, all keys released.")


if __name__ == "__main__":
    main()
