"""Calibrated short-dt optical-flow pseudo-action labeler directly from .mp4 videos.

Why direct .mp4 pairs instead of 2 Hz JPGs:
  At 2 Hz (500 ms gap), objects jump across the screen and dense optical flow breaks.
  Sampling consecutive pairs (frame t, frame t+dt_frames where dt ~ 65-100 ms) gives
  accurate camera ego-motion for steer/throttle and true spike detection for fire/explosions.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def compute_pair_signals(prev_gray: np.ndarray, curr_gray: np.ndarray) -> dict:
    """Compute raw optical-flow & brightness-spike signals from a short-dt frame pair."""
    h, w = prev_gray.shape[:2]
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    fx, fy = flow[..., 0], flow[..., 1]

    # Sample background / peripheral motion (exclude top HUD bar & centered ego kart)
    mask = np.ones((h, w), dtype=bool)
    mask[: int(h * 0.16), :] = False
    mask[int(h * 0.62) :, int(w * 0.34) : int(w * 0.66)] = False
    bg_fx = fx[mask]
    bg_fy = fy[mask]
    # Trimmed mean preserves steady camera rotation better than median=0
    mean_fx = float(np.mean(np.clip(bg_fx, -12.0, 12.0)))
    mag = float(np.mean(np.clip(np.hypot(bg_fx, bg_fy), 0.0, 15.0)))

    # Radial divergence (left pushes left, right pushes right => forward motion)
    left_fx = float(np.mean(np.clip(fx[int(h * 0.25) : int(h * 0.72), : int(w * 0.33)], -12.0, 12.0)))
    right_fx = float(np.mean(np.clip(fx[int(h * 0.25) : int(h * 0.72), int(w * 0.67) :], -12.0, 12.0)))
    div = right_fx - left_fx

    # Muzzle/rocket flash spike inside upper-center firing corridor minus global brightness shift
    roi_p = prev_gray[int(h * 0.22) : int(h * 0.62), int(w * 0.32) : int(w * 0.68)].astype(np.float32)
    roi_c = curr_gray[int(h * 0.22) : int(h * 0.62), int(w * 0.32) : int(w * 0.68)].astype(np.float32)
    global_shift = float(np.mean(curr_gray.astype(np.float32) - prev_gray.astype(np.float32)))
    local_diff = (roi_c - roi_p) - global_shift
    # 95th-percentile positive spike detects localized flashes instead of scene cuts
    flash_p95 = float(np.percentile(np.maximum(0.0, local_diff), 95))
    frame_diff = float(np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32))))

    return {
        "mean_fx": mean_fx,
        "flow_div": div,
        "flow_mag": mag,
        "flash_p95": flash_p95,
        "frame_diff": frame_diff,
    }


def infer_transition_action(prev_gray: np.ndarray, curr_gray: np.ndarray, yolo_boxes: list | None = None) -> dict:
    """Backward-compatible single-pair inference helper."""
    s = compute_pair_signals(prev_gray, curr_gray)
    # Default thresholds tuned for short-dt (65-100ms) 160x96 frames
    if s["mean_fx"] > 0.35:
        steer = 0
    elif s["mean_fx"] < -0.35:
        steer = 2
    else:
        steer = 1
    if s["flow_div"] > 0.25 or s["flow_mag"] > 1.2:
        throttle = 2
    elif s["flow_div"] < -0.45:
        throttle = 0
    else:
        throttle = 1
    fire = 1 if s["flash_p95"] > 22.0 else 0
    conf = float(np.clip(0.5 * min(1.0, abs(s["mean_fx"]) / 1.5 if steer != 1 else 0.7) + 0.5 * min(1.0, s["flow_mag"] / 3.0), 0.15, 0.98))
    return {
        "steer": steer,
        "throttle": throttle,
        "fire": fire,
        "action": (steer * 3 + throttle) * 2 + fire,
        "confidence": round(conf, 3),
        "mean_fx": round(s["mean_fx"], 3),
        "flow_div": round(s["flow_div"], 3),
        "flow_mag": round(s["flow_mag"], 3),
        "flash_p95": round(s["flash_p95"], 2),
        "num_boxes": len(yolo_boxes or []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrated short-dt video action labeler")
    parser.add_argument("--videos-dir", type=Path, default=Path("datasets/human_gameplay/videos"))
    parser.add_argument("--out-frames", type=Path, default=Path("datasets/human_gameplay/action_frames"))
    parser.add_argument("--out", type=Path, default=Path("datasets/human_gameplay/action_labels_shortdt.jsonl"))
    parser.add_argument("--samples-per-sec", type=float, default=2.0)
    parser.add_argument("--max-per-video", type=int, default=250)
    parser.add_argument("--dt-frames", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    videos = sorted(args.videos_dir.glob("*.mp4"))
    args.out_frames.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    raw_records: list[dict] = []
    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(args.dt_frames + 1, int(round(fps / args.samples_per_sec)))
        vid_id = vp.stem
        out_vd = args.out_frames / vid_id
        out_vd.mkdir(parents=True, exist_ok=True)

        saved = 0
        pos = 0
        while saved < args.max_per_video and (total == 0 or pos + args.dt_frames < total):
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok1, f1 = cap.read()
            if not ok1:
                break
            ok2 = True
            f2 = None
            for _ in range(args.dt_frames):
                ok2, f2 = cap.read()
                if not ok2:
                    break
            if not ok2 or f2 is None:
                break

            s1 = cv2.resize(f1, (160, 96), interpolation=cv2.INTER_AREA)
            s2 = cv2.resize(f2, (160, 96), interpolation=cv2.INTER_AREA)
            g1 = cv2.cvtColor(s1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(s2, cv2.COLOR_BGR2GRAY)

            sig = compute_pair_signals(g1, g2)
            # Filter out static menus, black frames, and hard scene cuts
            if sig["frame_diff"] < 1.5 or sig["frame_diff"] > 45.0:
                pos += stride
                continue

            fp = out_vd / f"f_{saved:04d}.jpg"
            cv2.imwrite(str(fp), s1, [cv2.IMWRITE_JPEG_QUALITY, 90])
            raw_records.append({
                "video": vid_id,
                "frame": str(fp),
                **sig,
            })
            saved += 1
            pos += stride
        cap.release()

    if not raw_records:
        raise SystemExit("No valid short-dt transitions extracted.")

    # Adaptive percentile-based calibration for balanced, physically meaningful labels
    fxs = np.array([r["mean_fx"] for r in raw_records], dtype=np.float32)
    divs = np.array([r["flow_div"] for r in raw_records], dtype=np.float32)
    mags = np.array([r["flow_mag"] for r in raw_records], dtype=np.float32)
    flashes = np.array([r["flash_p95"] for r in raw_records], dtype=np.float32)

    # Deadzone = 30th percentile of |mean_fx| (at least 0.12 px) so ~35% left / ~30% straight / ~35% right
    fx_dead = max(0.12, float(np.percentile(np.abs(fxs), 30)))
    div_fwd = float(np.percentile(divs, 40))
    div_rev = float(np.percentile(divs, 12))
    mag_fwd = float(np.percentile(mags, 45))
    flash_thr = float(np.percentile(flashes, 82))  # top ~18% spikes = firing / explosion events

    steer_hist = {0: 0, 1: 0, 2: 0}
    th_hist = {0: 0, 1: 0, 2: 0}
    fire_pos = 0

    with args.out.open("w") as f:
        for r in raw_records:
            if r["mean_fx"] > fx_dead:
                steer = 0  # scene right => kart turned left
            elif r["mean_fx"] < -fx_dead:
                steer = 2  # scene left => kart turned right
            else:
                steer = 1

            if r["flow_div"] < div_rev and r["flow_mag"] > 0.35:
                throttle = 0  # reverse
            elif r["flow_div"] > div_fwd or r["flow_mag"] > mag_fwd:
                throttle = 2  # forward
            else:
                throttle = 1  # coast

            fire = 1 if r["flash_p95"] >= flash_thr else 0
            steer_conf = min(1.0, abs(r["mean_fx"]) / (fx_dead * 3.0)) if steer != 1 else 0.72
            mot_conf = min(1.0, r["flow_mag"] / max(0.5, float(np.percentile(mags, 85))))
            conf = float(np.clip(0.55 * steer_conf + 0.45 * mot_conf, 0.2, 0.98))

            rec = {
                "video": r["video"],
                "frame": r["frame"],
                "steer": steer,
                "throttle": throttle,
                "fire": fire,
                "action": (steer * 3 + throttle) * 2 + fire,
                "confidence": round(conf, 3),
                "mean_fx": round(r["mean_fx"], 3),
                "flow_div": round(r["flow_div"], 3),
                "flow_mag": round(r["flow_mag"], 3),
                "flash_p95": round(r["flash_p95"], 2),
            }
            f.write(json.dumps(rec) + "\n")
            steer_hist[steer] += 1
            th_hist[throttle] += 1
            fire_pos += fire

    summary = {
        "videos": len(videos),
        "labeled_transitions": len(raw_records),
        "dt_frames": args.dt_frames,
        "thresholds": {
            "fx_dead": round(fx_dead, 3),
            "div_rev": round(div_rev, 3),
            "div_fwd": round(div_fwd, 3),
            "mag_fwd": round(mag_fwd, 3),
            "flash_thr": round(flash_thr, 2),
        },
        "signal_quantiles": {
            "fx_p10_p50_p90": [round(float(np.percentile(fxs, q)), 3) for q in (10, 50, 90)],
            "mag_p10_p50_p90": [round(float(np.percentile(mags, q)), 3) for q in (10, 50, 90)],
            "flash_p50_p90_p95": [round(float(np.percentile(flashes, q)), 2) for q in (50, 90, 95)],
        },
        "steer_hist": steer_hist,
        "throttle_hist": th_hist,
        "fire_positives": fire_pos,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "output": str(args.out),
    }
    (args.out.parent / "action_labels_shortdt_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
