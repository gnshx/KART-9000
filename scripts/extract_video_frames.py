"""Extract frames from authorized local gameplay videos (.mp4) for KART-WATCH."""
from __future__ import annotations

import argparse
from pathlib import Path


def extract(video_path: Path, out_dir: Path, target_fps: float = 5.0, max_frames: int = 500) -> int:
    try:
        import cv2
    except ImportError:
        raise SystemExit("OpenCV not installed. Install with: pip install opencv-python")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(src_fps / target_fps)))
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    idx = 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            out_file = out_dir / f"frame_{saved:05d}.jpg"
            cv2.imwrite(str(out_file), frame)
            saved += 1
        idx += 1
    cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from local gameplay video")
    parser.add_argument("video", type=Path, help="Path to local .mp4 file")
    parser.add_argument("--out", type=Path, default=Path("datasets/human_gameplay/frames"))
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--max-frames", type=int, default=500)
    args = parser.parse_args()

    n = extract(args.video, args.out, target_fps=args.fps, max_frames=args.max_frames)
    print(f"Extracted {n} frames from {args.video} -> {args.out}")


if __name__ == "__main__":
    main()
