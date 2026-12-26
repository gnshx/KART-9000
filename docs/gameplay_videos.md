# KART-WATCH Gameplay Video Pipeline

> Only download/train on gameplay videos you own or have explicit permission to use.

## Workflow (12 GB GPU)
1. Save authorized local gameplay `.mp4` files under `datasets/human_gameplay/videos/`.
2. Extract frames at 5 Hz:
   ```bash
   python3 scripts/extract_video_frames.py datasets/human_gameplay/videos/<clip>.mp4 --fps 5 --max-frames 2000
   ```
3. Run `KART-VISION` (YOLOv8n trained via `scripts/train_yolo_roboflow.py`) + ByteTrack to produce structured `WorldState` sequences.
4. Predict confidence-filtered pseudo-actions using `agents/observation_learning/idm.py` (`KART-WATCH`) and train the imitation policy.

## Candidate Reference Clips (Public Search Results)
- `https://www.youtube.com/watch?v=kfWy5zm94-o` (1:06 — early gameplay footage)
- `https://www.youtube.com/watch?v=c_4d4rLJtDs` (8:12 — 3D multiplayer kart battle gameplay)
- `https://www.youtube.com/watch?v=nVYZQZLnN4Q` (9:07 — multiplayer walkthrough)
- `https://www.youtube.com/watch?v=yHKPsZjupjQ` (6:37 — high-kill round)
- `https://www.youtube.com/watch?v=vQXBYOLWKL4` (3:16 — winning strategy tips)
