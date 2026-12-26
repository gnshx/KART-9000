# KART-9000 External Datasets Reference

## 1. Roboflow Universe — `smashkart/smash-kart` (Object Detection)
- **URL:** https://universe.roboflow.com/smashkart/smash-kart
- **License:** CC BY 4.0
- **Size:** 198 images (2 versions; script targets version `5`)
- **Classes (2):** `box`, `karts`
- **Use in KART-9000:** Phase 3 (`KART-VISION`) 2D YOLOv8n detector training via `scripts/train_yolo_roboflow.py` (requires `ROBOFLOW_API_KEY`).

## 2. Hugging Face — `amsminn/smash-karts-multiplayer-trajectory` (Agent Trace)
- **URL:** https://huggingface.co/datasets/amsminn/smash-karts-multiplayer-trajectory
- **Size:** 1 session (`385` JSONL records, `6.44 MB`, ~42 min)
- **Languages:** Korean / English
- **Content:** Codex CLI coding-agent trajectory implementing a multiplayer browser-based 3D kart battle game inspired by Smash Karts (rules, weapons, effects, keyboard controls, validation).
- **Use in KART-9000:** Reference architecture/design notes for future Phase 1B (3D browser multiplayer arena) — **not** gameplay observation data for RL/BC.
