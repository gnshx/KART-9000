"""Bundle real KART-9000 experiment JSONs into dashboard/data.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_json(rel: str) -> dict | None:
    p = ROOT / rel
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main() -> None:
    payload = {
        "tournament": load_json("experiments/baseline_tournament.json"),
        "full_eval": load_json("experiments/full_eval_report.json"),
        "kaggle_gpu_v2": load_json("experiments/kaggle_gpu_alpha_v2/kart_alpha_metrics.json"),
    }
    out = ROOT / "dashboard" / "data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
