"""Convert a pure-JAX KART-9000 `.npz` checkpoint into a PyTorch FactoredActorCritic `.pt` file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("out_pt", type=Path)
    args = ap.parse_args()

    data = np.load(args.npz, allow_pickle=False)
    meta = json.loads(str(data["__meta__"])) if "__meta__" in data.files else {}
    sd = {k: torch.from_numpy(data[k].astype(np.float32)) for k in data.files if k != "__meta__"}
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": sd,
            "obs_dim": int(meta.get("obs_dim", 30)),
            "hidden": int(meta.get("hidden", 512)),
            "factored": True,
            "source": str(args.npz),
            "metrics": meta.get("metrics", {}),
        },
        args.out_pt,
    )
    print(f"Converted {args.npz} -> {args.out_pt} ({len(sd)} tensors)")


if __name__ == "__main__":
    main()
