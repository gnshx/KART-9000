"""Standalone Native 3D 2-Frame Motion Pixel CNN v3 trainer for Kaggle Tesla T4 GPU.

Controlled 3-seed ablation against KART-PIXEL v2 (single-frame RGB: macro-F1=0.6090+/-0.0067,
mean_acc=0.6920+/-0.0235) using the EXACT same video-ID splits, optimizer, aug, and class weights.
Key hypothesis:
  Short-dt pseudo-labels (steer, throttle, fire) were derived from optical flow & flashes across
  consecutive frames (f_{t-1} -> f_t). Feeding a 9-channel tensor [prev_RGB, curr_RGB, curr-prev]
  lets the native 3D CNN perceive motion direction, expansion/speed, and muzzle flashes directly
  from pixels — zero 3D->2D heuristic conversion!
"""
from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def locate_dataset() -> tuple[Path, Path]:
    candidates = [
        Path("/kaggle/input/kart-9000-pixel-action-shortdt"),
        Path("/kaggle/input/datasets/nahiwin/kart-9000-pixel-action-shortdt"),
        Path("datasets/human_gameplay"),
        Path("artifacts/kaggle_pixel_ds"),
    ]
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for p in sorted(input_root.rglob("action_labels_shortdt.jsonl")):
            candidates.insert(0, p.parent)
            break

    manifest = ds_dir = None
    for c in candidates:
        m = c / "action_labels_shortdt.jsonl"
        if m.exists():
            manifest, ds_dir = m, c
            break
    if manifest is None or ds_dir is None:
        raise FileNotFoundError("Could not locate action_labels_shortdt.jsonl")

    frame_hits = list(ds_dir.rglob("action_frames"))
    if frame_hits and frame_hits[0].is_dir():
        frames_dir = frame_hits[0]
    else:
        tar_hits = list(ds_dir.rglob("action_frames.tar.gz"))
        if not tar_hits:
            raise FileNotFoundError(f"No action_frames dir or tar.gz under {ds_dir}")
        extract_to = Path("/tmp/pixel_ds_ext")
        extract_to.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_hits[0], "r:gz") as tf:
            tf.extractall(extract_to)
        frames_dir = extract_to / "action_frames"
    return manifest, frames_dir


def resolve_frame_path(raw_frame: str, frames_dir: Path) -> Path:
    marker = "action_frames/"
    if marker in raw_frame:
        return frames_dir / raw_frame.split(marker, 1)[1]
    return frames_dir / Path(raw_frame).name


def macro_f1_and_recall(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    f1s, recalls = [], {}
    for c in range(num_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1s.append((2.0 * prec * rec) / max(1e-8, prec + rec))
        recalls[str(c)] = round(rec, 4)
    return {"macro_f1": round(float(np.mean(f1s)), 4), "per_class_recall": recalls}


class MotionPixelDataset(Dataset):
    """Loads consecutive (prev_RGB, curr_RGB, curr-prev) 9-channel motion stack."""

    def __init__(self, records: list[dict], size: tuple[int, int] = (160, 96), augment: bool = False) -> None:
        self.records = records
        self.size = size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        curr = cv2.resize(cv2.imread(r["resolved_path"]), self.size, interpolation=cv2.INTER_AREA)
        prev = cv2.resize(cv2.imread(r["prev_resolved_path"]), self.size, interpolation=cv2.INTER_AREA)
        steer = int(r["steer"])
        if self.augment:
            if np.random.rand() < 0.5:
                curr = cv2.flip(curr, 1)
                prev = cv2.flip(prev, 1)
                if steer == 0:
                    steer = 2
                elif steer == 2:
                    steer = 0
            if np.random.rand() < 0.6:
                alpha = float(np.random.uniform(0.85, 1.15))
                beta = float(np.random.uniform(-12.0, 12.0))
                curr = np.clip(curr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                prev = np.clip(prev.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        curr_f = cv2.cvtColor(curr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        prev_f = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        diff_f = curr_f - prev_f  # signed pixel motion & muzzle-flash delta in [-1, 1]
        x9 = np.concatenate([prev_f, curr_f, diff_f], axis=-1)
        x = torch.from_numpy(x9).permute(2, 0, 1)
        return (
            x,
            torch.tensor(steer, dtype=torch.long),
            torch.tensor(int(r["throttle"]), dtype=torch.long),
            torch.tensor(int(r["fire"]), dtype=torch.long),
            torch.tensor(float(r["confidence"]), dtype=torch.float32),
        )


class KartPixelMotionCNN(nn.Module):
    def __init__(self, in_ch: int = 9) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((3, 5)),
        )
        self.trunk = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 5, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.steer_head = nn.Linear(256, 3)
        self.throttle_head = nn.Linear(256, 3)
        self.fire_head = nn.Linear(256, 2)

    def forward(self, x: torch.Tensor):
        h = self.trunk(self.backbone(x))
        return self.steer_head(h), self.throttle_head(h), self.fire_head(h)


def train_seed(records: list[dict], seed: int, epochs: int, batch_size: int, lr: float, out_dir: Path, device: torch.device) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    videos = sorted({r["video"] for r in records})
    rng = np.random.default_rng(seed)
    perm_vids = list(videos)
    if seed != 42:
        rng.shuffle(perm_vids)
    val_vids = set(perm_vids[max(1, int(len(perm_vids) * 0.85)) :])
    train_recs = [r for r in records if r["video"] not in val_vids]
    val_recs = [r for r in records if r["video"] in val_vids]

    train_loader = DataLoader(MotionPixelDataset(train_recs, augment=True), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(MotionPixelDataset(val_recs, augment=False), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    st_cnt = np.bincount([r["steer"] for r in train_recs], minlength=3).astype(np.float32)
    th_cnt = np.bincount([r["throttle"] for r in train_recs], minlength=3).astype(np.float32)
    fr_cnt = np.bincount([r["fire"] for r in train_recs], minlength=2).astype(np.float32)
    w_st = torch.tensor((st_cnt.sum() / (3.0 * np.maximum(1.0, st_cnt))) ** 0.5, device=device)
    w_th = torch.tensor((th_cnt.sum() / (3.0 * np.maximum(1.0, th_cnt))) ** 0.5, device=device)
    w_fr = torch.tensor((fr_cnt.sum() / (2.0 * np.maximum(1.0, fr_cnt))) ** 0.5, device=device)

    model = KartPixelMotionCNN(in_ch=9).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_ep = 0
    best_detail = {}
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, st, th, fr, w in train_loader:
            x, st, th, fr, w = x.to(device), st.to(device), th.to(device), fr.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ls, lt, lf = model(x)
                loss = (
                    (F.cross_entropy(ls, st, weight=w_st, reduction="none", label_smoothing=0.05) * w).mean()
                    + (F.cross_entropy(lt, th, weight=w_th, reduction="none", label_smoothing=0.05) * w).mean()
                    + (F.cross_entropy(lf, fr, weight=w_fr, reduction="none", label_smoothing=0.05) * w).mean()
                )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        ys, ps, yt, pt, yf, pf = [], [], [], [], [], []
        val_loss = 0.0
        with torch.no_grad():
            for x, st, th, fr, _ in val_loader:
                x, st, th, fr = x.to(device), st.to(device), th.to(device), fr.to(device)
                ls, lt, lf = model(x)
                val_loss += float((F.cross_entropy(ls, st) + F.cross_entropy(lt, th) + F.cross_entropy(lf, fr)).item())
                ys.append(st.cpu().numpy()); ps.append(ls.argmax(-1).cpu().numpy())
                yt.append(th.cpu().numpy()); pt.append(lt.argmax(-1).cpu().numpy())
                yf.append(fr.cpu().numpy()); pf.append(lf.argmax(-1).cpu().numpy())

        ys, ps = np.concatenate(ys), np.concatenate(ps)
        yt, pt = np.concatenate(yt), np.concatenate(pt)
        yf, pf = np.concatenate(yf), np.concatenate(pf)
        s_acc = float((ys == ps).mean())
        t_acc = float((yt == pt).mean())
        f_acc = float((yf == pf).mean())
        mean_acc = (s_acc + t_acc + f_acc) / 3.0
        sf1 = macro_f1_and_recall(ys, ps, 3)
        tf1 = macro_f1_and_recall(yt, pt, 3)
        ff1 = macro_f1_and_recall(yf, pf, 2)
        mean_f1 = (sf1["macro_f1"] + tf1["macro_f1"] + ff1["macro_f1"]) / 3.0

        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, len(train_loader)), 4),
            "val_loss": round(val_loss / max(1, len(val_loader)), 4),
            "steer_acc": round(s_acc, 4),
            "throttle_acc": round(t_acc, 4),
            "fire_acc": round(f_acc, 4),
            "mean_acc": round(mean_acc, 4),
            "steer_macro_f1": sf1["macro_f1"],
            "throttle_macro_f1": tf1["macro_f1"],
            "fire_macro_f1": ff1["macro_f1"],
            "mean_macro_f1": round(mean_f1, 4),
        }
        history.append(rec)
        print(
            f"[v3 s={seed}] ep={ep:02d} tr={rec['train_loss']:.3f} val={rec['val_loss']:.3f} | "
            f"acc=(s={s_acc:.3f},t={t_acc:.3f},f={f_acc:.3f},m={mean_acc:.3f}) | "
            f"macroF1={mean_f1:.3f}"
        )
        if mean_f1 > best_score:
            best_score = mean_f1
            best_ep = ep
            best_detail = {**rec, "steer_recall": sf1["per_class_recall"], "throttle_recall": tf1["per_class_recall"], "fire_recall": ff1["per_class_recall"]}
            torch.save(model.state_dict(), out_dir / f"kart_pixel_cnn_v3_s{seed}.pt")

    return {
        "seed": seed,
        "train_samples": len(train_recs),
        "val_samples": len(val_recs),
        "val_videos": sorted(val_vids),
        "best_epoch": best_ep,
        "best_mean_macro_f1": round(best_score, 4),
        "best_detail": best_detail,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("/kaggle/working/pixel_bc_v3") if Path("/kaggle/working").exists() else Path("experiments/pixel_bc_v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest, frames_dir = locate_dataset()
    ds_root = manifest.parent
    jpg_index: dict[tuple[str, str], Path] = {}
    for root_dir in (frames_dir, ds_root):
        if root_dir.exists():
            for jpg in root_dir.rglob("*.jpg"):
                jpg_index[(jpg.parent.name, jpg.name)] = jpg
        if jpg_index:
            break

    raw_by_video: dict[str, list[dict]] = {}
    with manifest.open() as f:
        for line in f:
            r = json.loads(line)
            fp = resolve_frame_path(r["frame"], frames_dir)
            if not fp.exists():
                parts = Path(r["frame"])
                fp = jpg_index.get((parts.parent.name, parts.name), fp)
            if fp.exists():
                r["resolved_path"] = str(fp)
                raw_by_video.setdefault(r["video"], []).append(r)

    # Pair each frame with its immediate previous frame in the same video
    records = []
    for vid, vlist in raw_by_video.items():
        vlist.sort(key=lambda x: x["frame"])
        for i in range(1, len(vlist)):
            r = vlist[i]
            if float(r["confidence"]) >= 0.35:
                r["prev_resolved_path"] = vlist[i - 1]["resolved_path"]
                records.append(r)

    print(f"[KART-PIXEL-V3] device={device} indexed_jpgs={len(jpg_index)} paired_samples={len(records)}")
    if not records:
        raise RuntimeError(f"Resolved 0 paired motion frames under {ds_root}!")

    seeds = [42, 43, 44]
    runs = [train_seed(records, s, epochs=20, batch_size=64, lr=1e-3, out_dir=out_dir, device=device) for s in seeds]
    f1s = [r["best_mean_macro_f1"] for r in runs]
    accs = [r["best_detail"]["mean_acc"] for r in runs]

    summary = {
        "version": "kart_pixel_cnn_v3_9ch_motion_3seed",
        "in_channels": 9,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_samples": len(records),
        "seeds": seeds,
        "mean_macro_f1_avg": round(float(np.mean(f1s)), 4),
        "mean_macro_f1_std": round(float(np.std(f1s)), 4),
        "mean_acc_avg": round(float(np.mean(accs)), 4),
        "mean_acc_std": round(float(np.std(accs)), 4),
        "runs": runs,
    }
    (out_dir / "pixel_bc_v3_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[KART-PIXEL-V3] DONE | mean_macro_f1={summary['mean_macro_f1_avg']:.4f}+/-{summary['mean_macro_f1_std']:.4f} | mean_acc={summary['mean_acc_avg']:.4f}+/-{summary['mean_acc_std']:.4f}")


if __name__ == "__main__":
    main()
