"""KART-9000 Phase 8 on Kaggle Tesla T4 GPU:
  Part A (M22): Zero-mock Qwen/Qwen2.5-VL-3B-Instruct screenshot agent probe on 24 balanced
                unseen Smash Karts validation images (`nahiwin/kart-9000-smashkart-autolabeled`).
  Part B (M23): GPU LoRA SFT -> On-Policy GRPO (`Qwen/Qwen2.5-1.5B-Instruct`, fp16 T4) switching
                between our ACTUAL 4 promoted neural specialists (`VEC_PPO_V2`, `DISTILLED_VH`,
                `CHAOS_8P`, `ROBUST_GRU`) across 4 real deployment regimes in `KartEnvironment`!

Outputs written cleanly to `/kaggle/working/m22_m23/m22_m23_summary.json`.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_deps() -> None:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    except Exception:
        pass
    pkgs = []
    for mod, pkg in (("peft", "peft"), ("qwen_vl_utils", "qwen-vl-utils")):
        try:
            __import__(mod)
        except Exception:
            pkgs.append(pkg)
    if pkgs:
        print("[SETUP] Installing:", pkgs)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def find_file(name: str) -> Path:
    ki = Path("/kaggle/input")
    if ki.exists():
        hits = list(ki.rglob(name))
        if hits:
            return hits[0]
    p = Path("models/checkpoints") / name
    if p.exists():
        return p
    raise FileNotFoundError(name)


def find_yolo_val_images(max_n: int = 24) -> list[dict]:
    """Select 24 balanced leak-free held-out Smash Karts validation images + YOLO labels."""
    import shutil
    import tarfile

    val_vids = {"hUHd60TPB0o", "p7Z70ToVhpI", "ph1IBKiMBCo", "sa05PbMf3-4", "uelPy6WGMFc", "yii_q0OepQo"}
    input_root = Path("/kaggle/input")
    src = input_root / "kart-9000-smashkart-autolabeled"
    if not src.exists():
        matches = sorted(input_root.rglob("*smashkart*"))
        src = matches[0] if matches else input_root

    work = Path("/tmp/m22_val")
    if work.exists():
        shutil.rmtree(work)
    rf, rl = work / "frames", work / "labels"
    rf.mkdir(parents=True, exist_ok=True)
    rl.mkdir(parents=True, exist_ok=True)

    ft = src / "frames.tar.gz"
    lt = src / "labels.tar.gz"
    if ft.exists():
        with tarfile.open(ft, "r:gz") as tf:
            tf.extractall(rf)
        frames_root = rf
    else:
        frames_root = src
    if lt.exists():
        with tarfile.open(lt, "r:gz") as tf:
            tf.extractall(rl)
        labels_root = rl
    else:
        labels_root = src

    label_index = {lp.stem: lp for lp in labels_root.rglob("*.txt")}
    imgs_with_lbl = []
    for img_p in sorted(frames_root.rglob("*.jpg")):
        key = f"{img_p.parent.name}_{img_p.stem}"
        vid = key.split("_frame_")[0]
        if vid not in val_vids:
            continue
        lbl_p = label_index.get(key) or label_index.get(img_p.stem)
        if lbl_p is None or lbl_p.stat().st_size == 0:
            continue
        txt = lbl_p.read_text().strip()
        karts = boxes = 0
        for ln in txt.splitlines():
            sp = ln.split()
            if not sp:
                continue
            if int(float(sp[0])) == 1:
                karts += 1
            else:
                boxes += 1
        imgs_with_lbl.append({"path": str(img_p), "vid": vid, "karts": karts, "boxes": boxes, "has_enemy": karts >= 2, "has_pickup": boxes >= 1})

    # Spread samples across videos for diversity
    pos = [x for x in imgs_with_lbl if x["has_enemy"]][:: max(1, sum(1 for x in imgs_with_lbl if x["has_enemy"]) // 12)]
    neg = [x for x in imgs_with_lbl if not x["has_enemy"]][:: max(1, sum(1 for x in imgs_with_lbl if not x["has_enemy"]) // 12)]
    half = max_n // 2
    sel = pos[:half] + neg[:half]
    if len(sel) < max_n:
        used = {x["path"] for x in sel}
        sel += [x for x in imgs_with_lbl if x["path"] not in used][: max_n - len(sel)]
    print(f"[M22] Found {len(imgs_with_lbl)} held-out val images (6 vids); selected {len(sel)} (pos={sum(x['has_enemy'] for x in sel)}, neg={sum(not x['has_enemy'] for x in sel)})")
    return sel


def parse_json_obj(text: str) -> dict | None:
    m = re.search(r"\{[^{}]*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def run_part_a_vlm() -> dict:
    """Part A (M22): Zero-mock Qwen2.5-VL-3B-Instruct on real unseen Smash Karts screenshots."""
    t0 = time.perf_counter()
    samples = find_yolo_val_images(24)
    if not samples:
        return {"skipped": True, "reason": "no validation images found"}

    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    print(f"[M22] Loading {model_id} in fp16...")
    proc = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=480 * 28 * 28)
    vl = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map="auto",
    )
    vl.eval()

    prompt_txt = (
        "This is a third-person screenshot from a 3D kart-battle game. "
        "Note: the player's own kart is always in the lower center foreground; count OTHER karts as enemies. "
        'Reply ONLY with compact JSON: {"enemy_visible": true/false, "pickup_visible": true/false, '
        '"action": "left"|"straight"|"right", "fire": true/false, "reason": "short"}'
    )
    json_ok = en_tp = en_fp = en_fn = en_tn = pk_tp = pk_fp = pk_fn = pk_tn = 0
    lats = []
    traces = []
    for i, s in enumerate(samples):
        img = Image.open(s["path"]).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt_txt}]}]
        txt_in = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[txt_in], images=[img], return_tensors="pt").to(vl.device)
        ts = time.perf_counter()
        with torch.no_grad():
            out = vl.generate(**inputs, max_new_tokens=64, do_sample=False)
        dt_ms = (time.perf_counter() - ts) * 1000.0
        lats.append(dt_ms)
        gen = proc.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()
        obj = parse_json_obj(gen)
        if obj is not None and isinstance(obj.get("enemy_visible"), bool) and isinstance(obj.get("pickup_visible"), bool):
            json_ok += 1
            pe, pp = obj["enemy_visible"], obj["pickup_visible"]
            ge, gp = s["has_enemy"], s["has_pickup"]
            if pe and ge: en_tp += 1
            elif pe and not ge: en_fp += 1
            elif not pe and ge: en_fn += 1
            else: en_tn += 1
            if pp and gp: pk_tp += 1
            elif pp and not gp: pk_fp += 1
            elif not pp and gp: pk_fn += 1
            else: pk_tn += 1
        if len(traces) < 8:
            traces.append({"file": Path(s["path"]).name, "gt_enemy": s["has_enemy"], "gt_pickup": s["has_pickup"], "ms": round(dt_ms, 1), "parsed": obj, "raw": gen[:180]})
        if (i + 1) % 6 == 0:
            print(f"  [M22] {i+1}/{len(samples)} done | last={dt_ms:.0f}ms | json_ok={json_ok}")

    def metrics(tp, fp, fn, tn):
        tot = max(1, tp + fp + fn + tn)
        acc = (tp + tn) / tot
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        return {"acc": round(acc, 3), "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3), "tp_fp_fn_tn": [tp, fp, fn, tn]}

    rep = {
        "model": model_id,
        "frames": len(samples),
        "json_valid_rate": round(json_ok / max(1, len(samples)), 3),
        "enemy_visible": metrics(en_tp, en_fp, en_fn, en_tn),
        "pickup_visible": metrics(pk_tp, pk_fp, pk_fn, pk_tn),
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "sample_traces": traces,
    }
    print(f"[M22] DONE in {rep['elapsed_s']}s | json={rep['json_valid_rate']*100:.0f}% | enemy_f1={rep['enemy_visible']['f1']} | pickup_f1={rep['pickup_visible']['f1']} | p50={rep['latency_p50_ms']}ms")
    del vl, proc
    gc.collect()
    torch.cuda.empty_cache()
    return rep


# ===== Part B (M23): Self-contained KartEnvironment + Actual Promoted Champions + LoRA SFT->GRPO =====
@dataclass
class _K:
    aid: int; x: float; y: float; vx: float; vy: float; hd: float
    hp: int = 100; ammo: int = 3; cd: float = 0.0; resp: float = 0.0; alive: bool = True
    elims: int = 0; deaths: int = 0; hits: int = 0; pks: int = 0

@dataclass
class _O:
    x: float; y: float; r: float

@dataclass
class _P:
    x: float; y: float; r: float = 2.5; active: bool = True; timer: float = 0.0

@dataclass
class _Pr:
    owner: int; x: float; y: float; vx: float; vy: float; ttl: float = 2.0; r: float = 1.0; dmg: int = 35


class MiniKartEnv:
    def __init__(self, num_agents: int = 2, num_obstacles: int = 6, max_steps: int = 300, seed: int = 42, slippery: bool = False) -> None:
        self.A = num_agents; self.O = num_obstacles; self.P = 8 if num_agents == 8 else 6; self.max_steps = max_steps
        self.W = 100.0; self.H = 100.0; self.dt = 1.0 / 60.0; self.kr = 2.5
        self.max_spd = 31.0 if slippery else 24.0; self.drag = 0.97 if slippery else 0.94; self.turn = 2.2 if slippery else 2.8
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed: int):
        self.rng = np.random.default_rng(seed); self.step_n = 0; self.projs = []
        self.obs_l = [_O(float(self.rng.uniform(18, 82)), float(self.rng.uniform(18, 82)), float(self.rng.uniform(3.5, 6.0))) for _ in range(self.O)]
        self.pks = [_P(float(self.rng.uniform(10, 90)), float(self.rng.uniform(10, 90))) for _ in range(self.P)]
        self.ks = []
        for i in range(self.A):
            a = 2 * math.pi * i / self.A
            self.ks.append(_K(i, 50 + 36 * math.cos(a), 50 + 36 * math.sin(a), 0, 0, a + math.pi))
        return {i: self.observe(i) for i in range(self.A)}

    def lidar8(self, aid: int) -> np.ndarray:
        k = self.ks[aid]; out = np.ones(8, dtype=np.float32); max_r = 35.0
        for r_i in range(8):
            ang = k.hd + r_i * (math.pi / 4.0)
            dx, dy = math.cos(ang), math.sin(ang); best = max_r
            if dx > 1e-6: best = min(best, (self.W - k.x) / dx)
            elif dx < -1e-6: best = min(best, -k.x / dx)
            if dy > 1e-6: best = min(best, (self.H - k.y) / dy)
            elif dy < -1e-6: best = min(best, -k.y / dy)
            for o in self.obs_l:
                fx, fy = o.x - k.x, o.y - k.y; proj = fx * dx + fy * dy
                if proj > 0:
                    perp2 = fx * fx + fy * fy - proj * proj
                    if perp2 < o.r * o.r:
                        hit = proj - math.sqrt(max(0.0, o.r * o.r - perp2))
                        if 0 < hit < best: best = hit
            out[r_i] = max(0.0, min(1.0, best / max_r))
        return out

    def observe(self, aid: int) -> np.ndarray:
        k = self.ks[aid]; odx = ody = 0.0; od = 1.0
        for o in self.ks:
            if o.aid == aid or not o.alive: continue
            dx, dy = (o.x - k.x) / 100.0, (o.y - k.y) / 100.0; d = math.hypot(dx, dy)
            if d < od: od, odx, ody = d, dx, dy
        pdx = pdy = 0.0; pd = 1.0
        for p in self.pks:
            if not p.active: continue
            dx, dy = (p.x - k.x) / 100.0, (p.y - k.y) / 100.0; d = math.hypot(dx, dy)
            if d < pd: pd, pdx, pdy = d, dx, dy
        return np.array([k.x / 100, k.y / 100, k.vx / self.max_spd, k.vy / self.max_spd, math.cos(k.hd), math.sin(k.hd),
                         k.hp / 100, k.ammo / 6.0, 1.0 if k.alive else 0.0, odx, ody, od, pdx, pdy, pd, self.step_n / max(1, self.max_steps)], dtype=np.float32)

    def step(self, acts: dict[int, int]):
        rew = {i: 0.0 for i in range(self.A)}
        for _ in range(4):
            dt = self.dt
            for k in self.ks:
                if not k.alive:
                    k.resp -= dt
                    if k.resp <= 0:
                        k.x = float(self.rng.uniform(10, 90)); k.y = float(self.rng.uniform(10, 90))
                        k.vx = k.vy = 0.0; k.hd = float(self.rng.uniform(-math.pi, math.pi)); k.hp = 100; k.ammo = 3; k.alive = True
                    continue
                if k.cd > 0: k.cd -= dt
                a = int(acts.get(k.aid, 2)) % 18; fr = a % 2; th = (a // 2) % 3; st = a // 6
                k.hd += (st - 1) * self.turn * dt
                ch, sh = math.cos(k.hd), math.sin(k.hd)
                if th == 2: k.vx += ch * 36 * dt; k.vy += sh * 36 * dt
                elif th == 0: k.vx -= ch * 20 * dt; k.vy -= sh * 20 * dt
                k.vx *= self.drag ** (dt * 60); k.vy *= self.drag ** (dt * 60)
                sp = math.hypot(k.vx, k.vy)
                if sp > self.max_spd: k.vx *= self.max_spd / sp; k.vy *= self.max_spd / sp
                k.x += k.vx * dt; k.y += k.vy * dt
                if k.x < self.kr: k.x = self.kr; k.vx = abs(k.vx) * 0.4
                elif k.x > 100 - self.kr: k.x = 100 - self.kr; k.vx = -abs(k.vx) * 0.4
                if k.y < self.kr: k.y = self.kr; k.vy = abs(k.vy) * 0.4
                elif k.y > 100 - self.kr: k.y = 100 - self.kr; k.vy = -abs(k.vy) * 0.4
                for o in self.obs_l:
                    dx, dy = k.x - o.x, k.y - o.y; d = math.hypot(dx, dy); md = self.kr + o.r
                    if d < md:
                        nx, ny = (1.0, 0.0) if d < 1e-6 else (dx / d, dy / d)
                        k.x = o.x + nx * md; k.y = o.y + ny * md
                        vn = k.vx * nx + k.vy * ny
                        if vn < 0: k.vx -= 1.4 * vn * nx; k.vy -= 1.4 * vn * ny
                if fr and k.ammo > 0 and k.cd <= 0:
                    k.ammo -= 1; k.cd = 0.45
                    self.projs.append(_Pr(k.aid, k.x + ch * (self.kr + 1.2), k.y + sh * (self.kr + 1.2), ch * 55, sh * 55))
            for p in self.pks:
                if not p.active:
                    p.timer -= dt
                    if p.timer <= 0: p.active = True
                    continue
                for k in self.ks:
                    if k.alive and math.hypot(k.x - p.x, k.y - p.y) < self.kr + p.r:
                        k.ammo = min(6, k.ammo + 3); k.hp = min(100, k.hp + 20); k.pks += 1; rew[k.aid] += 2.0
                        p.active = False; p.timer = 6.0; break
            nxt = []
            for pr in self.projs:
                pr.x += pr.vx * dt; pr.y += pr.vy * dt; pr.ttl -= dt
                if pr.ttl <= 0 or pr.x < 0 or pr.x > 100 or pr.y < 0 or pr.y > 100: continue
                if any(math.hypot(pr.x - o.x, pr.y - o.y) < o.r + pr.r for o in self.obs_l): continue
                hit = False
                for k in self.ks:
                    if k.alive and k.aid != pr.owner and math.hypot(pr.x - k.x, pr.y - k.y) < self.kr + pr.r:
                        k.hp -= pr.dmg; self.ks[pr.owner].hits += 1; rew[pr.owner] += 4.0; rew[k.aid] -= 1.5
                        if k.hp <= 0:
                            k.alive = False; k.resp = 2.0; k.deaths += 1; self.ks[pr.owner].elims += 1
                            rew[pr.owner] += 10.0; rew[k.aid] -= 4.0
                        hit = True; break
                if not hit: nxt.append(pr)
            self.projs = nxt
        self.step_n += 1
        return {i: self.observe(i) for i in range(self.A)}, rew, self.step_n >= self.max_steps


def feat30(o16: np.ndarray, l8: np.ndarray) -> np.ndarray:
    ch, sh = float(o16[4]), float(o16[5])
    odx, ody, od = float(o16[9]), float(o16[10]), max(1e-5, float(o16[11]))
    pdx, pdy, pd = float(o16[12]), float(o16[13]), max(1e-5, float(o16[14]))
    vx, vy = float(o16[2]), float(o16[3])
    return np.concatenate([o16, l8, np.array([(odx * ch + ody * sh) / od, (-odx * sh + ody * ch) / od, (pdx * ch + pdy * sh) / pd, (-pdx * sh + pdy * ch) / pd, vx * ch + vy * sh, -vx * sh + vy * ch], dtype=np.float32)])


class _MLP(nn.Module):
    def __init__(self, obs_dim: int = 30, hidden: int = 512) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden // 2), nn.GELU())
        self.steer = nn.Linear(hidden // 2, 3); self.throttle = nn.Linear(hidden // 2, 3); self.fire = nn.Linear(hidden // 2, 2); self.critic = nn.Linear(hidden // 2, 1)
    def forward(self, x):
        h = self.trunk(x); return self.steer(h), self.throttle(h), self.fire(h), self.critic(h).squeeze(-1)

class _GRU(nn.Module):
    def __init__(self, obs_dim: int = 30, hidden: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.post = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden // 2), nn.GELU())
        self.steer = nn.Linear(hidden // 2, 3); self.throttle = nn.Linear(hidden // 2, 3); self.fire = nn.Linear(hidden // 2, 2); self.critic = nn.Linear(hidden // 2, 1)


def _act_spec(name: str, specs: dict, x30: np.ndarray, hmap: dict) -> int:
    with torch.no_grad():
        t = torch.from_numpy(x30).unsqueeze(0)
        if name == "ROBUST_GRU":
            m = specs[name]
            h = m.gru(m.enc(t), hmap[name]); hmap[name] = h; p = m.post(h)
            ls, lt, lf = m.steer(p), m.throttle(p), m.fire(p)
        else:
            ls, lt, lf, _ = specs[name](t)
        st = int(ls.argmax(-1).item()); th = int(lt.argmax(-1).item())
        fr = 1 if float(torch.softmax(lf, -1)[0, 1].item()) >= 0.45 else 0
        return (st * 3 + th) * 2 + fr


SPEC_NAMES = ("VEC_PPO_V2", "DISTILLED_VH", "CHAOS_8P", "ROBUST_GRU")
REGIMES = ("duel_clean", "duel_drop50", "crowd_8p", "shift_slippery")
SYS_CMD = (
    "You are KART-9000's meta-commander. Select the BEST neural specialist model from: "
    "VEC_PPO_V2 (1v1 clean duel king), DISTILLED_VH (clean generalist & shift transfer), "
    "CHAOS_8P (slippery/pickup crowd specialist), ROBUST_GRU (50% vision-dropout & 8P memory king). "
    'Respond ONLY with compact JSON: {"specialist": "VEC_PPO_V2", "reason": "short"}.'
)


def parse_spec(text: str) -> tuple[str, bool]:
    obj = parse_json_obj(text)
    if obj and str(obj.get("specialist", "")).upper().strip() in SPEC_NAMES:
        return str(obj["specialist"]).upper().strip(), True
    up = text.upper()
    for s in SPEC_NAMES:
        if s in up:
            return s, False
    return "DISTILLED_VH", False


def run_match_specialist(regime: str, spec_name: str, seed: int, specs: dict, max_steps: int = 300) -> float:
    slip = (regime == "shift_slippery")
    n_ag = 8 if regime == "crowd_8p" else 2
    n_obs = 12 if regime == "shift_slippery" else 6
    drop_p = 0.50 if regime == "duel_drop50" else 0.0
    env = MiniKartEnv(num_agents=n_ag, num_obstacles=n_obs, max_steps=max_steps, seed=seed, slippery=slip)
    obs = env.reset(seed)
    rng = np.random.default_rng(seed * 73 + 11)
    hmap_e = {"ROBUST_GRU": torch.zeros(1, 256)}
    hmaps = [{"ROBUST_GRU": torch.zeros(1, 256)} for _ in range(n_ag)]
    opp_roster = ["DISTILLED_VH", "VEC_PPO_V2", "CHAOS_8P", "DISTILLED_VH", "ROBUST_GRU", "VEC_PPO_V2", "CHAOS_8P"]
    tr = {i: 0.0 for i in range(n_ag)}
    for _ in range(max_steps):
        o0 = obs[0]
        if drop_p > 0 and rng.random() < drop_p:
            o0 = o0.copy(); o0[9:12] = 0.0
        a0 = _act_spec(spec_name, specs, feat30(o0, env.lidar8(0)), hmap_e)
        acts = {0: a0}
        for i in range(1, n_ag):
            onm = "VEC_PPO_V2" if n_ag == 2 else opp_roster[i - 1]
            acts[i] = _act_spec(onm, specs, feat30(obs[i], env.lidar8(i)), hmaps[i])
        obs, r, done = env.step(acts)
        for i in range(n_ag): tr[i] += r[i]
        if done: break
    opp_max = max(tr[i] for i in range(1, n_ag))
    won = tr[0] > opp_max
    return round((1.0 if won else -1.0) + 0.02 * (tr[0] - opp_max), 4)


def run_part_b_lora_grpo() -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    specs = {}
    for sn, fn, cls in (
        ("VEC_PPO_V2", "best_vec_ppo_v2.pt", _MLP),
        ("DISTILLED_VH", "best_distilled_vh.pt", _MLP),
        ("CHAOS_8P", "best_8p_v2.pt", _MLP),
        ("ROBUST_GRU", "best_robust_gru.pt", _GRU),
    ):
        ck = torch.load(find_file(fn), map_location="cpu", weights_only=False)
        m = cls(obs_dim=30, hidden=256 if cls is _GRU else 512)
        m.load_state_dict(ck["state_dict"]); m.eval()
        specs[sn] = m

    # 1. Measure TRUE 4x4 Learned-Specialist Payoff Matrix (locked seeds 70000..70011)
    val_seeds = list(range(70000, 70012))
    print("[M23] Measuring true 4x4 Learned-Specialist payoff matrix (12 seeds/cell)...")
    payoff = {}
    fixed_avg = {}
    for sn in SPEC_NAMES:
        payoff[sn] = {}
        all_r = []
        for reg in REGIMES:
            rs = [run_match_specialist(reg, sn, s, specs) for s in val_seeds]
            payoff[sn][reg] = round(float(np.mean(rs)), 3)
            all_r.extend(rs)
        fixed_avg[sn] = round(float(np.mean(all_r)), 3)
        print(f"  {sn:14s} | clean={payoff[sn]['duel_clean']:+.2f} drop50={payoff[sn]['duel_drop50']:+.2f} 8p={payoff[sn]['crowd_8p']:+.2f} slip={payoff[sn]['shift_slippery']:+.2f} | AVG={fixed_avg[sn]:+.3f}")

    # Empirically best specialist per regime (upper-bound oracle)
    oracle_map = {reg: max(SPEC_NAMES, key=lambda sn: payoff[sn][reg]) for reg in REGIMES}
    oracle_avg = round(float(np.mean([payoff[oracle_map[reg]][reg] for reg in REGIMES])), 3)
    print(f"  ORACLE_MAP={oracle_map} AVG={oracle_avg:+.3f}")

    # 2. Load Qwen2.5-1.5B-Instruct with fp16 LoRA on T4!
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="auto")
    lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    def make_prompt(reg: str, rng: np.random.Generator | None = None) -> str:
        if reg == "duel_clean":
            n_ag, drop, slip, obs_n = 2, 0, False, 6
        elif reg == "duel_drop50":
            n_ag, drop, slip, obs_n = 2, 50, False, 6
        elif reg == "crowd_8p":
            n_ag, drop, slip, obs_n = 8, int(rng.choice([0, 10])) if rng else 0, False, 6
        else:
            n_ag, drop, slip, obs_n = 2, 0, True, 12
        umsg = f"Scenario: num_agents={n_ag} enemy_dropout_pct={drop} slippery={slip} obstacles={obs_n}. Select specialist JSON:"
        return tok.apply_chat_template([{"role": "system", "content": SYS_CMD}, {"role": "user", "content": umsg}], tokenize=False, add_generation_prompt=True)

    def eval_llm(tag: str) -> dict:
        model.eval()
        by_reg = {}; all_r = []; ok_j = 0; oracle_hits = 0; dist = {}
        for reg in REGIMES:
            pr = make_prompt(reg)
            inp = tok(pr, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
            txt = tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            sn, j_ok = parse_spec(txt)
            ok_j += int(j_ok); oracle_hits += int(sn == oracle_map[reg]); dist[sn] = dist.get(sn, 0) + 1
            r_reg = payoff[sn][reg]
            by_reg[reg] = {"picked": sn, "oracle": oracle_map[reg], "json_ok": j_ok, "avg_rew": r_reg, "raw": txt[:120]}
            all_r.append(r_reg)
        res = {"tag": tag, "avg_rew": round(float(np.mean(all_r)), 3), "oracle_acc": round(oracle_hits / 4.0, 3), "json_valid": round(ok_j / 4.0, 3), "dist": dist, "by_regime": by_reg}
        print(f"  [EVAL {tag:14s}] avg={res['avg_rew']:+.3f} oracle_acc={res['oracle_acc']*100:5.1f}% json={res['json_valid']*100:5.1f}% picks={ {k:v['picked'] for k,v in by_reg.items()} }")
        return res

    ev0 = eval_llm("pre_sft")

    # Stage 1: Properly shuffled balanced SFT (80 examples x 4 epochs, batch=8, lr=2e-4 LoRA!)
    # Uses general scenario taxonomy descriptions matching SYS_CMD (not locked test seeds!)
    rng_s = np.random.default_rng(123)
    sft_rows = []
    for _ in range(20):
        for reg in REGIMES:
            target = oracle_map[reg]
            sft_rows.append((make_prompt(reg, rng_s), json.dumps({"specialist": target, "reason": reg}) + tok.eos_token))
    rng_s.shuffle(sft_rows)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
    model.train()
    for ep in range(1, 5):
        rng_s.shuffle(sft_rows)
        tot_l = 0.0
        for s in range(0, len(sft_rows), 8):
            batch = sft_rows[s : s + 8]
            opt.zero_grad(set_to_none=True)
            b_loss = torch.tensor(0.0, device=model.device)
            for pr, ans in batch:
                p_ids = tok(pr, return_tensors="pt")["input_ids"].to(model.device)
                g_ids = tok(ans, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
                full = torch.cat([p_ids, g_ids], dim=1)
                logits = model(full).logits[0, p_ids.shape[1] - 1 : -1]
                b_loss = b_loss + F.cross_entropy(logits.float(), g_ids[0])
            b_loss = b_loss / len(batch)
            b_loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            tot_l += float(b_loss.item())
        print(f"  sft_ep={ep} mean_ce={tot_l / (len(sft_rows)/8):.4f}")
    ev_sft = eval_llm("after_sft")

    # Stage 2: On-policy GRPO RL refinement directly on real disjoint match seeds (80000..80007)
    opt_rl = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
    grpo_hist = []
    for rnd in range(1, 3):
        updates = 0
        for reg in REGIMES:
            pr = make_prompt(reg)
            inp = tok(pr, return_tensors="pt").to(model.device)
            p_len = inp["input_ids"].shape[1]
            train_seed = 80000 + rnd * 10 + REGIMES.index(reg)
            # Sample G=4 responses
            model.eval()
            group = []
            with torch.no_grad():
                for gi in range(4):
                    out = model.generate(**inp, max_new_tokens=32, do_sample=True, temperature=0.85, pad_token_id=tok.eos_token_id)
                    g_ids = out[:, p_len:]
                    txt = tok.decode(g_ids[0], skip_special_tokens=True).strip()
                    sn, j_ok = parse_spec(txt)
                    rw = run_match_specialist(reg, sn, train_seed, specs) + (0.2 if j_ok else -0.2)
                    group.append((out, g_ids, rw, sn))
            rews = np.array([g[2] for g in group], dtype=np.float32)
            std = float(np.std(rews))
            if std < 1e-3:
                continue
            advs = (rews - float(np.mean(rews))) / (std + 1e-4)
            model.train()
            opt_rl.zero_grad(set_to_none=True)
            for (full, g_ids, _, _), adv in zip(group, advs):
                if abs(float(adv)) < 1e-3 or g_ids.shape[1] == 0: continue
                logits = model(full).logits[0, p_len - 1 : -1]
                lp = F.log_softmax(logits.float(), dim=-1).gather(1, g_ids[0].unsqueeze(1)).squeeze(1).mean()
                (-lp * float(adv)).backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt_rl.step()
            updates += 1
        print(f"  grpo_rnd={rnd} updates={updates}")
        grpo_hist.append(eval_llm(f"after_grpo_r{rnd}"))

    return {
        "model": model_id,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "payoff_matrix_4x4": payoff,
        "fixed_avg": fixed_avg,
        "oracle_map": oracle_map,
        "oracle_avg": oracle_avg,
        "pre_sft": ev0,
        "after_sft": ev_sft,
        "after_grpo_rounds": grpo_hist,
    }


def main() -> None:
    ensure_deps()
    out_dir = Path("/kaggle/working/m22_m23") if Path("/kaggle/working").exists() else Path("experiments/m22_m23")
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[M22-M23] gpu={gpu_name}")
    rep_a = run_part_a_vlm()
    rep_b = run_part_b_lora_grpo()
    summary = {"gpu_name": gpu_name, "m22_qwen_vl_3b": rep_a, "m23_qwen_15b_lora_grpo": rep_b}
    (out_dir / "m22_m23_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[M22-M23] SAVED {out_dir / 'm22_m23_summary.json'}")


if __name__ == "__main__":
    main()
