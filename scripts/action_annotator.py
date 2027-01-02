"""Zero-dependency local web UI for manual Smash Karts action annotation (`kart-v1`).

Shows a 3-frame motion strip (prev -> CURRENT -> next) from video-disjoint frames
under `datasets/human_gameplay/action_frames/` (or any `--frames-root` folder of
per-video/session image directories), letting a human label `(steer, throttle, fire)`
plus an optional tactical tag using big clickable buttons (no fast WASD reflexes needed).

Labels append immediately to `artifacts/human_action_labels/labels.jsonl` and resume
automatically where you left off.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import random
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environments.contracts import NamedControl, encode_canonical_action

TAGS = ["chase", "dodge", "pickup", "wall_escape", "retreat", "ambush", "skip"]

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>KART-9000 Action Annotator</title>
<style>
  :root { color-scheme: dark; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; padding: 16px; background: #0f1115; color: #e8ecf1; max-width: 1120px; margin-inline: auto; }
  h1 { font-size: 1.15rem; margin: 0 0 6px; display: flex; justify-content: space-between; align-items: center; }
  .meta { color: #9aa4b2; font-size: 0.85rem; margin-bottom: 12px; }
  .strip { display: grid; grid-template-columns: 1fr 1.6fr 1fr; gap: 10px; align-items: end; margin-bottom: 14px; }
  .card { background: #171b22; border: 1px solid #262c36; border-radius: 10px; padding: 8px; text-align: center; }
  .card.curr { border-color: #3b82f6; box-shadow: 0 0 0 1px rgba(59,130,246,.35); }
  .card img { width: 100%; height: auto; border-radius: 6px; image-rendering: auto; display: block; background: #000; }
  .label { font-size: 0.78rem; color: #9aa4b2; margin-top: 4px; }
  .card.curr .label { color: #93c5fd; font-weight: 600; }
  .controls { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  @media (max-width: 780px) { .strip, .controls { grid-template-columns: 1fr; } }
  .group { background: #171b22; border: 1px solid #262c36; border-radius: 10px; padding: 10px; }
  .group h2 { font-size: 0.8rem; text-transform: uppercase; letter-spacing: .05em; color: #9aa4b2; margin: 0 0 8px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    flex: 1; min-width: 76px; padding: 12px 10px; border-radius: 8px; border: 1px solid #303744;
    background: #1f2530; color: #e8ecf1; font-size: 0.92rem; font-weight: 600; cursor: pointer;
  }
  button:hover { background: #293140; }
  button.active { background: #2563eb; border-color: #60a5fa; color: #fff; }
  button.fire.active { background: #dc2626; border-color: #f87171; }
  button.save { background: #16a34a; border-color: #4ade80; color: #fff; flex: 2; padding: 14px; font-size: 1rem; }
  button.save:hover { background: #15803d; }
  button.skip { background: #374151; }
  .tags button { flex: 0 1 auto; padding: 7px 12px; font-size: 0.82rem; font-weight: 500; }
  .tags button.active { background: #7c3aed; border-color: #a78bfa; }
  .bar { height: 6px; background: #1f2530; border-radius: 99px; overflow: hidden; margin-bottom: 12px; }
  .bar > div { height: 100%; background: #3b82f6; transition: width .15s; }
  .toast { min-height: 20px; font-size: 0.85rem; color: #86efac; margin-top: 8px; }
  .kbd { font-size: 0.75rem; color: #6b7280; margin-top: 8px; }
</style>
</head>
<body>
  <h1>
    <span>KART-9000 Action Annotator</span>
    <span id="progress" style="font-size:.9rem;color:#93c5fd">Loading...</span>
  </h1>
  <div class="bar"><div id="barfill" style="width:0%"></div></div>
  <div class="meta" id="meta"></div>

  <div class="strip">
    <div class="card"><img id="imgPrev" alt="prev" /><div class="label">Previous (t-1)</div></div>
    <div class="card curr"><img id="imgCurr" alt="curr" /><div class="label">CURRENT (t) — what should the kart do?</div></div>
    <div class="card"><img id="imgNext" alt="next" /><div class="label">Next (t+1)</div></div>
  </div>

  <div class="controls">
    <div class="group">
      <h2>Steer (A / Q / D)</h2>
      <div class="row" id="steerRow">
        <button data-v="0">← Left</button>
        <button data-v="1" class="active">↑ Straight</button>
        <button data-v="2">→ Right</button>
      </div>
    </div>
    <div class="group">
      <h2>Throttle (W / C / S)</h2>
      <div class="row" id="thrRow">
        <button data-v="2" class="active">▲ Forward</button>
        <button data-v="1">• Coast</button>
        <button data-v="0">▼ Reverse</button>
      </div>
    </div>
    <div class="group">
      <h2>Fire Weapon (Space)</h2>
      <div class="row" id="fireRow">
        <button data-v="0" class="active">Hold Fire</button>
        <button data-v="1" class="fire">🔥 FIRE</button>
      </div>
    </div>
  </div>

  <div class="group" style="margin-bottom:12px">
    <h2>Optional Tactical Tag</h2>
    <div class="row tags" id="tagRow"></div>
  </div>

  <div class="row">
    <button class="skip" id="btnSkip">Skip (unclear / menu)</button>
    <button class="save" id="btnSave">Save &amp; Next (Enter)</button>
  </div>
  <div class="toast" id="toast"></div>
  <div class="kbd">Shortcuts: A/← Left, D/→ Right, W Forward, C Coast, S Reverse, Space toggle Fire, Enter Save &amp; Next, K Skip.</div>

<script>
const TAGS = __TAGS__;
let item = null;
let state = { steer: 1, throttle: 2, fire: 0, tag: "" };

const tagRow = document.getElementById("tagRow");
TAGS.forEach(t => {
  const b = document.createElement("button");
  b.textContent = t;
  b.onclick = () => { state.tag = (state.tag === t) ? "" : t; syncButtons(); };
  b.dataset.v = t;
  tagRow.appendChild(b);
});

function bindRow(id, key) {
  document.querySelectorAll(`#${id} button`).forEach(b => {
    b.onclick = () => { state[key] = Number(b.dataset.v); syncButtons(); };
  });
}
bindRow("steerRow", "steer");
bindRow("thrRow", "throttle");
bindRow("fireRow", "fire");

function syncButtons() {
  for (const [id, key] of [["steerRow","steer"], ["thrRow","throttle"], ["fireRow","fire"]]) {
    document.querySelectorAll(`#${id} button`).forEach(b => b.classList.toggle("active", Number(b.dataset.v) === state[key]));
  }
  document.querySelectorAll("#tagRow button").forEach(b => b.classList.toggle("active", b.dataset.v === state.tag));
}

async function loadNext() {
  const res = await fetch("/api/next");
  const data = await res.json();
  document.getElementById("progress").textContent = `${data.done} / ${data.total} labeled`;
  document.getElementById("barfill").style.width = `${data.total ? (100 * data.done / data.total) : 0}%`;
  if (!data.item) {
    document.getElementById("meta").textContent = "All queued frames labeled! Stop the server with Ctrl+C.";
    item = null;
    document.getElementById("btnSave").disabled = true;
    document.getElementById("btnSkip").disabled = true;
    return;
  }
  item = data.item;
  document.getElementById("meta").textContent =
    `Split: ${item.split.toUpperCase()}  |  Video: ${item.video_id}  |  Frame: ${item.frame_name}  |  Size: ${item.size_hint}`;
  document.getElementById("imgPrev").src = "/img?p=" + encodeURIComponent(item.prev);
  document.getElementById("imgCurr").src = "/img?p=" + encodeURIComponent(item.curr);
  document.getElementById("imgNext").src = "/img?p=" + encodeURIComponent(item.next);
  state.tag = "";
  syncButtons();
}

async function save(skip=false) {
  if (!item) return;
  const payload = {
    video_id: item.video_id,
    split: item.split,
    frame: item.curr,
    frame_name: item.frame_name,
    steer: state.steer,
    throttle: state.throttle,
    fire: state.fire,
    tag: skip ? "skip" : state.tag,
    skipped: skip,
  };
  const res = await fetch("/api/label", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const out = await res.json();
  document.getElementById("toast").textContent = skip
    ? `Skipped ${item.frame_name}`
    : `Saved action=${out.action} (steer=${payload.steer}, thr=${payload.throttle}, fire=${payload.fire}${payload.tag ? ', tag='+payload.tag : ''})`;
  await loadNext();
}

document.getElementById("btnSave").onclick = () => save(false);
document.getElementById("btnSkip").onclick = () => save(true);
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  const k = e.key.toLowerCase();
  if (k === "a" || k === "arrowleft") { state.steer = 0; syncButtons(); }
  else if (k === "d" || k === "arrowright") { state.steer = 2; syncButtons(); }
  else if (k === "q") { state.steer = 1; syncButtons(); }
  else if (k === "w" || k === "arrowup") { state.throttle = 2; syncButtons(); }
  else if (k === "c") { state.throttle = 1; syncButtons(); }
  else if (k === "s" || k === "arrowdown") { state.throttle = 0; syncButtons(); }
  else if (k === " ") { e.preventDefault(); state.fire = state.fire ? 0 : 1; syncButtons(); }
  else if (k === "enter") { e.preventDefault(); save(false); }
  else if (k === "k") { save(true); }
});

loadNext();
</script>
</body>
</html>
"""


def build_queue(frames_root: Path, per_video: int, val_videos: int, seed: int) -> list[dict]:
    video_dirs = sorted(d for d in frames_root.iterdir() if d.is_dir())
    rng = random.Random(seed)
    shuffled = list(video_dirs)
    rng.shuffle(shuffled)
    val_set = {d.name for d in shuffled[: min(val_videos, max(1, len(shuffled) // 4))]}

    items: list[dict] = []
    for vdir in video_dirs:
        files = sorted(list(vdir.glob("*.jpg")) + list(vdir.glob("*.png")))
        if len(files) < 3:
            continue
        split = "val" if vdir.name in val_set else "train"
        # Pick evenly spaced interior frames so prev & next exist.
        n = min(per_video, len(files) - 2)
        idxs = sorted({1 + int(i * (len(files) - 3) / max(1, n - 1)) for i in range(n)})
        for i in idxs:
            curr = files[i]
            items.append(
                {
                    "video_id": vdir.name,
                    "split": split,
                    "frame_name": curr.name,
                    "prev": str(files[i - 1].resolve().relative_to(frames_root.resolve())),
                    "curr": str(curr.resolve().relative_to(frames_root.resolve())),
                    "next": str(files[i + 1].resolve().relative_to(frames_root.resolve())),
                    "size_hint": _size_hint(curr),
                }
            )
    rng.shuffle(items)
    return items


def _size_hint(path: Path) -> str:
    try:
        import cv2

        im = cv2.imread(str(path))
        if im is not None:
            return f"{im.shape[1]}x{im.shape[0]}"
    except Exception:
        pass
    return "unknown"


def make_handler(frames_root: Path, out_jsonl: Path, queue: list[dict]):
    root_res = frames_root.resolve()
    done_keys: set[str] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done_keys.add(rec["frame"])
            except Exception:
                continue

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # quiet stdout
            return

        def _json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                html = HTML_PAGE.replace("__TAGS__", json.dumps(TAGS)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if parsed.path == "/api/next":
                nxt = next((it for it in queue if it["curr"] not in done_keys), None)
                self._json(200, {"done": len(done_keys), "total": len(queue), "item": nxt})
                return
            if parsed.path == "/img":
                rel = parse_qs(parsed.query).get("p", [""])[0]
                target = (root_res / rel).resolve()
                if not str(target).startswith(str(root_res) + "/") or not target.is_file():
                    self.send_error(404)
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "image/jpeg"
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/label":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            ctrl = NamedControl(
                steer=int(body["steer"]),
                throttle=int(body["throttle"]),
                fire=int(body["fire"]),
            )
            action = -1 if body.get("skipped") else encode_canonical_action(ctrl)
            rec = {
                "video_id": body["video_id"],
                "split": body["split"],
                "frame": body["frame"],
                "frame_name": body["frame_name"],
                "steer": ctrl.steer,
                "throttle": ctrl.throttle,
                "fire": ctrl.fire,
                "action": action,
                "action_schema": "kart-v1",
                "tag": body.get("tag", ""),
                "skipped": bool(body.get("skipped", False)),
                "annotated_utc": datetime.now(timezone.utc).isoformat(),
            }
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with out_jsonl.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            done_keys.add(rec["frame"])
            self._json(200, {"ok": True, "action": action, "done": len(done_keys)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local browser action annotator for Smash Karts frames")
    parser.add_argument("--frames-root", type=Path, default=Path("datasets/human_gameplay/action_frames"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/human_action_labels/labels.jsonl"))
    parser.add_argument("--per-video", type=int, default=10)
    parser.add_argument("--val-videos", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    queue = build_queue(args.frames_root, args.per_video, args.val_videos, args.seed)
    if not queue:
        raise SystemExit(f"No video folders with >=3 frames found under {args.frames_root}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.frames_root, args.out, queue))
    print(f"[ANNOTATOR] Queued {len(queue)} frames -> {args.out}")
    print(f"[ANNOTATOR] Open http://{args.host}:{args.port}  (Ctrl+C to stop; progress auto-saves)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ANNOTATOR] Stopped cleanly.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
