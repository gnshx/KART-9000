"""Temporal Multi-Object Tracker (MOT) + Ego-Kart Estimator + Calibrated Distance Tiers.

Replaces single-frame center exclusion (`|dx| < 0.12`, which can hide an enemy directly ahead!)
with track continuity, lower-screen ego locking, velocity estimation, near/mid/far distance
classification (D2 calibrated bbox height + screen Y), and explicit observation age/confidence
masks matching expert roadmap Section 7.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Track:
    track_id: int
    cls: str  # "kart" | "pickup"
    cx: float
    cy: float
    w: float
    h: float
    confidence: float
    vx: float = 0.0
    vy: float = 0.0
    age: int = 1
    hits: int = 1
    misses: int = 0
    is_ego: bool = False
    ego_score: float = 0.0
    last_t: float = 0.0
    history: list[tuple[float, float]] = field(default_factory=list)


def estimate_distance_tier(box_h: float, cy: float, frame_h: float) -> tuple[float, str]:
    """D2 calibrated normalized distance in [0..1] + near/mid/far tier (not physical meters)."""
    h_frac = max(0.01, min(1.0, box_h / max(1.0, frame_h)))
    y_frac = max(0.0, min(1.0, cy / max(1.0, frame_h)))
    # Larger height & lower on screen => closer; blend inverse height + perspective Y term
    d_h = min(1.0, 0.10 / h_frac)
    d_y = max(0.0, min(1.0, 1.0 - (y_frac - 0.15) / 0.85))
    dist_norm = max(0.0, min(1.0, 0.65 * d_h + 0.35 * d_y))
    if dist_norm < 0.33:
        return round(dist_norm, 3), "near"
    if dist_norm < 0.66:
        return round(dist_norm, 3), "mid"
    return round(dist_norm, 3), "far"


class TemporalMOTTracker:
    """Lightweight centroid/size greedy tracker with persistent ego-kart lock."""

    def __init__(
        self,
        max_match_dist_frac: float = 0.14,
        max_misses: int = 5,
        ego_prior_xy: tuple[float, float] = (0.50, 0.64),
    ) -> None:
        self.max_match_dist_frac = max_match_dist_frac
        self.max_misses = max_misses
        self.ego_prior_xy = ego_prior_xy
        self._next_id = 1
        self.tracks: list[Track] = []
        self._ego_track_id: Optional[int] = None

    def reset(self) -> None:
        self._next_id = 1
        self.tracks = []
        self._ego_track_id = None

    def _compute_ego_score(self, tr: Track, frame_w: float, frame_h: float) -> float:
        nx = tr.cx / max(1.0, frame_w)
        ny = tr.cy / max(1.0, frame_h)
        px, py = self.ego_prior_xy
        # Distance from lower-center third-person anchor
        d_anchor = math.hypot((nx - px) * 1.4, (ny - py) * 1.1)
        anchor_sim = math.exp(-6.0 * d_anchor * d_anchor)
        # Ego kart moves much less relative to camera than enemies
        rel_spd = math.hypot(tr.vx / max(1.0, frame_w), tr.vy / max(1.0, frame_h))
        still_sim = math.exp(-25.0 * rel_spd * rel_spd)
        # Ego kart tends to be large & persistent
        size_sim = min(1.0, (tr.h / max(1.0, frame_h)) / 0.22)
        persist_sim = min(1.0, tr.hits / 5.0)
        bonus = 0.20 if (self._ego_track_id is not None and tr.track_id == self._ego_track_id) else 0.0
        return 0.40 * anchor_sim + 0.25 * still_sim + 0.20 * size_sim + 0.15 * persist_sim + bonus

    def update(
        self,
        detections: list[dict],
        timestamp: float,
        frame_w: float = 640.0,
        frame_h: float = 360.0,
    ) -> dict:
        """Update tracks from raw detections `{cls, cx, cy, w, h, confidence}`.

        Returns structured temporal world-state JSON with explicit masks/age/confidence.
        """
        max_dist = self.max_match_dist_frac * math.hypot(frame_w, frame_h)
        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_dets = list(range(len(detections)))

        # Greedy closest-pair matching within identical class
        pairs: list[tuple[float, int, int]] = []
        for ti in unmatched_tracks:
            tr = self.tracks[ti]
            pred_x = tr.cx + tr.vx * max(0.0, min(0.25, timestamp - tr.last_t))
            pred_y = tr.cy + tr.vy * max(0.0, min(0.25, timestamp - tr.last_t))
            for di in unmatched_dets:
                d = detections[di]
                if d.get("cls", "kart") != tr.cls:
                    continue
                dist = math.hypot(float(d["cx"]) - pred_x, float(d["cy"]) - pred_y)
                if dist <= max_dist:
                    pairs.append((dist, ti, di))
        pairs.sort(key=lambda x: x[0])

        matched_t, matched_d = set(), set()
        for _, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d.add(di)
            tr = self.tracks[ti]
            d = detections[di]
            dt = max(1e-3, timestamp - tr.last_t)
            ncx, ncy = float(d["cx"]), float(d["cy"])
            inst_vx = (ncx - tr.cx) / dt
            inst_vy = (ncy - tr.cy) / dt
            tr.vx = 0.6 * tr.vx + 0.4 * inst_vx
            tr.vy = 0.6 * tr.vy + 0.4 * inst_vy
            tr.cx, tr.cy = ncx, ncy
            tr.w = float(d.get("w", tr.w))
            tr.h = float(d.get("h", tr.h))
            tr.confidence = float(d.get("confidence", 0.5))
            tr.hits += 1
            tr.age += 1
            tr.misses = 0
            tr.last_t = timestamp
            tr.history.append((ncx, ncy))
            if len(tr.history) > 10:
                tr.history = tr.history[-10:]

        for ti in unmatched_tracks:
            if ti not in matched_t:
                self.tracks[ti].misses += 1
                self.tracks[ti].age += 1

        for di in unmatched_dets:
            if di not in matched_d:
                d = detections[di]
                self.tracks.append(
                    Track(
                        track_id=self._next_id,
                        cls=str(d.get("cls", "kart")),
                        cx=float(d["cx"]),
                        cy=float(d["cy"]),
                        w=float(d.get("w", 40.0)),
                        h=float(d.get("h", 40.0)),
                        confidence=float(d.get("confidence", 0.5)),
                        last_t=timestamp,
                        history=[(float(d["cx"]), float(d["cy"]))],
                    )
                )
                self._next_id += 1

        # Prune stale tracks
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        # Select single persistent ego-kart track (even if an enemy overlaps center X!)
        kart_tracks = [t for t in self.tracks if t.cls == "kart"]
        for t in self.tracks:
            t.is_ego = False
            t.ego_score = 0.0
        best_ego: Optional[Track] = None
        best_score = 0.30
        for t in kart_tracks:
            sc = self._compute_ego_score(t, frame_w, frame_h)
            t.ego_score = round(sc, 3)
            if sc > best_score:
                best_score = sc
                best_ego = t
        if best_ego is not None:
            best_ego.is_ego = True
            self._ego_track_id = best_ego.track_id
        else:
            self._ego_track_id = None

        enemies_out = []
        pickups_out = []
        center_x = frame_w * 0.5
        for t in self.tracks:
            if t.is_ego:
                continue
            d_norm, d_tier = estimate_distance_tier(t.h, t.cy, frame_h)
            bearing = max(-1.0, min(1.0, (t.cx - center_x) / max(1.0, center_x)))
            entry = {
                "track_id": t.track_id,
                "cx": round(t.cx, 1),
                "cy": round(t.cy, 1),
                "w": round(t.w, 1),
                "h": round(t.h, 1),
                "area": round(t.w * t.h, 1),
                "bearing": round(bearing, 3),
                "distance_normalized": d_norm,
                "distance_tier": d_tier,
                "relative_velocity": [round(t.vx / max(1.0, frame_w), 3), round(t.vy / max(1.0, frame_h), 3)],
                "confidence": round(t.confidence, 3),
                "obs_age_frames": t.misses,
                "observed_mask": 1 if t.misses == 0 else 0,
            }
            if t.cls == "kart":
                enemies_out.append(entry)
            else:
                pickups_out.append(entry)

        return {
            "timestamp": round(timestamp, 4),
            "ego": {
                "track_id": best_ego.track_id if best_ego else None,
                "ego_present": best_ego is not None,
                "ego_score": best_ego.ego_score if best_ego else 0.0,
            },
            "enemies": enemies_out,
            "pickups": pickups_out,
            "masks": {
                "has_enemy": bool(enemies_out),
                "has_pickup": bool(pickups_out),
                "has_ego": best_ego is not None,
            },
        }
