"""Safe Stage F/G Smash Karts browser adapter skeleton.

Provides:
- ``ACTION_TO_KEYS``: discrete action ``0..17`` -> ``WASD`` / ``space`` key sets.
- ``YoloPerceptionBridge``: lazy-loaded YOLOv8n bridge mapping ``box`` / ``karts``
  detections into :class:`perception.state_estimation.world_state.WorldState`.
- ``SafeBrowserAdapter``: dry-run-by-default adapter with confidence gating and
  an explicit :meth:`stop` kill-switch.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence

from environments.simulator_2d.env import ACTION_SPACE_SIZE, decode_action
from perception.state_estimation.world_state import WorldState

# Coast / no-op action: steer=1 (straight), throttle=1 (coast), fire=0 (no) -> 8
COAST_ACTION = 8

_STEER_KEYS: Dict[int, str] = {0: "a", 2: "d"}
_THROTTLE_KEYS: Dict[int, str] = {0: "s", 2: "w"}


def _build_action_to_keys() -> Dict[int, FrozenSet[str]]:
    mapping: Dict[int, FrozenSet[str]] = {}
    for action in range(ACTION_SPACE_SIZE):
        steer, throttle, fire = decode_action(action)
        keys = set()
        if steer in _STEER_KEYS:
            keys.add(_STEER_KEYS[steer])
        if throttle in _THROTTLE_KEYS:
            keys.add(_THROTTLE_KEYS[throttle])
        if fire == 1:
            keys.add("space")
        mapping[action] = frozenset(keys)
    return mapping


ACTION_TO_KEYS: Dict[int, FrozenSet[str]] = _build_action_to_keys()


def detections_to_world_state(
    detections: Iterable[dict],
    timestamp: Optional[float] = None,
) -> WorldState:
    """Map raw detection dicts into a :class:`WorldState`.

    Each detection dict may contain:
    - ``class_name`` (str): ``"box"`` (pickup) or ``"karts"`` (opponent kart).
    - ``x`` (float), ``y`` (float): center coordinates.
    - ``w`` (float, optional), ``h`` (float, optional): box size.
    - ``confidence`` (float, optional): detection confidence in ``[0, 1]``.

    Unknown fields (``ego_position``, ``ego_velocity``, ``ego_heading``,
    ``weapon_type``) intentionally remain ``None``.
    """
    pickups: List[dict] = []
    opponents: List[dict] = []
    confidences: List[float] = []

    for idx, det in enumerate(detections):
        label = str(det.get("class_name", "")).strip().lower()
        conf = float(det.get("confidence", 0.0))
        confidences.append(conf)
        entry = {
            "id": idx,
            "x": float(det["x"]),
            "y": float(det["y"]),
            "confidence": conf,
        }
        if "w" in det and "h" in det:
            entry["w"] = float(det["w"])
            entry["h"] = float(det["h"])

        if label in {"box", "pickup"}:
            pickups.append(entry)
        elif label in {"karts", "kart", "opponent"}:
            opponents.append(entry)

    overall_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return WorldState(
        timestamp=time.time() if timestamp is None else float(timestamp),
        ego_position=None,
        ego_velocity=None,
        ego_heading=None,
        opponents=opponents,
        obstacles=[],
        pickups=pickups,
        projectiles=[],
        weapon_type=None,
        score=0,
        remaining_time=0.0,
        confidence=overall_conf,
    )


class YoloPerceptionBridge:
    """Lazy-loading YOLOv8n bridge that converts frames into :class:`WorldState`."""

    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.25,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf = float(conf)
        self._model = None

    def load(self) -> None:
        """Load the YOLOv8n weights lazily.

        Raises:
            ImportError: If ``ultralytics`` is not installed.
            FileNotFoundError: If ``model_path`` does not exist.
        """
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YoloPerceptionBridge. "
                "Install it with `pip install ultralytics`."
            ) from exc

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YOLOv8n weights not found at: {self.model_path}"
            )
        self._model = YOLO(str(self.model_path))

    def predict(self, frame, timestamp: Optional[float] = None) -> WorldState:
        """Run detection on ``frame`` and return a :class:`WorldState`."""
        self.load()
        results = self._model.predict(source=frame, conf=self.conf, verbose=False)
        detections: List[dict] = []
        if results:
            result = results[0]
            names = getattr(result, "names", {}) or {}
            boxes = getattr(result, "boxes", None)
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = names.get(cls_id, str(cls_id))
                    conf = float(box.conf[0])
                    x, y, w, h = (float(v) for v in box.xywh[0])
                    detections.append(
                        {
                            "class_name": cls_name,
                            "x": x,
                            "y": y,
                            "w": w,
                            "h": h,
                            "confidence": conf,
                        }
                    )
        return detections_to_world_state(detections, timestamp=timestamp)


class SafeBrowserAdapter:
    """Dry-run-first browser control adapter with confidence gate and kill-switch."""

    def __init__(
        self,
        dry_run: bool = True,
        confidence_threshold: float = 0.4,
        key_sender: Optional[Callable[[FrozenSet[str]], None]] = None,
    ) -> None:
        self.dry_run = bool(dry_run)
        self.confidence_threshold = float(confidence_threshold)
        self._key_sender = key_sender
        self._stopped = False
        self.last_keys: FrozenSet[str] = frozenset()
        self.history: List[dict] = []

    @property
    def stopped(self) -> bool:
        return self._stopped

    def stop(self) -> None:
        """Explicit kill-switch: release keys and block further actions."""
        self._stopped = True
        empty: FrozenSet[str] = frozenset()
        self.last_keys = empty
        if not self.dry_run and self._key_sender is not None:
            self._key_sender(empty)

    def resolve_keys(
        self,
        action: int,
        confidence: float,
    ) -> tuple[int, FrozenSet[str], str]:
        """Apply kill-switch and confidence gate, returning ``(effective_action, keys, reason)``."""
        if self._stopped:
            return COAST_ACTION, frozenset(), "stopped"
        if float(confidence) < self.confidence_threshold:
            return COAST_ACTION, frozenset(), "low_confidence"
        if action not in ACTION_TO_KEYS:
            return COAST_ACTION, frozenset(), "invalid_action"
        return action, ACTION_TO_KEYS[action], "ok"

    def send_action(self, action: int, confidence: float = 1.0) -> dict:
        """Dispatch an action (or no-op/coast when gated, stopped, or dry-run)."""
        effective_action, keys, reason = self.resolve_keys(action, confidence)
        self.last_keys = keys

        dispatched = False
        if not self.dry_run and self._key_sender is not None and reason == "ok":
            self._key_sender(keys)
            dispatched = True
        elif not self.dry_run and self._key_sender is not None and reason != "ok":
            self._key_sender(frozenset())

        record = {
            "requested_action": int(action),
            "effective_action": int(effective_action),
            "keys": sorted(keys),
            "confidence": float(confidence),
            "dry_run": self.dry_run,
            "dispatched": dispatched,
            "reason": reason,
        }
        self.history.append(record)
        return record

    def valid_actions(self) -> Sequence[int]:
        return tuple(range(ACTION_SPACE_SIZE))


__all__ = [
    "ACTION_TO_KEYS",
    "COAST_ACTION",
    "SafeBrowserAdapter",
    "YoloPerceptionBridge",
    "detections_to_world_state",
]
