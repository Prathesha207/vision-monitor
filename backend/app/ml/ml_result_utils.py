"""Shared TrayCounter 1.4.4 session wrapper for camera and video inference."""

import os
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from traycount import TrayCounter
except ImportError:
    TrayCounter = None

from app.core.logger import setup_logger

logger = setup_logger("traycount-ml")

_shared_engine: Optional[Any] = None
_singleton_lock = threading.Lock()
ENGINE_LOCK = threading.Lock()


def resolve_config_path() -> str:
    """Resolve TrayCount config.yaml across dev and frozen PyInstaller layouts."""
    ml_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(ml_dir, "config", "config.yaml"),
        os.path.join(ml_dir, "config.yaml"),
        os.path.join(os.path.dirname(ml_dir), "config.yaml"),
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates = [
            os.path.join(meipass, "app", "ml", "config", "config.yaml"),
            os.path.join(meipass, "app", "ml", "config.yaml"),
        ] + candidates
    return next((c for c in candidates if os.path.exists(c)), candidates[0])


def get_shared_tray_counter(config_path: Optional[str] = None) -> Any:
    """Return the shared loaded TrayCounter instance, loading it once on first use."""
    global _shared_engine
    if _shared_engine is not None:
        return _shared_engine
    with _singleton_lock:
        if _shared_engine is not None:
            return _shared_engine
        if TrayCounter is None:
            raise RuntimeError("traycount package is not installed.")
        from app.core.app_paths import get_writable_traycount_config_path

        cfg_src = config_path or resolve_config_path()
        runtime_cfg = get_writable_traycount_config_path(cfg_src)
        logger.info(f"Loading TrayCounter model from {runtime_cfg}...")
        engine = TrayCounter(runtime_cfg)
        engine.load_model()
        _shared_engine = engine
        return _shared_engine


def unload_shared_tray_counter() -> None:
    """Unload the shared TrayCounter models and free GPU memory via TrayCounter.unload_model()."""
    global _shared_engine
    with _singleton_lock:
        engine = _shared_engine
        _shared_engine = None
    if engine is not None:
        with ENGINE_LOCK:
            if hasattr(engine, "unload_model"):
                engine.unload_model()
                logger.info("Unloaded shared TrayCounter model and freed GPU memory.")


def _to_jpeg_data_uri(b64_str: Any) -> Optional[str]:
    if not b64_str:
        return None
    s = str(b64_str)
    return s if s.startswith("data:image") else f"data:image/jpeg;base64,{s}"


def _bbox_from_toy(toy: Dict[str, Any]) -> List[float]:
    outline = toy.get("outline", [])
    all_pts = [pt for poly in outline for pt in poly] if outline else []
    if all_pts:
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        return [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]
    c = toy.get("center", [0, 0])
    return [c[0], c[1], c[0], c[1]]


class TrayCounterSession:
    """Unified session wrapper around the shared TrayCounter 1.4.4 engine."""

    def __init__(
        self,
        session_id: str,
        expected_duck_count: Optional[int] = None,
        fps: float = 30.0,
        config_path: Optional[str] = None,
    ) -> None:
        self.session_id = session_id
        self.expected_duck_count = int(expected_duck_count) if expected_duck_count is not None else None
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.tray_counter = get_shared_tray_counter(config_path or resolve_config_path())

        self.thumbnails: List[Dict[str, Any]] = []
        self.id_events: List[Dict[str, Any]] = []
        self._thumb_entries_by_id: Dict[int, Dict[str, Any]] = {}
        self._thumb_uri_cache: Dict[int, Tuple[Any, str]] = {}
        self._ws_sent_thumb_sig: Dict[int, Tuple[str, int, str]] = {}

    def reset(
        self,
        fps: Optional[float] = None,
        expected_duck_count: Optional[int] = None,
    ) -> None:
        """Reset TrayCounter tracker state and session gallery caches under ENGINE_LOCK."""
        if fps is not None and fps > 0:
            self.fps = float(fps)
        if expected_duck_count is not None:
            self.expected_duck_count = int(expected_duck_count)

        self.thumbnails.clear()
        self.id_events.clear()
        self._thumb_entries_by_id.clear()
        self._thumb_uri_cache.clear()
        self._ws_sent_thumb_sig.clear()

        with ENGINE_LOCK:
            self.tray_counter.reset(
                fps=self.fps,
                expected_duck_count=self.expected_duck_count,
                session=self.session_id,
            )

    def update_expected(self, count: int) -> None:
        """Update expected_duck_count passed to TrayCounter.process_frame()."""
        with ENGINE_LOCK:
            self.expected_duck_count = int(count)

    def infer_frame(
        self,
        frame: Any,
        frame_idx: int,
        draw: bool = False,
    ) -> Tuple[Dict[str, Any], Any]:
        """Run one frame through TrayCounter.process_frame() (+ optional draw) under ENGINE_LOCK."""
        with ENGINE_LOCK:
            raw_result = self.tray_counter.process_frame(
                frame, expected_duck_count=self.expected_duck_count
            )
            drawn_frame = frame
            if draw:
                try:
                    drawn_frame = self.tray_counter.draw(frame)
                except Exception as draw_err:
                    logger.warning(f"TrayCounter draw failed on frame {frame_idx}: {draw_err}")
                    drawn_frame = frame

            core = self._format_result(raw_result, frame_idx)
        return core, drawn_frame

    def _resolve_thumb_uri(self, toy_id: int, raw_b64: Any) -> Optional[str]:
        if not raw_b64:
            return None
        cached = self._thumb_uri_cache.get(toy_id)
        if cached is not None and cached[0] == raw_b64:
            return cached[1]
        uri = _to_jpeg_data_uri(raw_b64)
        if uri:
            self._thumb_uri_cache[toy_id] = (raw_b64, uri)
        return uri

    def _collect_raw_thumbs(self, result: Dict[str, Any]) -> Dict[int, Any]:
        raw_thumbs: Dict[int, Any] = {}
        if hasattr(self.tray_counter, "templates"):
            try:
                for tid, tdata in (self.tray_counter.templates() or {}).items():
                    if isinstance(tdata, dict) and tdata.get("b64"):
                        raw_thumbs[int(tid)] = tdata["b64"]
                    elif isinstance(tdata, str):
                        raw_thumbs[int(tid)] = tdata
            except Exception:
                pass
        for tid, b64_val in (result.get("thumbnails") or {}).items():
            if b64_val:
                raw_thumbs[int(tid)] = b64_val
        for ev in (result.get("id_events") or []):
            if not isinstance(ev, dict) or ev.get("type") not in ("swapped", "rematched", "new", "back"):
                continue
            for tid_raw, b64_val in (ev.get("thumbnails") or {}).items():
                if b64_val:
                    try:
                        raw_thumbs[int(tid_raw)] = b64_val
                    except (TypeError, ValueError):
                        pass
        return raw_thumbs

    def _sync_gallery(
        self,
        raw_thumbs: Dict[int, Any],
        frame_idx: int,
        missing_ids: Sequence[int],
        missing_other_ids: Sequence[int],
        false_mask_ids: Sequence[int],
        mask_missing_ids: Sequence[int],
        excess_ids: Sequence[int],
        added_ids: Sequence[int],
        other_ids: Sequence[int],
    ) -> None:
        for toy_id, raw_b64 in raw_thumbs.items():
            b64_uri = self._resolve_thumb_uri(toy_id, raw_b64)
            if not b64_uri:
                continue
            if toy_id in missing_ids or toy_id in missing_other_ids:
                evt = "missing"
            elif toy_id in false_mask_ids:
                evt = "false_mask"
            elif toy_id in mask_missing_ids:
                evt = "mask_missing"
            elif toy_id in excess_ids:
                evt = "excess"
            elif toy_id in added_ids:
                evt = "added"
            elif toy_id in other_ids:
                evt = "other_present"
            else:
                evt = "confirmed"

            existing = self._thumb_entries_by_id.get(toy_id)
            if existing is not None:
                existing["event"] = evt
                if existing.get("thumbnail") != b64_uri:
                    existing["thumbnail"] = b64_uri
                    existing["frame"] = frame_idx
            else:
                entry = {
                    "id": toy_id,
                    "event": evt,
                    "thumbnail": b64_uri,
                    "frame": frame_idx,
                }
                self._thumb_entries_by_id[toy_id] = entry
                self.thumbnails.append(entry)

    def _append_id_events(self, raw_events: Any, fallback_frame: int, max_events: int = 100) -> List[Dict[str, Any]]:
        if not isinstance(raw_events, list) or not raw_events:
            return []
        seen = {
            (ev.get("frame_index"), ev.get("type"), tuple(ev.get("ids") or []))
            for ev in self.id_events
        }
        added: List[Dict[str, Any]] = []
        for ev in raw_events:
            if not isinstance(ev, dict):
                continue
            ev_type = str(ev.get("type") or "").strip()
            if not ev_type:
                continue
            ev_frame = int(ev.get("frame_index", fallback_frame))
            ev_ids = [int(i) for i in (ev.get("ids") or [])]
            sig = (ev_frame, ev_type, tuple(ev_ids))
            if sig in seen:
                continue
            seen.add(sig)

            norm_thumbs: Dict[str, str] = {}
            ev_thumbs = ev.get("thumbnails")
            if isinstance(ev_thumbs, dict):
                for tid_raw, b64_val in ev_thumbs.items():
                    uri = _to_jpeg_data_uri(b64_val)
                    if uri:
                        norm_thumbs[str(tid_raw)] = uri

            entry = {
                "frame_index": ev_frame,
                "type": ev_type,
                "ids": ev_ids,
                "thumbnails": norm_thumbs,
            }
            self.id_events.append(entry)
            added.append(entry)

        if len(self.id_events) > max_events:
            del self.id_events[:-max_events]
        return added

    def _format_result(self, result: Dict[str, Any], frame_idx: int) -> Dict[str, Any]:
        status = result.get("status", "NORMAL")
        counts = result.get("counts") or {}
        missing_ids = list(result.get("missing_ids", []))
        missing_other_ids = list(result.get("missing_other_ids", []))
        added_ids = list(result.get("added_ids", []))
        excess_ids = list(result.get("excess_ids", []))
        other_ids = list(result.get("other_ids", []))
        mask_anomalies = list(result.get("mask_anomalies", []))
        false_mask_ids = [int(i) for m in mask_anomalies if m.get("type") == "false_mask" for i in m.get("ids", [])]
        mask_missing_ids = [int(i) for m in mask_anomalies if m.get("type") == "mask_missing" for i in m.get("ids", [])]
        anchor_locked = bool(status != "WARMING")

        raw_thumbs = self._collect_raw_thumbs(result)
        result_frame_idx = int(result.get("frame_index", frame_idx))
        new_events = self._append_id_events(result.get("id_events"), result_frame_idx)

        detections: List[Dict[str, Any]] = []
        for t in result.get("toys", []):
            toy_id = t.get("id")
            is_duck = (t.get("kind") == "duck")
            is_excess = toy_id in excess_ids
            is_false_mask = toy_id in false_mask_ids
            is_mask_missing = toy_id in mask_missing_ids
            detections.append({
                "id": toy_id,
                "species": "Duck" if is_duck else "Unknown",
                "class_name": t.get("kind"),
                "confidence": t.get("confidence"),
                "bbox": _bbox_from_toy(t),
                "outline": t.get("outline", []),
                "isAnomaly": is_excess or (not is_duck) or (toy_id in other_ids) or is_false_mask or is_mask_missing,
                "excess": is_excess,
                "false_mask": is_false_mask,
                "mask_anomaly": "false_mask" if is_false_mask else ("mask_missing" if is_mask_missing else None),
                "provisional": not anchor_locked,
            })

        self._sync_gallery(
            raw_thumbs=raw_thumbs,
            frame_idx=frame_idx,
            missing_ids=missing_ids,
            missing_other_ids=missing_other_ids,
            false_mask_ids=false_mask_ids,
            mask_missing_ids=mask_missing_ids,
            excess_ids=excess_ids,
            added_ids=added_ids,
            other_ids=other_ids,
        )

        changed_thumbs: List[Dict[str, Any]] = []
        for entry in self.thumbnails:
            tid = entry.get("id")
            if tid is None:
                continue
            sig = (str(entry.get("event") or ""), int(entry.get("frame") or 0), str(entry.get("thumbnail") or ""))
            if self._ws_sent_thumb_sig.get(int(tid)) != sig:
                self._ws_sent_thumb_sig[int(tid)] = sig
                changed_thumbs.append(dict(entry))

        raw_latency = result.get("latency_ms")
        latency_val = raw_latency.get("total", 0) if isinstance(raw_latency, dict) else (raw_latency or 0)
        expected_out = result.get("expected_duck_count")
        if expected_out is None:
            expected_out = self.expected_duck_count

        return {
            "status":                   status,
            "frame":                    result_frame_idx,
            "fps":                      result.get("fps") or 0.0,
            "latency_ms":               latency_val,
            "latency_breakdown":        raw_latency,
            "detected_duck_count":      counts.get("ducks", 0) if counts else 0,
            "expected_duck_count":      expected_out,
            "detected_other_toy_count": counts.get("non_ducks", 0) if counts else 0,
            "anchor_locked":            anchor_locked,
            "hand_detected":            bool(result.get("paused") or status == "HAND"),
            "missing_ids":              missing_ids,
            "missing_other_ids":        missing_other_ids,
            "added_ids":                added_ids,
            "excess_ids":               excess_ids,
            "excess_count":             result.get("excess_count", len(excess_ids)),
            "other_ids":                other_ids,
            "mask_anomalies":           mask_anomalies,
            "thumbnails":               [dict(t) for t in self.thumbnails],
            "id_events":                list(self.id_events),
            "_ws_changed_thumbs":       changed_thumbs,
            "_ws_new_id_events":        new_events,
            "reasons":                  list(result.get("reasons", [])),
            "detections":               detections,
        }
