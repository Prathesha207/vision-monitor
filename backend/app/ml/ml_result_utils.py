"""Shared result-normalization helpers for camera and video inference services."""

from contextlib import ExitStack
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
except ImportError:
    torch = None

try:
    from traycount import TrayCounter
except ImportError:
    TrayCounter = None

from app.core.logger import setup_logger

logger = setup_logger("traycount-ml")

_shared_engine: Optional[Any] = None
_singleton_lock = threading.Lock()
ENGINE_LOCK = threading.Lock()
_ID_RETEMPLATE_EVENTS = frozenset({"new", "back", "swapped", "rematched"})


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


def to_jpeg_data_uri(b64_str: Any) -> Optional[str]:
    """Normalize a raw base64 string or data URI into a JPEG data URI."""
    if not b64_str:
        return None
    s = str(b64_str)
    return s if s.startswith("data:image") else f"data:image/jpeg;base64,{s}"


def resolve_cached_thumb_uri(
    toy_id: int,
    raw_b: Any,
    cache: Dict[int, Tuple[Any, str]],
) -> Optional[str]:
    """Convert raw thumbnail base64 to a data URI, refreshing automatically if traycount replaces the template."""
    if not raw_b:
        return None
    cached = cache.get(toy_id)
    if cached is not None and cached[0] == raw_b:
        return cached[1]
    uri = to_jpeg_data_uri(raw_b)
    if uri:
        cache[toy_id] = (raw_b, uri)
    return uri


def sync_thumbnail_gallery(
    thumbnails_list: List[Dict[str, Any]],
    entries_by_id: Dict[int, Dict[str, Any]],
    raw_thumbs: Dict[int, Any],
    thumb_cache: Dict[int, Tuple[Any, str]],
    frame_idx: int,
    missing_ids: Sequence[int],
    false_mask_ids: Sequence[int],
    mask_missing_ids: Sequence[int],
    excess_ids: Sequence[int],
    added_ids: Sequence[int],
    other_ids: Sequence[int],
    missing_other_ids: Sequence[int] = (),
) -> None:
    """Upsert per-ID gallery thumbnails and overwrite stale pictures when traycount re-templates an ID."""
    for toy_id, raw_b in raw_thumbs.items():
        b64_uri = resolve_cached_thumb_uri(toy_id, raw_b, thumb_cache)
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

        existing_entry = entries_by_id.get(toy_id)
        if existing_entry is not None:
            existing_entry["event"] = evt
            if existing_entry.get("thumbnail") != b64_uri:
                existing_entry["thumbnail"] = b64_uri
                existing_entry["frame"] = frame_idx
        else:
            thumb_entry = {
                "id": toy_id,
                "event": evt,
                "thumbnail": b64_uri,
                "frame": frame_idx,
            }
            entries_by_id[toy_id] = thumb_entry
            thumbnails_list.append(thumb_entry)


def apply_id_event_thumbnails(
    raw_thumbs: Dict[int, Any],
    raw_events: Any,
    overrides: Dict[int, Tuple[Any, str]],
) -> None:
    """Keep gallery/detection thumbnails synchronized with ID-change event crops (swapped/rematched/back/new).

    If TrayCounter's templates() dict has not yet replaced an ID's crop when an
    id_event fires (or lagged by a frame/state), apply the event's live crop until
    templates() emits a newer template value.
    """
    for tid, (baseline_tpl, override_b64) in list(overrides.items()):
        cur_raw = raw_thumbs.get(tid)
        if cur_raw and cur_raw != baseline_tpl:
            overrides.pop(tid, None)
        else:
            raw_thumbs[tid] = override_b64

    if not isinstance(raw_events, list):
        return
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("type") or "").strip()
        if ev_type not in _ID_RETEMPLATE_EVENTS:
            continue
        ev_thumbs = ev.get("thumbnails")
        if not isinstance(ev_thumbs, dict):
            continue
        for tid_raw, ev_b64 in ev_thumbs.items():
            if not ev_b64:
                continue
            try:
                tid = int(tid_raw)
            except (TypeError, ValueError):
                continue
            baseline_tpl = overrides[tid][0] if tid in overrides else raw_thumbs.get(tid)
            overrides[tid] = (baseline_tpl, ev_b64)
            raw_thumbs[tid] = ev_b64


def accumulate_id_events(
    existing_events: List[Dict[str, Any]],
    raw_events: Any,
    fallback_frame: int,
    raw_thumbs: Dict[int, Any],
    max_events: int = 100,
) -> List[Dict[str, Any]]:
    """Normalize and append traycount id_events without duplicates."""
    if not isinstance(raw_events, list) or not raw_events:
        return existing_events

    seen = {
        (ev.get("frame_index"), ev.get("type"), tuple(ev.get("ids") or []))
        for ev in existing_events
    }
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

        ev_thumbs_raw = ev.get("thumbnails") if isinstance(ev.get("thumbnails"), dict) else {}
        norm_thumbs: Dict[str, str] = {}
        for tid_raw, b64_val in ev_thumbs_raw.items():
            uri = to_jpeg_data_uri(b64_val)
            if uri:
                norm_thumbs[str(tid_raw)] = uri
        for tid in ev_ids:
            tid_key = str(tid)
            if tid_key not in norm_thumbs and tid in raw_thumbs:
                uri = to_jpeg_data_uri(raw_thumbs[tid])
                if uri:
                    norm_thumbs[tid_key] = uri

        existing_events.append({
            "frame_index": ev_frame,
            "type": ev_type,
            "ids": ev_ids,
            "thumbnails": norm_thumbs,
        })

    if len(existing_events) > max_events:
        del existing_events[:-max_events]
    return existing_events


def _bbox_from_toy(toy: Dict[str, Any]) -> List[float]:
    """Compute [x0, y0, x1, y1] bounding box from TrayCounter outline polygons or center fallback."""
    outline = toy.get("outline", [])
    all_pts = [pt for poly in outline for pt in poly] if outline else []
    if all_pts:
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        return [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]
    c = toy.get("center", [0, 0])
    return [c[0] - 20, c[1] - 20, c[0] + 20, c[1] + 20]


def process_traycounter_result(
    tray_counter: Any,
    result: Dict[str, Any],
    frame_idx: int,
    fallback_expected: int,
    thumbnails_list: List[Dict[str, Any]],
    thumb_entries_by_id: Dict[int, Dict[str, Any]],
    thumb_uri_cache: Dict[int, Tuple[Any, str]],
    event_thumb_overrides: Dict[int, Tuple[Any, str]],
    id_events_list: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Map raw TrayCounter.process_frame() output into normalized frontend-ready telemetry and gallery state."""
    status = result.get("status", "NORMAL")
    counts = result.get("counts") or {}
    # Do not fabricate expected counts while counts is None during WARMING.
    detected_ducks = counts.get("ducks", 0) if counts else 0
    other_count = counts.get("non_ducks", 0) if counts else 0

    missing_ids = list(result.get("missing_ids", []))
    missing_other_ids = list(result.get("missing_other_ids", []))
    added_ids = list(result.get("added_ids", []))
    excess_ids = list(result.get("excess_ids", []))
    excess_count = result.get("excess_count", len(excess_ids))
    other_ids = list(result.get("other_ids", []))
    reasons = list(result.get("reasons", []))
    mask_anomalies = list(result.get("mask_anomalies", []))
    false_mask_ids = [int(i) for m in mask_anomalies if m.get("type") == "false_mask" for i in m.get("ids", [])]
    mask_missing_ids = [int(i) for m in mask_anomalies if m.get("type") == "mask_missing" for i in m.get("ids", [])]
    hand_detected = bool(result.get("paused") or status == "HAND")
    anchor_locked = bool(result.get("state") != "start" and status != "WARMING")
    is_anomaly = (status == "ANOMALY")

    all_templates = {}
    if hasattr(tray_counter, "templates"):
        try:
            all_templates = tray_counter.templates() or {}
        except Exception:
            all_templates = {}

    raw_thumbs: Dict[int, Any] = {}
    if isinstance(all_templates, dict):
        for tid, tdata in all_templates.items():
            if isinstance(tdata, dict) and tdata.get("b64"):
                raw_thumbs[int(tid)] = tdata["b64"]
            elif isinstance(tdata, str):
                raw_thumbs[int(tid)] = tdata

    frame_thumbs = result.get("thumbnails", {})
    if isinstance(frame_thumbs, dict):
        for tid, b64_val in frame_thumbs.items():
            if b64_val:
                raw_thumbs[int(tid)] = b64_val

    for m in mask_anomalies:
        m_img = m.get("image")
        if m_img:
            for fid in m.get("ids", []):
                if int(fid) not in raw_thumbs:
                    raw_thumbs[int(fid)] = m_img

    raw_id_events = result.get("id_events")
    apply_id_event_thumbnails(raw_thumbs, raw_id_events, event_thumb_overrides)

    result_frame_idx = int(result.get("frame_index", frame_idx))
    accumulate_id_events(id_events_list, raw_id_events, result_frame_idx, raw_thumbs)

    detections: List[Dict[str, Any]] = []
    for t in result.get("toys", []):
        toy_id = t.get("id")
        is_duck = (t.get("kind") == "duck")
        is_excess = toy_id in excess_ids
        is_false_mask = toy_id in false_mask_ids
        is_mask_missing = toy_id in mask_missing_ids
        is_toy_anomaly = is_excess or (not is_duck) or (toy_id in other_ids) or is_false_mask or is_mask_missing
        raw_conf = t.get("confidence")
        conf = raw_conf if raw_conf is not None else 0.9

        detections.append({
            "id": toy_id,
            "species": "Duck" if is_duck else "Unknown",
            "class_name": t.get("kind"),
            "confidence": conf,
            "bbox": _bbox_from_toy(t),
            "outline": t.get("outline", []),
            "isAnomaly": is_toy_anomaly,
            "excess": is_excess,
            "false_mask": is_false_mask,
            "mask_anomaly": "false_mask" if is_false_mask else ("mask_missing" if is_mask_missing else None),
            "provisional": not anchor_locked,
            "thumbnail": resolve_cached_thumb_uri(toy_id, raw_thumbs.get(toy_id), thumb_uri_cache),
        })

    for m in mask_anomalies:
        m_box = m.get("box")
        if not m_box or len(m_box) != 4:
            continue
        m_type = m.get("type")
        for fid in m.get("ids", []):
            fid_int = int(fid)
            if not any(d.get("id") == fid_int for d in detections):
                detections.append({
                    "id": fid_int,
                    "species": "Duck",
                    "class_name": "duck",
                    "confidence": 0.0,
                    "bbox": m_box,
                    "outline": [],
                    "isAnomaly": True,
                    "excess": False,
                    "false_mask": m_type == "false_mask",
                    "mask_anomaly": m_type,
                    "provisional": not anchor_locked,
                    "thumbnail": resolve_cached_thumb_uri(fid_int, raw_thumbs.get(fid_int), thumb_uri_cache),
                })

    sync_thumbnail_gallery(
        thumbnails_list=thumbnails_list,
        entries_by_id=thumb_entries_by_id,
        raw_thumbs=raw_thumbs,
        thumb_cache=thumb_uri_cache,
        frame_idx=frame_idx,
        missing_ids=missing_ids,
        missing_other_ids=missing_other_ids,
        false_mask_ids=false_mask_ids,
        mask_missing_ids=mask_missing_ids,
        excess_ids=excess_ids,
        added_ids=added_ids,
        other_ids=other_ids,
    )

    raw_latency = result.get("latency_ms")
    if isinstance(raw_latency, dict):
        latency_val = raw_latency.get("total", 0)
    elif isinstance(raw_latency, (int, float)):
        latency_val = raw_latency
    else:
        latency_val = 0

    expected_out = result.get("expected_duck_count")
    if expected_out is None:
        expected_out = fallback_expected

    return {
        "status":                  status,
        "frame":                   result_frame_idx,
        "latency_ms":              latency_val,
        "latency_breakdown":       raw_latency,
        "detected_duck_count":     detected_ducks,
        "expected_duck_count":     expected_out,
        "other_count":             other_count,
        "detected_other_toy_count": other_count,
        "anchor_locked":           anchor_locked,
        "hand_detected":           hand_detected,
        "missing_ids":             missing_ids,
        "missing_other_ids":       missing_other_ids,
        "missing_count":           len(missing_ids),
        "added_ids":               added_ids,
        "added_count":             len(added_ids),
        "excess_ids":              excess_ids,
        "excess_count":            excess_count,
        "other_ids":               other_ids,
        "mask_anomalies":          mask_anomalies,
        "id_events":               list(id_events_list),
        "reasons":                 reasons,
        "detections":              detections,
        "is_anomaly_frame":        is_anomaly,
    }


class TrayCounterSession:
    """Unified session wrapper around the shared TrayCounter engine for camera and video."""

    def __init__(
        self,
        session_id: str,
        expected_duck_count: int = 18,
        fps: float = 30.0,
        config_path: Optional[str] = None,
    ) -> None:
        self.session_id = session_id
        self.expected_duck_count = int(expected_duck_count)
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.config_path = config_path or resolve_config_path()
        self.tray_counter = get_shared_tray_counter(self.config_path)

        self.thumbnails: List[Dict[str, Any]] = []
        self.id_events: List[Dict[str, Any]] = []
        self._thumb_entries_by_id: Dict[int, Dict[str, Any]] = {}
        self._thumb_uri_cache: Dict[int, Tuple[Any, str]] = {}
        self._event_thumb_overrides: Dict[int, Tuple[Any, str]] = {}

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
        self._event_thumb_overrides.clear()

        with ENGINE_LOCK:
            self.tray_counter.reset(
                fps=self.fps,
                expected_duck_count=self.expected_duck_count,
                session=self.session_id,
            )

    def update_expected(self, count: int) -> None:
        """Update expected duck count on both this wrapper and the shared TrayCounter engine."""
        self.expected_duck_count = int(count)
        if self.tray_counter is None:
            return
        with ENGINE_LOCK:
            if hasattr(self.tray_counter, "expected"):
                self.tray_counter.expected = self.expected_duck_count
            if hasattr(self.tray_counter, "_expected_fixed"):
                self.tray_counter._expected_fixed = self.expected_duck_count

    def infer_frame(
        self,
        frame: Any,
        frame_idx: int,
        draw: bool = False,
    ) -> Tuple[Dict[str, Any], Any, float]:
        """Run one frame through TrayCounter (+ optional draw) and normalize the result under ENGINE_LOCK."""
        t_start = time.perf_counter()
        with ENGINE_LOCK:
            with ExitStack() as stack:
                if torch is not None:
                    stack.enter_context(torch.inference_mode())
                raw_result = self.tray_counter.process_frame(frame)

            ml_time_s = time.perf_counter() - t_start

            drawn_frame = frame
            if draw:
                try:
                    drawn_frame = self.tray_counter.draw(frame)
                except Exception as draw_err:
                    logger.warning(f"TrayCounter draw failed on frame {frame_idx}: {draw_err}")
                    drawn_frame = frame

            core = process_traycounter_result(
                tray_counter=self.tray_counter,
                result=raw_result,
                frame_idx=frame_idx,
                fallback_expected=self.expected_duck_count,
                thumbnails_list=self.thumbnails,
                thumb_entries_by_id=self._thumb_entries_by_id,
                thumb_uri_cache=self._thumb_uri_cache,
                event_thumb_overrides=self._event_thumb_overrides,
                id_events_list=self.id_events,
            )
        return core, drawn_frame, ml_time_s

