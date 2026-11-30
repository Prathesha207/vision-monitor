"""Shared result-normalization helpers for camera and video inference services."""

from typing import Any, Dict, List, Optional


def to_jpeg_data_uri(b64_str: Any) -> Optional[str]:
    """Normalize a raw base64 string or data URI into a JPEG data URI."""
    if not b64_str:
        return None
    s = str(b64_str)
    return s if s.startswith("data:image") else f"data:image/jpeg;base64,{s}"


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

