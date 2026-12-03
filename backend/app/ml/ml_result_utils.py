"""Shared result-normalization helpers for camera and video inference services."""

from typing import Any, Dict, List, Optional, Tuple


_ID_RETEMPLATE_EVENTS = frozenset({"new", "back", "swapped", "rematched"})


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
    missing_ids: List[int],
    false_mask_ids: List[int],
    mask_missing_ids: List[int],
    excess_ids: List[int],
    added_ids: List[int],
    other_ids: List[int],
    missing_other_ids: List[int] = (),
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

