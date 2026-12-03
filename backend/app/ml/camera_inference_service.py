"""
camera_inference_service.py
===========================
Handles live, real-time per-frame inference (camera feeds, OAK streams, RTSP).

When to use this file:
- A caller (e.g. `oak_camera_service.py`) captures one frame at a time from a camera
  and needs real-time duck detection, counting, and anomaly classification returned immediately.
- Manages fast in-memory sessions, per-frame tracking states, anchor counts, and idle session eviction.

When NOT to use this file:
- If you are processing a full uploaded/recorded video file (MP4/AVI) in the background,
  use `video_inference_service.py` instead!

Main functions:
- `run_inference(frame, session_id, expected_duck_count, video_name)`
- `get_session_status(session_id)`
- `update_expected_ducks(session_id, new_count)`
- `clear_session(session_id)`
"""

import threading
import time
from typing import Any, Dict, Optional, Tuple

from app.ml.ml_result_utils import (
    TrayCounter,
    TrayCounterSession,
)

from app.core.logger import setup_logger

logger = setup_logger("camera-inference")

_SESSION_IDLE_TIMEOUT_SEC = 300

_sessions: Dict[str, Dict[str, Any]] = {}
_expected_counts: Dict[str, int] = {}
_sessions_lock = threading.Lock()


def _release_session_entry(session_id: str, session: Dict[str, Any]) -> None:
    if "expected_duck_count" in session:
        _expected_counts[session_id] = session["expected_duck_count"]


def _get_or_create_session(
    session_id: str,
    expected_duck_count: int,
    original_filename: Optional[str],
    fps: float = 30.0,
) -> Dict[str, Any]:
    # Fast path: session already exists, no need to touch the lock at all.
    existing = _sessions.get(session_id)
    if existing is not None:
        return existing

    # Load shared TrayCounter outside _sessions_lock so first-time model load
    # never stalls update_expected_ducks or clear_session.
    effective_fps = float(fps) if fps and fps > 0 else 30.0
    ml_session = TrayCounterSession(
        session_id=session_id,
        expected_duck_count=expected_duck_count,
        fps=effective_fps,
    )

    with _sessions_lock:
        if session_id in _sessions:
            return _sessions[session_id]

        expected_duck_count = _expected_counts.get(session_id, expected_duck_count)

        # Since TrayCounter is a shared stateful engine, evict any prior camera session
        # before resetting the engine for this new session_id.
        for prev_id in list(_sessions.keys()):
            prev_sess = _sessions.pop(prev_id, None)
            if prev_sess is not None:
                _release_session_entry(prev_id, prev_sess)
                logger.info(f"Replaced previous camera session {prev_id} with {session_id}")

        try:
            logger.info(
                f"Resetting TrayCounter for camera session {session_id} "
                f"(fps={effective_fps}, expected={expected_duck_count})"
            )
            ml_session.reset(fps=effective_fps, expected_duck_count=expected_duck_count)
        except Exception as e:
            logger.error(f"Failed to initialize TrayCounter for camera: {e}", exc_info=True)
            raise

        session = {
            "ml_session": ml_session,
            "frames_processed": 0,
            "expected_duck_count": expected_duck_count,
            "original_filename": original_filename,
            "last_active": time.time(),
        }
        _sessions[session_id] = session
        return session


def cleanup_stale_sessions(max_idle_seconds: int = _SESSION_IDLE_TIMEOUT_SEC) -> None:
    """Call this periodically (e.g. from a FastAPI startup background task
    running every few minutes) -- without it, _sessions grows forever for
    any camera client that disconnects without calling clear_session()."""
    now = time.time()
    stale = [sid for sid, s in _sessions.items()
             if now - s.get("last_active", now) > max_idle_seconds]
    for sid in stale:
        logger.info(f"Evicting stale camera session {sid}")
        clear_session(sid)


def run_inference(
    frame,
    session_id: str,
    expected_duck_count: int = 18,
    video_name: Optional[str] = None,
    fps: float = 30.0,
) -> Tuple[Dict[str, Any], Any]:
    """Run one camera frame through TrayCounter and return (JSON-safe stats, raw_frame)."""
    if TrayCounter is None:
        logger.error("traycount package not installed.")
        return {"session_id": session_id, "status": "error",
                "reasons": ["traycount package not installed"], "done": True}, None

    try:
        session = _get_or_create_session(session_id, expected_duck_count, video_name, fps=fps)
    except RuntimeError as e:
        logger.warning(f"Could not start camera session {session_id}: {e}")
        return {"session_id": session_id, "status": "error",
                "reasons": [str(e)], "frames_processed": 0}, frame

    session["last_active"] = time.time()
    ml_session: TrayCounterSession = session["ml_session"]
    session["frames_processed"] += 1

    try:
        core, _, infer_s = ml_session.infer_frame(
            frame, session["frames_processed"], draw=False
        )
    except Exception as e:
        logger.error(f"Error in TrayCounter for session {session_id}: {e}", exc_info=True)
        return {"session_id": session_id, "status": "error",
                "reasons": [str(e)], "frames_processed": session["frames_processed"]}, frame

    infer_fps = round(1.0 / infer_s, 1) if infer_s > 0 else 0.0

    stats = {
        **core,
        "session_id":        session_id,
        "original_filename": session.get("original_filename"),
        "frames_processed":  session["frames_processed"],
        "fps":               infer_fps,
        "thumbnails":        [dict(t) for t in ml_session.thumbnails],
        "video_width":       frame.shape[1],
        "video_height":      frame.shape[0],
    }

    session["last_stats"] = stats
    return stats, frame


def get_session_status(session_id: str) -> Optional[Dict[str, Any]]:
    session = _sessions.get(session_id)
    if not session:
        return None
    return session.get("last_stats")


def update_expected_ducks(session_id: str, count: int) -> None:
    with _sessions_lock:
        _expected_counts[session_id] = count
        session = _sessions.get(session_id)
        if not session:
            return
        session["expected_duck_count"] = count
        session["last_active"] = time.time()
        ml_session = session.get("ml_session")
        if ml_session is not None:
            ml_session.update_expected(count)


def clear_session(session_id: str) -> None:
    with _sessions_lock:
        session = _sessions.pop(session_id, None)
        if session:
            _release_session_entry(session_id, session)
            logger.info(f"Cleared camera session {session_id}")