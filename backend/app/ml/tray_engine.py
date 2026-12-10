"""
tray_engine.py
==============
Calls the `traycount` wheel's pipeline file (replaces ml_result_utils.py). Nothing from the
wheel is re-implemented: every call goes straight to `pipeline.TrayCounter`
(load_model / unload_model / reset / process_frame / draw) and its result dict is returned as is.

    analyzer = get_analyzer()                       # one shared analyzer, model loaded once
    analyzer.reset(session_id, fps, expected)       # TrayCounter.reset()
    result = analyzer.infer(frame, expected)        # TrayCounter.process_frame()
    result = analyzer.infer(frame, expected, annotate=True)
    vis = analyzer.last_annotated                   # TrayCounter.draw() of that frame
    unload_analyzer()                               # TrayCounter.unload_model()

The wheel must be installed (`pip install app/ml/whl/traycount-<ver>-py3-none-any.whl`).
"""

import glob
import os
import re
import sys
import threading
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _activate_traycount_wheel() -> Optional[str]:
    """Prepend the newest traycount-*.whl in app/ml/whl onto sys.path before importing pipeline."""
    ml_dir = os.path.dirname(os.path.abspath(__file__))
    whl_dirs = [os.path.join(ml_dir, "whl")]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        whl_dirs.insert(0, os.path.join(meipass, "app", "ml", "whl"))

    candidates = []
    for d in whl_dirs:
        if os.path.isdir(d):
            candidates.extend(glob.glob(os.path.join(d, "traycount-*.whl")))
    if not candidates:
        return None

    def _sort_key(path: str):
        m = re.search(r"traycount-(\d+(?:\.\d+)*)", os.path.basename(path))
        ver = tuple(int(p) for p in m.group(1).split(".")) if m else (0,)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        return (ver, mtime)

    whl_path = max(candidates, key=_sort_key)
    norm_whl = os.path.normcase(os.path.abspath(whl_path))
    sys.path[:] = [
        p for p in sys.path
        if not (isinstance(p, str) and os.path.basename(p).startswith("traycount-") and p.endswith(".whl"))
    ]
    sys.path.insert(0, whl_path)

    loaded_tc = sys.modules.get("traycount")
    loaded_file = getattr(loaded_tc, "__file__", None) if loaded_tc else None
    if loaded_tc is not None and (not loaded_file or not os.path.normcase(os.path.abspath(loaded_file)).startswith(norm_whl)):
        for mod_name in [k for k in sys.modules if k == "traycount" or k.startswith("traycount.")]:
            sys.modules.pop(mod_name, None)

    return whl_path


ACTIVE_TRAYCOUNT_WHL: Optional[str] = _activate_traycount_wheel()

from traycount import pipeline

from app.core.logger import setup_logger

logger = setup_logger("traycount-ml")

# The wheel methods this app calls. Checked once at import so a wrong / old wheel fails clearly.
_REQUIRED_METHODS = ("load_model", "unload_model", "reset", "process_frame", "draw")

_missing = [m for m in _REQUIRED_METHODS if not callable(getattr(pipeline.TrayCounter, m, None))]
if _missing:
    raise RuntimeError(f"Installed traycount wheel is missing required methods: {_missing}")


def resolve_config_path() -> str:
    """TrayCount config.yaml across dev and frozen PyInstaller layouts."""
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


class TrayAnalyzer:
    """Thin wrapper over the wheel's TrayCounter. The lock is needed because TrayCounter is
    stateful and not thread-safe."""

    def __init__(self, config_path: str) -> None:
        self._tc = pipeline.TrayCounter(config_path)
        self._lock = threading.Lock()
        self._last_annotated: Optional[np.ndarray] = None
        self._sent_tpls: Dict[int, Tuple[int, str]] = {}

    def load(self) -> None:
        with self._lock:
            self._tc.load_model()

    def unload(self) -> None:
        with self._lock:
            self._tc.unload_model()

    def reset(self, session_id: str, fps: float = 30.0, expected_duck_count: Optional[int] = None) -> None:
        """Start a new video / camera session (forgets all toys, IDs and templates)."""
        fps = float(fps) if fps and fps > 0 else 30.0
        logger.info(f"Resetting TrayCounter for session {session_id} (fps={fps}, expected={expected_duck_count})")
        with self._lock:
            self._tc.reset(fps=fps, expected_duck_count=expected_duck_count, session=session_id)
            self._last_annotated = None
            self._sent_tpls.clear()

    def infer(
        self,
        frame: np.ndarray,
        expected_duck_count: Optional[int] = None,
        annotate: bool = False,
    ) -> Dict[str, Any]:
        """Run one BGR frame through TrayCounter.process_frame() and return its result dict."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return {"status": "error", "reasons": ["Empty frame"]}

        with self._lock:
            result = self._tc.process_frame(frame, expected_duck_count=expected_duck_count)
            vis = None
            if annotate:
                try:
                    vis = self._tc.draw(frame)
                except Exception as e:
                    logger.warning(f"TrayCounter draw failed: {e}")
            self._last_annotated = vis

            merged_thumbs: Dict[Any, Any] = dict(result.get("thumbnails") or {})
            if hasattr(self._tc, "templates"):
                try:
                    tpls = self._tc.templates() or {}
                    for tid, tp in tpls.items():
                        b64 = tp.get("b64") if isinstance(tp, dict) else (tp if isinstance(tp, str) else None)
                        if not b64:
                            continue
                        tid_int = int(tid)
                        fidx = int(tp.get("frame_index") or 0) if isinstance(tp, dict) else 0
                        sig = (fidx, b64)
                        if self._sent_tpls.get(tid_int) != sig:
                            self._sent_tpls[tid_int] = sig
                            merged_thumbs[tid_int] = b64
                except Exception as e:
                    logger.debug(f"TrayCounter templates lookup skipped: {e}")

            for ev in (result.get("id_events") or []):
                if not isinstance(ev, dict) or ev.get("type") not in ("swapped", "rematched", "new", "back"):
                    continue
                for tid_raw, b64_val in (ev.get("thumbnails") or {}).items():
                    if b64_val:
                        try:
                            merged_thumbs[int(tid_raw)] = b64_val
                        except (TypeError, ValueError):
                            pass

        out = dict(result)
        out["thumbnails"] = merged_thumbs
        return out

    @property
    def last_annotated(self) -> Optional[np.ndarray]:
        """The overlay frame from the last infer(annotate=True), else None."""
        return self._last_annotated


_analyzer: Optional[TrayAnalyzer] = None
_create_lock = threading.Lock()


def get_analyzer() -> TrayAnalyzer:
    """The one shared TrayAnalyzer; the models are loaded once, on first use."""
    global _analyzer
    if _analyzer is not None:
        return _analyzer
    with _create_lock:
        if _analyzer is None:
            from app.core.app_paths import get_writable_traycount_config_path

            cfg = get_writable_traycount_config_path(resolve_config_path())
            logger.info(f"Loading TrayCounter model from {cfg}...")
            analyzer = TrayAnalyzer(cfg)
            analyzer.load()
            _analyzer = analyzer
    return _analyzer


def unload_analyzer() -> None:
    """Free the GPU. The next get_analyzer() reloads the models."""
    global _analyzer
    with _create_lock:
        analyzer, _analyzer = _analyzer, None
    if analyzer is not None:
        analyzer.unload()
        logger.info("Unloaded shared TrayCounter model and freed GPU memory.")
