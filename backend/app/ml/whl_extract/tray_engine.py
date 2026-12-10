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

import os
import sys
import threading
from typing import Any, Dict, Optional

import numpy as np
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
        return dict(result)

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
