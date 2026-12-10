"""
video_inference_service.py
==========================
Handles batch / offline video file inference.

When to use this file:
- An MP4/AVI video has been uploaded by the user, OR
- A recorded camera video file is being processed asynchronously.
- Manages long-running video decoding sessions, Server-Sent Events (SSE) / stream queues,
  saving annotated videos to disk, and progress tracking.

When NOT to use this file:
- If you are receiving live frames in real-time from an OAK camera or RTSP stream,
  use `camera_inference_service.py` instead!

Main exports:

- `video_inference_service = VideoInferenceService()`
- `ml_inference_service` (backward compatibility alias)
"""

from collections import deque
import tempfile
import asyncio
import base64
import json
import os
import queue
import threading
import time
import uuid
from typing import Dict, Any, Optional
import cv2

import concurrent.futures

from app.ml.tray_engine import get_analyzer
from app.core.logger import setup_logger

logger = setup_logger("video-inference")


def _jpeg_data_uri(jpeg_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")


def _put_latest(q, item) -> None:
    """Put `item` on a bounded queue, dropping the oldest entry if it is full (never blocks)."""
    try:
        if q.full():
            try:
                q.get_nowait()
            except (asyncio.QueueEmpty, ValueError):
                pass
        q.put_nowait(item)
    except Exception:
        pass


class VideoInferenceService:
    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}
        # Global lock to ensure only one GPU inference runs at a time
        self._gpu_lock = asyncio.Lock()
        # Single-thread executor for synchronous inference to avoid blocking the asyncio event loop
        self._ml_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        # Non-blocking async background executor for saving anomaly frames to disk without stalling inference
        self._io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    def stop_all_sessions(self):
        for session in self.sessions.values():
            session["stop_event"].set()

    @staticmethod
    def _snapshot(session: Dict[str, Any]) -> Dict[str, Any]:
        """Copy of the session stats plus the last frame as a data URI (for WebSocket clients)."""
        snap = dict(session.get("stats") or {})
        last_bytes = session.get("last_frame_bytes")
        if last_bytes:
            snap["frame"] = _jpeg_data_uri(last_bytes)
        return snap

    @staticmethod
    def _save_last_frame(session: Dict[str, Any]) -> None:
        """Persist the last streamed frame so it can be served again after a reload."""
        last_bytes = session.get("last_frame_bytes")
        session_dir = session.get("session_dir")
        if not (last_bytes and session_dir and os.path.isdir(session_dir)):
            return
        try:
            with open(os.path.join(session_dir, "last_frame.jpg"), "wb") as f:
                f.write(last_bytes)
        except Exception as e:
            logger.warning(f"Could not write last_frame.jpg: {e}")

    def _build_initial_stats(
        self,
        session_id: str,
        original_filename: Optional[str],
        expected_ducks: Optional[int],
        total_frames: int = 0,
        status: str = "queued",
    ) -> Dict[str, Any]:
        return {
            "session_id": session_id,
            "original_filename": original_filename,
            "status": status,
            "frames_processed": 0,
            "total_frames": total_frames,
            "progress": 0.0,
            "fps": 0.0,
            "expected_duck_count": expected_ducks,
        }

    def create_session(
        self,
        expected_ducks: Optional[int] = None,
        original_filename: Optional[str] = None,
        session_id: Optional[str] = None,
        stop_existing: bool = True,
    ) -> str:
        # Preemptively stop any currently running video jobs when starting a new run.
        if stop_existing:
            self.stop_all_sessions()

        session_id = session_id or str(uuid.uuid4())
        resume_event = asyncio.Event()
        resume_event.set()
        self.sessions[session_id] = {
            "status": "queued",
            "queue": asyncio.Queue(maxsize=2),
            "ws_subscribers": set(),
            "expected_ducks": expected_ducks,
            "original_filename": original_filename,
            "temp_files_to_cleanup": [],
            "stats": self._build_initial_stats(session_id, original_filename, expected_ducks),
            "stop_event": asyncio.Event(),
            "resume_event": resume_event,
            "run_seq": 0,
            "temp_file": None
        }
        return session_id

    def get_status(self, session_id: str) -> Optional[Dict[str, Any]]:
        session = self.sessions.get(session_id)
        if not session:
            return None
        return session["stats"]

    async def get_stream_generator(self, session_id: str):
        session = self.sessions.get(session_id)
        if not session:
            return

        # Immediately yield pre-extracted frame 0 (if available) so the client's
        # <img> tag gets an instant frame without waiting for ML processing
        if session.get("last_frame_bytes"):
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + session["last_frame_bytes"] +
                b"\r\n"
            )

        queue = session["queue"]
        try:
            while True:
                frame_bytes = await queue.get()
                if frame_bytes is None:
                    # Graceful completion sentinel received
                    break
                
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame_bytes +
                    b"\r\n"
                )
        except asyncio.CancelledError:
            logger.info(f"Stream disconnected for session {session_id}")

    async def stop_session(self, session_id: str, timeout: float = 2.5):
        session = self.sessions.get(session_id)
        if session:
            session["stop_event"].set()
            if "resume_event" in session:
                session["resume_event"].set()
            session["status"] = "stopped"
            session["stats"]["status"] = "stopped"
            self._save_last_frame(session)

            # Gracefully wait for the active frame processing task to exit and release _gpu_lock
            start_wait = time.time()
            while session.get("is_task_active", False) and (time.time() - start_wait < timeout):
                await asyncio.sleep(0.01)

    def clear_session_files(self, session_id: str):
        """Explicitly called only when the user clears/resets the video session."""
        session = self.sessions.get(session_id)
        if not session:
            return
        temp_files = list(session.get("temp_files_to_cleanup", []))
        for tf in temp_files:
            try:
                if tf and os.path.exists(tf):
                    if "Desktop" in tf and "recordings" in tf:
                        continue
                    os.remove(tf)
                    logger.info(f"Cleaned up temporary upload file on session clear: {tf}")
            except Exception as e:
                logger.warning(f"Could not remove temporary file {tf}: {e}")
        session["temp_files_to_cleanup"] = []

    def start_run(self, session_id: str) -> int:
        """Invalidate any previous task and prepare an entirely fresh stream."""
        session = self.sessions[session_id]
        session["run_seq"] += 1
        session["stop_event"].set()  # tells an older task to stop promptly
        _put_latest(session["queue"], None)  # close old MJPEG consumers
        session["queue"] = asyncio.Queue(maxsize=2)
        session["stop_event"] = asyncio.Event()
        resume_event = asyncio.Event()
        resume_event.set()
        session["resume_event"] = resume_event
        session["status"] = "processing"
        self._reset_session_stats(session_id)
        return session["run_seq"]

    def pause_session(self, session_id: str) -> bool:
        session = self.sessions.get(session_id)
        if not session or not session.get("is_task_active", False):
            return False
        resume_event = session.get("resume_event")
        if resume_event is not None:
            resume_event.clear()
        session["status"] = "paused"
        session["stats"]["status"] = "paused"
        self._push_ws_payload(session_id, self._snapshot(session))
        logger.info(f"Paused video inference session {session_id}")
        return True

    def resume_session(self, session_id: str) -> bool:
        session = self.sessions.get(session_id)
        if not session or not session.get("is_task_active", False):
            return False
        session["status"] = "processing"
        session["stats"]["status"] = "processing"
        resume_event = session.get("resume_event")
        if resume_event is not None:
            resume_event.set()
        self._push_ws_payload(session_id, self._snapshot(session))
        logger.info(f"Resumed video inference session {session_id}")
        return True

    def _is_current_run(self, session_id: str, run_seq: int) -> bool:
        session = self.sessions.get(session_id)
        return bool(session and session.get("run_seq") == run_seq)

    def update_expected_ducks(self, session_id: str, count: int):
        session = self.sessions.get(session_id)
        if session:
            session["expected_ducks"] = count
            session["stats"]["expected_duck_count"] = count

    def _reset_session_stats(self, session_id: str):
        """Single source of truth for what a 'fresh run' of a session looks
        like. Used at the start of every process_video_task call, so a
        stop -> restart (replay) never leaks stale thumbnails/ids/reasons
        from a previous run into the new one. video_router.py should NOT
        hand-reset individual stat fields itself -- call this instead, so
        the two never drift out of sync."""
        session = self.sessions.get(session_id)
        if not session:
            return
        expected = session.get("expected_ducks", session["stats"].get("expected_duck_count"))
        prev_stats = session["stats"]
        fresh_stats = self._build_initial_stats(
            session_id=session_id,
            original_filename=session.get("original_filename"),
            expected_ducks=expected,
            total_frames=prev_stats.get("total_frames", 0),
            status="processing",
        )
        if "video_width" in prev_stats:
            fresh_stats["video_width"] = prev_stats["video_width"]
        if "video_height" in prev_stats:
            fresh_stats["video_height"] = prev_stats["video_height"]
        session["stats"] = fresh_stats

    async def process_video_task(self, session_id: str, temp_file_path: str,
                                 original_filename: Optional[str] = None,
                                 run_seq: Optional[int] = None):
        session = self.sessions.get(session_id)
        if not session or (run_seq is not None and not self._is_current_run(session_id, run_seq)):
            return

        # Direct callers without a router generation still get a generation.
        if run_seq is None:
            run_seq = session.get("run_seq", 0)

        session["temp_file"] = temp_file_path
        if original_filename:
            session["original_filename"] = original_filename
            session["stats"]["original_filename"] = original_filename

        async with self._gpu_lock:
            if not self._is_current_run(session_id, run_seq):
                return

            if session["stop_event"].is_set():
                session["status"] = "stopped"
                session["stats"]["status"] = "stopped"
                await self._cleanup_session(session_id)
                return

            session["status"] = "processing"
            session["stats"]["status"] = "processing"
            session["is_task_active"] = True
            
            logger.info(f"Starting inference for session {session_id}")
            
            cap = None
            out_writer = None
            reader_stop = None
            reader_thread = None
            read_queue = None
            io_queue = None
            writer_thread = None
            pending = None
            try:
                # Session output directory: reuse router's prepared directory or create neat <video>_<HH-MM-SS>
                session_dir = session.get("session_dir")
                if not session_dir:
                    try:
                        from app.core.app_paths import build_inference_session_dir
                        session_dir = str(build_inference_session_dir(
                            original_filename or session.get("original_filename"),
                            session_id,
                        ))
                    except Exception:
                        session_dir = os.path.join(tempfile.gettempdir(), "duck_monitor_output", session_id)
                os.makedirs(session_dir, exist_ok=True)
                session["session_dir"] = session_dir

                # Annotated video output filename
                orig_name = original_filename or session.get("original_filename")
                if orig_name:
                    base_name = os.path.splitext(os.path.basename(orig_name))[0]
                    video_filename = f"{base_name}.mp4" if base_name.startswith("annotated_") else f"annotated_{base_name}.mp4"
                else:
                    video_filename = f"annotated_{session_id}.mp4"

                output_path = os.path.join(session_dir, video_filename)
                results_json_path = os.path.join(session_dir, "results.json")

                # Force FFmpeg backend. The default MSMF backend on Windows often deadlocks in PyInstaller.
                cap = cv2.VideoCapture(temp_file_path, cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    # Some browser-uploaded codecs are not readable by the
                    # OpenCV build, but their browser-safe H.264 copy is.
                    fallback_path = session.get("browser_video_path")
                    if fallback_path and fallback_path != temp_file_path:
                        cap.release()
                        cap = cv2.VideoCapture(fallback_path, cv2.CAP_FFMPEG)
                        if cap.isOpened():
                            logger.warning("OpenCV could not open raw upload; using browser transcode fallback")
                    if not cap.isOpened():
                        raise ValueError(f"Could not open video file: {temp_file_path}")

                raw_fps = cap.get(cv2.CAP_PROP_FPS)
                video_fps = raw_fps if (raw_fps and raw_fps > 0) else 30.0

                analyzer = get_analyzer()
                analyzer.reset(session_id, video_fps, session["expected_ducks"])

                session["stats"]["output_dir"] = session_dir
                session["stats"]["results_json_path"] = results_json_path

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total_frames <= 0:
                    cached_total = session.get("stats", {}).get("total_frames", 0)
                    if cached_total and cached_total > 0:
                        total_frames = cached_total
                    else:
                        try:
                            import imageio_ffmpeg
                            nframes, _ = imageio_ffmpeg.count_frames_and_secs(temp_file_path)
                            if nframes and nframes > 0:
                                total_frames = int(nframes)
                        except Exception:
                            pass
                session["stats"]["total_frames"] = max(1, total_frames)
                
                # Setup VideoWriter to save annotated output (reuse resolved video_fps)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_writer = cv2.VideoWriter(output_path, fourcc, video_fps, (width, height))
                session["stats"]["output_file"] = output_path

                frame_idx = 0
                start_time = time.perf_counter()
                frame_times = deque(maxlen=30)
                last_frame_done = start_time
                per_frame_timeout_s = 20.0

                # Pipelined video prefetch reader: decodes next frames concurrently while GPU runs process_frame()
                reader_stop = threading.Event()
                read_queue = queue.Queue(maxsize=4)

                def _put(item):
                    while not reader_stop.is_set():
                        try:
                            read_queue.put(item, timeout=0.1)
                            return
                        except queue.Full:
                            continue

                def _reader_worker():
                    try:
                        while not reader_stop.is_set():
                            r_ok, r_frm = cap.read()
                            if not r_ok or r_frm is None:
                                # A few retries to recover from a transient decode failure.
                                r_frm = None
                                for _ in range(5):
                                    if reader_stop.is_set():
                                        break
                                    rr, rf = cap.read()
                                    if rr and rf is not None:
                                        r_frm = rf
                                        break
                                if r_frm is None:
                                    _put((False, None))
                                    return
                            _put((True, r_frm))
                    except Exception as read_err:
                        logger.warning(f"Video reader worker error for session {session_id}: {read_err}")
                        try:
                            read_queue.put_nowait((False, None))
                        except queue.Full:
                            pass

                reader_thread = threading.Thread(target=_reader_worker, daemon=True, name=f"vid-read-{session_id[:8]}")
                reader_thread.start()

                # Pipelined background MP4 writer + MJPEG streamer so disk/CPU encoding overlaps next GPU inference
                loop = asyncio.get_running_loop()
                io_queue = queue.Queue(maxsize=8)

                def _push_stream_frame(fb: bytes, ws_msg: Optional[Dict[str, Any]] = None):
                    _put_latest(session["queue"], fb)
                    if ws_msg is not None:
                        self._push_ws_payload(session_id, ws_msg)

                def _io_worker():
                    while True:
                        item = io_queue.get()
                        if item is None:
                            break
                        f_i, raw_f, drawn_f, stats_snap = item
                        try:
                            if not self._is_current_run(session_id, run_seq):
                                continue
                            if out_writer is not None and drawn_f is not None:
                                out_writer.write(drawn_f)
                            ok_jpg, buf = cv2.imencode(".jpg", raw_f, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                            if ok_jpg:
                                frame_bytes = buf.tobytes()
                                session["last_frame_bytes"] = frame_bytes
                                if f_i % 30 == 1:
                                    self._save_last_frame(session)
                                ws_msg = None
                                if stats_snap is not None and session.get("ws_subscribers"):
                                    ws_msg = json.dumps({**stats_snap, "frame": _jpeg_data_uri(frame_bytes)}, separators=(",", ":"))
                                if not loop.is_closed():
                                    loop.call_soon_threadsafe(_push_stream_frame, frame_bytes, ws_msg)
                        except Exception as io_err:
                            logger.warning(f"Background frame I/O error on frame {f_i}: {io_err}")

                writer_thread = threading.Thread(target=_io_worker, daemon=True, name=f"vid-io-{session_id[:8]}")
                writer_thread.start()

                while not session["stop_event"].is_set() and self._is_current_run(session_id, run_seq):
                    resume_event = session.get("resume_event")
                    if resume_event is not None and not resume_event.is_set():
                        session["status"] = "paused"
                        session["stats"]["status"] = "paused"
                        paused_at = time.perf_counter()
                        while (
                            not resume_event.is_set()
                            and not session["stop_event"].is_set()
                            and self._is_current_run(session_id, run_seq)
                        ):
                            await asyncio.sleep(0.05)
                        paused_dur = time.perf_counter() - paused_at
                        start_time += paused_dur
                        last_frame_done += paused_dur
                        if session["stop_event"].is_set() or not self._is_current_run(session_id, run_seq):
                            break
                        session["status"] = "processing"
                        session["stats"]["status"] = "processing"

                    ret, frame = await loop.run_in_executor(self._io_executor, read_queue.get)
                    # A Stop -> Start may replace this task while OpenCV was
                    # decoding. Never publish even one old frame/stat update
                    # into the replacement run.
                    if not self._is_current_run(session_id, run_seq):
                        break

                    if not ret or frame is None:
                        # Genuine End of Video
                        logger.info(f"Session {session_id}: reached true EOF at frame {frame_idx} (estimated total: {total_frames})")
                        if frame_idx > 0:
                            session["stats"]["total_frames"] = frame_idx
                        session["status"] = "completed"
                        session["stats"]["status"] = "completed"
                        session["stats"]["progress"] = 100.0
                        break
                    
                    height, width = frame.shape[:2]
                    frame_idx += 1
                    if frame_idx > session["stats"]["total_frames"]:
                        session["stats"]["total_frames"] = frame_idx

                    if frame_idx % 50 == 0:
                        logger.info(
                            f"Session {session_id}: heartbeat -- frame {frame_idx}/{total_frames}"
                        )

                    # Run heavy ML inference (+ optional overlay draw for MP4) in background thread.
                    # TrayCounter tracking is stateful across frames, so fail cleanly rather than
                    # skipping broken frames or fabricating counts.
                    annotated_frame = frame
                    try:
                        pending = loop.run_in_executor(
                            self._ml_executor, analyzer.infer, frame, session["expected_ducks"], out_writer is not None
                        )
                        core = await asyncio.wait_for(
                            pending,
                            timeout=per_frame_timeout_s,
                        )
                        annotated_frame = analyzer.last_annotated if analyzer.last_annotated is not None else frame
                        if not self._is_current_run(session_id, run_seq):
                            break
                    except asyncio.TimeoutError as frame_err:
                        raise RuntimeError(
                            f"Frame {frame_idx} inference timed out after {per_frame_timeout_s}s"
                        ) from frame_err
                    except Exception as frame_err:
                        raise RuntimeError(
                            f"Frame {frame_idx} inference failed [{type(frame_err).__name__}]: {frame_err}"
                        ) from frame_err

                    if not self._is_current_run(session_id, run_seq):
                        break

                    now_t = time.perf_counter()
                    frame_times.append(max(1e-6, now_t - last_frame_done))
                    last_frame_done = now_t
                    tray_fps = float(core.get("fps") or 0.0)
                    rolling_fps = len(frame_times) / sum(frame_times) if frame_times else 0.0
                    fps = tray_fps if tray_fps > 0 else rolling_fps
                    if total_frames > 0 and frame_idx < total_frames:
                        progress = min(99.0, round((frame_idx / total_frames) * 100, 1))
                    elif total_frames > 0 and frame_idx >= total_frames:
                        progress = 99.0
                    else:
                        progress = 0.0

                    prev_stats = session.get("stats") or {}
                    accum_thumbs = dict(prev_stats.get("thumbnails") or {}) if isinstance(prev_stats.get("thumbnails"), dict) else {}
                    delta_thumbs = core.get("thumbnails") or {}
                    if isinstance(delta_thumbs, dict):
                        accum_thumbs.update(delta_thumbs)

                    accum_events = list(prev_stats.get("id_events") or []) if isinstance(prev_stats.get("id_events"), list) else []
                    new_events = core.get("id_events") or []
                    if isinstance(new_events, list) and new_events:
                        seen_ev = {(e.get("frame_index"), e.get("type"), tuple(e.get("ids") or [])) for e in accum_events if isinstance(e, dict)}
                        for ev in new_events:
                            if not isinstance(ev, dict):
                                continue
                            sig = (ev.get("frame_index"), ev.get("type"), tuple(ev.get("ids") or []))
                            if sig not in seen_ev:
                                seen_ev.add(sig)
                                accum_events.append(ev)
                        if len(accum_events) > 100:
                            accum_events = accum_events[-100:]

                    stats_snapshot = {
                        **core,
                        "frames_processed": frame_idx,
                        "progress":         round(progress, 1),
                        "fps":              round(fps, 1),
                        "video_width":      width,
                        "video_height":     height,
                    }
                    session["stats"].update({
                        **stats_snapshot,
                        "thumbnails": accum_thumbs,
                        "id_events": accum_events,
                    })
                    if session.pop("_force_full_ws_sync", False):
                        stats_snapshot["thumbnails"] = accum_thumbs
                        stats_snapshot["id_events"] = accum_events

                    # Enqueue frame + matching stats snapshot together so WS emits 0-lag frame-locked telemetry
                    try:
                        io_queue.put_nowait((frame_idx, frame, annotated_frame, stats_snapshot))
                    except queue.Full:
                        await loop.run_in_executor(
                            self._io_executor,
                            io_queue.put,
                            (frame_idx, frame, annotated_frame, stats_snapshot),
                        )
                    
                    # Yield control back to loop so FastAPI can serve other requests and check for stop signals
                    if session["stop_event"].is_set():
                        break
                    await asyncio.sleep(0)

                if self._is_current_run(session_id, run_seq):
                    # Reached EOF => completed, even if a stop event was set afterwards.
                    if session.get("status") == "completed" or not session["stop_event"].is_set():
                        session["status"] = "completed"
                        session["stats"]["status"] = "completed"
                        session["stats"]["progress"] = 100.0
                        if frame_idx > 0:
                            session["stats"]["total_frames"] = frame_idx
                            session["stats"]["frames_processed"] = frame_idx
                    else:
                        session["status"] = "stopped"
                        session["stats"]["status"] = "stopped"

                # Finalize full-run (non-rolling) application FPS
                final_elapsed = time.perf_counter() - start_time
                if frame_idx > 0 and final_elapsed > 0:
                    session["stats"]["fps"] = round(frame_idx / final_elapsed, 1)

                # Persist the final frame on disk so get_last_frame can serve it even across reloads
                self._save_last_frame(session)

                # Write the final session summary.
                try:
                    with open(results_json_path, "w") as f:
                        json.dump(session["stats"], f, indent=2, default=str)
                except Exception as e:
                    logger.warning(f"Could not write results.json for session {session_id}: {e}")
                    
            except Exception as e:
                logger.error(f"Inference error in session {session_id}: {e}", exc_info=True)
                session["status"] = "error"
                session["stats"]["status"] = "error"
                cause = getattr(e, "__cause__", None)
                if cause and str(cause) not in str(e):
                    session["stats"]["reasons"] = [f"{e} (Root cause: {cause})"]
                else:
                    session["stats"]["reasons"] = [str(e)]
            finally:
                session["is_task_active"] = False
                if reader_stop is not None:
                    reader_stop.set()
                if read_queue is not None:
                    while True:
                        try:
                            read_queue.get_nowait()
                        except queue.Empty:
                            break
                if reader_thread is not None and reader_thread.is_alive():
                    reader_thread.join(timeout=2.0)

                if io_queue is not None:
                    while True:
                        try:
                            io_queue.put(None, timeout=0.5)
                            break
                        except queue.Full:
                            if writer_thread is None or not writer_thread.is_alive():
                                break
                if writer_thread is not None and writer_thread.is_alive():
                    writer_thread.join(timeout=15.0)

                if out_writer:
                    out_writer.release()
                if cap:
                    cap.release()

                # NOTE: Source video files (temp_file_path / inference_video_path)
                # are preserved so the user can pause, stop, and restart inference
                # at any time without receiving "Video file not found".
                # Cleanup is only performed when the session is explicitly cleared.

                # Always clean up queues even if pending deadlocked.
                try:
                    if pending:
                        # Give the previous frame a hard limit to finish before declaring the thread deadlocked
                        await asyncio.wait_for(pending, timeout=2.0)
                except asyncio.TimeoutError:
                    logger.error("FATAL: Previous ML frame is STILL running after timeout! The ML thread is deadlocked.")
                    raise RuntimeError("ML thread deadlocked. Session aborted to prevent application freeze.")
                except Exception:
                    pass
                finally:
                    if self._is_current_run(session_id, run_seq):
                        await self._cleanup_session(session_id)
                    logger.info(f"Finished inference for session {session_id} with status {session['status']}")

    def subscribe_ws(self, session_id: str) -> Optional[asyncio.Queue]:
        session = self.sessions.get(session_id)
        if not session:
            return None
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        session.setdefault("ws_subscribers", set()).add(q)

        # Send initial snapshot (especially if session already completed/stopped before WS connected)
        stats_copy = self._snapshot(session)
        cur_status = stats_copy.get("status") or session.get("status")
        if cur_status in ("completed", "stopped", "error"):
            stats_copy["done"] = True
            q.put_nowait(stats_copy)
            q.put_nowait(None)
        elif stats_copy.get("frames_processed", 0) > 0:
            q.put_nowait(stats_copy)
        return q

    def unsubscribe_ws(self, session_id: str, q: asyncio.Queue):
        session = self.sessions.get(session_id)
        if not session:
            return
        subscribers = session.get("ws_subscribers")
        if subscribers is not None:
            subscribers.discard(q)

    def _push_ws_payload(self, session_id: str, payload: Optional[Any]):
        session = self.sessions.get(session_id)
        if not session:
            return
        for sub_q in list(session.get("ws_subscribers") or ()):
            if sub_q.full():
                session["_force_full_ws_sync"] = True
            _put_latest(sub_q, payload)

    async def _cleanup_session(self, session_id: str):
        session = self.sessions.get(session_id)
        if not session:
            return

        # Emit final status snapshot + termination sentinel to WebSocket subscribers
        final_stats = dict(session.get("stats") or {})
        final_stats["done"] = True
        self._push_ws_payload(session_id, final_stats)
        self._push_ws_payload(session_id, None)

        # Send graceful termination to the stream generator.
        if session.get("queue") is not None:
            _put_latest(session["queue"], None)

# Primary export for video inference
video_inference_service = VideoInferenceService()

# Backward compatibility alias
ml_inference_service = video_inference_service