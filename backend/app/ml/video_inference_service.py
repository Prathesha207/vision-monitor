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

import tempfile
import asyncio
import base64
import os
import queue
import threading
import time
import uuid
from typing import Dict, Any, Optional
import cv2

import concurrent.futures

from app.ml.ml_result_utils import (
    TrayCounter,
    TrayCounterSession,
)
from app.core.logger import setup_logger

logger = setup_logger("video-inference")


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
        for sid, session in self.sessions.items():
            if not session["stop_event"].is_set():
                session["stop_event"].set()

    def create_session(
        self,
        expected_ducks: int = 18,
        original_filename: Optional[str] = None,
        session_id: Optional[str] = None,
        stop_existing: bool = True,
    ) -> str:
        # Preemptively stop any currently running video jobs when starting a new run.
        if stop_existing:
            self.stop_all_sessions()

        session_id = session_id or str(uuid.uuid4())
        self.sessions[session_id] = {
            "status": "queued",
            "queue": asyncio.Queue(maxsize=2),
            "ws_subscribers": set(),
            "expected_ducks": expected_ducks,
            "original_filename": original_filename,
            "temp_files_to_cleanup": [],
            "stats": {
                "session_id": session_id,
                "original_filename": original_filename,
                "status": "queued",
                "frames_processed": 0,
                "total_frames": 0,
                "progress": 0.0,
                "fps": 0.0,
                "ml_fps": 0.0,
                "overall_fps": 0.0,
                "detected_duck_count": 0,
                "expected_duck_count": expected_ducks,
                "other_count": 0,
                "detected_other_toy_count": 0,  # kept as an alias for older frontend code
                "anchor_locked": False,
                "hand_detected": False,
                "missing_ids": [],
                "added_ids": [],
                "excess_ids": [],
                "excess_count": 0,
                "other_ids": [],
                "reasons": [],
                "thumbnails": [],   # accumulates across the whole session (one-shot events)
                "id_events": [],
                "detections": []
            },
            "stop_event": asyncio.Event(),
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
            session["status"] = "stopped"
            session["stats"]["status"] = "stopped"
            last_bytes = session.get("last_frame_bytes")
            session_dir = session.get("session_dir")
            if last_bytes and session_dir and os.path.isdir(session_dir):
                try:
                    with open(os.path.join(session_dir, "last_frame.jpg"), "wb") as f:
                        f.write(last_bytes)
                except Exception as e:
                    logger.warning(f"Could not write last_frame.jpg on stop_session: {e}")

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
        old_queue = session["queue"]
        try:
            if old_queue.full():
                old_queue.get_nowait()
            old_queue.put_nowait(None)  # close old MJPEG consumers
        except (asyncio.QueueEmpty, asyncio.QueueFull):
            pass
        session["queue"] = asyncio.Queue(maxsize=2)
        session["stop_event"] = asyncio.Event()
        session["status"] = "processing"
        self._reset_session_stats(session_id)
        return session["run_seq"]

    def _is_current_run(self, session_id: str, run_seq: int) -> bool:
        session = self.sessions.get(session_id)
        return bool(session and session.get("run_seq") == run_seq)

    def update_expected_ducks(self, session_id: str, count: int):
        session = self.sessions.get(session_id)
        if session:
            session["expected_ducks"] = count
            session["stats"]["expected_duck_count"] = count
            ml_session = session.get("ml_session")
            if ml_session is not None:
                ml_session.update_expected(count)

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
        expected = session.get("expected_ducks", session["stats"].get("expected_duck_count", 18))
        session["stats"].update({
            "status": "processing",
            "frames_processed": 0,
            "total_frames": session["stats"].get("total_frames", 0),
            "progress": 0.0,
            "fps": 0.0,
            "detected_duck_count": 0,
            "expected_duck_count": expected,
            "other_count": 0,
            "detected_other_toy_count": 0,
            "anchor_locked": False,
            "hand_detected": False,
            "missing_ids": [],
            "added_ids": [],
            "excess_ids": [],
            "excess_count": 0,
            "other_ids": [],
            "reasons": [],
            "thumbnails": [],
            "id_events": [],
            "detections": [],
        })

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

        # Always start a run with a clean stats slate -- see _reset_session_stats
        # docstring for why this can't be left to the caller (router).
        # start_run has already reset these fields.  Do not let a superseded
        # task reset statistics belonging to its replacement.
        if not self._is_current_run(session_id, run_seq):
            return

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
                if TrayCounter is None:
                    raise RuntimeError("traycount package is not installed.")

                # Session output directory
                try:
                    from app.core.app_paths import get_ml_output_dir
                    base_output_dir = str(get_ml_output_dir())
                except Exception:
                    base_output_dir = os.path.join(tempfile.gettempdir(), "duck_monitor_output")
                session_dir = os.path.join(base_output_dir, session_id)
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
                video_fps = raw_fps if (raw_fps and 10.0 <= raw_fps <= 120.0) else 30.0

                ml_session = TrayCounterSession(
                    session_id=session_id,
                    expected_duck_count=session["expected_ducks"],
                    fps=video_fps,
                )
                logger.info(f"Resetting TrayCounter for video session {session_id} (fps={video_fps}, expected={session['expected_ducks']})")
                ml_session.reset(fps=video_fps, expected_duck_count=session["expected_ducks"])

                session["ml_session"] = ml_session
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
                ml_frames_counted = 0
                ml_total_time_s = 0.0
                start_time = time.perf_counter()
                pending = None
                per_frame_timeout_s = 20.0

                # Pipelined video prefetch reader: decodes next frames concurrently while GPU runs process_frame()
                reader_stop = threading.Event()
                read_queue = queue.Queue(maxsize=4)

                def _reader_worker():
                    try:
                        while not reader_stop.is_set():
                            r_ok, r_frm = cap.read()
                            if not r_ok or r_frm is None:
                                recovered = None
                                for _ in range(5):
                                    if reader_stop.is_set():
                                        break
                                    rr, rf = cap.read()
                                    if rr and rf is not None:
                                        recovered = rf
                                        break
                                if recovered is not None:
                                    r_frm = recovered
                                    r_ok = True
                                else:
                                    while not reader_stop.is_set():
                                        try:
                                            read_queue.put((False, None), timeout=0.1)
                                            break
                                        except queue.Full:
                                            continue
                                    return
                            while not reader_stop.is_set():
                                try:
                                    read_queue.put((True, r_frm), timeout=0.1)
                                    break
                                except queue.Full:
                                    continue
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
                    try:
                        if session["queue"].full():
                            session["queue"].get_nowait()
                        session["queue"].put_nowait(fb)
                    except Exception:
                        pass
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
                            ok_jpg, buf = cv2.imencode(".jpg", raw_f, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                            if ok_jpg:
                                frame_bytes = buf.tobytes()
                                session["last_frame_bytes"] = frame_bytes
                                if f_i % 30 == 1 and session_dir and os.path.isdir(session_dir):
                                    try:
                                        with open(os.path.join(session_dir, "last_frame.jpg"), "wb") as lf:
                                            lf.write(frame_bytes)
                                    except Exception:
                                        pass
                                ws_msg = None
                                if stats_snap is not None and session.get("ws_subscribers"):
                                    frame_b64 = "data:image/jpeg;base64," + base64.b64encode(frame_bytes).decode("ascii")
                                    ws_msg = {**stats_snap, "frame": frame_b64}
                                if not loop.is_closed():
                                    loop.call_soon_threadsafe(_push_stream_frame, frame_bytes, ws_msg)
                        except Exception as io_err:
                            logger.warning(f"Background frame I/O error on frame {f_i}: {io_err}")

                writer_thread = threading.Thread(target=_io_worker, daemon=True, name=f"vid-io-{session_id[:8]}")
                writer_thread.start()

                while not session["stop_event"].is_set() and self._is_current_run(session_id, run_seq):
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
                            f"Session {session_id}: heartbeat -- frame {frame_idx}/{total_frames} "
                            f"({round(time.perf_counter() - start_time, 1)}s elapsed)"
                        )

                    # Run heavy ML inference (+ optional overlay draw for MP4) in background thread.
                    # TrayCounter tracking is stateful across frames, so fail cleanly rather than
                    # skipping broken frames or fabricating counts.
                    annotated_frame = frame
                    try:
                        pending = loop.run_in_executor(
                            self._ml_executor, ml_session.infer_frame, frame, frame_idx, out_writer is not None
                        )
                        core, drawn_out, ml_frame_s = await asyncio.wait_for(
                            pending,
                            timeout=per_frame_timeout_s,
                        )
                        if ml_frame_s > 0:
                            ml_frames_counted += 1
                            ml_total_time_s += ml_frame_s
                        if drawn_out is not None:
                            annotated_frame = drawn_out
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

                    elapsed = time.perf_counter() - start_time
                    fps = frame_idx / elapsed if elapsed > 0 else 0
                    if total_frames > 0 and frame_idx < total_frames:
                        progress = min(99.0, round((frame_idx / total_frames) * 100, 1))
                    elif total_frames > 0 and frame_idx >= total_frames:
                        progress = 99.0
                    else:
                        progress = 0.0

                    ml_fps = round(ml_frames_counted / ml_total_time_s, 1) if ml_total_time_s > 0 else 0.0

                    thumbs_copy = [dict(t) for t in ml_session.thumbnails]
                    stats_snapshot = {
                        **core,
                        "frames_processed": frame_idx,
                        "progress":         round(progress, 1),
                        "fps":              round(fps, 1),
                        "ml_fps":           ml_fps,
                        "overall_fps":      round(fps, 1),
                        "thumbnails":       thumbs_copy,
                        "video_width":      width,
                        "video_height":     height,
                    }
                    session["stats"].update(stats_snapshot)
                    ws_snapshot = dict(stats_snapshot)

                    # Enqueue frame + matching stats snapshot together so WS emits 0-lag frame-locked telemetry
                    try:
                        io_queue.put_nowait((frame_idx, frame, annotated_frame, ws_snapshot))
                    except queue.Full:
                        await loop.run_in_executor(
                            self._io_executor,
                            io_queue.put,
                            (frame_idx, frame, annotated_frame, ws_snapshot),
                        )
                    
                    # Yield control back to loop so FastAPI can serve other requests and check for stop signals
                    if session["stop_event"].is_set():
                        break
                    await asyncio.sleep(0)

                if session.get("status") == "completed" and self._is_current_run(session_id, run_seq):
                    # True EOF was reached; maintain completed status even if a stop event was set afterwards
                    session["stats"]["status"] = "completed"
                    session["stats"]["progress"] = 100.0
                    if frame_idx > 0:
                        session["stats"]["total_frames"] = frame_idx
                        session["stats"]["frames_processed"] = frame_idx
                elif session["stop_event"].is_set() and self._is_current_run(session_id, run_seq):
                    session["status"] = "stopped"
                    session["stats"]["status"] = "stopped"
                elif self._is_current_run(session_id, run_seq):
                    session["status"] = "completed"
                    session["stats"]["status"] = "completed"
                    session["stats"]["progress"] = 100.0
                    if frame_idx > 0:
                        session["stats"]["total_frames"] = frame_idx
                        session["stats"]["frames_processed"] = frame_idx

                # Finalize full-run (non-rolling) overall application FPS and ML FPS
                final_elapsed = time.perf_counter() - start_time
                if frame_idx > 0 and final_elapsed > 0:
                    final_overall_fps = round(frame_idx / final_elapsed, 1)
                    session["stats"]["fps"] = final_overall_fps
                    session["stats"]["overall_fps"] = final_overall_fps
                if ml_frames_counted > 0 and ml_total_time_s > 0:
                    session["stats"]["ml_fps"] = round(ml_frames_counted / ml_total_time_s, 1)

                # Persist the final frame on disk so get_last_frame can serve it even across reloads
                last_bytes = session.get("last_frame_bytes")
                if last_bytes and session_dir and os.path.isdir(session_dir):
                    try:
                        with open(os.path.join(session_dir, "last_frame.jpg"), "wb") as f:
                            f.write(last_bytes)
                    except Exception as e:
                        logger.warning(f"Could not persist last_frame.jpg for session {session_id}: {e}")

                # analyzer.py does not write results.json itself -- that path
                # was being set on session_cfg but nothing ever wrote to it.
                # Write the final session summary here instead.
                try:
                    import json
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

                # Release per-session engine references while keeping model weights in GPU for next session
                session["ml_session"] = None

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

        # ── End of async with self._gpu_lock ──
        # Offload archiving to background I/O executor OUTSIDE of _gpu_lock,
        # and ONLY when inference genuinely finished/completed (never stall a restart on stop/pause).
        if session.get("status") == "completed":
            self._archive_completed_session(
                session_id=session_id,
                session_dir=session_dir,
                output_path=output_path,
                video_filename=video_filename,
                results_json_path=results_json_path,
            )

    def _archive_completed_session(
        self,
        session_id: str,
        session_dir: str,
        output_path: str,
        video_filename: str,
        results_json_path: str,
    ):
        """Asynchronously archives final video and artifacts in the background
        without blocking the GPU lock or delaying new inference runs."""
        def _do_archive():
            try:
                import shutil
                from app.core.app_paths import get_ml_output_dir

                archive_dir = os.path.join(str(get_ml_output_dir()), session_id)
                os.makedirs(archive_dir, exist_ok=True)

                if os.path.abspath(session_dir) != os.path.abspath(archive_dir):
                    if output_path and os.path.exists(output_path):
                        dest_video = os.path.join(archive_dir, video_filename)
                        shutil.copy2(output_path, dest_video)
                        session = self.sessions.get(session_id)
                        if session and "stats" in session:
                            session["stats"]["output_file"] = dest_video
                        logger.info(f"[ARCHIVE] Saved annotated video copy to Desktop: {dest_video}")

                    if results_json_path and os.path.exists(results_json_path):
                        shutil.copy2(results_json_path, archive_dir)

                    last_frame_file = os.path.join(session_dir, "last_frame.jpg")
                    if os.path.exists(last_frame_file):
                        shutil.copy2(last_frame_file, archive_dir)
                else:
                    session = self.sessions.get(session_id)
                    if session and "stats" in session:
                        session["stats"]["output_file"] = output_path
                    logger.info(f"[ARCHIVE] Video and artifacts saved directly on Desktop: {session_dir}")

                session = self.sessions.get(session_id)
                if session and "stats" in session:
                    session["stats"]["archived_results_dir"] = archive_dir
                logger.info(f"[ARCHIVE] Successfully finalized inference results in: {archive_dir}")
            except Exception as arch_err:
                logger.warning(f"[ARCHIVE] Could not finalize inference results to Desktop: {arch_err}")

        self._io_executor.submit(_do_archive)

    def subscribe_ws(self, session_id: str) -> Optional[asyncio.Queue]:
        session = self.sessions.get(session_id)
        if not session:
            return None
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        session.setdefault("ws_subscribers", set()).add(q)

        # Send initial snapshot (especially if session already completed/stopped before WS connected)
        stats_copy = dict(session.get("stats") or {})
        last_bytes = session.get("last_frame_bytes")
        if last_bytes:
            stats_copy["frame"] = "data:image/jpeg;base64," + base64.b64encode(last_bytes).decode("ascii")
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

    def _push_ws_payload(self, session_id: str, payload: Optional[Dict[str, Any]]):
        session = self.sessions.get(session_id)
        if not session:
            return
        for sub_q in list(session.get("ws_subscribers") or ()):
            try:
                if sub_q.full():
                    try:
                        sub_q.get_nowait()
                    except (asyncio.QueueEmpty, ValueError):
                        pass
                sub_q.put_nowait(payload)
            except Exception:
                pass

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
        # Drain a slot if full to make room, then always put None sentinel in sequence.
        try:
            q = session.get("queue")
            if q is not None:
                if q.full():
                    try:
                        q.get_nowait()
                    except (asyncio.QueueEmpty, ValueError):
                        pass
                q.put_nowait(None)
        except Exception:
            pass

# Primary export for video inference
video_inference_service = VideoInferenceService()

# Backward compatibility alias
ml_inference_service = video_inference_service