import asyncio
import json
import logging
import os
import subprocess
import tempfile
import time
from typing import Optional

import cv2
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse, Response
from pydantic import BaseModel

from app.ml.video_inference_service import video_inference_service, ml_inference_service
from app.services.realtime_log_service import realtime_log_service

logger = logging.getLogger("video-router")
router = APIRouter()


def _get_base_output_dir() -> str:
    try:
        from app.core.app_paths import get_ml_output_dir
        return str(get_ml_output_dir())
    except Exception:
        return os.path.join(tempfile.gettempdir(), "duck_monitor_output")


def _probe_video_preview(video_path: str, seek_last: bool = False):
    """Return (readable, total_frames, width, height, jpeg_bytes) for a video file."""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return False, 0, 0, 0, None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if seek_last and total > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 2))
        ret, frame = cap.read()
        if seek_last and (not ret or frame is None):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            jpeg_bytes = buf.tobytes() if ok else None
            return True, total, int(frame.shape[1]), int(frame.shape[0]), jpeg_bytes
    except Exception as e:
        logger.warning(f"OpenCV probe failed for {video_path}: {e}")
    return False, 0, 0, 0, None


def _get_registry_path() -> str:
    base_output_dir = _get_base_output_dir()
    os.makedirs(base_output_dir, exist_ok=True)
    return os.path.join(base_output_dir, "sessions_registry.json")


def _build_session_dir(video_name: Optional[str], session_id: str) -> str:
    try:
        from app.core.app_paths import build_inference_session_dir
        return str(build_inference_session_dir(video_name, session_id))
    except Exception:
        d = os.path.join(_get_base_output_dir(), session_id)
        os.makedirs(d, exist_ok=True)
        return d


def _resolve_session_dir(session_id: str) -> str:
    sess = ml_inference_service.sessions.get(session_id)
    if sess and sess.get("session_dir") and os.path.isdir(sess["session_dir"]):
        return sess["session_dir"]

    try:
        reg_file = _get_registry_path()
        if os.path.exists(reg_file):
            with open(reg_file, "r") as rf:
                reg = json.load(rf)
            reg_dir = (reg.get(session_id) or {}).get("session_dir")
            if reg_dir and os.path.isdir(reg_dir):
                return reg_dir
    except Exception:
        pass

    try:
        from app.core.app_paths import get_desktop_dir, get_inference_results_base_dir
        bases = (
            get_inference_results_base_dir(),
            get_desktop_dir() / "duck_inference_results",
            get_desktop_dir() / "inference_results",
        )
        for archive_base in bases:
            if not archive_base.exists():
                continue
            for date_folder in sorted(archive_base.iterdir(), reverse=True):
                if not date_folder.is_dir():
                    continue
                direct = date_folder / session_id
                if direct.is_dir():
                    return str(direct)
                for cand in date_folder.iterdir():
                    if not cand.is_dir():
                        continue
                    meta_p = cand / "session_meta.json"
                    if meta_p.is_file():
                        try:
                            with open(meta_p, "r") as mf:
                                if json.load(mf).get("session_id") == session_id:
                                    return str(cand)
                        except Exception:
                            pass
    except Exception:
        pass

    return os.path.join(_get_base_output_dir(), session_id)

def _save_session_meta(
    session_id: str,
    session_dir: str,
    video_file: str,
    original_filename: str,
    expected_ducks: int,
    browser_video_path: Optional[str] = None,
    raw_save_path: Optional[str] = None
):
    meta = {
        "session_id": session_id,
        "session_dir": session_dir,
        "video_file": video_file,
        "inference_video_path": video_file,
        "browser_video_path": browser_video_path or video_file,
        "raw_save_path": raw_save_path or video_file,
        "original_filename": original_filename,
        "expected_duck_count": expected_ducks,
        "updated_at": time.time(),
    }
    try:
        os.makedirs(session_dir, exist_ok=True)
        with open(os.path.join(session_dir, "session_meta.json"), "w") as mf:
            json.dump(meta, mf, indent=2)
    except Exception as e:
        logger.warning(f"Could not save session_meta.json for {session_id}: {e}")

    try:
        reg_file = _get_registry_path()
        registry = {}
        if os.path.exists(reg_file):
            try:
                with open(reg_file, "r") as rf:
                    registry = json.load(rf)
            except Exception:
                registry = {}
        registry[session_id] = meta
        with open(reg_file, "w") as rf:
            json.dump(registry, rf, indent=2)
    except Exception as e:
        logger.warning(f"Could not update sessions_registry.json for {session_id}: {e}")

@router.post("/upload")
async def upload_video(
    file: Optional[UploadFile] = File(None),
    file_path: Optional[str] = Form(None),
    expected_ducks: Optional[int] = Form(None),
    is_camera_recording: bool = Form(False),
    fps: Optional[int] = Form(None),
):
    try:
        video_name = file.filename if file else (os.path.basename(file_path) if file_path else "video.mp4")
        is_camera_rec = is_camera_recording or bool(video_name and video_name.startswith("recorded_camera"))
        if is_camera_rec:
            from app.services.oak_camera_service import oak_camera_service
            if oak_camera_service._inference_thread and oak_camera_service._inference_thread.is_alive():
                try:
                    await asyncio.to_thread(oak_camera_service.stop_inference)
                except Exception as e:
                    logger.warning(f"Failed to auto-stop camera inference on recording upload: {e}")

        # Determine target framerate from parameter or filename
        target_fps = fps
        if not target_fps and video_name:
            import re
            m = re.search(r"_(\d+)fps", video_name)
            if m:
                try:
                    target_fps = int(m.group(1))
                except Exception:
                    pass
        if not target_fps or target_fps <= 0:
            target_fps = 30

        session_id = ml_inference_service.create_session(expected_ducks, original_filename=video_name)

        # Save uploaded video into neat <base>/<YYYY-MM-DD>/<video_name>_<HH-MM-SS>/
        session_dir = _build_session_dir(video_name, session_id)
        if session_id in ml_inference_service.sessions:
            ml_inference_service.sessions[session_id]["session_dir"] = session_dir
        
        ext = os.path.splitext(video_name)[1] or ".mp4"
        is_direct_local = bool(file_path and os.path.exists(file_path) and os.path.isfile(file_path) and not is_camera_rec)

        if is_camera_rec:
            from datetime import datetime
            today = datetime.now().strftime("%Y-%m-%d")
            from app.core.app_paths import get_recordings_dir
            rec_dir = get_recordings_dir() / today
            rec_dir.mkdir(parents=True, exist_ok=True)
            raw_save_path = str(rec_dir / video_name)
            browser_video_path = raw_save_path
        elif is_direct_local:
            # DIRECT READING: When running in Desktop EXE / Electron, read directly from the user's hard drive!
            raw_save_path = os.path.abspath(file_path)
            # Ensure browser_video_path is unique in tempdir so transcoding (if needed) never attempts in-place edit
            browser_video_path = os.path.join(tempfile.gettempdir(), f"vision_transcode_{session_id}.mp4")
            logger.info(f"[DESKTOP EXE] Direct reading video from disk: {raw_save_path}")
        else:
            # Web browser fallback: save uploaded video in system tempdir, auto-cleaned after inference
            raw_save_path = os.path.join(tempfile.gettempdir(), f"vision_upload_{session_id}{ext}")
            browser_video_path = os.path.join(tempfile.gettempdir(), f"vision_transcode_{session_id}.mp4")
        
        if not is_direct_local:
            if not file:
                return JSONResponse(status_code=400, content={"message": "No file uploaded or file path not found on disk."})
            try:
                content = await file.read()
                if len(content) < 5000:
                    logger.warning(f"[UPLOAD] Video file {video_name} is too small ({len(content)} bytes)")
                    return JSONResponse(
                        status_code=400,
                        content={"message": "Recorded video is empty or too short. Please record for at least 2-3 seconds."}
                    )
                with open(raw_save_path, "wb") as f:
                    f.write(content)
                if is_camera_rec:
                    logger.info(f"[RECORD] Saved recorded camera video directly to Desktop: {raw_save_path}")
            except Exception as e:
                logger.error(f"Error saving uploaded file: {e}")
                return JSONResponse(status_code=500, content={"message": "Failed to save uploaded video."})

        # 1. First probe if OpenCV can directly read the raw uploaded video (instantaneous, <0.02s)
        can_read_directly = False
        frame0_bytes = None
        frame_width = None
        frame_height = None
        is_webm = raw_save_path.lower().endswith(".webm")

        if not is_webm:
            readable, total_cnt, w, h, preview_bytes = _probe_video_preview(raw_save_path)
            if readable and total_cnt > 0:
                can_read_directly = True
                frame_width, frame_height, frame0_bytes = w, h, preview_bytes
                logger.info(f"[UPLOAD] OpenCV directly read video ({frame_width}x{frame_height}, {total_cnt} frames), skipping heavy transcode.")

        effective_inference_path = raw_save_path
        if can_read_directly:
            browser_video_path = raw_save_path
        elif is_direct_local and file:
            # Fallback for OneDrive cloud-only files, synced folders, or files with exclusive locks:
            # save the uploaded browser stream (which was hydrated during upload) to local system tempdir
            try:
                temp_upload_path = os.path.join(tempfile.gettempdir(), f"vision_upload_{session_id}{ext}")
                content = await file.read()
                if len(content) >= 5000:
                    with open(temp_upload_path, "wb") as f:
                        f.write(content)
                    raw_save_path = temp_upload_path
                    effective_inference_path = raw_save_path
                    logger.info(f"[DESKTOP ONEDRIVE FALLBACK] Saved uploaded stream to local temp: {raw_save_path}")
                    readable, total_cnt, w, h, preview_bytes = _probe_video_preview(raw_save_path)
                    if readable and total_cnt > 0:
                        can_read_directly = True
                        frame_width, frame_height, frame0_bytes = w, h, preview_bytes
                        browser_video_path = raw_save_path
                        logger.info("[DESKTOP ONEDRIVE FALLBACK] Local temp copy verified readable by OpenCV.")
            except Exception as fe:
                logger.warning(f"Fallback write of uploaded file failed: {fe}")

        # 2. Only if OpenCV CANNOT open the raw file directly or for camera recordings, fall back to ffmpeg transcode
        if not can_read_directly:
            try:
                import imageio_ffmpeg
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                if ffmpeg_exe and not os.path.exists(ffmpeg_exe):
                    logger.warning(f"ffmpeg_exe path {ffmpeg_exe} does not exist. Falling back to raw video.")
                    ffmpeg_exe = None
            except Exception as e:
                logger.warning(f"Could not locate ffmpeg: {e}")
                ffmpeg_exe = None

            if ffmpeg_exe:
                def run_transcode():
                    return subprocess.run(
                        [
                            ffmpeg_exe, "-y", "-i", raw_save_path,
                            "-vf", f"fps={target_fps}",
                            "-r", str(target_fps),
                            "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.0",
                            "-preset", "ultrafast",
                            "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-movflags", "+faststart",
                            browser_video_path,
                        ],
                        capture_output=True, text=True, timeout=180,
                    )

                try:
                    loop = asyncio.get_running_loop()
                    result = await loop.run_in_executor(None, run_transcode)
                    if result.returncode == 0 and os.path.exists(browser_video_path) and os.path.getsize(browser_video_path) > 1000:
                        effective_inference_path = browser_video_path
                        readable, _, w, h, preview_bytes = _probe_video_preview(browser_video_path)
                        if readable:
                            frame_width, frame_height, frame0_bytes = w, h, preview_bytes
                        logger.info(f"[UPLOAD] Transcoded fallback cleanly to H.264 MP4: {browser_video_path}")
                    else:
                        logger.warning(f"ffmpeg transcode failed; using raw upload: {result.stderr}")
                except Exception as e:
                    logger.warning(f"ffmpeg execution failed; using raw upload: {e}")

        # Save path in session state so it's ready to start when user commands
        session = ml_inference_service.sessions.get(session_id)
        if session:
            session["session_dir"] = session_dir
            session["inference_video_path"] = effective_inference_path
            session["browser_video_path"] = browser_video_path
            if not is_camera_rec and (not is_direct_local or raw_save_path.startswith(tempfile.gettempdir())):
                temp_files = [raw_save_path]
                if effective_inference_path != raw_save_path and effective_inference_path.startswith(tempfile.gettempdir()):
                    temp_files.append(effective_inference_path)
                session["temp_files_to_cleanup"] = temp_files
            session["status"] = "ready"
            session["stats"]["status"] = "ready"
            if frame0_bytes:
                session["last_frame_bytes"] = frame0_bytes
                try:
                    with open(os.path.join(session_dir, "last_frame.jpg"), "wb") as f:
                        f.write(frame0_bytes)
                except Exception:
                    pass
            if frame_width and frame_height:
                session["stats"]["video_width"] = frame_width
                session["stats"]["video_height"] = frame_height

        # Persist session metadata into session_dir and global registry
        _save_session_meta(
            session_id=session_id,
            session_dir=session_dir,
            video_file=effective_inference_path,
            original_filename=video_name,
            expected_ducks=expected_ducks,
            browser_video_path=browser_video_path,
            raw_save_path=raw_save_path,
        )
        
        return {
            "session_id": session_id,
            "status": "ready",
            "is_camera_recording": is_camera_rec,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/upload: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Video upload failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to process video upload: {e}")

@router.get("/raw/{session_id}")
async def get_raw_video(session_id: str):
    try:
        session = await _ensure_session_exists(session_id)
        if not session:
            return JSONResponse(status_code=404, content={"message": "Session not found."})
        video_save_path = session.get("browser_video_path") or session.get("inference_video_path")
        if not video_save_path or not os.path.exists(video_save_path):
            return JSONResponse(status_code=404, content={"message": "Raw video file not found."})
        return FileResponse(video_save_path, media_type="video/mp4")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] GET /video/raw/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Get raw video failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to get raw video: {e}")

async def _ensure_session_exists(session_id: str):
    if not session_id or str(session_id).strip() in ("", "undefined", "null"):
        return None

    session = ml_inference_service.sessions.get(session_id)
    if session:
        v_path = session.get("inference_video_path")
        if v_path and os.path.exists(v_path):
            return session

    session_dir = _resolve_session_dir(session_id)

    video_file = None
    orig_fn = "video.mp4"
    expected_ducks = None
    browser_video_path = None

    # 1. Check session_meta.json in session_dir
    meta_path = os.path.join(session_dir, "session_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as mf:
                meta = json.load(mf)
                cand_v = meta.get("video_file") or meta.get("inference_video_path") or meta.get("raw_save_path")
                if cand_v and os.path.exists(cand_v):
                    video_file = cand_v
                orig_fn = meta.get("original_filename") or orig_fn
                expected_ducks = int(meta.get("expected_duck_count") or expected_ducks)
                browser_video_path = meta.get("browser_video_path")
        except Exception as e:
            logger.warning(f"Error reading session_meta.json for {session_id}: {e}")

    # 2. Check central sessions_registry.json
    if not video_file or not os.path.exists(video_file):
        try:
            reg_file = _get_registry_path()
            if os.path.exists(reg_file):
                with open(reg_file, "r") as rf:
                    registry = json.load(rf)
                    if session_id in registry:
                        reg_meta = registry[session_id]
                        cand_v = reg_meta.get("video_file") or reg_meta.get("inference_video_path") or reg_meta.get("raw_save_path")
                        if cand_v and os.path.exists(cand_v):
                            video_file = cand_v
                        orig_fn = reg_meta.get("original_filename") or orig_fn
                        expected_ducks = int(reg_meta.get("expected_duck_count") or expected_ducks)
                        browser_video_path = reg_meta.get("browser_video_path")
        except Exception as e:
            logger.warning(f"Error reading sessions_registry.json for {session_id}: {e}")

    # 3. Check temp directory for uploaded or transcoded video matching session_id
    if not video_file or not os.path.exists(video_file):
        temp_dir = tempfile.gettempdir()
        temp_candidates = []
        try:
            for fn in os.listdir(temp_dir):
                if session_id in fn and fn.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")):
                    full_p = os.path.join(temp_dir, fn)
                    if os.path.isfile(full_p) and os.path.getsize(full_p) > 1000:
                        temp_candidates.append(full_p)
        except Exception:
            pass
        if temp_candidates:
            temp_candidates.sort(key=lambda p: 0 if "transcode" in p else 1)
            video_file = temp_candidates[0]

    # 4. Check candidate video files inside session_dir
    if (not video_file or not os.path.exists(video_file)) and os.path.isdir(session_dir):
        dir_candidates = []
        for f in os.listdir(session_dir):
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")):
                full_p = os.path.join(session_dir, f)
                if os.path.isfile(full_p) and os.path.getsize(full_p) > 1000:
                    dir_candidates.append(full_p)
        if dir_candidates:
            dir_candidates.sort(key=lambda p: 1 if os.path.basename(p).lower().startswith("annotated_") else 0)
            video_file = dir_candidates[0]

    # 5. Check configured / Desktop recordings for camera recordings
    if not video_file or not os.path.exists(video_file):
        try:
            from app.core.app_paths import get_recordings_dir, get_desktop_dir
            for rec_base in (get_recordings_dir(), get_desktop_dir() / "duck_recordings", get_desktop_dir() / "recordings"):
                if rec_base.exists():
                    for date_folder in sorted(rec_base.iterdir(), reverse=True):
                        if date_folder.is_dir():
                            for rec_file in sorted(date_folder.iterdir(), reverse=True):
                                if rec_file.is_file() and session_id in rec_file.name:
                                    video_file = str(rec_file)
                                    break
                        if video_file:
                            break
                if video_file:
                    break
        except Exception:
            pass

    # 6. Check results.json in session_dir
    results_file = os.path.join(session_dir, "results.json")
    if os.path.exists(results_file):
        try:
            with open(results_file, "r") as rf:
                old_stats = json.load(rf)
                orig_fn = old_stats.get("original_filename") or orig_fn
                expected_ducks = int(old_stats.get("expected_duck_count", expected_ducks))
                out_f = old_stats.get("output_file")
                if (not video_file or not os.path.exists(video_file)) and out_f and os.path.exists(out_f):
                    video_file = out_f
        except Exception:
            pass

    # Resurrect session if valid video file found
    if video_file and os.path.exists(video_file):
        if not browser_video_path or not os.path.exists(browser_video_path):
            browser_video_path = video_file

        ml_inference_service.create_session(
            expected_ducks=expected_ducks,
            original_filename=orig_fn,
            session_id=session_id,
            stop_existing=False,
        )
        session = ml_inference_service.sessions.get(session_id)
        if session:
            session["session_dir"] = session_dir
            session["video_path"] = video_file
            session["inference_video_path"] = video_file
            session["browser_video_path"] = browser_video_path
            session["temp_file"] = video_file
            session["status"] = "ready"
            session["stats"]["status"] = "ready"
            session["stats"]["expected_duck_count"] = expected_ducks
            session["stats"]["original_filename"] = orig_fn

            last_frame_path = os.path.join(session_dir, "last_frame.jpg")
            if os.path.exists(last_frame_path):
                try:
                    with open(last_frame_path, "rb") as lf:
                        session["last_frame_bytes"] = lf.read()
                except Exception:
                    pass
            logger.info(f"Restored session {session_id} from disk: {video_file}")
            return session

    logger.warning(f"Could not restore session {session_id}: no valid video file found.")
    return None

@router.post("/start/{session_id}")
async def start_video_inference(session_id: str):
    try:
        session = await _ensure_session_exists(session_id)
        if not session:
            return JSONResponse(status_code=404, content={"message": "Session not found."})
        
        # Ensure any active camera inference is cleanly stopped before starting a video run
        from app.services.oak_camera_service import oak_camera_service
        if oak_camera_service._inference_thread and oak_camera_service._inference_thread.is_alive():
            try:
                await asyncio.to_thread(oak_camera_service.stop_inference)
            except Exception as e:
                logger.warning(f"Auto-stopping camera inference before starting video run: {e}")

        # If an active background task is currently running, await stopping it so _gpu_lock is released
        if session.get("is_task_active", False):
            await ml_inference_service.stop_session(session_id, timeout=2.5)
            # Wait up to 3s for the old task to fully exit and release _gpu_lock
            import time as _time
            _deadline = _time.time() + 3.0
            while session.get("is_task_active", False) and _time.time() < _deadline:
                await asyncio.sleep(0.05)

        video_save_path = session.get("inference_video_path")
        if not video_save_path or not os.path.exists(video_save_path):
            return JSONResponse(status_code=400, content={"message": "Video file not found for session."})
        
        # Always create a new run. A Stop request is asynchronous, so checking
        # only `status != processing` used to let a quick Stop -> Start silently
        # keep the old run alive. start_run invalidates that old task and clears
        # its queued MJPEG frames before the new task begins.
        run_seq = ml_inference_service.start_run(session_id)
        
        # Explicitly create the task and store it so stop_session can await its termination
        task = asyncio.create_task(
            ml_inference_service.process_video_task(
                session_id,
                video_save_path,
                session.get("original_filename"),
                run_seq,
            )
        )
        session["task"] = task
            
        return {"status": "started", "session_id": session_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/start/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Start video inference failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to start video inference: {e}")

@router.get("/stream/{session_id}")
async def stream_video(session_id: str):
    try:
        await _ensure_session_exists(session_id)
        status = ml_inference_service.get_status(session_id)
        if not status:
            return JSONResponse(status_code=404, content={"message": "Session not found."})

        return StreamingResponse(
            ml_inference_service.get_stream_generator(session_id),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
                "Connection": "close",
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] GET /video/stream/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Video streaming failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to stream video: {e}")

@router.get("/status/{session_id}")
async def get_status(session_id: str):
    try:
        await _ensure_session_exists(session_id)
        status = ml_inference_service.get_status(session_id)
        if not status:
            return JSONResponse(status_code=404, content={"message": "Session not found."})
        return status
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] GET /video/status/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Get video status failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to get video status: {e}")

@router.post("/stop/{session_id}")
async def stop_video(session_id: str):
    try:
        await _ensure_session_exists(session_id)
        status = ml_inference_service.get_status(session_id)
        if not status:
            return JSONResponse(status_code=404, content={"message": "Session not found."})
        
        # BUGFIX: bound the wait so a wedged task can't hang this request
        # (see stop_session() docstring in video_inference_service.py).
        await ml_inference_service.stop_session(session_id, timeout=3.0)
        return {"message": "Stop signal sent."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/stop/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Stop video inference failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to stop video inference: {e}")


@router.post("/pause/{session_id}")
async def pause_video_inference(session_id: str):
    try:
        session = await _ensure_session_exists(session_id)
        if not session:
            return JSONResponse(status_code=404, content={"message": "Session not found."})
        if not ml_inference_service.pause_session(session_id):
            return JSONResponse(status_code=409, content={"message": "Video inference is not currently active."})
        return {"status": "paused", "session_id": session_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/pause/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Pause video inference failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to pause video inference: {e}")


@router.post("/resume/{session_id}")
async def resume_video_inference(session_id: str):
    try:
        session = await _ensure_session_exists(session_id)
        if not session:
            return JSONResponse(status_code=404, content={"message": "Session not found."})
        if not ml_inference_service.resume_session(session_id):
            return JSONResponse(status_code=409, content={"message": "Video inference is not currently active."})
        return {"status": "resumed", "session_id": session_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/resume/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Resume video inference failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to resume video inference: {e}")

async def _clear_or_reset_video_session(session_id: str, status_label: str):
    session = await _ensure_session_exists(session_id)
    if session:
        await ml_inference_service.stop_session(session_id, timeout=3.0)
        ml_inference_service.clear_session_files(session_id)
        ml_inference_service.sessions.pop(session_id, None)
    return {"status": status_label, "session_id": session_id}


@router.post("/clear/{session_id}")
async def clear_video_session(session_id: str):
    try:
        return await _clear_or_reset_video_session(session_id, "cleared")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/clear/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Clear video session failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to clear video session: {e}")


@router.post("/reset/{session_id}")
async def reset_video_session(session_id: str):
    try:
        return await _clear_or_reset_video_session(session_id, "reset")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/reset/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Reset video session failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to reset video session: {e}")

@router.get("/last_frame/{session_id}")
async def get_last_frame(session_id: str):
    try:
        session = await _ensure_session_exists(session_id)
        frame_bytes = session.get("last_frame_bytes") if session else None
        
        if not frame_bytes:
            session_dir = os.path.join(_get_base_output_dir(), session_id)
            
            # 1. Check last_frame.jpg
            last_frame_file = os.path.join(session_dir, "last_frame.jpg")
            if os.path.exists(last_frame_file) and os.path.getsize(last_frame_file) > 0:
                try:
                    with open(last_frame_file, "rb") as f:
                        frame_bytes = f.read()
                except Exception:
                    pass

            # 2. Check anomaly_frames
            if not frame_bytes:
                anomaly_dir = os.path.join(session_dir, "anomaly_frames")
                if os.path.exists(anomaly_dir):
                    afiles = sorted(os.listdir(anomaly_dir))
                    if afiles:
                        try:
                            with open(os.path.join(anomaly_dir, afiles[-1]), "rb") as f:
                                frame_bytes = f.read()
                        except Exception:
                            pass

            # 3. Check raw_frames
            if not frame_bytes:
                raw_frames_dir = os.path.join(session_dir, "raw_frames")
                if os.path.exists(raw_frames_dir):
                    frames = sorted(os.listdir(raw_frames_dir))
                    if frames:
                        try:
                            with open(os.path.join(raw_frames_dir, frames[-1]), "rb") as f:
                                frame_bytes = f.read()
                        except Exception:
                            pass

            # 4. Check video files on disk or in Desktop archive
            if not frame_bytes:
                potential_videos = []
                if session:
                    for k in ("inference_video_path", "browser_video_path"):
                        p = session.get(k)
                        if p and os.path.exists(p):
                            potential_videos.append(p)
                session_dir = _resolve_session_dir(session_id)
                if os.path.exists(session_dir):
                    for f in os.listdir(session_dir):
                        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
                            potential_videos.append(os.path.join(session_dir, f))

                for video_path in potential_videos:
                    readable, _, _, _, preview_bytes = _probe_video_preview(video_path, seek_last=True)
                    if readable and preview_bytes:
                        frame_bytes = preview_bytes
                        if session:
                            session["last_frame_bytes"] = frame_bytes
                        break

        if not frame_bytes:
            return JSONResponse(status_code=404, content={"message": "No frame available."})
        return Response(
            content=frame_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] GET /video/last_frame/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Get last frame failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to get last frame: {e}")


class ExpectedCountUpdate(BaseModel):
    count: int

@router.post("/update_expected/{session_id}")
async def update_expected(session_id: str, payload: ExpectedCountUpdate):
    try:
        session = await _ensure_session_exists(session_id)
        if not session:
            return JSONResponse(status_code=404, content={"message": "Session not found."})
        
        ml_inference_service.update_expected_ducks(session_id, payload.count)
        return {"message": "Expected duck count updated."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/update_expected/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Update expected count failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to update expected count: {e}")


class StartPathInferenceRequest(BaseModel):
    video_path: str
    expected_ducks: Optional[int] = None

@router.post("/inference/path")
async def start_path_inference(data: StartPathInferenceRequest):
    try:
        video_path = os.path.abspath(data.video_path.strip('"').strip("'"))
        if not os.path.exists(video_path) or not os.path.isfile(video_path):
            return JSONResponse(status_code=400, content={"message": f"File does not exist: {video_path}"})
        
        ext = os.path.splitext(video_path)[1].lower()
        valid_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
        if ext not in valid_exts:
            return JSONResponse(status_code=400, content={"message": f"Unsupported video extension: {ext}"})

        filename = os.path.basename(video_path)
        session_id = ml_inference_service.create_session(data.expected_ducks, original_filename=filename)

        session = ml_inference_service.sessions.get(session_id)
        if session:
            session_dir = _build_session_dir(filename, session_id)

            session["session_dir"] = session_dir
            session["inference_video_path"] = video_path
            session["browser_video_path"] = video_path
            session["temp_file"] = video_path
            session["status"] = "ready"
            session["stats"]["status"] = "ready"
            readable, _, w, h, preview_bytes = _probe_video_preview(video_path)
            if readable:
                if preview_bytes:
                    session["last_frame_bytes"] = preview_bytes
                session["stats"]["video_width"] = w
                session["stats"]["video_height"] = h

            _save_session_meta(
                session_id=session_id,
                session_dir=session_dir,
                video_file=video_path,
                original_filename=filename,
                expected_ducks=data.expected_ducks,
                browser_video_path=video_path,
                raw_save_path=video_path,
            )

        return {"session_id": session_id, "status": "ready", "video_name": filename}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /video/inference/path: {e}", exc_info=True)
        realtime_log_service.add_log("video", "CRASH", f"Start path inference failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to start path inference: {e}")


@router.websocket("/ws/{session_id}")
async def websocket_video_stream(websocket: WebSocket, session_id: str):
    """Push paired frame JPEG + matching detections/stats/outlines atomically per frame."""
    await websocket.accept()
    sub_queue = video_inference_service.subscribe_ws(session_id)
    if sub_queue is None:
        await websocket.send_json({"error": "Session not found", "status": "error", "done": True})
        await websocket.close()
        return

    try:
        while True:
            payload = await sub_queue.get()
            if payload is None:
                break
            if isinstance(payload, str):
                await websocket.send_text(payload)
                if '"done":true' in payload or '"status":"completed"' in payload or '"status":"stopped"' in payload or '"status":"error"' in payload:
                    break
            else:
                await websocket.send_json(payload)
                st = payload.get("status")
                if payload.get("done") or st in ("completed", "stopped", "error"):
                    break
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.debug(f"Video WebSocket closed for session {session_id}: {e}")
    finally:
        video_inference_service.unsubscribe_ws(session_id, sub_queue)