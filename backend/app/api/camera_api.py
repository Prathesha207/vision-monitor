import logging
import os
import string
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session
from app.core.app_paths import get_desktop_dir
from app.dependencies import get_db
from app.schemas.camera_schema import CameraCreate, CameraResponse, CameraUpdate
from app.schemas.basic_config_schema import BasicConfigResponse, BasicConfigUpdate

from app.services import camera_service
from app.schemas.camera_live_control_schema import CameraLiveControl
from app.services.oak_camera_service import oak_camera_service
from app.services.realtime_log_service import realtime_log_service


class InferenceModeUpdate(BaseModel):
    mode: Literal["testing", "production"]

logger = logging.getLogger("camera-api")

router = APIRouter()


@router.post("/create", response_model=CameraResponse)
def create_camera(data: CameraCreate, db: Session = Depends(get_db)):
    try:
        return camera_service.create_camera(db, data)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /camera/create: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Create camera failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Internal error creating camera: {e}")


@router.put("/update/{camera_id}", response_model=CameraResponse)
def update_camera(camera_id: int, data: CameraUpdate, db: Session = Depends(get_db)):
    try:
        return camera_service.update_camera_partial(db, camera_id, data)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] PUT /camera/update/{camera_id}: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Update camera {camera_id} failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Internal error updating camera: {e}")


@router.post("/enable/{camera_id}", response_model=CameraResponse)
def enable_camera(camera_id: int, db: Session = Depends(get_db)):
    try:
        return camera_service.enable_camera(db, camera_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /camera/enable/{camera_id}: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Enable camera {camera_id} failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Internal error enabling camera: {e}")


@router.post("/disable/{camera_id}", response_model=CameraResponse)
def disable_camera(camera_id: int, db: Session = Depends(get_db)):
    try:
        return camera_service.disable_camera(db, camera_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /camera/disable/{camera_id}: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Disable camera {camera_id} failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Internal error disabling camera: {e}")


@router.delete("/{camera_id}")
@router.delete("/delete/{camera_id}")
def delete_camera(camera_id: int, db: Session = Depends(get_db)):
    try:
        return camera_service.delete_camera(db, camera_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] DELETE /camera/{camera_id}: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Delete camera {camera_id} failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Internal error deleting camera: {e}")


@router.get("/", response_model=List[CameraResponse])
def get_cameras(db: Session = Depends(get_db)):
    try:
        return camera_service.get_cameras(db)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] GET /camera/: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Get cameras failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Internal error fetching cameras: {e}")


@router.put("/basic-config-update")
def update_basic_config(
    data: BasicConfigUpdate,
    db: Session = Depends(get_db)
):
    try:
        return camera_service.update_basic_config(db, data)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] PUT /camera/basic-config-update: {e}", exc_info=True)
        realtime_log_service.add_log("system", "CRASH", f"Update basic config failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Internal error updating config: {e}")


@router.get("/config", response_model=BasicConfigResponse)
def get_basic_config(db: Session = Depends(get_db)):
    try:
        return camera_service.get_basic_config(db)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] GET /camera/config: {e}", exc_info=True)
        realtime_log_service.add_log("system", "CRASH", f"Get basic config failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Internal error fetching config: {e}")


@router.patch("/inference-mode")
def update_inference_mode(data: InferenceModeUpdate, db: Session = Depends(get_db)):
    return camera_service.update_inference_mode(db, data.mode)


class CreateFolderRequest(BaseModel):
    parent_path: str
    name: str


def _get_quick_folder_roots() -> list[dict]:
    """Build cross-platform quick-access directory shortcuts for Windows and Ubuntu/Linux."""
    roots: list[dict] = []
    seen: set[str] = set()

    def _add(label: str, p: Path):
        try:
            resolved = str(p.resolve()) if p.exists() else str(p)
            if p.exists() and p.is_dir() and resolved not in seen:
                seen.add(resolved)
                roots.append({"label": label, "path": resolved})
        except Exception:
            pass

    home = Path.home()
    _add("Desktop", get_desktop_dir())
    _add("Home", home)
    _add("Videos", home / "Videos")
    _add("Documents", home / "Documents")

    if os.name == "nt":
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            if drive.exists():
                _add(f"{letter}:\\", drive)
    else:
        _add("/", Path("/"))
        user = os.getenv("USER") or home.name
        for mnt in (Path(f"/media/{user}"), Path("/media"), Path("/mnt")):
            if mnt.exists() and mnt.is_dir():
                try:
                    for entry in sorted(mnt.iterdir()):
                        if entry.is_dir():
                            _add(entry.name, entry)
                except Exception:
                    pass

    return roots


@router.get("/browse-folders")
def browse_folders(path: Optional[str] = Query(default=None), db: Session = Depends(get_db)):
    """List server directories across Windows and Linux so browser & desktop UIs can pick any save path."""
    target: Optional[Path] = None
    if path and path.strip():
        cand = Path(path.strip()).expanduser()
        if cand.exists() and cand.is_dir():
            target = cand

    if target is None:
        cam = camera_service.get_camera_config(db)
        saved_path = getattr(cam, "recording_video_path", None) if cam else None
        if isinstance(saved_path, str) and saved_path.strip():
            cand = Path(saved_path.strip()).expanduser()
            if cand.exists() and cand.is_dir():
                target = cand

    if target is None:
        target = get_desktop_dir()

    try:
        resolved = target.resolve()
    except Exception:
        resolved = target

    parent = resolved.parent
    parent_path = str(parent) if parent != resolved else None

    directories: list[dict] = []
    try:
        entries = []
        with os.scandir(resolved) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=True):
                        entries.append({"name": entry.name, "path": entry.path})
                except PermissionError:
                    continue
                except OSError:
                    continue
        entries.sort(key=lambda item: item["name"].lower())
        directories = entries
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Permission denied accessing folder: {resolved}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot open folder {resolved}: {e}")

    return {
        "current_path": str(resolved),
        "parent_path": parent_path,
        "default_path": str(get_desktop_dir()),
        "roots": _get_quick_folder_roots(),
        "directories": directories,
    }


@router.post("/browse-folders/mkdir")
def create_browse_folder(body: CreateFolderRequest):
    """Create a subfolder inside an existing directory so users can create an output directory cleanly."""
    name = (body.name or "").strip()
    if not name or name in (".", "..") or any(sep in name for sep in ("/", "\\", "\x00")):
        raise HTTPException(status_code=400, detail="Invalid folder name")

    parent = Path(body.parent_path).expanduser()
    if not parent.exists() or not parent.is_dir():
        raise HTTPException(status_code=404, detail="Parent folder does not exist")

    new_dir = parent / name
    try:
        new_dir.mkdir(parents=True, exist_ok=True)
        return {"status": "ok", "path": str(new_dir.resolve()), "name": name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not create folder: {e}")


class CreateFolderRequest(BaseModel):
    parent_path: str
    name: str


def _get_quick_folder_roots() -> list[dict]:
    """Build cross-platform quick-access directory shortcuts for Windows and Ubuntu/Linux."""
    roots: list[dict] = []
    seen: set[str] = set()

    def _add(label: str, p: Path):
        try:
            resolved = str(p.resolve()) if p.exists() else str(p)
            if p.exists() and p.is_dir() and resolved not in seen:
                seen.add(resolved)
                roots.append({"label": label, "path": resolved})
        except Exception:
            pass

    home = Path.home()
    _add("Desktop", get_desktop_dir())
    _add("Home", home)
    _add("Videos", home / "Videos")
    _add("Documents", home / "Documents")

    if os.name == "nt":
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            if drive.exists():
                _add(f"{letter}:\\", drive)
    else:
        _add("/", Path("/"))
        user = os.getenv("USER") or home.name
        for mnt in (Path(f"/media/{user}"), Path("/media"), Path("/mnt")):
            if mnt.exists() and mnt.is_dir():
                try:
                    for entry in sorted(mnt.iterdir()):
                        if entry.is_dir():
                            _add(entry.name, entry)
                except Exception:
                    pass

    return roots


@router.get("/browse-folders")
def browse_folders(path: Optional[str] = Query(default=None), db: Session = Depends(get_db)):
    """List server directories across Windows and Linux so browser & desktop UIs can pick any save path."""
    target: Optional[Path] = None
    if path and path.strip():
        cand = Path(path.strip()).expanduser()
        if cand.exists() and cand.is_dir():
            target = cand

    if target is None:
        cam = camera_service.get_camera_config(db)
        saved_path = getattr(cam, "recording_video_path", None) if cam else None
        if isinstance(saved_path, str) and saved_path.strip():
            cand = Path(saved_path.strip()).expanduser()
            if cand.exists() and cand.is_dir():
                target = cand

    if target is None:
        target = get_desktop_dir()

    try:
        resolved = target.resolve()
    except Exception:
        resolved = target

    parent = resolved.parent
    parent_path = str(parent) if parent != resolved else None

    directories: list[dict] = []
    try:
        entries = []
        with os.scandir(resolved) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=True):
                        entries.append({"name": entry.name, "path": entry.path})
                except PermissionError:
                    continue
                except OSError:
                    continue
        entries.sort(key=lambda item: item["name"].lower())
        directories = entries
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Permission denied accessing folder: {resolved}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot open folder {resolved}: {e}")

    return {
        "current_path": str(resolved),
        "parent_path": parent_path,
        "default_path": str(get_desktop_dir()),
        "roots": _get_quick_folder_roots(),
        "directories": directories,
    }


@router.post("/browse-folders/mkdir")
def create_browse_folder(body: CreateFolderRequest):
    """Create a subfolder inside an existing directory so users can create an output directory cleanly."""
    name = (body.name or "").strip()
    if not name or name in (".", "..") or any(sep in name for sep in ("/", "\\", "\x00")):
        raise HTTPException(status_code=400, detail="Invalid folder name")

    parent = Path(body.parent_path).expanduser()
    if not parent.exists() or not parent.is_dir():
        raise HTTPException(status_code=404, detail="Parent folder does not exist")

    new_dir = parent / name
    try:
        new_dir.mkdir(parents=True, exist_ok=True)
        return {"status": "ok", "path": str(new_dir.resolve()), "name": name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not create folder: {e}")


class CreateFolderRequest(BaseModel):
    parent_path: str
    name: str


def _get_quick_folder_roots() -> list[dict]:
    """Build cross-platform quick-access directory shortcuts for Windows and Ubuntu/Linux."""
    roots: list[dict] = []
    seen: set[str] = set()

    def _add(label: str, p: Path):
        try:
            resolved = str(p.resolve()) if p.exists() else str(p)
            if p.exists() and p.is_dir() and resolved not in seen:
                seen.add(resolved)
                roots.append({"label": label, "path": resolved})
        except Exception:
            pass

    home = Path.home()
    _add("Desktop", get_desktop_dir())
    _add("Home", home)
    _add("Videos", home / "Videos")
    _add("Documents", home / "Documents")

    if os.name == "nt":
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            if drive.exists():
                _add(f"{letter}:\\", drive)
    else:
        _add("/", Path("/"))
        user = os.getenv("USER") or home.name
        for mnt in (Path(f"/media/{user}"), Path("/media"), Path("/mnt")):
            if mnt.exists() and mnt.is_dir():
                try:
                    for entry in sorted(mnt.iterdir()):
                        if entry.is_dir():
                            _add(entry.name, entry)
                except Exception:
                    pass

    return roots


@router.get("/browse-folders")
def browse_folders(path: Optional[str] = Query(default=None), db: Session = Depends(get_db)):
    """List server directories across Windows and Linux so browser & desktop UIs can pick any save path."""
    target: Optional[Path] = None
    if path and path.strip():
        cand = Path(path.strip()).expanduser()
        if cand.exists() and cand.is_dir():
            target = cand

    if target is None:
        cam = camera_service.get_camera_config(db)
        saved_path = getattr(cam, "recording_video_path", None) if cam else None
        if isinstance(saved_path, str) and saved_path.strip():
            cand = Path(saved_path.strip()).expanduser()
            if cand.exists() and cand.is_dir():
                target = cand

    if target is None:
        target = get_desktop_dir()

    try:
        resolved = target.resolve()
    except Exception:
        resolved = target

    parent = resolved.parent
    parent_path = str(parent) if parent != resolved else None

    directories: list[dict] = []
    try:
        entries = []
        with os.scandir(resolved) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=True):
                        entries.append({"name": entry.name, "path": entry.path})
                except PermissionError:
                    continue
                except OSError:
                    continue
        entries.sort(key=lambda item: item["name"].lower())
        directories = entries
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Permission denied accessing folder: {resolved}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot open folder {resolved}: {e}")

    return {
        "current_path": str(resolved),
        "parent_path": parent_path,
        "default_path": str(get_desktop_dir()),
        "roots": _get_quick_folder_roots(),
        "directories": directories,
    }


@router.post("/browse-folders/mkdir")
def create_browse_folder(body: CreateFolderRequest):
    """Create a subfolder inside an existing directory so users can create an output directory cleanly."""
    name = (body.name or "").strip()
    if not name or name in (".", "..") or any(sep in name for sep in ("/", "\\", "\x00")):
        raise HTTPException(status_code=400, detail="Invalid folder name")

    parent = Path(body.parent_path).expanduser()
    if not parent.exists() or not parent.is_dir():
        raise HTTPException(status_code=404, detail="Parent folder does not exist")

    new_dir = parent / name
    try:
        new_dir.mkdir(parents=True, exist_ok=True)
        return {"status": "ok", "path": str(new_dir.resolve()), "name": name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not create folder: {e}")


@router.patch("/live-controls/{camera_id}")
def update_live_controls(camera_id: int, data: CameraLiveControl):
    logger.info(
        f"[LIVE CONTROLS] camera_id={camera_id} | "
        f"exposure={data.exposure}, gain={data.gain}, focus={data.focus}, "
        f"brightness={data.brightness}, contrast={data.contrast}"
    )

    if oak_camera_service.is_recording_active():
        logger.warning("[LIVE CONTROLS] Rejected — recording is active")
        raise HTTPException(
            status_code=409,
            detail="Camera controls are locked while recording is active",
        )

    if not oak_camera_service._is_running:
        logger.warning("[LIVE CONTROLS] Rejected — pipeline not running")
        return {"status": "error", "message": "Camera is not running"}

    try:
        af = data.auto_focus if data.auto_focus is not None else data.autoFocus
        ae = data.auto_exposure if data.auto_exposure is not None else data.autoExposure
        oak_camera_service.update_controls(
            exposure=data.exposure,
            gain=data.gain,
            focus=data.focus,
            brightness=data.brightness,
            contrast=data.contrast,
            auto_focus=af,
            auto_exposure=ae,
        )
        logger.info("[LIVE CONTROLS] Applied successfully")
        return {"status": "success", "message": "Live controls applied"}

    except Exception as e:
        logger.error(f"[LIVE CONTROLS] Failed: {e}", exc_info=True)
        return {"status": "error", "message": str(e)}