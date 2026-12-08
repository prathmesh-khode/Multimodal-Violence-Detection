import json
import threading
import uuid
from datetime import datetime, timezone

from fastapi import HTTPException
from pydantic import BaseModel, Field, field_validator

from app.config import CAMERA_CONFIG_FILE


_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc).astimezone().isoformat()


class CameraInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    location: str = Field(default="", max_length=150)
    source_type: str
    source: str = Field(min_length=1, max_length=2048)
    enabled: bool = True

    @field_validator("name", "source")
    @classmethod
    def strip_required_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be empty")
        return value

    @field_validator("source_type")
    @classmethod
    def validate_source_type(cls, value):
        value = value.strip().lower()
        if value not in {"rtsp", "file"}:
            raise ValueError("source_type must be 'rtsp' or 'file'")
        return value

    @field_validator("source")
    @classmethod
    def validate_source(cls, value, info):
        # Validate RTSP URL format without attempting a connection.
        if info.data.get("source_type") == "rtsp":
            if not value.lower().startswith(("rtsp://", "rtsps://")):
                raise ValueError("RTSP source must start with rtsp:// or rtsps://")
        return value


def _read_cameras():
    if not CAMERA_CONFIG_FILE.exists():
        return []

    try:
        with CAMERA_CONFIG_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to read camera configuration file",
        ) from exc

    if not isinstance(data, list):
        raise HTTPException(
            status_code=500,
            detail="Camera configuration file has an invalid format",
        )

    return data


def _write_cameras(cameras):
    CAMERA_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)

    temp_path = CAMERA_CONFIG_FILE.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(cameras, file, indent=2, ensure_ascii=False)

    temp_path.replace(CAMERA_CONFIG_FILE)


def list_cameras():
    with _lock:
        return _read_cameras()


def get_camera(camera_id):
    with _lock:
        cameras = _read_cameras()

    for camera in cameras:
        if camera["id"] == camera_id:
            return camera

    raise HTTPException(status_code=404, detail="Camera not found")


def create_camera(camera_data):
    with _lock:
        cameras = _read_cameras()

        camera = camera_data.model_dump()
        camera.update({
            "id": str(uuid.uuid4()),
            "created_at": _now(),
            "updated_at": _now(),
            "status": "not_tested",
        })

        cameras.append(camera)
        _write_cameras(cameras)

    return camera


def update_camera(camera_id, camera_data):
    with _lock:
        cameras = _read_cameras()

        for index, existing in enumerate(cameras):
            if existing["id"] == camera_id:
                updated = camera_data.model_dump()
                updated.update({
                    "id": camera_id,
                    "created_at": existing.get("created_at"),
                    "updated_at": _now(),
                    "status": "not_tested",
                })

                cameras[index] = updated
                _write_cameras(cameras)
                return updated

    raise HTTPException(status_code=404, detail="Camera not found")


def delete_camera(camera_id):
    with _lock:
        cameras = _read_cameras()
        remaining = [
            camera for camera in cameras
            if camera["id"] != camera_id
        ]

        if len(remaining) == len(cameras):
            raise HTTPException(status_code=404, detail="Camera not found")

        _write_cameras(remaining)

    return {"message": "Camera deleted successfully"}