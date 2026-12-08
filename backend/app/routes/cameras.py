from fastapi import APIRouter

from app.services.camera_service import (
    CameraInput,
    create_camera,
    delete_camera,
    get_camera,
    list_cameras,
    update_camera,
)

router = APIRouter(prefix="/cameras", tags=["Cameras"])


@router.get("")
def read_cameras():
    cameras = list_cameras()
    return {"items": cameras, "total": len(cameras)}


@router.get("/{camera_id}")
def read_camera(camera_id: str):
    return get_camera(camera_id)


@router.post("", status_code=201)
def add_camera(camera: CameraInput):
    return create_camera(camera)


@router.put("/{camera_id}")
def edit_camera(camera_id: str, camera: CameraInput):
    return update_camera(camera_id, camera)


@router.delete("/{camera_id}")
def remove_camera(camera_id: str):
    return delete_camera(camera_id)