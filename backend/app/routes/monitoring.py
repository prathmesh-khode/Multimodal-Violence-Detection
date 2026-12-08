"""
monitoring_router.py — add to the FastAPI backend.

Thin proxy to the integration runtime service. The backend never imports
model code. Mount with:   app.include_router(monitoring_router.router)

ADAPT: the import of get_camera below must match where your camera service file lives.
ADAPT: add your auth dependency to the router if the rest of the API uses one.
"""

import os

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.services.camera_service import get_camera   # <- adjust module path

RUNTIME_URL = os.getenv("RUNTIME_URL", "http://127.0.0.1:8100")

router = APIRouter(prefix="/cameras", tags=["Monitoring"])


def camera_source(cam: dict):
    """Returns (source, loop) for the runtime from a registered camera."""
    if not cam.get("enabled", True):
        raise HTTPException(status_code=409, detail="Camera is disabled.")
    source = (cam.get("source") or "").strip()
    if not source:
        raise HTTPException(status_code=422, detail="Camera has no source configured.")
    # RTSP streams reconnect on their own. File sources play once, so loop
    # them to keep monitoring running until the user clicks Stop.
    return source, cam.get("source_type") == "file"


async def _call(method: str, path: str, **kw):
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.request(method, f"{RUNTIME_URL}{path}", **kw)
    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="Monitoring runtime is not reachable.")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise HTTPException(status_code=r.status_code, detail=detail)
    return r.json()


@router.post("/{camera_id}/monitoring/start")
async def start_monitoring(camera_id: str):
    cam = get_camera(camera_id)                 # raises 404 if unknown
    source, loop = camera_source(cam)
    return await _call("POST", f"/cameras/{camera_id}/start",
                       json={"source": source, "loop": loop,
                             "camera_name": cam.get("name")})


@router.post("/{camera_id}/monitoring/stop")
async def stop_monitoring(camera_id: str):
    return await _call("POST", f"/cameras/{camera_id}/stop")


@router.get("/{camera_id}/monitoring/status")
async def monitoring_status(camera_id: str):
    return await _call("GET", f"/cameras/{camera_id}/status")


async def _proxy_stream(path: str, default_type: str):
    client = httpx.AsyncClient(timeout=None)
    try:
        req = client.build_request("GET", f"{RUNTIME_URL}{path}")
        r = await client.send(req, stream=True)
    except httpx.HTTPError:
        await client.aclose()
        raise HTTPException(status_code=503, detail="Monitoring runtime is not reachable.")
    if r.status_code != 200:
        code = r.status_code
        await r.aclose()
        await client.aclose()
        raise HTTPException(status_code=code, detail="Stream unavailable.")

    async def body():
        try:
            async for chunk in r.aiter_raw():
                yield chunk
        finally:
            await r.aclose()
            await client.aclose()

    return StreamingResponse(
        body(),
        media_type=r.headers.get("content-type", default_type),
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


# NOTE: <img>/EventSource cannot send an Authorization header. If your API
# requires auth, accept a short-lived token as a query parameter here.
@router.get("/{camera_id}/monitoring/stream")
async def video_stream(camera_id: str):
    return await _proxy_stream(f"/cameras/{camera_id}/stream",
                               "multipart/x-mixed-replace; boundary=frame")


@router.get("/{camera_id}/monitoring/events")
async def live_events(camera_id: str):
    return await _proxy_stream(f"/cameras/{camera_id}/events", "text/event-stream")