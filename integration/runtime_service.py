"""
runtime_service.py — Standalone FastAPI service that owns camera pipelines.

Run (ONE worker only: models and camera runtimes live in this process):
    uvicorn runtime_service:app --host 127.0.0.1 --port 8100

Endpoints
    GET  /health
    POST /cameras/{id}/start    body: {"source": "rtsp://...", "enable_audio": true}
    POST /cameras/{id}/stop
    GET  /cameras/{id}/status
    GET  /cameras/{id}/stream   MJPEG (multipart/x-mixed-replace)
    GET  /cameras/{id}/events   Server-Sent Events: DL/AST/ML/fused/state
"""

import torch  # noqa: F401  MUST stay first: on Windows, importing cv2/numpy-heavy libs before torch breaks its DLLs

import json
import os
import sys
import time
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.env_loader import load_env
print('[env] .env files loaded:', load_env() or 'none found')

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from typing import Optional

from pydantic import BaseModel

from pipeline.camera_runtime import CameraRuntimeManager

manager = CameraRuntimeManager(enable_audio=True)

STREAM_FPS = float(os.environ.get("STREAM_FPS", "12"))


@asynccontextmanager
async def lifespan(app):
    manager.load_models()          # load DL/ML/AST once at boot
    yield
    manager.shutdown()


app = FastAPI(title="Violence Detection Runtime", lifespan=lifespan)


class StartBody(BaseModel):
    source: str
    enable_audio: bool = True
    loop: bool = False          # loop a video FILE (testing only)
    camera_name: Optional[str] = None


@app.get("/health")
def health():
    return {"ok": True, "cameras": {cid: r.state for cid, r in manager.runtimes.items()}}


@app.post("/cameras/{camera_id}/start")
def start(camera_id: str, body: StartBody):
    try:
        return manager.start(camera_id, body.source, enable_audio=body.enable_audio, loop=body.loop,
                             camera_name=body.camera_name)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/cameras/{camera_id}/stop")
def stop(camera_id: str):
    st = manager.stop(camera_id)
    return st or {"camera_id": camera_id, "state": "stopped", "error": None}


@app.get("/cameras/{camera_id}/status")
def status(camera_id: str):
    return manager.status(camera_id)


@app.get("/cameras/{camera_id}/stream")
def stream(camera_id: str):
    rt = manager.get(camera_id)
    if rt is None or not rt.running:
        raise HTTPException(status_code=404, detail="Camera is not being monitored.")

    def gen():
        interval = 1.0 / STREAM_FPS
        while rt.running:
            t0 = time.monotonic()
            jpg = rt.get_frame_jpeg()
            if jpg is not None:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            time.sleep(max(0.0, interval - (time.monotonic() - t0)))

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/cameras/{camera_id}/events")
def events(camera_id: str):
    rt = manager.get(camera_id)
    if rt is None or not rt.running:
        raise HTTPException(status_code=404, detail="Camera is not being monitored.")

    def gen():
        q = rt.results.subscribe()
        try:
            latest = rt.results.latest()
            if latest:
                yield f"data: {json.dumps(latest)}\n\n"
            while rt.running:
                try:
                    payload = q.get(timeout=10)
                    yield f"data: {json.dumps(payload)}\n\n"
                except Exception:
                    yield ": keepalive\n\n"
        finally:
            rt.results.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})