import os
from pathlib import Path

# backend/app/config.py -> repository root is two levels above this file.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ALERT_EVENTS_FILE = Path(
    os.getenv(
        "ALERT_EVENTS_FILE",
        PROJECT_ROOT / "integration" / "logs" / "alert_events.json",
    )
).resolve()

EVENT_CLIP_DIR = Path(
    os.getenv(
        "EVENT_CLIP_DIR",
        PROJECT_ROOT / "integration" / "logs" / "event_clips",
    )
).resolve()

CAMERA_CONFIG_FILE = Path(
    os.getenv(
        "CAMERA_CONFIG_FILE",
        PROJECT_ROOT / "integration" / "logs" / "cameras.json",
    )
).resolve()

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
