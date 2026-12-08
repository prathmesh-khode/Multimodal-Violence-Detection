from fastapi import APIRouter

from app.config import ALERT_EVENTS_FILE, EVENT_CLIP_DIR

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "alert_store_configured": str(ALERT_EVENTS_FILE),
        "alert_store_exists": ALERT_EVENTS_FILE.exists(),
        "clip_directory_configured": str(EVENT_CLIP_DIR),
        "clip_directory_exists": EVENT_CLIP_DIR.exists(),
    }
