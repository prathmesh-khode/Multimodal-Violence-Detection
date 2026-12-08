from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.services.alert_service import (
    get_alert,
    get_alert_clip_path,
    list_alerts,
)

router = APIRouter(prefix="/alerts", tags=["Alerts"])


@router.get("")
def read_alerts():
    items = list_alerts()
    return {"items": items, "total": len(items)}


@router.get("/{event_id}")
def read_alert(event_id: str):
    return get_alert(event_id)


@router.get("/{event_id}/clip")
def read_alert_clip(event_id: str):
    clip_path = get_alert_clip_path(event_id)
    return FileResponse(
        path=clip_path,
        media_type="video/mp4",
        filename=clip_path.name,
    )
