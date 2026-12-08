
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.config import ALERT_EVENTS_FILE, EVENT_CLIP_DIR


ALERT_HISTORY_FILE = ALERT_EVENTS_FILE.parent / "alerts.csv"


def _read_events() -> list[dict[str, Any]]:
    if not ALERT_EVENTS_FILE.exists():
        return []

    try:
        with ALERT_EVENTS_FILE.open("r", encoding="utf-8") as file:
            events = json.load(file)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail="The alert event store contains invalid JSON.",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="The alert event store could not be read.",
        ) from exc

    if not isinstance(events, list):
        raise HTTPException(
            status_code=500,
            detail="The alert event store must contain a JSON array.",
        )

    return [event for event in events if isinstance(event, dict)]


def _number(value: Any) -> float:
    try:
        result = float(value)
        if result == result and abs(result) != float("inf"):
            return result
    except (TypeError, ValueError):
        pass

    return 0.0


def _optional_number(value: Any):
    if value is None or value == "":
        return None

    try:
        result = float(value)
        if result == result and abs(result) != float("inf"):
            return result
    except (TypeError, ValueError):
        pass

    return None


def _read_warning_events() -> list[dict[str, Any]]:
    """Group consecutive WARNING samples into individual episodes."""

    if not ALERT_HISTORY_FILE.exists():
        return []

    try:
        with ALERT_HISTORY_FILE.open(
            "r", encoding="utf-8", newline=""
        ) as file:
            rows = list(csv.DictReader(file))
    except (OSError, csv.Error) as exc:
        raise HTTPException(
            status_code=500,
            detail="The alert history CSV could not be read.",
        ) from exc

    episodes = []
    current_episode = []

    def finish_episode():
        if not current_episode:
            return

        best = max(
            current_episode,
            key=lambda row: _number(row.get("fused_score")),
        )

        first_timestamp = current_episode[0].get("timestamp", "")
        last_timestamp = current_episode[-1].get("timestamp", "")

        # The first timestamp and row index provide a stable episode ID.
        episode_index = len(episodes)
        identifier = hashlib.sha1(
            f"{episode_index}:{first_timestamp}".encode("utf-8")
        ).hexdigest()[:12]

        episodes.append({
            "id": f"WARNING-{identifier}",
            "created_at": first_timestamp,
            "ended_at": last_timestamp,
            "source_time_s": None,
            "state": "WARNING",
            "fused_score": _number(best.get("fused_score")),
            "model_scores": {
                "dl": _optional_number(best.get("dl_score")),
                "ast": _optional_number(best.get("ast_score")),
                "ml": _optional_number(best.get("ml_score")),
            },
            "sample_count": len(current_episode),
            "clip": {
                "status": "not_available",
                "path": None,
            },
            "clip_url": None,
        })

        current_episode.clear()

    for row in rows:
        if row.get("state", "").strip().upper() == "WARNING":
            current_episode.append(row)
        else:
            # Any other state ends the current WARNING episode.
            finish_episode()

    finish_episode()

    return episodes


def _with_clip_url(event: dict[str, Any]) -> dict[str, Any]:
    result = dict(event)
    clip = dict(event.get("clip") or {})
    result["clip"] = clip

    event_id = event.get("id")

    if clip.get("status") == "saved" and event_id:
        result["clip_url"] = f"/api/alerts/{event_id}/clip"
    else:
        result["clip_url"] = None

    return result


def list_alerts() -> list[dict[str, Any]]:
    danger_events = [
        _with_clip_url(event)
        for event in _read_events()
        if event.get("state", "").upper() == "DANGER"
    ]

    warning_events = _read_warning_events()

    combined = danger_events + warning_events
    combined.sort(
        key=lambda item: str(item.get("created_at") or ""),
        reverse=True,
    )

    return combined


def get_alert(event_id: str) -> dict[str, Any]:
    for event in _read_events():
        if event.get("id") == event_id:
            return _with_clip_url(event)

    for event in _read_warning_events():
        if event.get("id") == event_id:
            return event

    raise HTTPException(status_code=404, detail="Alert not found.")


def get_alert_clip_path(event_id: str) -> Path:
    event = None

    for item in _read_events():
        if item.get("id") == event_id:
            event = item
            break

    if event is None:
        raise HTTPException(status_code=404, detail="Alert not found.")

    clip = event.get("clip") or {}

    if clip.get("status") != "saved" or not clip.get("path"):
        raise HTTPException(
            status_code=404,
            detail="A saved clip is not available for this alert yet.",
        )

    candidate = Path(clip["path"])

    if not candidate.is_absolute():
        candidate = EVENT_CLIP_DIR / candidate

    try:
        resolved_path = candidate.resolve(strict=True)
        resolved_path.relative_to(EVENT_CLIP_DIR.resolve())
    except (OSError, ValueError):
        raise HTTPException(
            status_code=404,
            detail="The saved clip file could not be found.",
        )

    if not resolved_path.is_file():
        raise HTTPException(status_code=404, detail="Clip file not found.")

    return resolved_path
