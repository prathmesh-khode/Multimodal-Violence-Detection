# Violence Detection Backend

Minimal FastAPI service for the existing `integration/logs/alert_events.json`
event store and saved event clips. It does not modify the inference pipeline
or introduce a database.

## Setup (Windows PowerShell)

From the repository root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

If PowerShell blocks activation, use the Python executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

## Endpoints

- `GET /api/health`
- `GET /api/alerts`
- `GET /api/alerts/{event_id}`
- `GET /api/alerts/{event_id}/clip`

Interactive API docs: `http://127.0.0.1:8000/docs`

## Event data

By default, the API reads:

- `integration/logs/alert_events.json`
- `integration/logs/event_clips/`

These match the current integration configuration. Set `ALERT_EVENTS_FILE`
and `EVENT_CLIP_DIR` environment variables if your runtime paths differ.

The API returns the existing event fields (`id`, `created_at`, `source_time_s`,
`state`, `fused_score`, `model_scores`, and `clip`) and adds a response-only
`clip_url`. It does not invent camera names or review statuses because those
fields are not currently stored in the event JSON.

This first backend milestone is read-only: it does not start or control the
inference pipeline and does not write to the event store.
