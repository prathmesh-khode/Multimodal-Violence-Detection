# Multimodal Violence Detection — Live CCTV Monitoring

Register an RTSP camera on the website, click **Start Monitoring**, and watch live video
with DL (R3D-18), AST (audio) and ML (classical) predictions fused into one alert score.
Confirmed alerts save an event clip and notify you on Telegram (or WhatsApp).

## Architecture

```
React frontend ──► FastAPI backend ──► Integration runtime service
 (InferencePage)    (cameras, alerts)   (RTSP capture, DL/AST/ML, fusion, clips)
```

Three independently runnable processes, each with its **own Python environment**:

| Part | Folder | Port |
|---|---|---|
| Frontend | `frontend/` | 5173 |
| Backend | `backend/` | 8000 |
| Runtime service | `integration/` | 8100 |

## Setup

1. Copy `.env.example` to `.env` (integration root, and frontend/backend where noted) and fill in values.
2. Install ffmpeg and make sure `ffmpeg` is on your PATH.

### Runtime service (integration environment)
```powershell
cd integration
python -m venv integration          # or your existing environment
.\integration\Scripts\Activate
pip install -r requirements.txt
python -m uvicorn runtime_service:app --host 127.0.0.1 --port 8100
```
Run diagnostics for alerts/notifications: `python debug_alerts.py --send`

### Backend
```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

### Frontend
```powershell
cd frontend
npm install
npm run dev
```

## Model files
Model weights are **not** stored in this repository (GitHub limits files to 100 MB).
Place them in: `integration/<path to models>` (see `integration/config.py` for exact locations).
<!-- Describe where to download them, or track them with Git LFS. -->

## Security
- Never commit `.env`, camera configuration files (they contain RTSP passwords), logs or clips.
- If a token or password was ever committed, rotate it — deleting the file does not remove it from history.