"""
pipeline/telegram_notifier.py — free alert notifications through a Telegram bot.

Sends the alert text plus the saved video clip (Telegram accepts up to 50 MB).
Same interface as WhatsAppNotifier, so the clip extractor needs no changes.

.env:
    TELEGRAM_BOT_TOKEN=123456:ABC...      (from @BotFather)
    TELEGRAM_CHAT_ID=123456789            (your chat id)
"""
import json
import os
import threading
import urllib.error
import urllib.request
import uuid

from pipeline.env_loader import load_env

MAX_VIDEO_BYTES = 49 * 1024 * 1024


def _num(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt(value):
    v = _num(value)
    return f"{v:.3f}" if v is not None else "N/A"


def _multipart(fields, file_field, filename, data, content_type="video/mp4"):
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
             f"{value}\r\n").encode("utf-8"))
    parts.append(
        (f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
         f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n').encode("utf-8"))
    parts.append(data)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class TelegramNotifier:
    def __init__(self, event_store):
        load_env()
        self.token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
        self.chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
        url = (os.getenv("WEBSITE_PUBLIC_URL", "") or "").strip().strip('"').strip("'").rstrip("/")
        if url and not url.lower().startswith(("http://", "https://")):
            url = "http://" + url          # Telegram only makes links clickable with a scheme
        self.website_url = url
        # Telegram does not make "http://localhost:5173" clickable (no domain ending),
        # but an IP address is. Same machine either way.
        if url:
            url = url.replace("://localhost", "://127.0.0.1").replace("://LOCALHOST", "://127.0.0.1")
        self.website_url = url
        self.event_store = event_store

    def _mark(self, event_id, status, error=None):
        try:
            if error is None:
                self.event_store.update_notification(event_id, status)
            else:
                self.event_store.update_notification(event_id, status, error)
        except Exception as exc:
            print(f"[TelegramNotifier] Could not update notification status "
                  f"for {event_id}: {exc}")

    def send_alert_async(self, event_id, event, clip_path):
        def _run():
            try:
                self.send_alert(event_id, event, clip_path)
            except Exception as exc:
                self._mark(event_id, "failed", f"Unexpected error: {exc}")
                print(f"[TelegramNotifier] Unexpected error for {event_id}: {exc}")
        threading.Thread(target=_run, name=f"Telegram-{event_id}", daemon=True).start()

    def _api(self, method, body, content_type, timeout):
        url = f"https://api.telegram.org/bot{self.token}/{method}"
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": content_type})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
        if not payload.get("ok"):
            raise RuntimeError(payload.get("description", "Telegram returned ok=false"))
        return payload

    def send_alert(self, event_id, event, clip_path):
        if not self.token or not self.chat_id:
            self._mark(event_id, "failed",
                       "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing.")
            print("[TelegramNotifier] Missing Telegram configuration.")
            return False

        event = event or {}
        scores = event.get("model_scores") or {}
        fused = _num(event.get("fused_score"), 0.0)
        smoothed = _num(event.get("smoothed_score"), fused)
        lines = ["🚨 VIOLENCE DETECTION ALERT 🚨", ""]
        if event.get("camera_name"):
            lines.append(f"Camera: {event['camera_name']}")
        lines += [
            f"Event ID: {event_id}",
            f"Fused Score: {_fmt(fused)}",
            f"Smoothed Score: {_fmt(smoothed)}",
            "",
            f"DL: {_fmt(scores.get('dl'))}   AST: {_fmt(scores.get('ast'))}   "
            f"ML: {_fmt(scores.get('ml'))}",
        ]
        if self.website_url:
            lines += ["", f"🔗 View live monitoring and alerts: {self.website_url}"]
        text = "\n".join(lines)[:1000]          # caption limit is 1024

        error = None
        try:
            has_clip = (clip_path and os.path.isfile(clip_path)
                        and os.path.getsize(clip_path) <= MAX_VIDEO_BYTES)
            if has_clip:
                with open(clip_path, "rb") as f:
                    data = f.read()
                body, ctype = _multipart(
                    {"chat_id": self.chat_id, "caption": text,
                     "supports_streaming": "true"},
                    "video", os.path.basename(clip_path), data)
                try:
                    self._api("sendVideo", body, ctype, timeout=90)
                except Exception as exc:
                    # Fall back to text so the alert is never lost.
                    print(f"[TelegramNotifier] Video send failed ({exc}); sending text only.")
                    self._send_text(text + "\n\n(Clip could not be attached.)")
            else:
                note = "" if not clip_path or not os.path.isfile(clip_path) else \
                    "\n\n(Clip is larger than Telegram's 50 MB limit.)"
                self._send_text(text + note)
        except urllib.error.HTTPError as exc:
            error = f"Telegram HTTP {exc.code}: " + \
                exc.read().decode("utf-8", errors="replace")[:500]
        except Exception as exc:
            error = str(exc)

        if error is None:
            self._mark(event_id, "sent")
            print(f"[TelegramNotifier] Sent notification for {event_id}")
            return True

        self._mark(event_id, "failed", error)
        print(f"[TelegramNotifier] Failed for {event_id}: {error}")
        return False

    def _send_text(self, text):
        body = json.dumps({"chat_id": self.chat_id, "text": text}).encode("utf-8")
        self._api("sendMessage", body, "application/json", timeout=20)