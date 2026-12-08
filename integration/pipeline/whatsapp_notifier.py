import os
import base64
import threading
import urllib.parse
import urllib.request
import urllib.error

from pipeline.env_loader import load_env


def _num(value, default=None):
    """Float or default (never raises)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _wa(number):
    """Twilio needs 'whatsapp:+<country><number>'. Accept a bare number too."""
    n = (number or "").strip().strip('"').strip("'")
    if not n:
        return n
    if n.lower().startswith("whatsapp:"):
        n = n[9:].strip()
    n = n.replace(" ", "").replace("-", "")
    if not n.startswith("+"):
        n = "+" + n
    return "whatsapp:" + n


def _fmt(value):
    v = _num(value)
    return f"{v:.3f}" if v is not None else "N/A"


class WhatsAppNotifier:
    def __init__(self, event_store):
        load_env()   # read integration/.env (does not override real env vars)
        self.account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        self.auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        self.whatsapp_from = _wa(os.getenv("TWILIO_WHATSAPP_FROM"))
        self.whatsapp_to = _wa(os.getenv("TWILIO_WHATSAPP_TO"))
        self.website_url = os.getenv("WEBSITE_PUBLIC_URL", "").rstrip("/")
        # Optional: attach the clip to the WhatsApp message. Must be a PUBLIC
        # https URL Twilio can download, e.g.
        #   WHATSAPP_MEDIA_URL_TEMPLATE=https://example.com/api/alerts/{event_id}/clip
        # Twilio accepts MP4 (H.264) up to 16 MB.
        self.media_template = os.getenv("WHATSAPP_MEDIA_URL_TEMPLATE", "")

        self.event_store = event_store

    def _mark(self, event_id, status, error=None):
        """Event-store write that can never break the notification flow."""
        try:
            if error is None:
                self.event_store.update_notification(event_id, status)
            else:
                self.event_store.update_notification(event_id, status, error)
        except Exception as exc:
            print(f"[WhatsAppNotifier] Could not update notification status "
                  f"for {event_id}: {exc}")

    def send_alert_async(self, event_id, event, clip_path):
        """Send on a background thread so a slow Twilio call never delays
        saving the next clip."""
        def _run():
            try:
                self.send_alert(event_id, event, clip_path)
            except Exception as exc:
                self._mark(event_id, "failed", f"Unexpected error: {exc}")
                print(f"[WhatsAppNotifier] Unexpected error for {event_id}: {exc}")

        threading.Thread(target=_run, name=f"WhatsApp-{event_id}", daemon=True).start()

    def send_alert(self, event_id, event, clip_path):
        credentials = (
            self.account_sid,
            self.auth_token,
            self.whatsapp_from,
            self.whatsapp_to,
        )

        if not all(credentials):
            self._mark(event_id, "failed",
                       "Twilio credentials or WhatsApp numbers are missing.")
            print("[WhatsAppNotifier] Missing Twilio configuration.")
            return False

        if not os.path.isfile(clip_path):
            self._mark(event_id, "failed", "Saved clip file could not be found.")
            return False

        event = event or {}
        fused_score = _num(event.get("fused_score"), 0.0)
        smoothed_score = _num(event.get("smoothed_score"), fused_score)
        source_time = event.get("source_time")
        model_scores = event.get("model_scores") or {}
        camera_name = event.get("camera_name")

        lines = [
            "🚨 VIOLENCE DETECTION ALERT 🚨",
            "",
            "A confirmed DANGER event has been detected.",
            "",
        ]
        if camera_name:
            lines.append(f"Camera: {camera_name}")
        lines += [
            f"Event ID: {event_id}",
            f"Fused Score: {_fmt(fused_score)}",
            f"Smoothed Score: {_fmt(smoothed_score)}",
            f"Source Time: {_fmt(source_time) if source_time is not None else 'Unknown'}",
            "",
            "Model Scores:",
            f"DL: {_fmt(model_scores.get('dl'))}",
            f"AST: {_fmt(model_scores.get('ast'))}",
            f"ML: {_fmt(model_scores.get('ml'))}",
            "",
            f"Recorded Clip: {os.path.basename(clip_path)}",
        ]
        message = "\n".join(lines)

        if self.website_url:
            message += f"\n\nDashboard: {self.website_url}"

        fields = {
            "From": self.whatsapp_from,
            "To": self.whatsapp_to,
            "Body": message,
        }
        if self.media_template:
            fields["MediaUrl"] = self.media_template.format(event_id=event_id)

        url = (
            "https://api.twilio.com/2010-04-01/"
            f"Accounts/{self.account_sid}/Messages.json"
        )

        data = urllib.parse.urlencode(fields).encode("utf-8")

        auth = base64.b64encode(
            f"{self.account_sid}:{self.auth_token}".encode("utf-8")
        ).decode("ascii")

        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Basic {auth}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )

        # Only the network call is inside the try. Store updates happen
        # outside it, so a store error can never turn a SENT message into
        # a "failed" one.
        sent = False
        error_message = "Twilio did not return a success status."

        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                sent = 200 <= response.status < 300
                if not sent:
                    error_message = f"Twilio HTTP {response.status}"

        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            error_message = f"Twilio HTTP {exc.code}: {body[:500]}"

        except Exception as exc:
            error_message = str(exc)

        if sent:
            self._mark(event_id, "sent")
            print(f"[WhatsAppNotifier] Sent notification for {event_id}")
            return True

        self._mark(event_id, "failed", error_message)
        print(f"[WhatsAppNotifier] Failed for {event_id}: {error_message}")
        return False