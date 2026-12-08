import json
import os
import threading
import time
import uuid
from datetime import datetime

# One lock PER FILE for the whole process. Each camera creates its own
# AlertLogger -> AlertEventStore; with a lock per instance, two cameras could
# read-modify-write alert_events.json at the same time and lose an event.
_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path):
    key = os.path.normcase(os.path.abspath(path))
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


class AlertEventStore:
    def __init__(self, log_dir):
        self.path = os.path.join(log_dir, "alert_events.json")
        self.lock = _lock_for(self.path)

        os.makedirs(log_dir, exist_ok=True)

        with self.lock:
            if not os.path.exists(self.path):
                self._write([])

    def _read(self):
        last_exc = None

        for attempt in range(6):
            try:
                with open(self.path, "r", encoding="utf-8") as file:
                    return json.load(file)
            except FileNotFoundError:
                return []
            except json.JSONDecodeError:
                # Never silently overwrite history: keep a copy of the bad file.
                try:
                    os.replace(self.path, f"{self.path}.corrupt-{int(time.time())}")
                except OSError:
                    pass
                return []
            except PermissionError as exc:
                # Windows: the backend may have the file open at this instant.
                last_exc = exc
                time.sleep(0.05 * (attempt + 1))

        raise last_exc

    def _write(self, events):
        temp_path = f"{self.path}.{os.getpid()}.tmp"

        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(events, file, indent=2, allow_nan=False)

        # Windows: os.replace fails with PermissionError while another process
        # (the backend) is reading the target. Retry briefly.
        for attempt in range(10):
            try:
                os.replace(temp_path, self.path)
                return
            except PermissionError:
                time.sleep(0.05 * (attempt + 1))

        os.replace(temp_path, self.path)

    def create_event(self, fused_score, components, source_time=None,
                     camera_id=None, camera_name=None):
        event = {
            "id": str(uuid.uuid4()),
            "created_at": datetime.now().astimezone().isoformat(),
            "camera_id": camera_id,
            "camera_name": camera_name,
            "source_time_s": source_time,
            "state": "DANGER",
            "fused_score": float(fused_score),
            "model_scores": {
                name: float(score) if score is not None else None
                for name, score in components.items()
                if score is None or (
                    isinstance(score, (int, float))
                    and score == score
                    and abs(score) != float("inf")
                )
            },
            "clip": {
                "status": "pending",
                "path": None
            },
            "notification": {
                "status": "pending",
                "sent_at": None,
                "error": None
            }
        }

        with self.lock:
            events = self._read()
            events.append(event)
            self._write(events)

        return event["id"]

    def update_clip(self, event_id, status, path=None):
        with self.lock:
            events = self._read()

            for event in events:
                if event["id"] == event_id:
                    event["clip"] = {
                        "status": status,
                        "path": path
                    }
                    self._write(events)
                    return True

        return False

    def update_notification(self, event_id, status, error=None):
        with self.lock:
            events = self._read()

            for event in events:
                if event["id"] == event_id:
                    event["notification"] = {
                        "status": status,
                        "sent_at": (
                            datetime.now().astimezone().isoformat()
                            if status == "sent"
                            else None
                        ),
                        "error": error
                    }
                    self._write(events)
                    return True

        return False