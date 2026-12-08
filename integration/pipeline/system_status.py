
import json
import os
import threading
import time


class SystemStatus:
    """Thread-safe runtime status publisher for the monitoring backend."""

    def __init__(self, output_path):
        self.output_path = output_path
        self.lock = threading.Lock()

        self.data = {
            "pipeline": {
                "status": "stopped",
                "started_at": None,
                "updated_at": None,
            },
            "video": {
                "status": "not_started",
                "source": None,
                "frames_read": 0,
                "last_frame_at": None,
                "reconnect_count": 0,
                "error": None,
            },
            "audio": {
                "status": "not_started",
                "samples_read": 0,
                "last_audio_at": None,
                "reconnect_count": 0,
                "error": None,
            },
            "models": {
                "dl": {"status": "not_started", "last_inference_at": None},
                "ast": {"status": "not_started", "last_inference_at": None},
                "ml": {"status": "not_started", "last_inference_at": None},
            },
            "fusion": {
                "status": "not_started",
                "last_fusion_at": None,
                "fusion_events": 0,
            },
        }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    def update(self, section, values):
        """Update one section without blocking other status readers for long."""
        with self.lock:
            if section not in self.data:
                raise ValueError(f"Unknown status section: {section}")

            self.data[section].update(values)
            self.data[section]["updated_at"] = time.time()

    def set_model(self, name, status, last_inference_at=None):
        if name not in self.data["models"]:
            raise ValueError(f"Unknown model: {name}")

        values = {"status": status}
        if last_inference_at is not None:
            values["last_inference_at"] = last_inference_at

        with self.lock:
            self.data["models"][name].update(values)

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.data))

    def publish(self):
        """Atomically write a consistent snapshot to disk."""
        snapshot = self.snapshot()
        temp_path = self.output_path + ".tmp"

        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(snapshot, file, indent=2)

        os.replace(temp_path, self.output_path)
