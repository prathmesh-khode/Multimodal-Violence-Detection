"""
pipeline/alert_logger.py — Alert dispatch with cooldown, matching your
existing AST 4-state design (MONITORING/WATCH/WARNING/DANGER) but driven
by the FUSED multimodal score instead of audio alone.

Confirmed alerts are also stored as individual records in alert_events.json.
"""

import os
import time
import csv
import json
from datetime import datetime

import config
from pipeline.alert_event_store import AlertEventStore

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False


class AlertLogger:
    def __init__(self, use_mqtt=True, camera_id=None, camera_name=None):
        self.camera_id = camera_id
        self.camera_name = camera_name

        # One state-history CSV per camera, so cameras never interleave rows.
        suffix = f"_{camera_id}" if camera_id else ""
        self.log_path = os.path.join(config.LOG_DIR, f"alerts{suffix}.csv")
        self._ensure_log_header()

        # Persistent records for confirmed alerts
        self.event_store = AlertEventStore(config.LOG_DIR)
        self.last_event_id = None

        self.last_alert_time = 0
        self.cooldown = config.ALERT_COOLDOWN_S
        self.state = "MONITORING"
        self.consecutive_high = 0

        # An ALERT is dispatched only once the state has stayed DANGER for
        # at least this many seconds (and the cooldown has elapsed).
        self.min_danger_s = float(
            getattr(config, "ALERT_MIN_DANGER_S", 0.0)
        )
        self.danger_since = None

        self.mqtt_client = None
        if use_mqtt and MQTT_AVAILABLE:
            try:
                try:
                    # paho-mqtt 2.x requires the callback API version.
                    self.mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
                except AttributeError:
                    self.mqtt_client = mqtt.Client()
                self.mqtt_client.connect(
                    config.MQTT_BROKER,
                    config.MQTT_PORT,
                    keepalive=30
                )
                self.mqtt_client.loop_start()
                print(
                    f"[AlertLogger] Connected to MQTT broker "
                    f"{config.MQTT_BROKER}:{config.MQTT_PORT}"
                )
            except Exception as e:
                print(
                    f"[AlertLogger] MQTT connection failed ({e}); "
                    f"continuing without MQTT publishing."
                )
                self.mqtt_client = None

    def _ensure_log_header(self):
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "timestamp",
                    "state",
                    "fused_score",
                    "dl_score",
                    "ast_score",
                    "ml_score"
                ])

    def update_state(self, fused_smoothed):
        """4-state escalation logic, thresholds mirror your AST design."""
        if fused_smoothed > config.FUSION_THRESHOLD:
            self.consecutive_high += 1
        else:
            self.consecutive_high = 0

        if fused_smoothed <= 0.35:
            self.state = "MONITORING"
        elif fused_smoothed <= 0.55:
            self.state = "WATCH"
        elif self.consecutive_high < 2:
            self.state = "WARNING"
        else:
            self.state = "DANGER"

        return self.state

    def maybe_alert(self, fused_smoothed, components: dict, source_time=None):
        """
        components: {"dl": c_dl, "ast": c_ast, "ml": c_ml}

        Fires an alert if DANGER has lasted long enough and cooldown
        has elapsed. A JSON event record is created for each dispatched alert.
        source_time is the source-video timeline timestamp, when available.
        """
        state = self.update_state(fused_smoothed)
        now = time.time()

        if state == "DANGER":
            if self.danger_since is None:
                self.danger_since = now
        else:
            self.danger_since = None

        # Preserve existing state-history CSV logging
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                datetime.now().isoformat(),
                state,
                f"{fused_smoothed:.4f}",
                f"{components['dl']:.4f}",
                f"{components['ast']:.4f}",
                f"{components['ml']:.4f}",
            ])

        if (
            state == "DANGER"
            and (now - self.danger_since) >= self.min_danger_s
            and (now - self.last_alert_time) > self.cooldown
        ):
            self.last_alert_time = now

            # Store a unique event record only for a dispatched alert
            # A store failure must not crash the fusion loop; the alert is
            # still printed/published, just without a stored event or clip.
            self.last_event_id = None
            try:
                self.last_event_id = self.event_store.create_event(
                    fused_score=fused_smoothed,
                    components=components,
                    source_time=source_time,
                    camera_id=self.camera_id,
                    camera_name=self.camera_name,
                )
            except Exception as e:
                print(f"[AlertLogger] Could not store alert event: {e}")

            self._fire_alert(fused_smoothed, components)
            return True

        return False

    def _fire_alert(self, fused_smoothed, components):
        payload = {
            "timestamp": datetime.now().isoformat(),
            "event_id": self.last_event_id,
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "fused_score": round(fused_smoothed, 4),
            "components": {
                k: round(v, 4) for k, v in components.items()
            },
            "state": "DANGER",
        }

        print(
            f"\n{'=' * 50}\n"
            f"  ALERT — VIOLENCE DETECTED\n"
            f"  Event ID: {self.last_event_id}\n"
            f"  Fused score: {fused_smoothed:.3f}\n"
            f"  DL={components['dl']:.3f}  "
            f"AST={components['ast']:.3f}  "
            f"ML={components['ml']:.3f}\n"
            f"{'=' * 50}\n"
        )

        if self.mqtt_client is not None:
            try:
                self.mqtt_client.publish(
                    config.MQTT_TOPIC,
                    json.dumps(payload)
                )
            except Exception as e:
                print(f"[AlertLogger] MQTT publish failed: {e}")