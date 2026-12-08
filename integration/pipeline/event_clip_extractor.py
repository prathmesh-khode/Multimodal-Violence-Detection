import json
import os
import queue
import subprocess
import threading
from collections import deque

import cv2
import numpy as np


class EventClipExtractor:
    def __init__(
        self,
        output_dir,
        pre_seconds=5,
        post_seconds=5,
        queue_size=256,
        retention_seconds=60,
        event_store=None,
        whatsapp_notifier=None,
        camera_info=None,
    ):
        self.output_dir = output_dir
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds
        self.retention_seconds = max(
            retention_seconds, pre_seconds + post_seconds
        )
        self.event_store = event_store
        self.whatsapp_notifier = whatsapp_notifier
        self.camera_info = dict(camera_info or {})   # camera_id / camera_name
        self.fps = 25.0
        self.frame_queue = queue.Queue(maxsize=queue_size)
        self.save_queue = queue.Queue()

        # Stores (source_time, JPEG-encoded frame).
        self.frames = deque()
        self.pending_events = {}
        self.clip_status = {}

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.buffer_done = threading.Event()

        self.latest_source_time = -1.0
        self.dropped_frames = 0

        self.buffer_thread = None
        self.save_thread = None

    def start(self):
        os.makedirs(self.output_dir, exist_ok=True)

        self.buffer_thread = threading.Thread(
            target=self._buffer_worker,
            daemon=True,
        )
        self.save_thread = threading.Thread(
            target=self._save_worker,
            daemon=True,
        )

        self.buffer_thread.start()
        self.save_thread.start()

    def set_fps(self, fps):
        if fps and fps > 0:
            self.fps = float(fps)

    def add_frame(self, frame_index, frame):
        """Non-blocking frame submission from the capture thread."""
        if self.stop_event.is_set():
            return False

        source_time = frame_index / self.fps

        try:
            self.frame_queue.put_nowait(
                (source_time, frame.copy())
            )
            return True
        except queue.Full:
            self.dropped_frames += 1
            return False

    def trigger_event(self, source_time, event_id, metadata=None):
        """Register a clip request using the AlertLogger event ID."""
        if source_time is None or source_time < 0 or not event_id:
            return None

        event = {
            "event_id": event_id,
            "source_time": float(source_time),
            "metadata": metadata or {},
        }

        with self.lock:
            self.pending_events[event_id] = event
            self.clip_status[event_id] = {
                "event_id": event_id,
                "status": "recording",
                "clip_path": None,
                "error": None,
            }

        return event_id

    def _update_event_store(self, event_id, status, path=None):
        """Persist clip status against the original alert event."""
        if self.event_store is None:
            return

        try:
            updated = self.event_store.update_clip(
                event_id,
                status,
                path,
            )

            if not updated:
                print(
                    "[EventClipExtractor] Event not found in store: "
                    f"{event_id}"
                )

        except Exception as exc:
            print(
                "[EventClipExtractor] Could not update event store "
                f"for {event_id}: {exc}"
            )

    def _collect_ready_locked(self, force=False):
        """Move completed event clips to the separate save worker."""
        for event_id, event in list(self.pending_events.items()):
            event_end = event["source_time"] + self.post_seconds

            if not force and self.latest_source_time < event_end:
                continue

            event_start = event["source_time"] - self.pre_seconds

            selected_frames = [
                (timestamp, jpeg)
                for timestamp, jpeg in self.frames
                if event_start <= timestamp <= event_end
            ]

            if not selected_frames:
                self.clip_status[event_id].update({
                    "status": "failed",
                    "error": "No frames available for this event.",
                })
                self._update_event_store(event_id, "failed")
                del self.pending_events[event_id]
                continue

            self.clip_status[event_id]["status"] = "queued"

            self.save_queue.put({
                "event": event,
                "frames": selected_frames,
                "fps": self.fps,
            })

            del self.pending_events[event_id]

    def _buffer_worker(self):
        while (
            not self.stop_event.is_set()
            or not self.frame_queue.empty()
        ):
            try:
                source_time, frame = self.frame_queue.get(timeout=0.1)
            except queue.Empty:
                with self.lock:
                    self._collect_ready_locked()
                continue

            try:
                success, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )

                if not success:
                    continue

                with self.lock:
                    self.frames.append(
                        (source_time, encoded.tobytes())
                    )
                    self.latest_source_time = source_time

                    cutoff = source_time - self.retention_seconds

                    while (
                        self.frames
                        and self.frames[0][0] < cutoff
                    ):
                        self.frames.popleft()

                    self._collect_ready_locked()

            finally:
                self.frame_queue.task_done()

        # Finalize pending events with footage available at shutdown.
        with self.lock:
            self._collect_ready_locked(force=True)

        self.buffer_done.set()

    def _save_worker(self):
        while (
            not self.buffer_done.is_set()
            or not self.save_queue.empty()
        ):
            try:
                task = self.save_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                self._save_clip(task)
            finally:
                self.save_queue.task_done()

    def _save_clip(self, task):
        event = task["event"]
        event_id = event["event_id"]
        frames = task["frames"]
        fps = task["fps"]

        clip_path = os.path.join(
            self.output_dir,
            f"{event_id}.mp4",
        )

        writer = None

        try:
            first_frame = cv2.imdecode(
                np.frombuffer(frames[0][1], dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )

            if first_frame is None:
                raise RuntimeError("Could not decode the first frame.")

            height, width = first_frame.shape[:2]

            writer = cv2.VideoWriter(
                clip_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )

            if not writer.isOpened():
                raise RuntimeError("Could not initialize MP4 writer.")

            for _, jpeg in frames:
                frame = cv2.imdecode(
                    np.frombuffer(jpeg, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )

                if frame is not None:
                    writer.write(frame)

            writer.release()
            writer = None

            # OpenCV's mp4v is not playable in browsers; convert to H.264.
            self._to_h264(clip_path)

            metadata_path = os.path.join(
                self.output_dir,
                f"{event_id}.json",
            )

            metadata = {
                "event_id": event_id,
                "event_source_time": event["source_time"],
                "pre_seconds": self.pre_seconds,
                "post_seconds": self.post_seconds,
                "fps": fps,
                "frame_count": len(frames),
                "clip_path": clip_path,
                "metadata": event["metadata"],
            }

            with open(metadata_path, "w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=2, default=str)

            with self.lock:
                self.clip_status[event_id].update({
                    "status": "saved",
                    "clip_path": clip_path,
                    "metadata_path": metadata_path,
                })

            self._update_event_store(
                event_id,
                "saved",
                clip_path,
            )

            if self.whatsapp_notifier is not None:
                # fusion_loop's metadata has no "event_record" key, so fall back
                # to the metadata itself (fused/smoothed score, model scores).
                record = dict(
                    event["metadata"].get("event_record")
                    or event["metadata"]
                )
                record.setdefault("source_time", event["source_time"])
                record.update(self.camera_info)
                # Background thread: a slow Twilio call must not block saving.
                self.whatsapp_notifier.send_alert_async(
                    event_id, record, clip_path
                )

            print(f"[EventClipExtractor] Saved: {clip_path}")

        except Exception as exc:
            if writer is not None:
                writer.release()

            with self.lock:
                self.clip_status[event_id].update({
                    "status": "failed",
                    "error": str(exc),
                })

            self._update_event_store(event_id, "failed")

            print(f"[EventClipExtractor] Failed {event_id}: {exc}")

    @staticmethod
    def _to_h264(clip_path):
        """Re-encode in place to browser-playable H.264. If ffmpeg is missing
        or fails, the original file is kept."""
        tmp = clip_path + ".h264.mp4"
        try:
            result = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", clip_path,
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-preset", "veryfast", "-movflags", "+faststart", tmp],
                capture_output=True, timeout=120,
            )
            if result.returncode == 0 and os.path.isfile(tmp):
                os.replace(tmp, clip_path)
            else:
                print("[EventClipExtractor] H.264 conversion failed; "
                      "keeping original clip.")
        except Exception as exc:
            print(f"[EventClipExtractor] H.264 conversion skipped: {exc}")
        finally:
            if os.path.isfile(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    def get_clip_status(self, event_id):
        with self.lock:
            status = self.clip_status.get(event_id)
            return dict(status) if status else None

    def get_all_status(self):
        with self.lock:
            return [dict(item) for item in self.clip_status.values()]

    def stop(self):
        self.stop_event.set()

        if self.buffer_thread is not None:
            self.buffer_thread.join()

        if self.save_thread is not None:
            self.save_thread.join()