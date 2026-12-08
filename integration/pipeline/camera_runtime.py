"""
pipeline/camera_runtime.py — Per-camera runtime management for the website.

This does NOT change any inference, synchronisation or fusion logic. It reuses
the exact loop functions from pipeline/orchestrator.py (dl/ml/ast inference
loops, fusion_loop, runtime_status_publisher, SharedScoreState) and only does
what orchestrator.main() does, but:

  * as an object that can be started / stopped from a web request,
  * with models loaded ONCE and shared (SharedModels),
  * with all mutable per-stream state (buffers, shared score state, EMA,
    alert logger, fusion engine, clip extractor) owned per camera,
  * publishing live results through `LiveResultState`, which has the same
    `update(...)` signature as pipeline.live_display.DisplayState, so
    fusion_loop(display_state=...) feeds it without any change to fusion_loop.

The single RTSP connection is the existing VideoCaptureThread; frames for the
browser are read from its `get_latest_frame()` (no second connection).
"""

import torch  # noqa: F401  keep first (Windows DLL load order)

import os
import re
import time
import queue
import threading
from typing import Optional

import cv2

import config
from pipeline.stream_buffers import VideoBuffer, AudioBuffer
from pipeline.rtsp_capture import create_capture_threads
from pipeline.alert_logger import AlertLogger
from pipeline.event_clip_extractor import EventClipExtractor
from pipeline.notifier_factory import build_notifier, selected_channel
from pipeline.system_status import SystemStatus
from fusion.fusion_engine import FusionEngine, EMASmoother
from pipeline.orchestrator import (
    MODEL_ORDER,
    SharedScoreState,
    dl_inference_loop,
    ml_inference_loop,
    ast_inference_loop,
    fusion_loop,
    runtime_status_publisher,
)
from wrappers.dl_wrapper import DLWrapper
from wrappers.ast_wrapper import ASTWrapper
from wrappers.ml_wrapper import MLWrapper


MAX_CAMERAS = int(os.environ.get("MAX_CAMERAS", "1"))   # validate with 1 first


def _clean(v):
    """JSON-safe number (NaN -> None)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def _mask_source(src):
    return re.sub(r"://[^/@]+@", "://***@", str(src))


def _parse_source(src):
    try:
        return int(src)          # webcam index
    except (TypeError, ValueError):
        return src


# ============================================================
# Models: loaded once, shared by every camera
# ============================================================

class SharedModels:
    def __init__(self, enable_audio=True):
        print("[Runtime] Loading DL model...")
        self.dl = DLWrapper()
        print("[Runtime] Loading ML model...")
        self.ml = MLWrapper()
        self.ast = None
        if enable_audio:
            print("[Runtime] Loading AST model...")
            self.ast = ASTWrapper()


# ============================================================
# Live result hand-off (duck-types DisplayState.update)
# ============================================================

class LiveResultState:
    def __init__(self):
        self._lock = threading.Lock()
        self._latest = None
        self._subs = set()

    # Same positional signature fusion_loop uses for DisplayState.update
    def update(self, event_no, fused, smoothed, state, calibrated,
               weights_used, anchor_name, ages, lag, alerted):
        payload = {
            "event": int(event_no),
            "timestamp": time.time(),
            "fused": _clean(fused),
            "smoothed": _clean(smoothed),
            "state": str(state),
            "components": {n: _clean(calibrated.get(n)) for n in MODEL_ORDER},
            "weights_used": list(weights_used) if weights_used else [],
            "anchor": anchor_name,
            "ages": {k: _clean(v) for k, v in (ages or {}).items()},
            "lag": _clean(lag),
            "alerted": bool(alerted),
        }
        with self._lock:
            self._latest = payload
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass

    def latest(self):
        with self._lock:
            return self._latest

    def subscribe(self):
        q = queue.Queue(maxsize=20)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q):
        with self._lock:
            self._subs.discard(q)


# ============================================================
# One camera
# ============================================================

class CameraRuntime:
    def __init__(self, camera_id, source, models: SharedModels, enable_audio=True, loop=False,
                 camera_name=None):
        self.loop = bool(loop)
        self.camera_id = str(camera_id)
        self.camera_name = camera_name or self.camera_id
        self.source = _parse_source(source)
        self.models = models
        self.enable_audio = enable_audio and models.ast is not None

        self.state = "starting"          # starting | running | stopped | error
        self.error: Optional[str] = None
        self.started_at = None
        self.running = False

        self.stop_event = threading.Event()
        self.results = LiveResultState()

        self.video_thread = None
        self.audio_thread = None
        self.shared_state = SharedScoreState()
        self._threads = []
        self._runner = None
        self._clip_extractor = None
        self._status_writer = None

    # ---------------- lifecycle ----------------

    def start(self):
        self.started_at = time.time()
        self.running = True

        fusion_engine = FusionEngine()
        ema = EMASmoother()
        alert_logger = AlertLogger(camera_id=self.camera_id,
                                   camera_name=self.camera_name)

        notifier = build_notifier(alert_logger.event_store)
        print(f"[Runtime:{self.camera_id}] Alert notifications via: {selected_channel()}")
        # Same clip folder as orchestrator.py so the alerts API finds clips
        # exactly where it does today (event IDs name the files).
        self._clip_extractor = EventClipExtractor(
            output_dir=config.EVENT_CLIP_DIR,
            pre_seconds=config.EVENT_PRE_SECONDS,
            post_seconds=config.EVENT_POST_SECONDS,
            queue_size=config.EVENT_CLIP_QUEUE_SIZE,
            event_store=alert_logger.event_store,
            whatsapp_notifier=notifier,
            camera_info={"camera_id": self.camera_id,
                         "camera_name": self.camera_name},
        )
        self._clip_extractor.start()

        video_buffer = VideoBuffer(maxlen=config.DL_NUM_FRAMES)
        audio_buffer = AudioBuffer(sample_rate=config.AST_SAMPLE_RATE,
                                   duration_s=config.AST_DURATION_S)

        status_dir = os.path.join(config.LOG_DIR, "cameras", self.camera_id)
        os.makedirs(status_dir, exist_ok=True)
        self._status_writer = SystemStatus(os.path.join(status_dir, "system_status.json"))
        self._status_writer.update("pipeline", {"status": "starting", "started_at": time.time()})

        self.video_thread, self.audio_thread = create_capture_threads(
            self.source, video_buffer, audio_buffer,
            loop=self.loop, enable_audio=self.enable_audio,
            frame_sink=self._clip_extractor,
        )
        self.video_thread.start()
        if self.audio_thread is not None:
            self.audio_thread.start()

        max_age = getattr(config, "MAX_SCORE_AGE_S", 3.0)
        align_skew = getattr(config, "LIVE_ALIGN_SKEW_S", 0.0)

        dl_t = threading.Thread(target=dl_inference_loop, name=f"DL-{self.camera_id}", daemon=True,
                                args=(video_buffer, self.models.dl, self.shared_state, self.stop_event, max_age))
        ml_t = threading.Thread(target=ml_inference_loop, name=f"ML-{self.camera_id}", daemon=True,
                                args=(video_buffer, self.models.ml, self.shared_state, self.stop_event, max_age))
        model_threads = {"dl": dl_t, "ml": ml_t}

        if self.audio_thread is not None:
            at, vt = self.audio_thread, self.video_thread

            def _audio_offset():
                if getattr(vt, "is_file", True):
                    return 0.0
                if at.first_wall is not None and vt.first_wall is not None:
                    return at.first_wall - vt.first_wall
                return 0.0

            ast_t = threading.Thread(target=ast_inference_loop, name=f"AST-{self.camera_id}", daemon=True,
                                     args=(audio_buffer, self.models.ast, self.shared_state,
                                           self.stop_event, _audio_offset))
            model_threads["ast"] = ast_t
        else:
            self._status_writer.set_model("ast", "disabled")

        self._model_threads = model_threads
        for t in model_threads.values():
            t.start()

        pub = threading.Thread(
            target=runtime_status_publisher, name=f"Status-{self.camera_id}", daemon=True,
            args=(self._status_writer, self.video_thread, self.audio_thread,
                  model_threads, self.shared_state, self.stop_event, self.source))
        pub.start()
        self._threads = list(model_threads.values()) + [pub]

        def _run():
            try:
                fusion_loop(
                    self.shared_state, fusion_engine, ema, alert_logger,
                    self.stop_event, self.video_thread,
                    poll_interval=0.1, max_age=max_age, align_skew=align_skew,
                    display_state=self.results, clip_extractor=self._clip_extractor,
                )
                if not self.stop_event.is_set():
                    self.state = "error"
                    self.error = self.error or "Video source ended or could not be opened."
            except Exception as exc:                       # noqa: BLE001
                self.state = "error"
                self.error = str(exc)
            finally:
                self._teardown()

        self._runner = threading.Thread(target=_run, name=f"Fusion-{self.camera_id}", daemon=True)
        self._runner.start()
        self.state = "running"

    def stop(self, timeout=10.0):
        self.stop_event.set()
        if self._runner is not None:
            self._runner.join(timeout=timeout)
        if self.state != "error":
            self.state = "stopped"

    def _teardown(self):
        self.running = False
        self.stop_event.set()
        try:
            if self.video_thread is not None:
                self.video_thread.stop()
            if self.audio_thread is not None:
                self.audio_thread.stop()
            if self.video_thread is not None:
                self.video_thread.join(timeout=3.0)
            if self.audio_thread is not None:
                self.audio_thread.join(timeout=3.0)
            if self._clip_extractor is not None:
                self._clip_extractor.stop()
            if self._status_writer is not None:
                self._status_writer.update("pipeline", {"status": "stopped"})
                self._status_writer.publish()
        except Exception as exc:                           # noqa: BLE001
            print(f"[Runtime:{self.camera_id}] teardown error: {exc}")
        if self.state == "running":
            self.state = "stopped"

    # ---------------- reading ----------------

    def get_frame_jpeg(self, max_width=960, quality=70):
        if self.video_thread is None:
            return None
        frame = self.video_thread.get_latest_frame()
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if w > max_width:
            frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def status(self):
        vt, at = self.video_thread, self.audio_thread
        now = time.time()
        latest = self.shared_state.snapshot()

        models = {}
        for name in MODEL_ORDER:
            th = getattr(self, "_model_threads", {}).get(name)
            if th is None:
                models[name] = {"state": "disabled", "last_inference_at": None}
            elif not th.is_alive():
                models[name] = {"state": "stopped", "last_inference_at": None}
            elif name not in latest:
                models[name] = {"state": "waiting", "last_inference_at": None}
            else:
                age = now - latest[name].completed_at
                models[name] = {"state": "stale" if age > 10 else "running",
                                "last_inference_at": latest[name].completed_at}

        frames = getattr(vt, "frames_read", 0) if vt else 0
        if self.state == "running" and frames == 0:
            video_state = "connecting"
        else:
            video_state = getattr(vt, "connection_state", None) or ("streaming" if frames else "stopped")

        fusion = self.shared_state.fusion_snapshot()
        return {
            "camera_id": self.camera_id,
            "state": self.state,
            "error": self.error,
            "source": _mask_source(self.source),
            "started_at": self.started_at,
            "video": {"status": video_state, "frames_read": frames},
            "audio": {"status": "disabled" if at is None else
                      (getattr(at, "connection_state", None) or
                       ("flowing" if at.audio_available.is_set() else "waiting"))},
            "models": models,
            "fusion": fusion,
        }


# ============================================================
# Manager
# ============================================================

class CameraRuntimeManager:
    def __init__(self, enable_audio=True):
        self._lock = threading.RLock()
        self._enable_audio = enable_audio
        self._models: Optional[SharedModels] = None
        self.runtimes = {}

    def load_models(self):
        with self._lock:
            if self._models is None:
                self._models = SharedModels(enable_audio=self._enable_audio)

    def start(self, camera_id, source, enable_audio=True, loop=False,
              camera_name=None):
        with self._lock:
            self.load_models()
            cid = str(camera_id)
            existing = self.runtimes.get(cid)
            if existing is not None and existing.running:
                return existing.status()
            active = [r for r in self.runtimes.values() if r.running]
            if len(active) >= MAX_CAMERAS:
                raise RuntimeError(f"Maximum of {MAX_CAMERAS} concurrent camera(s) reached.")
            rt = CameraRuntime(cid, source, self._models, enable_audio=enable_audio,
                               loop=loop, camera_name=camera_name)
            self.runtimes[cid] = rt
            rt.start()
            return rt.status()

    def stop(self, camera_id):
        with self._lock:
            rt = self.runtimes.get(str(camera_id))
        if rt is None:
            return None
        rt.stop()
        return rt.status()

    def get(self, camera_id):
        return self.runtimes.get(str(camera_id))

    def status(self, camera_id):
        rt = self.get(camera_id)
        if rt is None:
            return {"camera_id": str(camera_id), "state": "stopped", "error": None}
        return rt.status()

    def shutdown(self):
        for rt in list(self.runtimes.values()):
            rt.stop(timeout=5.0)