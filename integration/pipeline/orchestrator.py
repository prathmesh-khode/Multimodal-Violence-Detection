
"""
pipeline/orchestrator.py — Main entry point for multimodal violence detection.

Runs:
  - RTSP/webcam/file video and audio capture
  - Independent DL, AST and ML inference threads
  - Timestamp-aware prediction synchronization
  - Calibrated score fusion and EMA smoothing
  - Alert logging and event clip extraction
  - Runtime status publishing for the monitoring backend

Runtime status is written to config.LOG_DIR/system_status.json.
It does not participate in inference or fusion decisions.
"""

import os
import sys
import time
import argparse
import itertools
import threading
import signal
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import torch  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from pipeline.stream_buffers import VideoBuffer, AudioBuffer
from pipeline.rtsp_capture import create_capture_threads
from pipeline.alert_logger import AlertLogger
from pipeline.event_clip_extractor import EventClipExtractor
from pipeline.whatsapp_notifier import WhatsAppNotifier
from pipeline.system_status import SystemStatus
from fusion.fusion_engine import FusionEngine, EMASmoother

from wrappers.dl_wrapper import DLWrapper
from wrappers.ast_wrapper import ASTWrapper
from wrappers.ml_wrapper import MLWrapper


MODEL_ORDER = ("dl", "ast", "ml")
_id_counter = itertools.count(1)

TIMING = {
    "t_start": None,
    "t_ready": None,
    "t_first_output": None,
    "t_end": None,
    "video_seconds": None,
}

LAG_SAMPLES = []


def _since_start():
    t0 = TIMING["t_ready"]
    return time.time() - t0 if t0 is not None else float("nan")


def _mark_first_output():
    if TIMING["t_first_output"] is None:
        TIMING["t_first_output"] = time.time()


# ============================================================
# Prediction state
# ============================================================

@dataclass
class Prediction:
    id: int
    score: float
    source_start: Optional[float]
    source_end: Optional[float]
    completed_at: float
    latency: float

    def overlaps(self, other: "Prediction", skew: float = 0.0) -> bool:
        if self.source_start is None or other.source_start is None:
            return False

        return (
            self.source_start < other.source_end + skew
            and other.source_start < self.source_end + skew
        )


class SharedScoreState:
    def __init__(self, history_seconds=20.0):
        self.lock = threading.Lock()

        self.latest = {}
        self.history = {n: [] for n in MODEL_ORDER}
        self.history_seconds = history_seconds

        self.stats = {
            n: {"count": 0, "lat_sum": 0.0, "lat_max": 0.0}
            for n in MODEL_ORDER
        }

        # Runtime fusion statistics.
        self.last_fusion_at = None
        self.fusion_events = 0

    def set(self, name, score, source_interval, latency):
        start, end = (
            source_interval if source_interval else (None, None)
        )

        pred = Prediction(
            id=next(_id_counter),
            score=float(score),
            source_start=start,
            source_end=end,
            completed_at=time.time(),
            latency=latency,
        )

        with self.lock:
            self.latest[name] = pred

            hist = self.history[name]
            hist.append(pred)

            cutoff_source = (
                end - self.history_seconds if end is not None else None
            )

            if cutoff_source is not None:
                while (
                    len(hist) > 1
                    and hist[0].source_end is not None
                    and hist[0].source_end < cutoff_source
                ):
                    hist.pop(0)

            elif len(hist) > 500:
                hist.pop(0)

            stats = self.stats[name]
            stats["count"] += 1
            stats["lat_sum"] += latency
            stats["lat_max"] = max(stats["lat_max"], latency)

        return pred

    def snapshot(self):
        with self.lock:
            return dict(self.latest)

    def history_snapshot(self):
        with self.lock:
            return {
                n: list(preds)
                for n, preds in self.history.items()
            }

    def mark_fusion(self):
        """Record a successful fusion operation."""
        with self.lock:
            self.last_fusion_at = time.time()
            self.fusion_events += 1

    def fusion_snapshot(self):
        with self.lock:
            return {
                "last_fusion_at": self.last_fusion_at,
                "fusion_events": self.fusion_events,
            }


# ============================================================
# Prediction synchronization
# ============================================================

def select_aligned_predictions(
    snapshot,
    max_age,
    now,
    max_skew=0.0,
):
    fresh = {
        n: p
        for n, p in snapshot.items()
        if now - p.completed_at <= max_age
    }

    if not fresh:
        return {}, None

    anchor_name = max(
        fresh,
        key=lambda n: fresh[n].completed_at,
    )

    anchor = fresh[anchor_name]
    aligned = {anchor_name: anchor}

    for name, pred in fresh.items():
        if name == anchor_name:
            continue

        if pred.source_start is None or anchor.source_start is None:
            continue

        if pred.overlaps(anchor, max_skew):
            aligned[name] = pred

    return aligned, anchor_name


def signature_of(aligned):
    return tuple(
        sorted((name, pred.id) for name, pred in aligned.items())
    )


# ============================================================
# Inference loops
# ============================================================

_err_counts = defaultdict(int)


def _log_error(tag, exc):
    _err_counts[tag] += 1
    count = _err_counts[tag]

    if count <= 3 or count % 50 == 0:
        print(f"\n[{tag} loop] inference error (#{count}): {exc}")


def _video_inference_loop(
    name,
    video_buffer,
    model,
    shared_state,
    stop_event,
    get_window,
    max_window_age,
):
    stride = max(1, int(config.VIDEO_STRIDE))
    last_consumed = 0

    while not stop_event.is_set():
        count = video_buffer.get_frame_count()

        if count - last_consumed < stride or not video_buffer.is_ready():
            stop_event.wait(0.01)
            continue

        last_consumed = count
        window, interval = get_window()

        if window is None:
            continue

        t0 = time.time()

        try:
            score = model.predict(window)
        except Exception as exc:
            _log_error(name.upper(), exc)
            continue

        latency = time.time() - t0

        if latency > max_window_age:
            _log_error(
                f"{name.upper()}-slow",
                f"inference took {latency:.2f}s "
                f"(> {max_window_age:.2f}s budget); score dropped",
            )
            continue

        shared_state.set(name, score, interval, latency)


def dl_inference_loop(
    video_buffer,
    dl_model,
    shared_state,
    stop_event,
    max_window_age=3.0,
):
    _video_inference_loop(
        "dl",
        video_buffer,
        dl_model,
        shared_state,
        stop_event,
        video_buffer.get_dl_window,
        max_window_age,
    )


def ml_inference_loop(
    video_buffer,
    ml_model,
    shared_state,
    stop_event,
    max_window_age=3.0,
):
    _video_inference_loop(
        "ml",
        video_buffer,
        ml_model,
        shared_state,
        stop_event,
        video_buffer.get_raw_window,
        max_window_age,
    )


def ast_inference_loop(
    audio_buffer,
    ast_model,
    shared_state,
    stop_event,
    offset_fn=None,
):
    min_new = int(
        audio_buffer.sr * config.INFERENCE_INTERVAL_AUDIO * 0.9
    )

    last_total = 0

    while not stop_event.is_set():
        total = audio_buffer.get_total_samples()

        if (
            audio_buffer.is_ready(min_seconds=2.0)
            and total - last_total >= min_new
        ):
            last_total = total
            waveform, interval = audio_buffer.get_window()

            if offset_fn is not None and interval is not None:
                offset = offset_fn()
                interval = (
                    interval[0] + offset,
                    interval[1] + offset,
                )

            t0 = time.time()

            try:
                score = ast_model.predict(waveform)

                shared_state.set(
                    "ast",
                    score,
                    interval,
                    time.time() - t0,
                )

            except Exception as exc:
                _log_error("AST", exc)

        else:
            stop_event.wait(0.02)


# ============================================================
# Runtime status publisher
# ============================================================

def runtime_status_publisher(
    status,
    video_thread,
    audio_thread,
    model_threads,
    shared_state,
    stop_event,
    source,
):
    """
    Periodically publishes actual capture, inference and fusion status.

    This function only reads runtime state. It does not modify
    model execution, synchronization or fusion behavior.
    """

    while not stop_event.is_set():
        # Video capture status.
        status.update("video", {
            "status": getattr(video_thread, "connection_state", "unknown"),
            "source": str(source),
            "frames_read": video_thread.frames_read,
            "last_frame_at": getattr(video_thread, "last_frame_at", None),
            "reconnect_count": getattr(video_thread, "reconnect_count", 0),
            "error": getattr(video_thread, "error", None),
        })

        # Audio capture status.
        if audio_thread is None:
            audio_values = {
                "status": "disabled",
                "samples_read": 0,
                "last_audio_at": None,
                "reconnect_count": 0,
                "error": None,
            }
        else:
            audio_values = {
                "status": getattr(audio_thread, "connection_state", "unknown"),
                "samples_read": audio_thread.total_samples,
                "last_audio_at": getattr(audio_thread, "last_audio_at", None),
                "reconnect_count": getattr(audio_thread, "reconnect_count", 0),
                "error": getattr(audio_thread, "error", None),
            }

        status.update("audio", audio_values)

        # Model status.
        latest = shared_state.snapshot()
        now = time.time()

        for name, thread in model_threads.items():
            if not thread.is_alive():
                model_state = "stopped"
            elif name not in latest:
                model_state = "waiting"
            elif now - latest[name].completed_at > 10:
                model_state = "stale"
            else:
                model_state = "running"

            prediction_time = (
                latest[name].completed_at
                if name in latest
                else None
            )

            status.set_model(
                name,
                model_state,
                last_inference_at=prediction_time,
            )

        # Fusion status.
        fusion = shared_state.fusion_snapshot()

        if not any(t.is_alive() for t in model_threads.values()):
            fusion_state = "stopped"
        elif fusion["last_fusion_at"] is None:
            fusion_state = "waiting"
        elif now - fusion["last_fusion_at"] > 10:
            fusion_state = "stale"
        else:
            fusion_state = "active"

        status.update("fusion", {
            "status": fusion_state,
            "last_fusion_at": fusion["last_fusion_at"],
            "fusion_events": fusion["fusion_events"],
        })

        # Pipeline lifecycle.
        status.update("pipeline", {
            "status": "running",
        })

        status.publish()
        stop_event.wait(1.0)


# ============================================================
# Live fusion loop
# ============================================================

def fusion_loop(
    shared_state,
    fusion_engine,
    ema,
    alert_logger,
    stop_event,
    video_thread,
    poll_interval=0.1,
    max_age=3.0,
    drain_s=1.5,
    align_skew=0.0,
    display_state=None,
    clip_extractor=None,
):
    last_signature = None
    ticks_per_state = defaultdict(int)

    fusion_events = 0
    skipped_unaligned = 0
    peak_smoothed = 0.0
    end_deadline = None
    event_rows = []

    while not stop_event.is_set():
        if video_thread.finished.is_set():
            if end_deadline is None:
                end_deadline = time.time() + drain_s
            elif time.time() >= end_deadline:
                break

        now = time.time()

        snapshot = shared_state.snapshot()

        aligned, anchor_name = select_aligned_predictions(
            snapshot,
            max_age,
            now,
            align_skew,
        )

        if not aligned:
            print(
                "\r[Fusion] Waiting for a fresh prediction...".ljust(110),
                end="",
                flush=True,
            )
            stop_event.wait(poll_interval)
            continue

        sig = signature_of(aligned)

        if sig == last_signature:
            stop_event.wait(poll_interval)
            continue

        last_signature = sig

        raw = {
            name: pred.score
            for name, pred in aligned.items()
        }

        result = fusion_engine.fuse_available(raw)

        if result is None:
            stop_event.wait(poll_interval)
            continue

        fused, calibrated, weights_used = result

        shared_state.mark_fusion()

        smoothed = ema.update(fused)

        _mark_first_output()

        fusion_events += 1
        peak_smoothed = max(peak_smoothed, smoothed)
    
        
        components = {
            name: calibrated.get(name, float("nan"))
            for name in MODEL_ORDER
        }

        # Use the source timestamp of the aligned anchor prediction.
        anchor_end = aligned[anchor_name].source_end

        # Exactly one alert-state update per newly fused prediction.
        alerted = alert_logger.maybe_alert(
            smoothed,
            components,
            source_time=anchor_end,
        )
        ticks_per_state[alert_logger.state] += 1

        now_s = _since_start()
        if (
            not getattr(video_thread, "is_file", True)
            and getattr(video_thread, "first_wall", None)
        ):
            now_s = time.time() - video_thread.first_wall

        # Request one clip only for a newly logged alert event.
        if (
            alerted
            and clip_extractor is not None
            and anchor_end is not None
        ):
            event_id = alert_logger.last_event_id
            if event_id:
                clip_id = clip_extractor.trigger_event(
                    source_time=anchor_end,
                    event_id=event_id,
                    metadata={
                        "state": alert_logger.state,
                        "fused_score": float(fused),
                        "smoothed_score": float(smoothed),
                        "model_scores": {
                            name: float(score)
                            for name, score in components.items()
                            if score == score
                        },
                    },
                )
                if clip_id:
                    print(
                        f"\n[Alert] Event clip requested: {clip_id}"
                    )

        lag = (
            now_s - anchor_end
            if anchor_end is not None
            else float("nan")
        )

        if lag == lag:
            LAG_SAMPLES.append(lag)

        if display_state is not None:
            display_state.update(
                fusion_events,
                fused,
                smoothed,
                alert_logger.state,
                calibrated,
                weights_used,
                anchor_name,
                {
                    name: now_s - aligned[name].source_end
                    for name in aligned
                    if aligned[name].source_end is not None
                },
                lag,
                bool(alerted),
            )

        event_rows.append({
            "event": fusion_events,
            "emitted_at_s": round(now_s, 3),
            "anchor": anchor_name,
            "output_lag_s": round(lag, 3),
            "fused": fused,
            "smoothed": smoothed,
            "state": alert_logger.state,
            **{
                f"{name}_score": calibrated.get(name)
                for name in MODEL_ORDER
            },
            **{
                f"{name}_age_s": (
                    round(now_s - aligned[name].source_end, 3)
                    if name in aligned
                    and aligned[name].source_end is not None
                    else None
                )
                for name in MODEL_ORDER
            },
        })

        dropped = [
            name
            for name in snapshot
            if name not in aligned
        ]

        if dropped:
            skipped_unaligned += len(dropped)

        parts = []

        for name in MODEL_ORDER:
            if name in aligned:
                pred = aligned[name]
                mark = "" if name in weights_used else "*"

                src = (
                    f"[{pred.source_start:.1f}-{pred.source_end:.1f}s]"
                    if pred.source_start is not None
                    else ""
                )

                tag = "(anchor)" if name == anchor_name else ""

                parts.append(
                    f"{name}={calibrated[name]:.2f}{src}{tag}{mark}"
                )
            else:
                parts.append(f"{name}=---")

        print(
            f"\r[Fusion #{fusion_events}] "
            f"raw={fused:.3f} smoothed={smoothed:.3f} "
            f"state={alert_logger.state:<10} "
            + " ".join(parts)
            + "  ",
            end="",
            flush=True,
        )

        stop_event.wait(poll_interval)

    return {
        "ticks_per_state": dict(ticks_per_state),
        "peak_smoothed": peak_smoothed,
        "fusion_events": fusion_events,
        "predictions_excluded_for_misalignment": skipped_unaligned,
        "event_rows": event_rows,
    }


# ============================================================
# Per-second fusion helpers
# ============================================================

def best_for_second(predictions, second, bin_seconds=1.0):
    bin_start = second
    bin_end = second + bin_seconds

    best = None
    best_overlap = 0.0

    for pred in predictions:
        if (
            pred.source_start is None
            or pred.source_end is None
        ):
            continue

        overlap = (
            min(pred.source_end, bin_end)
            - max(pred.source_start, bin_start)
        )

        if overlap > best_overlap:
            best = pred
            best_overlap = overlap

    return best


def per_second_fusion_loop(
    shared_state,
    fusion_engine,
    ema,
    alert_logger,
    stop_event,
    video_thread,
    bin_seconds=1.0,
    lag_seconds=1.5,
    poll_interval=0.2,
    drain_s=3.0,
):
    next_second = [0]
    results = []
    end_deadline = None

    def _finalize_tail():
        history = shared_state.history_snapshot()

        while True:
            per_model = {
                name: best_for_second(
                    history.get(name, []),
                    next_second[0],
                    bin_seconds,
                )
                for name in MODEL_ORDER
            }

            per_model = {
                name: pred
                for name, pred in per_model.items()
                if pred is not None
            }

            if not per_model:
                return

            raw = {
                name: pred.score
                for name, pred in per_model.items()
            }

            result = fusion_engine.fuse_available(raw)

            if result is None:
                return

            fused, calibrated, weights_used = result

            shared_state.mark_fusion()

            smoothed = ema.update(fused)

            _mark_first_output()

            components = {
                name: calibrated.get(name, float("nan"))
                for name in MODEL_ORDER
            }

            alert_logger.maybe_alert(smoothed, components)

            results.append({
                "second": next_second[0],
                "fused": fused,
                "smoothed": smoothed,
                "state": alert_logger.state,
                **{
                    f"{name}_score": calibrated.get(name)
                    for name in MODEL_ORDER
                },
                **{
                    f"{name}_window": (
                        f"[{per_model[name].source_start:.2f}-"
                        f"{per_model[name].source_end:.2f}]"
                        if name in per_model
                        else None
                    )
                    for name in MODEL_ORDER
                },
                "emitted_at_s": round(_since_start(), 3),
                "output_lag_s": round(
                    _since_start()
                    - (next_second[0] + bin_seconds),
                    3,
                ),
            })

            parts = []

            for name in MODEL_ORDER:
                if name in per_model:
                    mark = "" if name in weights_used else "*"
                    win = (
                        f"[{per_model[name].source_start:.2f}-"
                        f"{per_model[name].source_end:.2f}]"
                    )
                    parts.append(
                        f"{name}={calibrated[name]:.2f}{win}{mark}"
                    )
                else:
                    parts.append(f"{name}=---")

            print(
                f"\r[Sec {next_second[0]:>4}] "
                f"fused={fused:.3f} smoothed={smoothed:.3f} "
                f"state={alert_logger.state:<10} "
                + " ".join(parts)
                + "  (tail)",
                end="\n",
                flush=True,
            )

            next_second[0] += 1

    while not stop_event.is_set():
        if video_thread.finished.is_set():
            if end_deadline is None:
                end_deadline = time.time() + drain_s
            elif time.time() >= end_deadline:
                _finalize_tail()
                break

        history = shared_state.history_snapshot()

        furthest_covered = min(
            (
                max(
                    (
                        pred.source_end
                        for pred in predictions
                        if pred.source_end is not None
                    ),
                    default=0.0,
                )
                for predictions in history.values()
                if predictions
            ),
            default=0.0,
        )

        if (
            furthest_covered
            < next_second[0] + bin_seconds + lag_seconds
        ):
            stop_event.wait(poll_interval)
            continue

        per_model = {}

        for name in MODEL_ORDER:
            best = best_for_second(
                history.get(name, []),
                next_second[0],
                bin_seconds,
            )

            if best is not None:
                per_model[name] = best

        if not per_model:
            next_second[0] += 1
            continue

        raw = {
            name: pred.score
            for name, pred in per_model.items()
        }

        result = fusion_engine.fuse_available(raw)

        if result is None:
            next_second[0] += 1
            continue

        fused, calibrated, weights_used = result

        shared_state.mark_fusion()

        smoothed = ema.update(fused)

        _mark_first_output()

        components = {
            name: calibrated.get(name, float("nan"))
            for name in MODEL_ORDER
        }

        alert_logger.maybe_alert(smoothed, components)

        row = {
            "second": next_second[0],
            "fused": fused,
            "smoothed": smoothed,
            "state": alert_logger.state,
            **{
                f"{name}_score": calibrated.get(name)
                for name in MODEL_ORDER
            },
            **{
                f"{name}_window": (
                    f"[{per_model[name].source_start:.2f}-"
                    f"{per_model[name].source_end:.2f}]"
                    if name in per_model
                    else None
                )
                for name in MODEL_ORDER
            },
            "emitted_at_s": round(_since_start(), 3),
            "output_lag_s": round(
                _since_start()
                - (next_second[0] + bin_seconds),
                3,
            ),
        }

        LAG_SAMPLES.append(row["output_lag_s"])
        results.append(row)

        parts = []

        for name in MODEL_ORDER:
            if name in per_model:
                mark = "" if name in weights_used else "*"
                parts.append(
                    f"{name}={calibrated[name]:.2f}"
                    f"{row[f'{name}_window']}{mark}"
                )
            else:
                parts.append(f"{name}=---")

        print(
            f"\r[Sec {next_second[0]:>4}] "
            f"fused={fused:.3f} smoothed={smoothed:.3f} "
            f"state={alert_logger.state:<10} "
            + " ".join(parts)
            + "  ",
            end="",
            flush=True,
        )

        next_second[0] += 1

    return {
        "mode": "per_second",
        "rows": results,
        "seconds_produced": len(results),
        "peak_smoothed": max(
            (row["smoothed"] for row in results),
            default=0.0,
        ),
        "ticks_per_state": {
            state: sum(
                1 for row in results
                if row["state"] == state
            )
            for state in {row["state"] for row in results}
        },
    }


# ============================================================
# Summary
# ============================================================

def print_summary(run_stats, shared_state):
    print("\n" + "-" * 60)
    print("  Run summary")
    print("-" * 60)

    if run_stats.get("mode") == "per_second":
        print("  Mode                            : per_second")
        print(
            f"  Seconds with a fused result      : "
            f"{run_stats['seconds_produced']}"
        )
        print(
            f"  Peak smoothed fused score        : "
            f"{run_stats['peak_smoothed']:.3f}"
        )
        print(
            f"  Seconds per state                : "
            f"{run_stats['ticks_per_state']}"
        )
    else:
        print("  Mode                            : live")
        print(
            f"  Peak smoothed fused score       : "
            f"{run_stats['peak_smoothed']:.3f}"
        )
        print(
            f"  Fusion + EMA updates performed   : "
            f"{run_stats['fusion_events']}"
        )
        print(
            f"  Predictions excluded (no overlap): "
            f"{run_stats['predictions_excluded_for_misalignment']}"
        )
        print(
            f"  Fusion ticks per state           : "
            f"{run_stats['ticks_per_state']}"
        )

    for name in MODEL_ORDER:
        stats = shared_state.stats[name]

        if stats["count"]:
            print(
                f"  {name.upper():<4} inferences: {stats['count']:>4}   "
                f"mean latency "
                f"{1000 * stats['lat_sum'] / stats['count']:>6.0f} ms   "
                f"max {1000 * stats['lat_max']:>6.0f} ms"
            )
        else:
            print(
                f"  {name.upper():<4} inferences:    0 "
                f" (never produced a score)"
            )

    timing = TIMING

    if (
        timing["t_start"] is not None
        and timing["t_ready"] is not None
    ):
        print(
            f"  Startup (model loading)          : "
            f"{timing['t_ready'] - timing['t_start']:>7.1f} s"
        )

        if timing["t_first_output"] is not None:
            print(
                f"  First output after capture start : "
                f"{timing['t_first_output'] - timing['t_ready']:>7.1f} s"
            )

        if timing["t_end"] is not None:
            processing = timing["t_end"] - timing["t_ready"]

            line = (
                f"  Processing time (capture -> last output): "
                f"{processing:.1f} s"
            )

            if timing["video_seconds"]:
                line += (
                    f" for {timing['video_seconds']:.1f} s of video "
                    f"({processing / timing['video_seconds']:.2f}x video length)"
                )

            print(line)

    if LAG_SAMPLES:
        samples = sorted(LAG_SAMPLES)
        count = len(samples)

        what = (
            "delay after each 1-s bin ended"
            if run_stats.get("mode") == "per_second"
            else "age of newest video frame in each output"
        )

        print(
            f"  Output lag ({what}): "
            f"mean {sum(samples) / count:.2f} s  "
            f"p95 {samples[int(0.95 * (count - 1))]:.2f} s  "
            f"max {samples[-1]:.2f} s  (n={count})"
        )

    print("-" * 60)


# ============================================================
# Main
# ============================================================

def main():
    TIMING["t_start"] = time.time()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default=config.RTSP_URL,
        help="RTSP URL, webcam index, or video file path",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="loop a video file forever",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="skip audio capture and AST",
    )
    parser.add_argument(
        "--max-score-age",
        type=float,
        default=getattr(config, "MAX_SCORE_AGE_S", 3.0),
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--fusion-mode",
        choices=["live", "per_second"],
        default="live",
    )
    parser.add_argument(
        "--per-second-csv",
        default=None,
    )
    parser.add_argument(
        "--align-skew",
        type=float,
        default=getattr(config, "LIVE_ALIGN_SKEW_S", 0.0),
    )
    parser.add_argument(
        "--live-csv",
        default=None,
    )
    parser.add_argument(
        "--display",
        action="store_true",
    )
    parser.add_argument(
        "--save-video",
        default=None,
    )
    parser.add_argument(
        "--listen",
        action="store_true",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--web",
        nargs="?",
        const=8080,
        type=int,
        default=None,
    )
    parser.add_argument(
        "--web-host",
        default="0.0.0.0",
    )
    parser.add_argument(
        "--web-token",
        default=None,
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=960,
    )
    parser.add_argument(
        "--display-delay",
        default="0",
    )

    args = parser.parse_args()

    source = args.source

    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    print("=" * 60)
    print("  Violence Detection — Multimodal Integration (PC Phase)")
    print("=" * 60)
    print(f"  Source: {source}")

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    print("\n[Init] Loading DL model...")
    dl_model = DLWrapper()

    ast_model = None

    if not args.no_audio:
        print("[Init] Loading AST model...")
        ast_model = ASTWrapper()

    print("[Init] Loading ML model...")
    ml_model = MLWrapper()

    print("[Init] Loading fusion engine + calibrators...")
    fusion_engine = FusionEngine()
    ema = EMASmoother()
    alert_logger = AlertLogger()
    whatsapp_notifier = WhatsAppNotifier(
        event_store=alert_logger.event_store
    )

    # --------------------------------------------------------
    # Clip extractor
    # --------------------------------------------------------

    
    clip_extractor = None

    if args.fusion_mode == "live":
        clip_extractor = EventClipExtractor(
            output_dir=config.EVENT_CLIP_DIR,
            pre_seconds=config.EVENT_PRE_SECONDS,
            post_seconds=config.EVENT_POST_SECONDS,
            queue_size=config.EVENT_CLIP_QUEUE_SIZE,
            event_store=alert_logger.event_store,
            whatsapp_notifier=whatsapp_notifier,
        )

        clip_extractor.start()


    # --------------------------------------------------------
    # Buffers and status provider
    # --------------------------------------------------------

    video_buffer = VideoBuffer(
        maxlen=config.DL_NUM_FRAMES
    )

    audio_buffer = AudioBuffer(
        sample_rate=config.AST_SAMPLE_RATE,
        duration_s=config.AST_DURATION_S,
    )

    system_status = SystemStatus(
        os.path.join(config.LOG_DIR, "system_status.json")
    )

    system_status.update("pipeline", {
        "status": "starting",
        "started_at": time.time(),
    })

    TIMING["t_ready"] = time.time()

    # --------------------------------------------------------
    # Capture threads
    # --------------------------------------------------------

    video_thread, audio_thread = create_capture_threads(
        source,
        video_buffer,
        audio_buffer,
        loop=args.loop,
        enable_audio=not args.no_audio,
        frame_sink=clip_extractor,
    )

    if audio_thread is None and not args.no_audio:
        print(
            "[Init] Webcam source: no audio capture "
            "(AST left out of the fused score)."
        )

    shared_state = SharedScoreState()
    stop_event = threading.Event()

    video_thread.start()

    if audio_thread is not None:
        audio_thread.start()

    # --------------------------------------------------------
    # Inference threads
    # --------------------------------------------------------

    threads = [
        threading.Thread(
            target=dl_inference_loop,
            args=(
                video_buffer,
                dl_model,
                shared_state,
                stop_event,
                args.max_score_age,
            ),
            daemon=True,
            name="DL-Inference",
        ),
        threading.Thread(
            target=ml_inference_loop,
            args=(
                video_buffer,
                ml_model,
                shared_state,
                stop_event,
                args.max_score_age,
            ),
            daemon=True,
            name="ML-Inference",
        ),
    ]

    if audio_thread is not None and ast_model is not None:

        def _audio_offset():
            if getattr(video_thread, "is_file", True):
                return 0.0

            audio_first = audio_thread.first_wall
            video_first = video_thread.first_wall

            return (
                audio_first - video_first
                if audio_first is not None and video_first is not None
                else 0.0
            )

        threads.append(
            threading.Thread(
                target=ast_inference_loop,
                args=(
                    audio_buffer,
                    ast_model,
                    shared_state,
                    stop_event,
                    _audio_offset,
                ),
                daemon=True,
                name="AST-Inference",
            )
        )

    # Keep explicit model-to-thread references.
    model_threads = {
        "dl": threads[0],
        "ml": threads[1],
    }

    if audio_thread is not None and ast_model is not None:
        model_threads["ast"] = threads[2]
    else:
        system_status.set_model("ast", "disabled")

    for thread in threads:
        thread.start()

    # --------------------------------------------------------
    # Runtime status publisher
    # --------------------------------------------------------

    status_thread = threading.Thread(
        target=runtime_status_publisher,
        args=(
            system_status,
            video_thread,
            audio_thread,
            model_threads,
            shared_state,
            stop_event,
            source,
        ),
        daemon=True,
        name="Runtime-Status",
    )

    status_thread.start()

    # --------------------------------------------------------
    # Optional display / web dashboard / audio player
    # --------------------------------------------------------

    display_state = None
    display_thread = None
    web_dashboard = None
    audio_player = None

    delay = (
        "auto"
        if str(args.display_delay).lower() == "auto"
        else float(args.display_delay)
    )

    if (
        args.display
        or args.save_video
        or args.web is not None
        or args.listen
    ) and args.fusion_mode == "live":

        from pipeline.live_display import DisplayState, LiveDisplay

        display_state = DisplayState()

        if args.display or args.save_video:
            display_thread = LiveDisplay(
                video_thread,
                display_state,
                stop_event,
                width=args.display_width,
                delay_s=delay,
                save_path=args.save_video,
                show=args.display,
                source_label=str(source),
                audio_thread=audio_thread,
            )
            display_thread.start()

        if args.listen:
            if audio_thread is None:
                print(
                    "[Init] --listen: this source has no audio capture; ignored."
                )
            else:
                from pipeline.live_audio import LiveAudioPlayer

                delay_fn = (
                    (lambda: display_thread.delay_s)
                    if display_thread is not None
                    else (
                        lambda: 0.0
                        if delay == "auto"
                        else float(delay)
                    )
                )

                audio_player = LiveAudioPlayer(
                    audio_thread,
                    stop_event,
                    delay_fn=delay_fn,
                    volume=args.volume,
                )

                audio_player.start()

                if display_thread is not None:
                    display_thread.audio_player = audio_player

        if args.web is not None:
            from pipeline.web_dashboard import WebDashboard

            web_dashboard = WebDashboard(
                video_thread,
                display_state,
                stop_event,
                host=args.web_host,
                port=args.web,
                token=args.web_token,
                delay_s=delay,
                audio_thread=audio_thread,
            )

            if not web_dashboard.start():
                web_dashboard = None

    elif (
        args.display
        or args.save_video
        or args.web is not None
        or args.listen
    ):
        print(
            "[Init] --display / --save-video / --web / --listen "
            "need --fusion-mode live; ignored."
        )

    # --------------------------------------------------------
    # Start fusion
    # --------------------------------------------------------

    print(
        "\n[Init] All threads started. "
        "Running fusion loop (Ctrl+C to stop)..."
    )

    if args.fusion_mode == "live":
        print(
            f"       live alignment tolerance: {args.align_skew:.2f}s "
            f"({'strict overlap' if args.align_skew <= 0 else 'ML/AST may trail the anchor'})"
        )
        print(
            "       ( * = shown but weight is 0, not in fused score )"
        )
        print(
            "         (anchor) = freshest prediction used for alignment\n"
        )
    else:
        print(
            "       mode=per_second: one fused result per second, "
            f"~{getattr(config, 'PER_SECOND_LAG_S', 1.5):.1f}s behind"
        )

    # --------------------------------------------------------
    # Graceful Ctrl+C
    # --------------------------------------------------------

    sigint_count = [0]

    def _on_sigint(signum, frame):
        sigint_count[0] += 1

        if sigint_count[0] >= 2:
            raise KeyboardInterrupt

        print(
            "\n[Main] Stopping... "
            "(press Ctrl+C again to abort immediately)"
        )

        stop_event.set()

    try:
        signal.signal(signal.SIGINT, _on_sigint)
    except Exception:
        pass

    run_stats = {
        "ticks_per_state": {},
        "peak_smoothed": 0.0,
        "fusion_events": 0,
        "predictions_excluded_for_misalignment": 0,
    }

    # --------------------------------------------------------
    # Run selected fusion mode
    # --------------------------------------------------------

    try:
        if args.fusion_mode == "per_second":
            run_stats = per_second_fusion_loop(
                shared_state,
                fusion_engine,
                ema,
                alert_logger,
                stop_event,
                video_thread,
                lag_seconds=getattr(
                    config,
                    "PER_SECOND_LAG_S",
                    1.5,
                ),
            )

        else:
            run_stats = fusion_loop(
                shared_state,
                fusion_engine,
                ema,
                alert_logger,
                stop_event,
                video_thread,
                poll_interval=args.poll_interval,
                max_age=args.max_score_age,
                align_skew=args.align_skew,
                display_state=display_state,
                clip_extractor=clip_extractor,
            )

    except KeyboardInterrupt:
        print("\n[Main] Stopping...")

    finally:
        # ----------------------------------------------------
        # Stop capture and auxiliary services
        # ----------------------------------------------------

        TIMING["t_end"] = time.time()

        try:
            TIMING["video_seconds"] = (
                video_buffer.get_frame_count() / video_buffer.fps
            )
        except Exception:
            pass

        stop_event.set()

        if web_dashboard is not None:
            web_dashboard.stop()

        if display_thread is not None:
            display_thread.join(timeout=3.0)

        video_thread.stop()

        if audio_thread is not None:
            audio_thread.stop()

        video_thread.join(timeout=3.0)

        if audio_thread is not None:
            audio_thread.join(timeout=3.0)

        if clip_extractor is not None:
            clip_extractor.stop()

        # Wait for the status publisher to exit before the final write.
        status_thread.join(timeout=3.0)

        # ----------------------------------------------------
        # Publish final status
        # ----------------------------------------------------

        system_status.update("pipeline", {
            "status": "stopped",
        })

        system_status.update("video", {
            "status": video_thread.connection_state,
            "frames_read": video_thread.frames_read,
            "last_frame_at": video_thread.last_frame_at,
            "reconnect_count": video_thread.reconnect_count,
            "error": video_thread.error,
        })

        if audio_thread is not None:
            system_status.update("audio", {
                "status": audio_thread.connection_state,
                "samples_read": audio_thread.total_samples,
                "last_audio_at": audio_thread.last_audio_at,
                "reconnect_count": audio_thread.reconnect_count,
                "error": audio_thread.error,
            })

        for name in model_threads:
            system_status.set_model(name, "stopped")

        system_status.update("fusion", {
            "status": "stopped",
            "last_fusion_at": shared_state.fusion_snapshot()["last_fusion_at"],
            "fusion_events": shared_state.fusion_snapshot()["fusion_events"],
        })

        system_status.publish()

        print_summary(run_stats, shared_state)

        # ----------------------------------------------------
        # CSV output
        # ----------------------------------------------------

        if (
            args.fusion_mode == "per_second"
            and args.per_second_csv
            and run_stats.get("rows")
        ):
            import csv

            rows = run_stats["rows"]

            with open(
                args.per_second_csv,
                "w",
                newline="",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(rows[0].keys()),
                )
                writer.writeheader()
                writer.writerows(rows)

            print(
                f"[Main] Wrote {len(rows)} per-second rows "
                f"to {args.per_second_csv}"
            )

        if (
            args.fusion_mode == "live"
            and args.live_csv
            and run_stats.get("event_rows")
        ):
            import csv

            rows = run_stats["event_rows"]

            with open(
                args.live_csv,
                "w",
                newline="",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(rows[0].keys()),
                )
                writer.writeheader()
                writer.writerows(rows)

            print(
                f"[Main] Wrote {len(rows)} live fusion-event rows "
                f"to {args.live_csv}"
            )

        print(
            "[Main] Total wall time (start -> finished, incl. model loading): "
            f"{time.time() - TIMING['t_start']:.1f} s"
        )

        print("[Main] Stopped cleanly.")


if __name__ == "__main__":
    main()
