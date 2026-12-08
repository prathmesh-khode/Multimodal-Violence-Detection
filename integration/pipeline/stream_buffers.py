"""
pipeline/stream_buffers.py — Sliding buffers for video frames and audio
samples, with SOURCE-TIMESTAMP tracking (frame index / fps, sample count /
sample rate), per Section 3.2 of the event-sync spec: "For prerecorded
video, source timestamps should be derived from the frame index and video
frame rate. Audio timestamps should be derived from the decoded sample
count and sampling rate."

This mirrors the buffer interface your existing rtsp_capture.py / wrappers
already expect (push(), is_ready(), get_dl_window(), get_raw_window(),
get_window()) but every window getter now also returns (source_start,
source_end) in seconds, instead of just the data.
"""

import os
import threading
import collections
import numpy as np
import cv2

import config

_MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
_STD = np.array([0.225, 0.225, 0.225], dtype=np.float32)


class VideoBuffer:
    def __init__(self, maxlen=16, fps=25.0, ml_frame_skip=None):
        self.buffer = collections.deque(maxlen=maxlen)        # preprocessed RGB, for DL
        self.frame_indices = collections.deque(maxlen=maxlen)  # source frame index per entry

        # ML window = the TRAINING protocol: `maxlen` frames taken from every
        # (ml_frame_skip + 1)-th source frame (skip=2 -> every 3rd frame, so a
        # 16-frame window spans 48 raw frames = 1.6 s at 30 fps). Only those
        # frames are stored in raw_buffer, so memory stays at 16 frames.
        # ml_frame_skip=0 reproduces the old behaviour (16 consecutive frames).
        # Override order: constructor arg > env ML_WINDOW_SKIP > config.ML_FRAME_SKIP > 2.
        if ml_frame_skip is None:
            ml_frame_skip = int(os.environ.get("ML_WINDOW_SKIP",
                                               getattr(config, "ML_FRAME_SKIP", 2)))
        self.ml_step = max(0, int(ml_frame_skip)) + 1
        self.raw_buffer = collections.deque(maxlen=maxlen)         # unprocessed BGR, for ML
        self.ml_frame_indices = collections.deque(maxlen=maxlen)   # source index of each ML frame
        self._last_ml_served = -1                                  # newest ML frame index already handed out

        self.lock = threading.Lock()
        self.frame_count = 0
        self.fps = fps

    def set_fps(self, fps):
        with self.lock:
            if fps and fps > 0:
                self.fps = fps

    def push(self, bgr_frame):
        # push() is only ever called from the single capture thread, so reading
        # frame_count here without the lock is safe (it is only written below).
        keep_for_ml = (self.frame_count % self.ml_step == 0)
        raw = bgr_frame.copy() if keep_for_ml else None
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (config.DL_IMG_SIZE, config.DL_IMG_SIZE)).astype(np.float32) / 255.0
        rgb = (rgb - _MEAN) / _STD
        with self.lock:
            if keep_for_ml:
                self.raw_buffer.append(raw)
                self.ml_frame_indices.append(self.frame_count)
            self.buffer.append(rgb)
            self.frame_indices.append(self.frame_count)
            self.frame_count += 1

    def get_frame_count(self):
        with self.lock:
            return self.frame_count

    def _source_interval_locked(self):
        if not self.frame_indices:
            return None
        return (self.frame_indices[0] / self.fps, (self.frame_indices[-1] + 1) / self.fps)

    def get_dl_window(self):
        """(frames, (source_start, source_end)) or (None, None) if not full."""
        with self.lock:
            if len(self.buffer) < self.buffer.maxlen:
                return None, None
            return list(self.buffer), self._source_interval_locked()

    def get_raw_window(self):
        """ML window: (frames, (source_start, source_end)) or (None, None).

        None is returned while the buffer is not full (needs maxlen kept frames,
        i.e. maxlen*step raw frames) and when no new ML frame has arrived since
        the last window handed out (so the same window is never scored twice).
        The interval covers the full raw span of the window (first kept frame
        to end of last kept frame)."""
        with self.lock:
            if len(self.raw_buffer) < self.raw_buffer.maxlen:
                return None, None
            newest = self.ml_frame_indices[-1]
            if newest == self._last_ml_served:
                return None, None
            self._last_ml_served = newest
            return list(self.raw_buffer), (self.ml_frame_indices[0] / self.fps,
                                           (newest + 1) / self.fps)

    def is_ready(self):
        with self.lock:
            return len(self.buffer) >= self.buffer.maxlen


class AudioBuffer:
    def __init__(self, sample_rate=16000, duration_s=10.0):
        self.sr = sample_rate
        self.maxlen_samples = int(sample_rate * duration_s)
        self.buffer = np.zeros(self.maxlen_samples, dtype=np.float32)
        self.lock = threading.Lock()
        self.filled_samples = 0
        self.total_samples = 0

    def push(self, audio_chunk):
        audio_chunk = np.asarray(audio_chunk, dtype=np.float32)
        n = len(audio_chunk)
        if n == 0:
            return
        with self.lock:
            if n >= self.maxlen_samples:
                self.buffer[:] = audio_chunk[-self.maxlen_samples:]
            else:
                self.buffer[:-n] = self.buffer[n:].copy()
                self.buffer[-n:] = audio_chunk
            self.filled_samples = min(self.filled_samples + n, self.maxlen_samples)
            self.total_samples += n

    def get_total_samples(self):
        with self.lock:
            return self.total_samples

    def _source_interval_locked(self):
        end_s = self.total_samples / self.sr
        start_s = max(0.0, end_s - self.filled_samples / self.sr)
        return (start_s, end_s)

    def get_window(self):
        """(waveform, (source_start, source_end)); interval reflects only
        the REAL audio within the window, not zero-padding."""
        with self.lock:
            return self.buffer.copy(), self._source_interval_locked()

    def is_ready(self, min_seconds=2.0):
        with self.lock:
            return self.filled_samples >= int(min_seconds * self.sr)