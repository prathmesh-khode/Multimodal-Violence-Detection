"""
pipeline/live_audio.py -- OPTIONAL: play the camera's audio on this PC while the pipeline runs (--listen).

It listens to the same 16 kHz mono audio that AST receives (a "tap" on AudioCaptureThread), so there is no second
connection to the camera and nothing changes for detection. If the annotated view shows the video D seconds late
(--display-delay), the sound is delayed by the same D, so picture and sound stay together.

Needs one package:   python -m pip install sounddevice      (the Windows wheel includes PortAudio)
Keys in the display window:  m = mute / unmute.
Use headphones if the camera is in the same room - the speakers would be picked up by the microphone (echo).
"""

import collections
import queue
import threading
import time

import numpy as np


class LiveAudioPlayer(threading.Thread):
    def __init__(self, audio_thread, stop_event, delay_fn=None, volume=1.0, device=None, sample_rate=16000,
                 max_backlog_s=1.5):
        super().__init__(daemon=True)
        self.audio_thread, self.stop_event = audio_thread, stop_event
        self.delay_fn = delay_fn or (lambda: 0.0)
        self.volume, self.device, self.in_sr, self.max_backlog_s = float(volume), device, int(sample_rate), max_backlog_s
        self.q = queue.Queue(maxsize=400)
        self.pending = collections.deque()        # [t_ready_base, samples(float32 at out_sr), pos]
        self.lock = threading.Lock()
        self.muted = False
        self.status = "starting"
        self.out_sr = self.in_sr
        audio_thread.taps.append(self.q)

    # state text for the display footer
    def label(self):
        return "muted (m)" if self.muted and self.status == "playing" else self.status

    def toggle_mute(self):
        self.muted = not self.muted
        return self.muted

    def _callback(self, outdata, frames, time_info, status):
        out = np.zeros(frames, np.float32)
        filled, now, d = 0, time.time(), float(self.delay_fn() or 0.0)
        with self.lock:
            while filled < frames and self.pending:
                t_base, arr, pos = self.pending[0]
                if now < t_base + d:              # not yet time: the picture it belongs to is still delayed
                    break
                take = min(frames - filled, len(arr) - pos)
                out[filled:filled + take] = arr[pos:pos + take]
                filled += take
                pos += take
                if pos >= len(arr):
                    self.pending.popleft()
                else:
                    self.pending[0][2] = pos
        outdata[:, 0] = 0.0 if self.muted else np.clip(out * self.volume, -1.0, 1.0)

    def _ingest(self):
        try:
            while True:
                t_arr, chunk = self.q.get_nowait()
                arr = np.array(chunk, dtype=np.float32)
                if self.out_sr != self.in_sr:    # device refuses 16 kHz: linear resample
                    n = int(round(len(arr) * self.out_sr / self.in_sr))
                    arr = np.interp(np.linspace(0, len(arr) - 1, n), np.arange(len(arr)), arr).astype(np.float32)
                t_base = t_arr - len(chunk) / self.in_sr          # wall time this chunk started
                with self.lock:
                    self.pending.append([t_base, arr, 0])
        except queue.Empty:
            pass
        # bounded latency: if a stall left a pile of already-due audio, drop the oldest so sound doesn't trail forever
        now, d = time.time(), float(self.delay_fn() or 0.0)
        with self.lock:
            due = [p for p in self.pending if now >= p[0] + d]
            backlog = sum(len(p[1]) - p[2] for p in due) / float(self.out_sr)
            while backlog > self.max_backlog_s and self.pending and now >= self.pending[0][0] + d:
                p = self.pending.popleft()
                backlog -= (len(p[1]) - p[2]) / float(self.out_sr)

    def run(self):
        try:
            import sounddevice as sd
        except Exception:
            import sys
            self.status = "off (pip install sounddevice)"
            print(f"\n[Audio] --listen needs the 'sounddevice' package. Run:  \"{sys.executable}\" -m pip install sounddevice")
            return
        stream = None
        try:
            for sr in (self.in_sr, None):
                try:
                    self.out_sr = self.in_sr if sr else int(sd.query_devices(self.device, "output")["default_samplerate"])
                    stream = sd.OutputStream(samplerate=self.out_sr, channels=1, dtype="float32",
                                             device=self.device, callback=self._callback)
                    stream.start()
                    break
                except Exception as e:
                    stream = None
                    last = e
            if stream is None:
                raise last
            self.status = "playing"
            print(f"[Audio] Playing camera audio ({self.out_sr} Hz). Press m in the window to mute.")
            while not self.stop_event.is_set():
                self._ingest()
                self.stop_event.wait(0.02)
        except Exception as e:
            self.status = "off (no audio device)"
            print(f"\n[Audio] cannot play audio ({type(e).__name__}: {e}). Detection continues without sound.")
        finally:
            try:
                if stream is not None:
                    stream.stop(); stream.close()
            except Exception:
                pass
            try:
                self.audio_thread.taps.remove(self.q)
            except Exception:
                pass