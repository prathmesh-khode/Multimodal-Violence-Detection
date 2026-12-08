"""
pipeline/rtsp_capture.py — Captures video frames and audio samples from
an RTSP stream (or webcam / file for testing) into the shared buffers.

Video: OpenCV VideoCapture.
Audio: demuxes the SAME source via an ffmpeg subprocess piping raw PCM.

Changes vs. the original (root causes of the observed bugs):

  1. FILE SOURCES NO LONGER LOOP FOREVER. The old code treated end-of-file
     as a dropped network stream and re-opened the file from frame 0,
     endlessly. Now: file -> stop at EOF (set `finished`), or loop only
     if loop=True (--loop). RTSP/webcam still reconnect as before.

  2. AUDIO IS PLAYED AT REAL TIME FOR FILES (`ffmpeg -re`). Without it,
     ffmpeg decodes a file at maximum speed: 8 s of audio arrived in
     0.05 s, the audio thread hit EOF within a second, and the 10 s ring
     buffer was left frozen on the LAST 10 s of the clip while video kept
     playing. AST then re-scored that frozen buffer every 0.5 s, giving a
     constant output. Live RTSP is already real-time, so -re is not used.

  3. HONEST STATUS FLAGS. `audio_available` / `finished` events replace
     the misleading "FATAL: no audio stream" message, which used to be
     printed on ANY end-of-stream, even after successfully decoding audio.

  4. Video is paced by a drift-free deadline (files only); live sources are
     not artificially slowed, so no latency builds up in the RTSP buffer.
"""

import os
import subprocess
import threading
import time
import numpy as np
import cv2

import config
from pipeline.stream_buffers import VideoBuffer, AudioBuffer


def is_file_source(source):
    return isinstance(source, str) and os.path.isfile(source)


class VideoCaptureThread(threading.Thread):
    def __init__(self, source, video_buffer: VideoBuffer, target_fps=25, loop=False,
                 frame_sink=None):
        super().__init__(daemon=True)
        self.source = source
        self.video_buffer = video_buffer
        self.frame_sink = frame_sink
        self.target_fps = target_fps
        self.is_file = is_file_source(source)
        self.loop = bool(loop) and self.is_file
        self.running = True
        self.finished = threading.Event()      # set when the thread has exited
        self.frames_read = 0
        self.first_wall = None                 # wall-clock time of the first frame (live timeline origin)
        self.latest_frame = None
        self.frame_lock = threading.Lock()

    def _resolve_fps(self, cap):
        """Frame rate used for source-time math (frame index / fps).

        Files: the file's own fps (as before), else target_fps.
        Live sources: previously ALWAYS target_fps (25), which makes the video
        timeline drift from real time if the camera is not 25 fps. Now:
          1. env CAMERA_FPS, if set (use this when the camera reports garbage)
          2. the fps the stream reports, if plausible (5-120)
          3. target_fps (25) as a last resort, with a warning
        Returns (fps, note)."""
        reported = cap.get(cv2.CAP_PROP_FPS)
        ok = lambda v, lo, hi: bool(v) and v == v and lo <= v <= hi
        if self.is_file:
            return (reported if ok(reported, 1, 240) else self.target_fps), "file"
        env = os.environ.get("CAMERA_FPS")
        if env:
            try:
                v = float(env)
                if ok(v, 1, 240):
                    return v, "from CAMERA_FPS"
            except ValueError:
                pass
            print(f"[VideoCapture] WARNING: ignoring invalid CAMERA_FPS={env!r}")
        if ok(reported, 5, 120):
            return float(reported), "reported by stream"
        print(f"[VideoCapture] WARNING: stream reported fps={reported!r}; assuming "
              f"{self.target_fps}. If your camera is not {self.target_fps} fps, set CAMERA_FPS.")
        return float(self.target_fps), "assumed default"

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"[VideoCapture] FATAL: cannot open video source: {self.source}")
            self.finished.set()
            return

        fps, fps_note = self._resolve_fps(cap)
        delay = 1.0 / fps
        self.video_buffer.set_fps(fps)   # so source-interval math matches the real frame rate
        if self.frame_sink is not None:
            self.frame_sink.set_fps(fps)
        print(f"[VideoCapture] Started on {self.source} "
              f"({'file, %.1f fps, %s' % (fps, 'looping' if self.loop else 'plays once') if self.is_file else 'live source, %.1f fps (%s)' % (fps, fps_note)})")

        next_t = time.monotonic()
        while self.running:
            ret, frame = cap.read()

            if not ret:
                if self.is_file:
                    if self.loop and self.frames_read > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        next_t = time.monotonic()
                        continue
                    print(f"\n[VideoCapture] End of file after {self.frames_read} frames.")
                    break
                # live source: treat as a dropped connection and reconnect
                print("\n[VideoCapture] Stream dropped, reconnecting...")
                time.sleep(1.0)
                cap.release()
                cap = cv2.VideoCapture(self.source)
                continue

            if self.first_wall is None:
                self.first_wall = time.time()
            self.frames_read += 1
            self.video_buffer.push(frame)
            if self.frame_sink is not None:
                # The sink only queues a frame; encoding/writing is asynchronous.
                if not self.frame_sink.add_frame(self.frames_read - 1, frame):
                    pass  # Queue overflow is counted by EventClipExtractor.
            with self.frame_lock:
                self.latest_frame = frame.copy()

            if self.is_file:
                # real-time pacing for files only; live sources block in read()
                next_t += delay
                wait = next_t - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                else:
                    next_t = time.monotonic()      # fell behind: don't burst to catch up

        cap.release()
        self.finished.set()

    def get_latest_frame(self):
        with self.frame_lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def stop(self):
        self.running = False


class AudioCaptureThread(threading.Thread):
    """
    Demuxes audio from the same source using ffmpeg, decoded to 16 kHz mono
    float32 PCM and streamed into the AudioBuffer in 0.5 s chunks.

    Requires ffmpeg on PATH.
    """
    def __init__(self, source, audio_buffer: AudioBuffer, sample_rate=16000, loop=False):
        super().__init__(daemon=True)
        self.source = source
        self.audio_buffer = audio_buffer
        self.sr = sample_rate
        self.is_file = is_file_source(source)
        self.loop = bool(loop) and self.is_file
        self.running = True
        self.chunk_samples = int(sample_rate * 0.5)          # 0.5 s chunks
        self.audio_available = threading.Event()             # set once real audio arrives
        self.finished = threading.Event()                    # set when the thread has exited
        self.total_samples = 0
        self.first_wall = None                               # wall-clock time of audio sample 0 (live only)
        self.taps = []                                       # optional queues that also receive (wall_time, chunk) - used by --listen
        self._proc = None

    def _build_cmd(self):
        cmd = ["ffmpeg", "-nostdin"]
        if self.is_file:
            cmd += ["-re"]                       # read file at native speed (real time)
            if self.loop:
                cmd += ["-stream_loop", "-1"]
        elif isinstance(self.source, str) and self.source.lower().startswith("rtsp://"):
            # The video side already forces TCP through OPENCV_FFMPEG_CAPTURE_OPTIONS; this ffmpeg is a separate
            # process and does not see that variable. Without TCP it tries UDP first, which many cameras/relays
            # never deliver -> "audio is not coming". Also: do not buffer, and probe for 2 s instead of the 5 s default.
            cmd += ["-rtsp_transport", "tcp", "-fflags", "nobuffer",
                    "-analyzeduration", "2000000", "-probesize", "2000000"]
        cmd += [
            "-i", str(self.source),
            "-vn",
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", "1",
            "-ar", str(self.sr),
            "-loglevel", "error",
            "-",
        ]
        return cmd

    def _run_once(self):
        """Run one ffmpeg session. Returns True if any audio was received."""
        print(f"[AudioCapture] Starting ffmpeg demux on {self.source}"
              f"{' (real-time file playback)' if self.is_file else ''}")
        try:
            proc = subprocess.Popen(self._build_cmd(),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            print("[AudioCapture] FATAL: 'ffmpeg' not found on PATH "
                  "(run `where ffmpeg` in this shell). Audio disabled; AST will be "
                  "left out of the fused score.")
            return False
        self._proc = proc

        got_audio = False
        bytes_per_chunk = self.chunk_samples * 4         # float32 = 4 bytes

        while self.running:
            # read() blocks until a full chunk or end-of-stream, so an empty
            # result means the stream has ENDED (not "not connected yet").
            raw = proc.stdout.read(bytes_per_chunk)
            if len(raw) == 0:
                break
            usable = len(raw) - (len(raw) % 4)           # keep whole float32 samples
            if usable == 0:
                continue
            chunk = np.frombuffer(raw[:usable], dtype=np.float32)
            if self.first_wall is None:
                self.first_wall = time.time() - len(chunk) / self.sr    # the chunk just finished arriving
            self.audio_buffer.push(chunk)
            for _q in self.taps:
                try:
                    _q.put_nowait((time.time(), chunk))
                except Exception:
                    pass
            self.total_samples += len(chunk)
            if not got_audio:
                got_audio = True
                self.audio_available.set()
                print("[AudioCapture] Audio is flowing.")

        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        stderr_text = ""
        try:
            stderr_text = proc.stderr.read().decode(errors="replace").strip()
        except Exception:
            pass

        if self.running:      # ended by itself, not because we were stopped
            if got_audio:
                print(f"\n[AudioCapture] Audio stream ended after "
                      f"{self.total_samples / self.sr:.1f}s of audio.")
            else:
                print(f"\n[AudioCapture] No audio track decoded from this source "
                      f"(ffmpeg exit code {proc.returncode}"
                      f"{', stderr: ' + stderr_text if stderr_text else ''}). "
                      f"AST will be left out of the fused score.")
        return got_audio

    def run(self):
        while self.running:
            got_audio = self._run_once()
            if not self.running or self.is_file:
                break               # file: ffmpeg's work is done (looping uses -stream_loop)
            if not got_audio:
                break               # live source without an audio track: don't retry forever
            time.sleep(2.0)         # live source dropped after working: reconnect
        self.finished.set()

    def stop(self):
        self.running = False
        p = self._proc
        if p is not None and p.poll() is None:
            try:
                p.terminate()       # unblocks the pending stdout.read()
            except Exception:
                pass


def create_capture_threads(source, video_buffer, audio_buffer, loop=False,
                           enable_audio=True, frame_sink=None):
    """Factory. `source` can be an RTSP URL, webcam index, or file path.
    Returns (video_thread, audio_thread_or_None)."""
    video_thread = VideoCaptureThread(source, video_buffer, loop=loop,
                                      frame_sink=frame_sink)
    audio_thread = None
    if enable_audio and not isinstance(source, int):
        audio_thread = AudioCaptureThread(source, audio_buffer,
                                          sample_rate=config.AST_SAMPLE_RATE, loop=loop)
    return video_thread, audio_thread