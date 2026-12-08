"""
pipeline/live_display.py -- OPTIONAL annotated live view (nothing else imports this unless --display /
--save-video is used, so the normal pipeline is unchanged).

Shows the newest camera frame with a side panel that carries every score the system produces:

  * a state box (MONITORING / WATCH / WARNING / DANGER) that flashes "ALERT" when an alert is dispatched
  * the smoothed fused score as a bar, with the 0.35 and 0.55 state thresholds marked (raw value underneath)
  * one bar per model (DL video / AST audio / ML classical) with its calibrated score, the weight it had in the
    fusion, the age of that score, and "anchor" for the prediction the others were aligned against
  * a 60 s history of the smoothed score, with alert markers
  * event count, how far the scores lag the video, and the display frame rate

Keys (window focused):  q or Esc = quit,  s = save a snapshot PNG to logs/snapshots/

The scores describe the scene ~1 s before the newest frame (the "output lag" in the run summary). With
--display-delay D the video is shown D seconds late, so a score and the picture it was computed from appear
together; use D close to the mean output lag (about 1.1 s on the live camera test).
"""

import collections
import math
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import config

# BGR colours. Same hue per model as the report figures: fused blue, DL orange, AST aqua, ML yellow.
COL = {"fused": (214, 120, 42), "dl": (52, 104, 235), "ast": (122, 175, 27), "ml": (0, 161, 237)}
STATE_COL = {"MONITORING": (74, 150, 52), "WATCH": (0, 170, 235), "WARNING": (20, 120, 240), "DANGER": (50, 50, 225)}
PANEL_BG, BAR_BG, TXT, TXT2 = (30, 30, 30), (64, 64, 64), (240, 240, 240), (170, 170, 170)
NAMES = {"dl": "DL  video", "ast": "AST audio", "ml": "ML  classical"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


class DisplayState:
    """Thread-safe 'latest fusion event' shared between the fusion loop (writer) and the display (reader)."""

    def __init__(self, history_s=60.0):
        self._lock = threading.Lock()
        self.history_s = history_s
        self._d = None
        self.history = collections.deque()       # (wall_time, smoothed, state)
        self.alert_marks = collections.deque()   # wall_time of each dispatched alert
        self.alert_count = 0
        self.last_alert = 0.0
        self.alerts = collections.deque(maxlen=50)   # one record per dispatched alert (for the web dashboard)
        self.last_seen = {}                      # model -> (calibrated score, wall time) of its last appearance
        self.lags = collections.deque(maxlen=40)   # recent output lags, for --display-delay auto

    def update(self, event, fused, smoothed, state, calibrated, weights_used, anchor, ages, lag, alert):
        now = time.time()
        clean = {k: (None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)) for k, v in calibrated.items()}
        with self._lock:
            for k, v in clean.items():
                if v is not None:
                    self.last_seen[k] = (v, now)
            held = {k: (sc, now - t) for k, (sc, t) in self.last_seen.items() if clean.get(k) is None}
            if lag is not None and lag == lag:
                self.lags.append(float(lag))
            self._d = {"t": now, "held": held, "event": int(event), "fused": float(fused), "smoothed": float(smoothed), "state": state,
                       "scores": clean, "weights": dict(weights_used or {}), "anchor": anchor, "ages": dict(ages),
                       "lag": (None if lag is None or lag != lag else float(lag))}
            self.history.append((now, float(smoothed), state))
            while self.history and now - self.history[0][0] > self.history_s:
                self.history.popleft()
            if alert:
                self.alert_marks.append(now); self.alert_count += 1; self.last_alert = now
                self.alerts.append({"id": self.alert_count, "t": now, "smoothed": float(smoothed), "state": state,
                                    "scores": clean, "weights": dict(weights_used or {})})
            while self.alert_marks and now - self.alert_marks[0] > self.history_s:
                self.alert_marks.popleft()

    def alerts_snapshot(self):
        with self._lock:
            return list(reversed(self.alerts))          # newest first

    def median_lag(self):
        with self._lock:
            return float(np.median(self.lags)) if self.lags else 0.0

    def snapshot(self):
        with self._lock:
            return (None if self._d is None else dict(self._d)), list(self.history), list(self.alert_marks), self.alert_count, self.last_alert


def _text(img, s, x, y, scale=0.5, color=TXT, thick=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, cv2.LINE_AA)


def _bar(img, x, y, w, h, value, color, marks=()):
    cv2.rectangle(img, (x, y), (x + w, y + h), BAR_BG, -1)
    if value is not None:
        cv2.rectangle(img, (x, y), (x + int(w * max(0.0, min(1.0, value))), y + h), color, -1)
    for m in marks:
        cv2.line(img, (x + int(w * m), y - 3), (x + int(w * m), y + h + 3), TXT, 1)


class LiveDisplay(threading.Thread):
    def __init__(self, video_thread, state, stop_event, width=960, delay_s=0.0, save_path=None, show=True,
                 fps=20.0, source_label="", window="Violence detection - live", audio_thread=None):
        super().__init__(daemon=True)
        self.video_thread, self.state, self.stop_event = video_thread, state, stop_event
        self.auto_delay = isinstance(delay_s, str) and delay_s.lower() == "auto"
        self.width, self.delay_s, self.save_path, self.show, self.fps = int(width), (0.0 if self.auto_delay else float(delay_s)), save_path, show, float(fps)
        self.audio_thread = audio_thread
        self.audio_player = None                 # set by the orchestrator when --listen is used
        self._last_n = -1
        self.source_label, self.window = source_label, window
        self.panel_w = 340
        self._frames = collections.deque()       # (wall_time, resized frame) for --display-delay
        self._writer = None
        self._shown_fps = 0.0
        self.thr_hi = float(getattr(config, "FUSION_THRESHOLD", 0.55))
        self.thr_lo = 0.35

    # ───────────── drawing ─────────────
    def _video_part(self, frame, d):
        if frame is None:
            v = np.full((int(self.width * 9 / 16), self.width, 3), 20, np.uint8)
            _text(v, "waiting for video ...", 30, v.shape[0] // 2, 0.9, TXT2, 2)
            return v
        h, w = frame.shape[:2]
        v = cv2.resize(frame, (self.width, max(1, int(h * self.width / w))))
        if d is not None:
            col = STATE_COL.get(d["state"], TXT2)
            cv2.rectangle(v, (0, 0), (v.shape[1] - 1, v.shape[0] - 1), col, 8 if d["state"] == "DANGER" else 4)
            band = v.copy(); cv2.rectangle(band, (0, 0), (330, 44), (0, 0, 0), -1); v = cv2.addWeighted(band, 0.55, v, 0.45, 0)
            _text(v, f"{d['state']}  {d['smoothed']:.2f}", 14, 31, 0.95, col, 2)
        _text(v, datetime.now().strftime("%H:%M:%S") + "  LIVE" + (f"  (video delayed {self.delay_s:.1f}s{' auto' if self.auto_delay else ''})" if self.delay_s > 0 else ""),
              12, v.shape[0] - 12, 0.5, TXT, 1)
        return v

    def _panel(self, H, d, hist, marks, n_alerts, last_alert):
        p = np.full((H, self.panel_w, 3), PANEL_BG, np.uint8); x0, bw, now = 14, self.panel_w - 28, time.time()
        stale = d is None or now - d["t"] > 3.0
        # state box
        state = "STARTING" if d is None else d["state"]
        flash = (now - last_alert) < 6.0 and int(now * 3) % 2 == 0
        col = STATE_COL.get(state, (90, 90, 90))
        if (now - last_alert) < 6.0:
            col = (50, 50, 225) if flash else (255, 255, 255)
        cv2.rectangle(p, (x0, 12), (x0 + bw, 76), col, -1)
        _text(p, state, x0 + 12, 46, 0.95, (255, 255, 255) if col != (255, 255, 255) else (50, 50, 225), 2)
        if (now - last_alert) < 6.0:
            _text(p, "ALERT - VIOLENCE DETECTED", x0 + 12, 68, 0.5, (255, 255, 255) if col != (255, 255, 255) else (50, 50, 225), 1)
        # fused
        _text(p, "FUSED (smoothed)", x0, 100, 0.5, TXT)
        _text(p, "--" if d is None else f"{d['smoothed']:.3f}", x0 + bw - 56, 100, 0.55, TXT, 1)
        _bar(p, x0, 108, bw, 18, None if d is None else d["smoothed"], COL["fused"], marks=(self.thr_lo, self.thr_hi))
        _text(p, f"{self.thr_lo:.2f}", x0 + int(bw * self.thr_lo) - 12, 144, 0.38, TXT2)
        _text(p, f"{self.thr_hi:.2f}", x0 + int(bw * self.thr_hi) - 12, 144, 0.38, TXT2)
        _text(p, "" if d is None else f"raw {d['fused']:.3f}", x0, 144, 0.4, TXT2)
        # per model
        y = 168
        for n in ("dl", "ast", "ml"):
            s = None if d is None else d["scores"].get(n)
            w = None if d is None else d["weights"].get(n)
            held = None if (d is None or s is not None) else d["held"].get(n)
            shown = s if s is not None else (held[0] if held else None)
            dim = tuple(int(c * 0.45) for c in COL[n])
            _text(p, NAMES[n], x0, y, 0.5, TXT)
            _text(p, "no score" if shown is None else f"{shown:.3f}", x0 + bw - 62, y, 0.55, TXT if s is not None else TXT2, 1)
            _bar(p, x0, y + 8, bw, 14, shown, COL[n] if s is not None else dim, marks=(self.thr_hi,))
            extra = []
            if held is not None:
                extra.append(f"held {held[1]:.1f}s ago - not aligned with this event")
            elif shown is None and d is not None:
                extra.append(self._why_missing(n))
            if d is not None and s is not None:
                extra.append(f"w {w:.2f}" if w else "not in fused")
                age = d["ages"].get(n)
                if age is not None:
                    extra.append(f"{max(age, 0):.1f}s ago")
                if d["anchor"] == n:
                    extra.append("anchor")
            _text(p, "   ".join(extra), x0, y + 38, 0.4, TXT2)
            y += 62
        # history sparkline
        top, hgt = y + 6, 96
        _text(p, f"smoothed score, last {int(self.state.history_s)} s", x0, top, 0.42, TXT2)
        gy0, gy1 = top + 8, top + 8 + hgt
        cv2.rectangle(p, (x0, gy0), (x0 + bw, gy1), (46, 46, 46), -1)
        for thr in (self.thr_lo, self.thr_hi):
            yy = int(gy1 - thr * hgt); cv2.line(p, (x0, yy), (x0 + bw, yy), (110, 110, 110), 1)
        if len(hist) > 1:
            pts = np.array([[x0 + bw - int((now - t) / self.state.history_s * bw), int(gy1 - max(0, min(1, v)) * hgt)] for t, v, _ in hist], np.int32)
            pts = pts[pts[:, 0] >= x0]
            if len(pts) > 1:
                cv2.polylines(p, [pts.reshape(-1, 1, 2)], False, COL["fused"], 2, cv2.LINE_AA)
        for t in marks:
            xx = x0 + bw - int((now - t) / self.state.history_s * bw)
            if xx >= x0:
                cv2.drawMarker(p, (xx, gy0 + 6), STATE_COL["DANGER"], cv2.MARKER_TRIANGLE_DOWN, 10, 2)
        # footer
        lag = None if d is None else d["lag"]
        _text(p, f"events {0 if d is None else d['event']}   score lag {'--' if lag is None else f'{lag:.1f}s'}   alerts {n_alerts}", x0, H - 38, 0.42, TXT2)
        ap = self.audio_player
        _text(p, "sound: " + (ap.label() if ap is not None else "off (start with --listen)"), x0, H - 58, 0.4, TXT2)
        _text(p, f"display {self._shown_fps:.0f} fps" + ("   (no new scores)" if stale and d is not None else "") + "   q quit  s snap  m mute", x0, H - 16, 0.4, TXT2)
        return p

    def _why_missing(self, n):
        if n != "ast":
            return "waiting for first window"
        a = self.audio_thread
        if a is None:
            return "audio capture off (--no-audio or webcam)"
        if a.audio_available.is_set():
            return "audio flowing - waiting for first window"
        if a.finished.is_set():
            return "NO AUDIO from source (ffmpeg gave none)"
        return "connecting audio ..."

    def _compose(self, frame):
        d, hist, marks, n_alerts, last_alert = self.state.snapshot()
        v = self._video_part(frame, d)
        H = max(v.shape[0], 540)
        canvas = np.full((H, v.shape[1] + self.panel_w, 3), PANEL_BG, np.uint8)
        canvas[: v.shape[0], : v.shape[1]] = v
        canvas[:, v.shape[1]:] = self._panel(H, d, hist, marks, n_alerts, last_alert)
        return canvas

    # ───────────── thread ─────────────
    def _frame_to_show(self):
        now = time.time()
        n = getattr(self.video_thread, "frames_read", None)
        if n is None or n != self._last_n:           # only resize a frame once
            self._last_n = n
            f = self.video_thread.get_latest_frame()
            if f is not None:
                h, w = f.shape[:2]
                self._frames.append((now, cv2.resize(f, (self.width, max(1, int(h * self.width / w))))))
        if self.auto_delay:                          # follow the measured score lag, smoothly
            target = min(3.0, self.state.median_lag())
            self.delay_s = target if self.delay_s == 0.0 else 0.95 * self.delay_s + 0.05 * target
        if self.delay_s <= 0:
            while len(self._frames) > 1:
                self._frames.popleft()
            return self._frames[-1][1] if self._frames else None
        target_t = now - self.delay_s
        while len(self._frames) > 1 and self._frames[1][0] <= target_t:
            self._frames.popleft()
        return self._frames[0][1] if self._frames and self._frames[0][0] <= target_t + 1.0 else None

    def run(self):
        have_window = False
        try:
            period, last = 1.0 / self.fps, time.time()
            while not self.stop_event.is_set():
                t0 = time.time()
                canvas = self._compose(self._frame_to_show())
                if self.save_path:
                    if self._writer is None:
                        os.makedirs(os.path.dirname(os.path.abspath(self.save_path)), exist_ok=True)
                        self._writer = cv2.VideoWriter(self.save_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (canvas.shape[1], canvas.shape[0]))
                        print(f"[Display] recording annotated video to {self.save_path}")
                    self._writer.write(canvas)
                if self.show:
                    if not have_window:
                        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE); have_window = True
                    cv2.imshow(self.window, canvas)
                    k = cv2.waitKey(1) & 0xFF
                    if k in (ord("q"), 27) or cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                        print("\n[Display] closed by user - stopping.")
                        self.stop_event.set()
                    elif k == ord("m") and self.audio_player is not None:
                        print(f"\n[Audio] {'muted' if self.audio_player.toggle_mute() else 'unmuted'}")
                    elif k == ord("s"):
                        d = os.path.join(config.LOG_DIR, "snapshots"); os.makedirs(d, exist_ok=True)
                        fn = os.path.join(d, datetime.now().strftime("snapshot_%Y%m%d_%H%M%S.png")); cv2.imwrite(fn, canvas); print(f"\n[Display] saved {fn}")
                now = time.time(); dt = now - last; last = now
                self._shown_fps = 0.9 * self._shown_fps + 0.1 * (1.0 / dt) if dt > 0 else self._shown_fps
                self.stop_event.wait(max(0.0, period - (time.time() - t0)))
        except Exception as e:                      # a display problem must never stop detection
            print(f"\n[Display] disabled ({type(e).__name__}: {e}). Detection continues without the window.")
        finally:
            if self._writer is not None:
                self._writer.release()
                print(f"[Display] saved {self.save_path}")
            if have_window:
                try:
                    cv2.destroyWindow(self.window)
                except Exception:
                    pass