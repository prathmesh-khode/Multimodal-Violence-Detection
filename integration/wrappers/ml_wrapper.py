"""
wrappers/ml_wrapper.py — Motion-based ML (Stream A+B+C -> PCA -> XGBoost) wrapper.

This wrapper does NOT reimplement feature extraction. It imports the
existing `streams/` package (stream_a_classical.py, stream_b_pose.py,
stream_c_yolo.py) from the ML project and wraps scaler -> pca -> xgboost
around it, exposing the same uniform interface as the DL and AST wrappers.

Confirmed interface (via diagnostic, Step 9a):
    streams.stream_a_classical.StreamAClassical.extract(frames)
    streams.stream_b_pose.StreamBPose.extract(frames)          (+ .close(), .zero_pose_rate)
    streams.stream_c_yolo.StreamCYolo.extract(frames)

IMPORTANT: Set ML_PROJECT_PATH to the root of the existing
violence_detection ML repository so the streams/ package can be
imported without copying any files. This must be the folder that
directly *contains* streams/, pipeline/, config.py — not streams/
itself.

Uniform interface: predict(window_frames) -> raw_score in [0,1]
window_frames: list of 16 raw BGR frames (uint8, original resolution)
               — feature extraction (resize, YOLO, MediaPipe, MOG2)
               happens inside this wrapper exactly as in the training
               pipeline.

LATENCY OPTIONS  (environment variables, read once in __init__)
---------------------------------------------------------------
Each option is independent, so each can be validated on its own with
validate_predict.py. The 208 feature VALUES are unchanged by every option
except where stated.

  ML_SHARE_YOLO=1     default ON.  Stream C uses Stream A's YOLO model instead of
                      loading a second copy (same weights -> same detections;
                      saves one model load and its VRAM).
  ML_REUSE_BOXES=1    default ON.  Stream C consumes the boxes Stream A already
                      computed instead of running YOLO again (32 -> 16 YOLO calls
                      per window). Needs the patched stream_a_classical.py and
                      stream_c_yolo.py; silently stays OFF if they are not patched.
                      Bit-identical (tested).
  ML_PARALLEL_POSE=0  default OFF. Run Stream B (BlazePose, CPU) in ONE dedicated
                      thread while Stream A and C run. Same values; the speed-up
                      depends on MediaPipe releasing the GIL, so measure it.
  ML_XGB_CPU=0        default OFF. Predict the single row on the CPU instead of the
                      GPU. Probabilities may differ by ~1e-7; validate first.
  ML_CV_THREADS=<n>   default unset. cv2.setNumThreads(n) for the WHOLE process.
  ML_STAGE_TIMING=0   print median per-stage milliseconds every 10 windows.
  ML_PROBE=0          print one-shot runtime facts once (see ml_runtime_probe.py).
"""

import os
import sys
import time
import inspect
import statistics
import importlib.util
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np

import config  # this project's (integration_system) config.py

# ── Point this at the existing ML project root ───────────────────────
ML_PROJECT_PATH = os.environ.get(
    "ML_PROJECT_PATH",
    os.path.join(config.PROJECT_ROOT, "..", "violence_detection_ml")
)
if ML_PROJECT_PATH not in sys.path:
    sys.path.insert(0, ML_PROJECT_PATH)


def _load_module_from_path(module_name, file_path):
    """Load a .py file as a module under an explicit name, bypassing sys.path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Import streams/ under a swapped 'config' module ──────────────────
# streams/*.py (e.g. camera_stabilizer.py) do `from config import X`,
# expecting the ML project's own config.py. But this file already did
# `import config` above, which cached THIS project's config.py under
# the module name "config" in sys.modules. Because Python resolves
# `from config import X` via that cache (not by re-walking sys.path),
# the streams package would otherwise pick up the wrong config.py even
# though ML_PROJECT_PATH is first on sys.path.
#
# Fix: temporarily point sys.modules["config"] at the ML project's own
# config.py while importing streams.*, then restore this project's
# config module immediately afterward so nothing else here is affected.
_this_config = sys.modules.get("config")
_ml_config_path = os.path.join(ML_PROJECT_PATH, "config.py")

try:
    _ml_config = _load_module_from_path("config", _ml_config_path)
    sys.modules["config"] = _ml_config

    from streams.stream_a_classical import StreamAClassical
    from streams.stream_b_pose import StreamBPose
    from streams.stream_c_yolo import StreamCYolo
except ImportError as e:
    raise ImportError(
        f"Could not import streams/ package from {ML_PROJECT_PATH}.\n"
        f"Set the ML_PROJECT_PATH environment variable to the root of the\n"
        f"existing ML repository (the folder containing streams/, pipeline/, etc.)\n"
        f"Original error: {e}"
    )
finally:
    # Restore this project's own config module for everything else.
    if _this_config is not None:
        sys.modules["config"] = _this_config
    else:
        del sys.modules["config"]

# xgboost is imported AFTER streams/torch/ultralytics on purpose.
#
# On Windows, xgboost bundles its own OpenMP runtime DLL. If it's
# imported first, torch's own runtime DLLs (loaded transitively via
# ultralytics -> torch inside streams.stream_a_classical above) can
# fail to initialize with:
#   OSError: [WinError 1114] A dynamic link library (DLL)
#   initialization routine failed ... torch\lib\c10.dll
# even though `import torch` works fine completely on its own. This
# is a DLL load-order conflict, not a torch installation problem —
# importing torch (via streams) before xgboost avoids it.
import xgboost as xgb


def _flag(name, default):
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _ms(t0):
    return (time.perf_counter() - t0) * 1000.0


class _StageStats:
    """Rolling per-stage timings, printed every `every` windows."""

    def __init__(self, every=10, keep=50):
        self.rows, self.every, self.keep, self.n = [], every, keep, 0

    def add(self, row):
        self.rows.append(row)
        self.rows = self.rows[-self.keep:]
        self.n += 1
        if self.n % self.every == 0:
            keys = self.rows[0].keys()
            med = {k: statistics.median(r.get(k, 0.0) for r in self.rows)
                   for k in keys}
            print(f"[MLWrapper timing] windows={self.n} "
                  f"(median of last {len(self.rows)}, ms) | "
                  + " | ".join(f"{k} {v:.1f}" for k, v in med.items()),
                  flush=True)


class MLWrapper:
    def __init__(self, scaler_path=None, pca_path=None, xgb_path=None):
        scaler_path = scaler_path or config.ML_SCALER_PATH
        pca_path    = pca_path or config.ML_PCA_PATH
        xgb_path    = xgb_path or config.ML_XGB_PATH

        # ── latency options (see module docstring) ───────────────────
        cv_threads = os.environ.get("ML_CV_THREADS")
        if cv_threads:
            import cv2
            cv2.setNumThreads(int(cv_threads))
        self._timing = _flag("ML_STAGE_TIMING", False)
        self._stats = _StageStats() if self._timing else None
        self._probe = _flag("ML_PROBE", False)
        self._tm = {}

        # scaler.pkl / pca.pkl were saved with joblib.dump() (sklearn's
        # recommended persistence method — it stores large numpy arrays,
        # e.g. StandardScaler.mean_/PCA.components_, as raw appended
        # payloads outside the normal pickle opcode stream). Plain
        # pickle.load() cannot parse that layout and fails part-way
        # through with "invalid load key" even though the file is
        # completely intact, so these must be loaded with joblib.
        self.scaler = joblib.load(scaler_path)
        self.pca = joblib.load(pca_path)

        self.model = xgb.XGBClassifier()
        self.model.load_model(xgb_path)
        if _flag("ML_XGB_CPU", False):
            try:
                self.model.set_params(device="cpu")
            except Exception as e:                       # noqa: BLE001
                print(f"[MLWrapper] ML_XGB_CPU requested but could not be "
                      f"applied: {e}")

        # Instantiate the stream extractor classes once, reused across calls
        os.environ.setdefault("ML_FLOW_WORKERS", "8")
        self.stream_a = StreamAClassical()
        if _flag("ML_SHARE_YOLO", True):
            # one YOLO model for A and C (same weights as the second copy
            # StreamCYolo() would otherwise load for itself)
            self.stream_c = StreamCYolo(hme=self.stream_a.hme)
        else:
            self.stream_c = StreamCYolo()

        # Stream C may reuse Stream A's boxes only if BOTH files are patched.
        self._reuse_boxes = (
            _flag("ML_REUSE_BOXES", True)
            and hasattr(self.stream_a, "last_boxes_list")
            and "boxes_list" in inspect.signature(self.stream_c.extract).parameters
        )

        # Stream B (MediaPipe) is NOT thread-safe: one instance per thread.
        # With ML_PARALLEL_POSE the instance is created INSIDE its own single
        # worker thread and only ever used from that thread.
        self._pose_pool = None
        if _flag("ML_PARALLEL_POSE", True):
            self._pose_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="ml-pose")
            self.stream_b = self._pose_pool.submit(StreamBPose).result()
        else:
            self.stream_b = StreamBPose()

        print(f"[MLWrapper] Loaded scaler, PCA(128), XGBoost from {os.path.dirname(scaler_path)}")
        print(f"[MLWrapper] options: share_yolo={self.stream_c.hme is self.stream_a.hme} "
              f"reuse_boxes={self._reuse_boxes} "
              f"parallel_pose={self._pose_pool is not None} "
              f"xgb_cpu={_flag('ML_XGB_CPU', False)} "
              f"cv_threads={cv_threads or 'default'} "
              f"timing={self._timing}")

    def _timed_pose(self, frames):
        t0 = time.perf_counter()
        out = self.stream_b.extract(frames)
        return out, _ms(t0)

    def _extract_features(self, window_frames):
        """
        window_frames: list of 16 raw BGR uint8 frames at native resolution.
        Reproduces the locked pipeline: resize -> Stream A/B/C -> concat(208).
        """
        tm = {}
        t0 = time.perf_counter()
        resized = [
            self._resize(f, config.ML_RESIZE_W, config.ML_RESIZE_H)
            for f in window_frames
        ]
        tm["resize"] = _ms(t0)

        fut_b = None
        if self._pose_pool is not None:
            fut_b = self._pose_pool.submit(self._timed_pose, resized)

        t = time.perf_counter()
        feat_a = self.stream_a.extract(resized)   # 80-dim: optical flow, HOG, MOG2
        tm["A"] = _ms(t)

        if fut_b is None:
            t = time.perf_counter()
            feat_b = self.stream_b.extract(resized)   # 96-dim: pose kinematics
            tm["B"] = _ms(t)

        t = time.perf_counter()
        if self._reuse_boxes:
            feat_c = self.stream_c.extract(
                resized, boxes_list=self.stream_a.last_boxes_list)
        else:
            feat_c = self.stream_c.extract(resized)   # 32-dim: YOLO person dynamics
        tm["C"] = _ms(t)

        if fut_b is not None:
            t = time.perf_counter()
            feat_b, tm["B"] = fut_b.result()
            tm["B_wait"] = _ms(t)

        feat_a = np.asarray(feat_a).flatten()
        feat_b = np.asarray(feat_b).flatten()
        feat_c = np.asarray(feat_c).flatten()

        raw_features = np.concatenate([feat_a, feat_b, feat_c])  # 208-dim
        assert raw_features.shape[0] == 208, \
            f"Expected 208-dim feature vector, got {raw_features.shape[0]}"
        self._tm = tm

        if self._probe:
            try:
                from ml_runtime_probe import probe_once
                probe_once(window_frames, raw_features, self.scaler,
                           resized=resized, wrapper=self)
            except Exception as e:                       # noqa: BLE001
                print(f"[MLWrapper] ML_PROBE failed: {e}")
        return raw_features

    @staticmethod
    def _resize(frame, w, h):
        import cv2
        return cv2.resize(frame, (w, h))

    def predict(self, window_frames):
        """
        window_frames: list of 16 raw BGR frames.
        Returns: raw violence probability (float, uncalibrated XGBoost score)
        """
        t0 = time.perf_counter()
        raw_features = self._extract_features(window_frames)
        t1 = time.perf_counter()
        scaled = self.scaler.transform(raw_features.reshape(1, -1))
        reduced = self.pca.transform(scaled)
        t2 = time.perf_counter()
        prob = self.model.predict_proba(reduced)[0, 1]
        t3 = time.perf_counter()

        if self._timing:
            row = dict(self._tm)
            row["scaler+pca"] = (t2 - t1) * 1000.0
            row["xgb"] = (t3 - t2) * 1000.0
            row["TOTAL"] = (t3 - t0) * 1000.0
            self._stats.add(row)
        return float(prob)

    def predict_batch(self, list_of_windows):
        """For offline calibration scoring over many windows."""
        feats = np.stack([self._extract_features(w) for w in list_of_windows])
        scaled = self.scaler.transform(feats)
        reduced = self.pca.transform(scaled)
        probs = self.model.predict_proba(reduced)[:, 1]
        return probs

    def close(self):
        """Release resources held by StreamBPose (e.g. MediaPipe)."""
        close_fn = getattr(self.stream_b, "close", None)
        if callable(close_fn):
            if self._pose_pool is not None:
                self._pose_pool.submit(close_fn).result()
            else:
                close_fn()
        if self._pose_pool is not None:
            self._pose_pool.shutdown(wait=True)
            self._pose_pool = None