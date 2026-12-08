"""
ml_runtime_probe.py -- one-shot facts about what the RUNNING integration really does.

Easiest use: set the environment variable ML_PROBE=1 before starting the integration
(wrappers/ml_wrapper.py then calls probe_once() on its first window). Put this file
in the integration root, next to wrappers/. It prints one "[ML PROBE]" block, once.
It only reads values.

Why it reads values from the streams modules and not from `config`: the wrapper swaps
the ML project's config.py in ONLY while importing streams/, then restores the
integration's config. The streams modules keep the values they bound at import time,
so those are the values that actually matter.
"""
import os
import sys
import threading

_done = False


def _g(modname, attr):
    m = sys.modules.get(modname)
    return getattr(m, attr, "<not found>") if m is not None else "<module not loaded>"


def probe_once(raw_frames, vec=None, scaler=None, resized=None, wrapper=None):
    global _done
    if _done:
        return
    _done = True
    out = ["[ML PROBE] ------------------------------------------------"]
    try:
        import cv2
        import numpy as np
        out.append(f"raw frames        : {len(raw_frames)} x {raw_frames[0].shape} {raw_frames[0].dtype}")
        if resized is not None:
            out.append(f"resized frames    : {len(resized)} x {resized[0].shape}")
        trained = (_g("streams.stream_c_yolo", "RESIZE_H"), _g("streams.stream_c_yolo", "RESIZE_W"))
        out.append(f"trained size HxW  : {trained} (ML project config, bound by streams)")
        if resized is not None:
            out.append(f"  resized == trained size: {tuple(resized[0].shape[:2]) == trained}")
        try:
            import config as icfg
            out.append(f"integration config: {icfg.__file__}")
            out.append(f"  ML_RESIZE_W/H   : {getattr(icfg, 'ML_RESIZE_W', '<missing>')} / "
                       f"{getattr(icfg, 'ML_RESIZE_H', '<missing>')}")
        except Exception as e:                                   # noqa: BLE001
            out.append(f"integration config import failed: {e}")
        out.append(f"STABILIZER_MODE   : {_g('streams.camera_stabilizer', 'STABILIZER_MODE')}"
                   "   (trained model needs 'homography')")
        out.append(f"YOLO device/conf  : {_g('streams.human_mask', 'YOLO_DEVICE')} / "
                   f"{_g('streams.human_mask', 'YOLO_CONF')}")
        out.append(f"POSE_MIN_VISIBILITY: {_g('streams.stream_b_pose', 'POSE_MIN_VISIBILITY')}")
        for name in ("streams.stream_a_classical", "streams.stream_c_yolo", "streams.human_mask"):
            m = sys.modules.get(name)
            out.append(f"file {name:<28}: {getattr(m, '__file__', '<not loaded>')}")
        sa = sys.modules.get("streams.stream_a_classical")
        if sa is not None and getattr(sa, "__file__", None):
            patched = "last_boxes_list" in open(sa.__file__, encoding="utf-8").read()
            out.append(f"Stream C reuse patch present in stream_a file: {patched}")
        if wrapper is not None:
            out.append(f"one shared YOLO model (A is C): {wrapper.stream_c.hme is wrapper.stream_a.hme}")
            out.append(f"Stream C reuses A's boxes     : {getattr(wrapper, '_reuse_boxes', '?')}")
        if vec is not None:
            out.append(f"feature vector    : length {np.asarray(vec).shape[-1]}")
        if scaler is not None:
            out.append(f"scaler expects    : {getattr(scaler, 'n_features_in_', '?')} features")
        out.append(f"cv2 threads       : {cv2.getNumThreads()}")
    except Exception as e:                                       # noqa: BLE001
        out.append(f"probe error: {type(e).__name__}: {e}")
    try:
        import torch
        out.append(f"torch             : {torch.__version__} | cuda build {torch.version.cuda} "
                   f"| available {torch.cuda.is_available()} | intra-op threads {torch.get_num_threads()}")
    except Exception as e:                                       # noqa: BLE001
        out.append(f"torch import failed: {e}")
    out.append(f"process threads   : {threading.active_count()} "
               f"({', '.join(sorted(t.name for t in threading.enumerate()))})")
    out.append(f"os.cpu_count      : {os.cpu_count()}")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        out.append(f"env {k:<21}: {os.environ.get(k, '<unset>')}")
    out.append(f"python            : {sys.version.split()[0]} | {sys.executable}")
    out.append("[ML PROBE] ------------------------------------------------")
    print("\n".join(out), flush=True)