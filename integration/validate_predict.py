"""
validate_predict.py -- end-to-end safety net through the ML WRAPPER itself.

validate_features.py checks the feature vectors inside the ML MODEL folder.
This one checks what the integration actually consumes: the score returned by the
wrapper's predict(frames) -- including its resize, scaler, PCA and XGBoost.

It feeds the wrapper RAW frames exactly like the scheduler does (native resolution,
every FRAME_SKIP+1-th frame, 16 per window) and saves / compares the returned scores.

    python validate_predict.py save    ref_scores.npz --target my_wrapper:predict --videos a.mp4 b.mp4
    python validate_predict.py compare ref_scores.npz --target my_wrapper:predict --videos a.mp4 b.mp4

--target  module:attribute.  attribute is either a function predict(frames), or, with
          --factory, a zero-argument callable that returns an object with .predict(frames).
Run it from the integration folder (so the wrapper imports exactly as in production),
in a FRESH process each time, with the same videos and --windows-per-video.

Pass criteria (suggested): bit-identical for pure refactors; max |score diff| < 0.01 and
no decision flips at your threshold for numerically-near changes (batched YOLO, FP16).
"""
import argparse
import importlib
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.getcwd())

FRAME_SKIP, WINDOW_SIZE, WINDOW_STEP = 2, 16, 8      # trained protocol


def raw_windows(path, max_windows):
    cap, frames, i = cv2.VideoCapture(path), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % (FRAME_SKIP + 1) == 0:
            frames.append(f)                          # native resolution, untouched
        i += 1
    cap.release()
    wins = [frames[s:s + WINDOW_SIZE]
            for s in range(0, len(frames) - WINDOW_SIZE + 1, WINDOW_STEP)]
    return wins[:max_windows]


def resolve(target, factory):
    mod, attr = target.split(":")
    obj = getattr(importlib.import_module(mod), attr)
    return getattr(obj(), "predict") if factory else obj


def scalars(result):
    """Flatten whatever predict() returns into a list of floats."""
    if isinstance(result, dict):
        return [float(v) for _, v in sorted(result.items())
                if isinstance(v, (int, float, np.floating, np.integer))]
    if isinstance(result, (tuple, list, np.ndarray)):
        return [float(x) for x in np.ravel(result)
                if isinstance(x, (int, float, np.floating, np.integer))]
    return [float(result)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["save", "compare"])
    ap.add_argument("ref")
    ap.add_argument("--target", required=True)
    ap.add_argument("--factory", action="store_true")
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--windows-per-video", type=int, default=8)
    ap.add_argument("--thr", type=float, default=0.5, help="decision threshold for flip count")
    a = ap.parse_args()

    predict = resolve(a.target, a.factory)
    scores, tags = [], []
    for v in a.videos:
        for k, w in enumerate(raw_windows(v, a.windows_per_video)):
            scores.append(scalars(predict(w)))
            tags.append(f"{os.path.basename(v)}#{k}")
    S = np.array(scores, dtype=np.float64)
    print(f"scored {S.shape[0]} windows, {S.shape[1]} value(s) per window")

    if a.mode == "save":
        np.savez(a.ref, S=S, tags=np.array(tags))
        print("saved reference ->", a.ref)
        return

    R = np.load(a.ref, allow_pickle=False)
    if R["S"].shape != S.shape or list(R["tags"]) != tags:
        sys.exit(f"WINDOW MISMATCH: ref {R['S'].shape} vs now {S.shape}")
    d = np.abs(S - R["S"])
    print(f"max |diff| {d.max():.3e} | mean |diff| {d.mean():.3e} | "
          f"identical: {bool(np.array_equal(S, R['S']))}")
    flips = int(((S[:, 0] >= a.thr) != (R["S"][:, 0] >= a.thr)).sum())
    print(f"decision flips at {a.thr} on first value: {flips}")


if __name__ == "__main__":
    main()