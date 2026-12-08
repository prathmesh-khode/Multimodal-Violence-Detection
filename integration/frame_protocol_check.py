"""
frame_protocol_check.py -- does the ML wrapper score the SAME video differently when it is
fed the TRAINING frame protocol vs 16 CONSECUTIVE frames?

Training protocol (config FRAME_SKIP=2): keep every 3rd frame, 16 kept frames per window
(= 48 raw frames, 1.6 s at 30 fps), window step 8 kept frames (= 24 raw frames).
The live CSV window labels (length 0.53 s, start frames in every phase mod 3) suggest the
live system may instead hand the wrapper 16 CONSECUTIVE raw frames (0.53 s). If so, every
motion feature is computed over a 3x shorter frame interval than the model was trained on.

This script feeds the wrapper BOTH versions of each window, starting at the same raw frame:
    train  : raw[s : s+48 : 3]   (16 frames, every 3rd)
    consec : raw[s : s+16]       (16 consecutive frames)
for s = 0, 24, 48, ... (one fresh wrapper instance per protocol, windows in time order).

Run from the integration folder:
    python frame_protocol_check.py --target wrappers.ml_wrapper:MLWrapper ^
        --videos sample3.mp4 sample4.mp4 --windows-per-video 20

It only measures. Scores are the wrapper's raw P(violence) (before the calibrator).
"""
import argparse
import importlib
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.getcwd())
from validate_predict import scalars                       # noqa: E402

FRAME_SKIP, WINDOW_SIZE, STEP_RAW = 2, 16, 24             # trained protocol; 24 raw = 8 kept frames


def read_frames(path, n_windows):
    need = (n_windows - 1) * STEP_RAW + WINDOW_SIZE * (FRAME_SKIP + 1)
    cap, frames = cv2.VideoCapture(path), []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    while len(frames) < need:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def starts_for(n_frames, n_windows):
    last = n_frames - WINDOW_SIZE * (FRAME_SKIP + 1)
    return [s for s in range(0, last + 1, STEP_RAW)][:n_windows]


def score_all(target, windows):
    mod, attr = target.split(":")
    inst = getattr(importlib.import_module(mod), attr)()
    try:
        out = [scalars(inst.predict(w))[0] for w in windows]
        zr = getattr(getattr(inst, "stream_b", None), "zero_pose_rate", None)
        return np.array(out), (float(zr()) if callable(zr) else None)
    finally:
        close = getattr(inst, "close", None)
        if callable(close):
            try:
                close()
            except Exception:                               # noqa: BLE001
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--windows-per-video", type=int, default=20)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()

    allT, allC = [], []
    for v in a.videos:
        frames, fps = read_frames(v, a.windows_per_video)
        ss = starts_for(len(frames), a.windows_per_video)
        if len(ss) < 3:
            print(f"{os.path.basename(v)}: too short, skipped"); continue
        train = [frames[s:s + WINDOW_SIZE * (FRAME_SKIP + 1):FRAME_SKIP + 1] for s in ss]
        consec = [frames[s:s + WINDOW_SIZE] for s in ss]
        assert all(len(w) == WINDOW_SIZE for w in train + consec)
        T, zt = score_all(a.target, train)
        C, zc = score_all(a.target, consec)
        allT.append(T); allC.append(C)
        corr = float(np.corrcoef(T, C)[0, 1]) if T.std() > 0 and C.std() > 0 else float("nan")
        flips = int(((T >= a.thr) != (C >= a.thr)).sum())
        print(f"\n== {os.path.basename(v)}  ({len(ss)} windows, {fps:.0f} fps)")
        print(f"{'t_start(s)':>10}{'train(skip2)':>14}{'consecutive':>13}{'diff':>9}")
        for s, t, c in zip(ss, T, C):
            print(f"{s / fps:>10.2f}{t:>14.3f}{c:>13.3f}{c - t:>+9.3f}")
        zs = lambda z: "n/a" if z is None else f"{z:.2f}"
        print(f"mean train {T.mean():.3f} | mean consecutive {C.mean():.3f} | corr {corr:.2f} | "
              f"windows >= {a.thr}: train {int((T >= a.thr).sum())}, consecutive {int((C >= a.thr).sum())} | "
              f"decision flips {flips} | pose zero-rate train {zs(zt)}, consecutive {zs(zc)}")
    if allT:
        T, C = np.concatenate(allT), np.concatenate(allC)
        corr = float(np.corrcoef(T, C)[0, 1]) if T.std() > 0 and C.std() > 0 else float("nan")
        print(f"\n== ALL: {len(T)} windows | mean train {T.mean():.3f}, consecutive {C.mean():.3f} | corr {corr:.2f} | "
              f"flips {int(((T >= a.thr) != (C >= a.thr)).sum())} | "
              f"windows >= {a.thr}: train {int((T >= a.thr).sum())}, consecutive {int((C >= a.thr).sum())}")


if __name__ == "__main__":
    main()