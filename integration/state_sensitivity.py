"""
state_sensitivity.py -- how much does an ML score depend on WHICH windows were
scored before it?

Why: the pose stream (MediaPipe, static_image_mode=False, smooth_landmarks=True)
keeps a tracker and a smoothing filter between calls, so the first frames of a
window depend on the last frame of the previous window. In the live system the
worker skips windows depending on timing, so the same window can get slightly
different scores in different runs. This script measures how large that effect is.

For every video it scores the SAME windows with a FRESH wrapper instance for each
sequence:
    A   all windows in order                (reference; this is the training-like cadence)
    A2  all windows in order, new instance  (CONTROL: must equal A exactly)
    B   every second window only            (gaps, like a worker that skips)
    C   random ~35% of windows dropped      (irregular gaps; fixed seed)
and compares the scores of the windows each sequence has in common with A.

Run from the integration folder (so the wrapper imports as in production):
    python state_sensitivity.py --target wrappers.ml_wrapper:MLWrapper ^
        --videos sample1.mp4 sample2.mp4 sample3.mp4 sample4.mp4 --windows-per-video 20

--target is module:Class, a class whose instances have .predict(frames) (optional .close()).
"""
import argparse
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from validate_predict import raw_windows, scalars          # noqa: E402  (same window protocol)


def make_instance(target):
    mod, attr = target.split(":")
    return getattr(importlib.import_module(mod), attr)()


def run_sequence(target, windows, indices):
    inst = make_instance(target)
    out = {}
    try:
        for i in indices:
            out[i] = scalars(inst.predict(windows[i]))[0]
        zr = getattr(getattr(inst, "stream_b", None), "zero_pose_rate", None)
        zero_rate = float(zr()) if callable(zr) else None
    finally:
        close = getattr(inst, "close", None)
        if callable(close):
            try:
                close()
            except Exception:                               # noqa: BLE001
                pass
    return out, zero_rate


def compare(ref, other, thr):
    common = sorted(set(ref) & set(other))
    if not common:
        return None
    a = np.array([ref[i] for i in common]); b = np.array([other[i] for i in common])
    d = np.abs(a - b)
    return dict(n=len(common), differing=int((d > 1e-9).sum()), max=float(d.max()),
                mean=float(d.mean()), flips=int(((a >= thr) != (b >= thr)).sum()),
                big=int((d > 0.1).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="module:Class")
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--windows-per-video", type=int, default=20)
    ap.add_argument("--drop", type=float, default=0.35, help="fraction dropped in sequence C")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()

    tot = {k: dict(n=0, differing=0, flips=0, big=0, max=0.0, sum=0.0) for k in ("A2 (control)", "B every 2nd", "C random drop")}
    for v in a.videos:
        wins = raw_windows(v, a.windows_per_video)
        if len(wins) < 4:
            print(f"{os.path.basename(v)}: only {len(wins)} windows, skipped"); continue
        n = len(wins)
        rng = np.random.RandomState(a.seed)
        keep_c = [i for i in range(n) if rng.rand() >= a.drop] or [0]
        seqs = {"A": list(range(n)), "A2 (control)": list(range(n)),
                "B every 2nd": list(range(0, n, 2)), "C random drop": keep_c}
        res, zr = {}, {}
        for name, idx in seqs.items():
            res[name], zr[name] = run_sequence(a.target, wins, idx)
        print(f"\n== {os.path.basename(v)}  ({n} windows)   pose zero-rate by sequence: "
              + ", ".join(f"{k}={'n/a' if z is None else f'{z:.2f}'}" for k, z in zr.items()))
        print(f"{'sequence':<16}{'common':>7}{'differ':>8}{'max|d|':>10}{'mean|d|':>10}{'|d|>0.1':>9}{'flips':>7}")
        for name in ("A2 (control)", "B every 2nd", "C random drop"):
            r = compare(res["A"], res[name], a.thr)
            if r is None:
                continue
            print(f"{name:<16}{r['n']:>7}{r['differing']:>8}{r['max']:>10.4f}{r['mean']:>10.5f}{r['big']:>9}{r['flips']:>7}")
            t = tot[name]
            t["n"] += r["n"]; t["differing"] += r["differing"]; t["flips"] += r["flips"]
            t["big"] += r["big"]; t["max"] = max(t["max"], r["max"]); t["sum"] += r["mean"] * r["n"]
    print("\n== ALL VIDEOS")
    print(f"{'sequence':<16}{'common':>7}{'differ':>8}{'max|d|':>10}{'mean|d|':>10}{'|d|>0.1':>9}{'flips':>7}")
    for name, t in tot.items():
        if t["n"]:
            print(f"{name:<16}{t['n']:>7}{t['differing']:>8}{t['max']:>10.4f}{t['sum']/t['n']:>10.5f}{t['big']:>9}{t['flips']:>7}")
    c = tot["A2 (control)"]
    if c["n"] and c["differing"]:
        print("\nWARNING: the control differs -> scores are not even repeatable for the SAME sequence; "
              "fix that first (the B/C numbers are not interpretable).")


if __name__ == "__main__":
    main()