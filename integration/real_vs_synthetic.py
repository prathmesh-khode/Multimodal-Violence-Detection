# profile_real_video_vs_synthetic.py
"""
Investigates why profile_full_breakdown.py measured ~4.9s/window on a
SYNTHETIC random-noise window, but the real events.csv run shows
ml_latency_ms around 1431-1770ms per real call -- a ~3x gap that needs
explaining before ML_TRIGGER_INTERVAL_S is retuned from either number.

Tests two hypotheses directly:
  1. Warm-up cost: does the FIRST extract() call cost much more than
     subsequent calls, even on the same input? (profile_full_breakdown.py
     only ever ran extract() ONCE, right after constructing MLWrapper()
     fresh -- which includes one-time CUDA kernel compilation/caching.)
  2. Content-dependent cost: does extract() cost meaningfully different
     amounts on real video frames (with real people, real backgrounds)
     vs synthetic random noise (which may trigger different YOLO
     detection-count code paths downstream)?

Run from D:\\integration_system\\integration\\ :
    python profile_real_video_vs_synthetic.py --video path\\to\\real_clip.mp4
"""

import argparse
import time
import numpy as np
import cv2

from wrappers.ml_wrapper import MLWrapper


def time_n_calls(stream_a, frames, n=5, label=""):
    times = []
    for i in range(n):
        t0 = time.time()
        stream_a.extract(frames)
        dt = time.time() - t0
        times.append(dt)
        print(f"  [{label}] call {i+1}/{n}: {dt*1000:.0f} ms")
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    args = ap.parse_args()

    print("Constructing MLWrapper() (includes any one-time CUDA warm-up)...")
    ml = MLWrapper()
    stream_a = ml.stream_a

    # ── Real video frames ──────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    real_frames = []
    while len(real_frames) < 16:
        ret, frame = cap.read()
        if not ret:
            break
        real_frames.append(frame)
    cap.release()

    if len(real_frames) < 16:
        raise SystemExit(f"Video only yielded {len(real_frames)} frames, need 16.")

    print(f"\nRead {len(real_frames)} real frames from {args.video}")

    # ── Synthetic random-noise frames (same as profile_full_breakdown.py) ──
    synthetic_frames = [
        np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(16)
    ]
    # Resize real frames to match if needed, so shape isn't a confound
    H, W = real_frames[0].shape[:2]
    print(f"Real frame shape: {real_frames[0].shape} -- resizing synthetic to match")
    synthetic_frames = [
        np.random.randint(0, 255, (H, W, 3), dtype=np.uint8) for _ in range(16)
    ]

    print("\n" + "=" * 70)
    print("ROUND 1: first-ever calls (tests warm-up hypothesis)")
    print("=" * 70)
    print("Real video, call 1 (includes any first-call warm-up):")
    real_times = time_n_calls(stream_a, real_frames, n=1, label="real-first")

    print("\nSynthetic noise, same warmed-up wrapper, call 1:")
    synth_times = time_n_calls(stream_a, synthetic_frames, n=1, label="synth-first")

    print("\n" + "=" * 70)
    print("ROUND 2: repeated calls on REAL frames (steady-state real cost)")
    print("=" * 70)
    real_times_repeat = time_n_calls(stream_a, real_frames, n=5, label="real-repeat")

    print("\n" + "=" * 70)
    print("ROUND 3: repeated calls on SYNTHETIC frames (steady-state synthetic cost)")
    print("=" * 70)
    synth_times_repeat = time_n_calls(stream_a, synthetic_frames, n=5, label="synth-repeat")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Real video,  1st call         : {real_times[0]*1000:7.0f} ms")
    print(f"Synthetic,   1st call (warm)   : {synth_times[0]*1000:7.0f} ms")
    print(f"Real video,  steady-state mean : {np.mean(real_times_repeat)*1000:7.0f} ms "
         f"(min {min(real_times_repeat)*1000:.0f}, max {max(real_times_repeat)*1000:.0f})")
    print(f"Synthetic,   steady-state mean : {np.mean(synth_times_repeat)*1000:7.0f} ms "
         f"(min {min(synth_times_repeat)*1000:.0f}, max {max(synth_times_repeat)*1000:.0f})")

    print("\nInterpretation:")
    real_steady = np.mean(real_times_repeat)
    synth_steady = np.mean(synth_times_repeat)
    if abs(real_steady - synth_steady) / max(real_steady, synth_steady) < 0.15:
        print("  Real vs synthetic steady-state times are CLOSE (<15% apart) --")
        print("  content (real people vs noise) is NOT the main explanation.")
        print("  The gap vs the original 4948ms single-call measurement is most")
        print("  likely WARM-UP cost (first call after constructing MLWrapper())")
        print("  rather than a real/synthetic content difference.")
    else:
        ratio = real_steady / synth_steady
        print(f"  Real vs synthetic steady-state times DIFFER meaningfully "
             f"(ratio {ratio:.2f}x) -- frame CONTENT matters, likely via "
             f"YOLO detection count differences cascading into downstream "
             f"per-person loops (_hog_features, bg_sub._person_features).")

    print(f"\n  Use the REAL-VIDEO STEADY-STATE number ({real_steady*1000:.0f} ms) "
         f"as the basis for ML_TRIGGER_INTERVAL_S, not the single synthetic-"
         f"noise measurement from profile_full_breakdown.py and not the "
         f"fanned-out events.csv latency values (which, since they're the "
         f"SAME ModelPrediction object copied across events, only ever show "
         f"you ONE real measurement per gap, not a distribution).")


if __name__ == "__main__":
    main()