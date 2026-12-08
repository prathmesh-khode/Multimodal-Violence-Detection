"""
profile_farneback.py

Measure Farneback optical-flow latency for several parameter configurations.

IMPORTANT:
- This script does NOT modify StreamAClassical.
- It only calls cv2.calcOpticalFlowFarneback() directly.
- All configurations are tested on the same 16-frame windows.
- Run from the integration environment.

Run:
    python profile_farneback.py
"""

import sys
import time
import cv2
import numpy as np


# ============================================================
# PATH TO ML PROJECT
# ============================================================

ML_PROJECT_PATH = r"D:\ML-Violence Detection"

if ML_PROJECT_PATH not in sys.path:
    sys.path.insert(0, ML_PROJECT_PATH)


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = r"D:\integration_system\integration\sample3.mp4"

WINDOW_SIZE = 16
NUM_WINDOWS = 10
WARMUP_WINDOWS = 1


# Current production configuration
BASE_CONFIG = {
    "pyr_scale": 0.5,
    "levels": 3,
    "winsize": 15,
    "iterations": 3,
    "poly_n": 5,
    "poly_sigma": 1.2,
    "flags": 0,
}


# ============================================================
# CONFIGURATIONS TO TEST
# ============================================================
#
# Change ONE parameter at a time.
#
# Baseline:
#   levels=3, winsize=15, iterations=3
#
# Candidates:
#   levels=2
#   iterations=2
#   winsize=11
#   winsize=9
#
# We deliberately do not change multiple parameters together yet.
# ============================================================

TEST_CONFIGS = [
    (
        "BASELINE",
        BASE_CONFIG.copy(),
    ),

    (
        "levels=2",
        {
            **BASE_CONFIG,
            "levels": 2,
        },
    ),

    (
        "iterations=2",
        {
            **BASE_CONFIG,
            "iterations": 2,
        },
    ),

    (
        "winsize=11",
        {
            **BASE_CONFIG,
            "winsize": 11,
        },
    ),

    (
        "winsize=9",
        {
            **BASE_CONFIG,
            "winsize": 9,
        },
    ),
]


# ============================================================
# LOAD VIDEO
# ============================================================

print("=" * 70)
print("FARNEBACK PARAMETER PROFILER")
print("=" * 70)

print(f"Video: {VIDEO_PATH}")
print(f"Window size: {WINDOW_SIZE}")
print(f"Measured windows: {NUM_WINDOWS}")
print()

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")


windows = []

while len(windows) < NUM_WINDOWS + WARMUP_WINDOWS:

    frames = []

    for _ in range(WINDOW_SIZE):
        ret, frame = cap.read()

        if not ret:
            break

        frames.append(frame)

    if len(frames) == WINDOW_SIZE:
        windows.append(frames)
    else:
        break

cap.release()

print(f"Loaded {len(windows)} windows")

if len(windows) < NUM_WINDOWS + WARMUP_WINDOWS:
    raise RuntimeError(
        f"Not enough windows. Required "
        f"{NUM_WINDOWS + WARMUP_WINDOWS}, got {len(windows)}."
    )


# ============================================================
# CONVERT TO GRAYSCALE
# ============================================================

print()
print("Converting frames to grayscale...")

gray_windows = []

for i, frames in enumerate(windows):

    grays = [
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for frame in frames
    ]

    gray_windows.append(grays)

    print(
        f"Prepared window {i + 1}/"
        f"{len(windows)}"
    )


# ============================================================
# FARNEBACK BENCHMARK
# ============================================================

def benchmark_config(name, config):

    print()
    print("-" * 70)
    print(f"Testing: {name}")
    print(f"Configuration: {config}")
    print("-" * 70)

    # --------------------------------------------------------
    # Warmup
    # --------------------------------------------------------

    print("Warmup...")

    warmup_grays = gray_windows[0]

    for i in range(len(warmup_grays) - 1):

        cv2.calcOpticalFlowFarneback(
            warmup_grays[i],
            warmup_grays[i + 1],
            None,
            **config,
        )

    # --------------------------------------------------------
    # Measurement
    # --------------------------------------------------------

    window_times = []
    call_times = []

    for window_idx in range(
        WARMUP_WINDOWS,
        WARMUP_WINDOWS + NUM_WINDOWS
    ):

        grays = gray_windows[window_idx]

        start_window = time.perf_counter()

        for i in range(len(grays) - 1):

            start_call = time.perf_counter()

            flow = cv2.calcOpticalFlowFarneback(
                grays[i],
                grays[i + 1],
                None,
                **config,
            )

            end_call = time.perf_counter()

            call_times.append(
                (end_call - start_call) * 1000.0
            )

            # Prevent accidental optimization/elimination.
            if flow is None:
                raise RuntimeError(
                    "Farneback returned None."
                )

        end_window = time.perf_counter()

        window_ms = (
            end_window - start_window
        ) * 1000.0

        window_times.append(window_ms)

        print(
            f"Window {window_idx - WARMUP_WINDOWS + 1:2d}: "
            f"{window_ms:8.2f} ms"
        )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    mean_window = float(np.mean(window_times))
    median_window = float(np.median(window_times))
    min_window = float(np.min(window_times))
    max_window = float(np.max(window_times))
    p95_window = float(np.percentile(window_times, 95))

    mean_call = float(np.mean(call_times))
    median_call = float(np.median(call_times))

    return {
        "name": name,
        "config": config,
        "mean_window": mean_window,
        "median_window": median_window,
        "min_window": min_window,
        "max_window": max_window,
        "p95_window": p95_window,
        "mean_call": mean_call,
        "median_call": median_call,
    }


# ============================================================
# RUN ALL CONFIGURATIONS
# ============================================================

results = []

for name, config in TEST_CONFIGS:

    result = benchmark_config(
        name,
        config,
    )

    results.append(result)


# ============================================================
# FINAL COMPARISON
# ============================================================

baseline = results[0]["mean_window"]


print()
print("=" * 70)
print("FINAL FARNEBACK COMPARISON")
print("=" * 70)

print()

print(
    f"{'Configuration':<20}"
    f"{'Mean/window':>15}"
    f"{'Median':>12}"
    f"{'P95':>12}"
    f"{'Speedup':>12}"
    f"{'Saving':>12}"
)

print("-" * 70)

for result in results:

    mean_ms = result["mean_window"]

    speedup = baseline / mean_ms

    saving = (
        (baseline - mean_ms)
        / baseline
        * 100.0
    )

    print(
        f"{result['name']:<20}"
        f"{mean_ms:>15.2f}"
        f"{result['median_window']:>12.2f}"
        f"{result['p95_window']:>12.2f}"
        f"{speedup:>12.3f}x"
        f"{saving:>11.2f}%"
    )


# ============================================================
# CALL-LEVEL INFORMATION
# ============================================================

print()
print("=" * 70)
print("CALL-LEVEL INFORMATION")
print("=" * 70)

print()

for result in results:

    print(
        f"{result['name']:<20}"
        f"mean call = {result['mean_call']:.3f} ms, "
        f"median call = {result['median_call']:.3f} ms"
    )


# ============================================================
# BASELINE REMINDER
# ============================================================

print()
print("=" * 70)
print("IMPORTANT")
print("=" * 70)

print(
    "Baseline is the current production configuration."
)

print(
    "Do NOT change StreamAClassical yet."
)

print(
    "This test only measures Farneback runtime."
)

print(
    "A faster configuration is NOT automatically acceptable:"
)

print(
    "we must later verify its effect on the optical-flow "
    "features and final ML predictions."
)

print()