"""
profile_farneback_feature_impact.py

Compare the 20 A1 optical-flow features produced by:

    Baseline:    Farneback iterations=3
    Candidate:   Farneback iterations=2

IMPORTANT:
- This does NOT modify StreamAClassical.
- This does NOT modify production configuration.
- Both configurations use exactly the same video windows.
- Homography stabilization is kept identical.
- Only Farneback iterations are changed.

Run from:
    D:\integration_system\integration

Command:
    python profile_farneback_feature_impact.py
"""

import sys
import time
import cv2
import numpy as np


# ============================================================
# ML PROJECT PATH
# ============================================================

ML_PROJECT_PATH = r"D:\ML-Violence Detection"

if ML_PROJECT_PATH not in sys.path:
    sys.path.insert(0, ML_PROJECT_PATH)


# ============================================================
# IMPORT PROJECT COMPONENTS
# ============================================================

from streams.camera_stabilizer import CameraStabilizer


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = r"D:\integration_system\integration\sample3.mp4"

WINDOW_SIZE = 16
NUM_WINDOWS = 10
WARMUP_WINDOWS = 1


BASE_CONFIG = {
    "pyr_scale": 0.5,
    "levels": 3,
    "winsize": 15,
    "iterations": 3,
    "poly_n": 5,
    "poly_sigma": 1.2,
    "flags": 0,
}


CANDIDATE_CONFIG = {
    **BASE_CONFIG,
    "iterations": 2,
}


# ============================================================
# A1 FEATURE NAMES
# ============================================================
#
# These correspond to the exact 20-element return vector
# currently used by StreamAClassical._optical_flow().
# ============================================================

FEATURE_NAMES = [
    "flow_mean_magnitude",       # [0]
    "flow_std_magnitude",        # [1]
    "flow_max_magnitude",        # [2]
    "flow_mean_jerk",            # [3]
    "flow_max_jerk",             # [4]
    "flow_mean_acceleration",    # [5]
    "flow_entropy",              # [6]
    "flow_mean_divergence",      # [7]
    "flow_max_divergence",       # [8]
    "flow_mean_curl",            # [9]
    "direction_hist_0",          # [10]
    "direction_hist_1",          # [11]
    "direction_hist_2",          # [12]
    "direction_hist_3",          # [13]
    "direction_hist_4",          # [14]
    "direction_hist_5",          # [15]
    "direction_hist_6",          # [16]
    "direction_hist_7",          # [17]
    "active_flow_ratio",         # [18]
    "ego_motion",                # [19]
]


# ============================================================
# FARNEBACK + A1 IMPLEMENTATION
# ============================================================
#
# This mirrors the current _optical_flow() computation.
#
# The ONLY intentional difference between baseline and
# candidate is the Farneback configuration.
# ============================================================

def compute_a1(grays, stabilizer, farneback_config):

    H, W = grays[0].shape[:2]

    DIAG = float(
        np.sqrt(H ** 2 + W ** 2)
    )

    flows = []
    mag_series = []

    for i in range(len(grays) - 1):

        raw = cv2.calcOpticalFlowFarneback(
            grays[i],
            grays[i + 1],
            None,
            **farneback_config,
        )

        flow = stabilizer.compensate(
            raw,
            grays[i],
            grays[i + 1],
        )

        flows.append(flow)

        mag, _ = cv2.cartToPolar(
            flow[..., 0],
            flow[..., 1],
        )

        mag = mag / DIAG

        mag_series.append(mag)

    if not flows:

        return np.zeros(
            20,
            dtype=np.float32,
        )

    # --------------------------------------------------------
    # Normalize flow vectors
    # --------------------------------------------------------

    flows_norm = []

    for flow in flows:

        fn = flow.copy()

        fn[..., 0] /= DIAG
        fn[..., 1] /= DIAG

        flows_norm.append(fn)

    # --------------------------------------------------------
    # Stack magnitude maps
    # --------------------------------------------------------

    mag_stack = np.stack(
        mag_series
    )

    # --------------------------------------------------------
    # Global statistics
    # --------------------------------------------------------

    mean_mag = float(
        mag_stack.mean()
    )

    std_mag = float(
        mag_stack.std()
    )

    max_mag = float(
        mag_stack.max()
    )

    # --------------------------------------------------------
    # Temporal statistics
    # --------------------------------------------------------

    mpf = mag_stack.mean(
        axis=(1, 2)
    )

    if len(mpf) > 1:

        j = np.abs(
            np.diff(mpf)
        )

        mean_jerk = float(
            j.mean()
        )

        max_jerk = float(
            j.max()
        )

    else:

        mean_jerk = 0.0
        max_jerk = 0.0

    mean_accel = (
        float(
            np.abs(
                np.diff(
                    mpf,
                    n=2,
                )
            ).mean()
        )
        if len(mpf) > 2
        else 0.0
    )

    # --------------------------------------------------------
    # Direction histogram
    # --------------------------------------------------------

    all_angles = np.concatenate([
        cv2.cartToPolar(
            fn[..., 0],
            fn[..., 1],
        )[1].flatten()
        for fn in flows_norm
    ])

    dir_hist, _ = np.histogram(
        all_angles,
        bins=8,
        range=(0, 2 * np.pi),
        density=True,
    )

    dir_hist = dir_hist.astype(
        np.float32
    )

    hn = dir_hist / (
        dir_hist.sum() + 1e-9
    )

    # scipy is used by the production code
    from scipy.stats import entropy as scipy_entropy

    flow_ent = float(
        scipy_entropy(
            hn + 1e-9
        )
    )

    # --------------------------------------------------------
    # Divergence + curl
    # --------------------------------------------------------

    div_list = []
    curl_list = []

    for fn in flows_norm:

        u = fn[..., 0]
        v = fn[..., 1]

        div = (
            np.gradient(
                u,
                axis=1,
            )
            +
            np.gradient(
                v,
                axis=0,
            )
        )

        curl = (
            np.gradient(
                v,
                axis=1,
            )
            -
            np.gradient(
                u,
                axis=0,
            )
        )

        div_list.append(
            float(
                np.abs(div).mean()
            )
        )

        curl_list.append(
            float(
                np.abs(curl).mean()
            )
        )

    mean_div = float(
        np.mean(div_list)
    )

    max_div = float(
        np.max(div_list)
    )

    mean_curl = float(
        np.mean(curl_list)
    )

    # --------------------------------------------------------
    # Active flow ratio
    # --------------------------------------------------------

    active_ratio = float(
        (
            mag_stack > 0.005
        ).mean()
    )

    # --------------------------------------------------------
    # Ego-motion
    # --------------------------------------------------------

    ego_mags = []

    for fn in flows_norm:

        c = fn.copy()

        c[..., 0] -= np.median(
            fn[..., 0]
        )

        c[..., 1] -= np.median(
            fn[..., 1]
        )

        m, _ = cv2.cartToPolar(
            c[..., 0],
            c[..., 1],
        )

        ego_mags.append(
            float(m.mean())
        )

    ego_mag = float(
        np.mean(ego_mags)
    )

    # --------------------------------------------------------
    # Final exact 20-D vector
    # --------------------------------------------------------

    features = np.array(
        [
            mean_mag,
            std_mag,
            max_mag,
            mean_jerk,
            max_jerk,
            mean_accel,
            flow_ent,
            mean_div,
            max_div,
            mean_curl,
            *dir_hist,
            active_ratio,
            ego_mag,
        ],
        dtype=np.float32,
    )

    return features


# ============================================================
# LOAD VIDEO
# ============================================================

print("=" * 70)
print("FARNEBACK FEATURE-IMPACT PROFILER")
print("=" * 70)

print(f"Video: {VIDEO_PATH}")
print(f"Window size: {WINDOW_SIZE}")
print(f"Measured windows: {NUM_WINDOWS}")
print()

cap = cv2.VideoCapture(
    VIDEO_PATH
)

if not cap.isOpened():

    raise RuntimeError(
        f"Could not open video: {VIDEO_PATH}"
    )


windows = []

while len(windows) < (
    NUM_WINDOWS + WARMUP_WINDOWS
):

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


print(
    f"Loaded {len(windows)} windows"
)

if len(windows) < (
    NUM_WINDOWS + WARMUP_WINDOWS
):

    raise RuntimeError(
        "Not enough complete windows."
    )


# ============================================================
# GRAYSCALE PREPARATION
# ============================================================

print()
print("Preparing grayscale frames...")

gray_windows = []

for i, frames in enumerate(windows):

    grays = [
        cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )
        for frame in frames
    ]

    gray_windows.append(grays)

    print(
        f"Prepared window "
        f"{i + 1}/{len(windows)}"
    )


# ============================================================
# CREATE TWO INDEPENDENT STABILIZERS
# ============================================================
#
# Each configuration gets its own stabilizer so that no
# internal state can accidentally leak between tests.
# ============================================================

baseline_stabilizer = CameraStabilizer(
    mode="homography"
)

candidate_stabilizer = CameraStabilizer(
    mode="homography"
)


# ============================================================
# WARMUP
# ============================================================

print()
print("Running warmup...")

warmup_frames = gray_windows[0]

_ = compute_a1(
    warmup_frames,
    baseline_stabilizer,
    BASE_CONFIG,
)

_ = compute_a1(
    warmup_frames,
    candidate_stabilizer,
    CANDIDATE_CONFIG,
)


# ============================================================
# MEASURE FEATURES
# ============================================================

print()
print("Running feature comparison...")
print()

baseline_features = []
candidate_features = []

baseline_times = []
candidate_times = []


for i in range(
    WARMUP_WINDOWS,
    WARMUP_WINDOWS + NUM_WINDOWS
):

    grays = gray_windows[i]

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    start = time.perf_counter()

    baseline = compute_a1(
        grays,
        baseline_stabilizer,
        BASE_CONFIG,
    )

    end = time.perf_counter()

    baseline_ms = (
        end - start
    ) * 1000.0

    # --------------------------------------------------------
    # Candidate
    # --------------------------------------------------------

    start = time.perf_counter()

    candidate = compute_a1(
        grays,
        candidate_stabilizer,
        CANDIDATE_CONFIG,
    )

    end = time.perf_counter()

    candidate_ms = (
        end - start
    ) * 1000.0

    baseline_features.append(
        baseline
    )

    candidate_features.append(
        candidate
    )

    baseline_times.append(
        baseline_ms
    )

    candidate_times.append(
        candidate_ms
    )

    print(
        f"Window {i - WARMUP_WINDOWS + 1:2d}: "
        f"baseline={baseline_ms:8.2f} ms   "
        f"candidate={candidate_ms:8.2f} ms"
    )


baseline_features = np.asarray(
    baseline_features,
    dtype=np.float64,
)

candidate_features = np.asarray(
    candidate_features,
    dtype=np.float64,
)


# ============================================================
# FEATURE DIFFERENCES
# ============================================================

absolute_diff = np.abs(
    candidate_features
    -
    baseline_features
)


mean_baseline = np.mean(
    baseline_features,
    axis=0,
)

mean_candidate = np.mean(
    candidate_features,
    axis=0,
)

mean_abs_diff = np.mean(
    absolute_diff,
    axis=0,
)

max_abs_diff = np.max(
    absolute_diff,
    axis=0,
)


# ============================================================
# RELATIVE DIFFERENCE
# ============================================================
#
# We use a small epsilon because some features can be very
# close to zero.
# ============================================================

EPS = 1e-8

relative_diff = (
    absolute_diff
    /
    (
        np.abs(baseline_features)
        + EPS
    )
)

mean_relative_diff = np.mean(
    relative_diff,
    axis=0,
) * 100.0

max_relative_diff = np.max(
    relative_diff,
    axis=0,
) * 100.0


# ============================================================
# CORRELATION
# ============================================================

correlations = []

for feature_idx in range(20):

    x = baseline_features[:, feature_idx]
    y = candidate_features[:, feature_idx]

    if (
        np.std(x) < EPS
        or
        np.std(y) < EPS
    ):

        correlations.append(
            np.nan
        )

    else:

        correlations.append(
            np.corrcoef(
                x,
                y,
            )[0, 1]
        )


correlations = np.asarray(
    correlations
)


# ============================================================
# LATENCY RESULTS
# ============================================================

print()
print("=" * 70)
print("LATENCY COMPARISON")
print("=" * 70)

baseline_mean_ms = float(
    np.mean(baseline_times)
)

candidate_mean_ms = float(
    np.mean(candidate_times)
)

saving_ms = (
    baseline_mean_ms
    -
    candidate_mean_ms
)

saving_percent = (
    saving_ms
    /
    baseline_mean_ms
    *
    100.0
)

print(
    f"Baseline iterations=3 : "
    f"{baseline_mean_ms:.2f} ms/window"
)

print(
    f"Candidate iterations=2: "
    f"{candidate_mean_ms:.2f} ms/window"
)

print(
    f"Saving                 : "
    f"{saving_ms:.2f} ms/window"
)

print(
    f"Saving percentage      : "
    f"{saving_percent:.2f}%"
)


# ============================================================
# FEATURE IMPACT TABLE
# ============================================================

print()
print("=" * 70)
print("20-D FEATURE IMPACT")
print("=" * 70)

print()

print(
    f"{'Idx':>3} "
    f"{'Feature':<27} "
    f"{'Base Mean':>12} "
    f"{'Cand Mean':>12} "
    f"{'Abs Diff':>12} "
    f"{'Rel Diff':>11} "
    f"{'Corr':>9}"
)

print("-" * 95)

for i, name in enumerate(
    FEATURE_NAMES
):

    corr = correlations[i]

    corr_text = (
        f"{corr:.5f}"
        if np.isfinite(corr)
        else "N/A"
    )

    print(
        f"{i:>3} "
        f"{name:<27} "
        f"{mean_baseline[i]:>12.6g} "
        f"{mean_candidate[i]:>12.6g} "
        f"{mean_abs_diff[i]:>12.6g} "
        f"{mean_relative_diff[i]:>10.3f}% "
        f"{corr_text:>9}"
    )


# ============================================================
# MAXIMUM DIFFERENCE
# ============================================================

print()
print("=" * 70)
print("MAXIMUM ABSOLUTE DIFFERENCE")
print("=" * 70)

print()

print(
    f"{'Idx':>3} "
    f"{'Feature':<27} "
    f"{'Max Abs Diff':>15} "
    f"{'Max Rel Diff':>15}"
)

print("-" * 70)

for i, name in enumerate(
    FEATURE_NAMES
):

    print(
        f"{i:>3} "
        f"{name:<27} "
        f"{max_abs_diff[i]:>15.6g} "
        f"{max_relative_diff[i]:>14.3f}%"
    )


# ============================================================
# OVERALL SUMMARY
# ============================================================

print()
print("=" * 70)
print("OVERALL FEATURE-IMPACT SUMMARY")
print("=" * 70)

overall_mean_abs = float(
    np.mean(mean_abs_diff)
)

overall_max_abs = float(
    np.max(max_abs_diff)
)

overall_mean_relative = float(
    np.mean(mean_relative_diff)
)

overall_max_relative = float(
    np.max(max_relative_diff)
)

finite_corr = correlations[
    np.isfinite(correlations)
]

mean_corr = (
    float(np.mean(finite_corr))
    if len(finite_corr) > 0
    else float("nan")
)

print(
    f"Mean absolute feature difference : "
    f"{overall_mean_abs:.6g}"
)

print(
    f"Maximum absolute feature diff   : "
    f"{overall_max_abs:.6g}"
)

print(
    f"Mean relative feature difference: "
    f"{overall_mean_relative:.3f}%"
)

print(
    f"Maximum relative feature diff   : "
    f"{overall_max_relative:.3f}%"
)

print(
    f"Mean feature correlation         : "
    f"{mean_corr:.6f}"
)


# ============================================================
# MOST AFFECTED FEATURES
# ============================================================

print()
print("=" * 70)
print("MOST AFFECTED FEATURES")
print("=" * 70)

ranking = np.argsort(
    mean_relative_diff
)[::-1]

print()

for rank, idx in enumerate(
    ranking[:10],
    start=1,
):

    print(
        f"{rank:2d}. "
        f"{FEATURE_NAMES[idx]:<27} "
        f"mean relative diff = "
        f"{mean_relative_diff[idx]:.3f}%   "
        f"mean abs diff = "
        f"{mean_abs_diff[idx]:.6g}"
    )


# ============================================================
# IMPORTANT
# ============================================================

print()
print("=" * 70)
print("IMPORTANT")
print("=" * 70)

print(
    "This experiment does NOT modify StreamAClassical."
)

print(
    "iterations=2 is NOT being accepted yet."
)

print(
    "The next decision must consider both:"
)

print(
    "1. Feature stability"
)

print(
    "2. Final ML prediction stability"
)

print(
    "Do not retrain scaler/PCA/XGBoost based on this test."
)

print(
    "Do not change production Farneback parameters yet."
)

print()