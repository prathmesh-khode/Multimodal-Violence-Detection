"""
profile_ml_stages.py

Profiles the current Stream A classical ML feature-extraction pipeline
stage by stage using real video frames.

IMPORTANT:
- This script does NOT modify production code.
- Run it from the integration environment.
- The ML project remains at D:\\ML-Violence Detection.
- STABILIZER_MODE must remain "homography" for the current setup.

Stages measured:
    1. YOLO person detection + masks
    2. Mask application
    3. A1 Optical Flow + Homography stabilization
    4. A2 Frame Difference
    5. A3 HOG
    6. A4 Background Subtraction
    7. Feature concatenation + sanitization
    8. Total extraction time
"""

import os
import sys
import time
import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

# Change this to your actual test video.
VIDEO_PATH = r"D:\integration_system\integration\sample3.mp4"

# Number of frames used by the ML model for one window.
WINDOW_SIZE = 16

# Use non-overlapping windows ONLY for profiling.
# This does NOT change production scheduling.
WINDOW_STEP = 16

# Number of windows to profile.
NUM_WINDOWS = 10


# ============================================================
# PATH SETUP
# ============================================================

INTEGRATION_ROOT = os.path.dirname(os.path.abspath(__file__))
ML_PROJECT_ROOT = r"D:\ML-Violence Detection"

if ML_PROJECT_ROOT not in sys.path:
    sys.path.insert(0, ML_PROJECT_ROOT)

print("=" * 70)
print("ML STAGE-BY-STAGE LATENCY PROFILER")
print("=" * 70)

print(f"Integration root : {INTEGRATION_ROOT}")
print(f"ML project root : {ML_PROJECT_ROOT}")
print(f"Video            : {VIDEO_PATH}")
print()


# ============================================================
# IMPORT ML PIPELINE
# ============================================================

try:
    from streams.stream_a_classical import StreamAClassical
except Exception as e:
    print("\nERROR: Could not import StreamAClassical.")
    print(e)
    raise


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def now():
    return time.perf_counter()


def ms(start, end):
    return (end - start) * 1000.0


def summarize(name, values):
    values = np.asarray(values, dtype=np.float64)

    print(f"\n{name}")
    print("-" * 70)
    print(f"Mean   : {values.mean():10.2f} ms")
    print(f"Median : {np.median(values):10.2f} ms")
    print(f"Min    : {values.min():10.2f} ms")
    print(f"Max    : {values.max():10.2f} ms")
    print(f"P95    : {np.percentile(values, 95):10.2f} ms")


# ============================================================
# CHECK VIDEO
# ============================================================

if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(
        f"\nVideo not found:\n{VIDEO_PATH}\n\n"
        "Change VIDEO_PATH at the top of profile_ml_stages.py."
    )


# ============================================================
# READ VIDEO
# ============================================================

print("Opening video...")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

video_fps = cap.get(cv2.CAP_PROP_FPS)
video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"FPS              : {video_fps}")
print(f"Total frames     : {video_frames}")
print(f"Resolution       : {video_width} x {video_height}")

# Read enough frames for the requested number of windows.
required_frames = (
    (NUM_WINDOWS - 1) * WINDOW_STEP
    + WINDOW_SIZE
)

print(f"Frames required  : {required_frames}")

all_frames = []

for _ in range(required_frames):
    ret, frame = cap.read()

    if not ret:
        break

    all_frames.append(frame)

cap.release()

if len(all_frames) < WINDOW_SIZE:
    raise RuntimeError(
        f"Video contains only {len(all_frames)} readable frames. "
        f"Need at least {WINDOW_SIZE}."
    )

actual_windows = min(
    NUM_WINDOWS,
    1 + (len(all_frames) - WINDOW_SIZE) // WINDOW_STEP
)

print(f"Windows available: {actual_windows}")
print()


# ============================================================
# INITIALIZE ML
# ============================================================

print("=" * 70)
print("INITIALIZING StreamAClassical")
print("=" * 70)

ml = StreamAClassical()

print("Initialization complete.")
print()


# ============================================================
# VERIFY STABILIZER MODE
# ============================================================

print("=" * 70)
print("STABILIZER CHECK")
print("=" * 70)

try:
    stabilizer_mode = ml.stabilizer.mode
except Exception:
    stabilizer_mode = "UNKNOWN"

print(f"Active stabilizer mode: {stabilizer_mode}")

if str(stabilizer_mode).lower() != "homography":
    print()
    print("WARNING:")
    print("The active stabilizer is NOT homography.")
    print("For this profiling experiment, verify your config.py.")
    print()

print()


# ============================================================
# WARM-UP
# ============================================================

print("=" * 70)
print("WARM-UP")
print("=" * 70)

warmup_frames = all_frames[:WINDOW_SIZE]

print("Running one complete extraction to warm up...")
warmup_start = now()

_ = ml.extract(warmup_frames)

warmup_end = now()

print(f"Warm-up extraction: {ms(warmup_start, warmup_end):.2f} ms")
print("(Warm-up time is excluded from final statistics.)")
print()


# ============================================================
# STORAGE
# ============================================================

stage_times = {
    "YOLO + masks": [],
    "Mask application": [],
    "A1 Optical Flow + Homography": [],
    "A2 Frame Difference": [],
    "A3 HOG": [],
    "A4 Background Subtraction": [],
    "Concat + sanitize": [],
    "TOTAL": [],
}


# ============================================================
# PROFILE WINDOWS
# ============================================================

print("=" * 70)
print("STAGE PROFILING")
print("=" * 70)

for window_idx in range(actual_windows):

    start_idx = window_idx * WINDOW_STEP
    end_idx = start_idx + WINDOW_SIZE

    frames = all_frames[start_idx:end_idx]

    print()
    print(
        f"Window {window_idx + 1}/{actual_windows} "
        f"(frames {start_idx} -> {end_idx - 1})"
    )

    # --------------------------------------------------------
    # TOTAL START
    # --------------------------------------------------------

    total_start = now()

    # --------------------------------------------------------
    # 1. YOLO + MASKS
    # --------------------------------------------------------

    t0 = now()

    masks, person_flags, boxes_list = (
        ml.hme.get_mask_sequence(frames)
    )

    t1 = now()

    yolo_time = ms(t0, t1)

    stage_times["YOLO + masks"].append(yolo_time)

    # --------------------------------------------------------
    # 2. MASK APPLICATION
    # --------------------------------------------------------

    t0 = now()

    masked_frames = []

    for frame, mask in zip(frames, masks):

        # Keep the same masking behavior used by StreamAClassical.
        masked = frame.copy()

        if mask is not None:
            masked[mask == 0] = 0

        masked_frames.append(masked)

    t1 = now()

    mask_time = ms(t0, t1)

    stage_times["Mask application"].append(mask_time)

    # --------------------------------------------------------
    # 3. A1 OPTICAL FLOW + HOMOGRAPHY
    # --------------------------------------------------------

    t0 = now()

    a1 = ml._optical_flow(masked_frames)

    t1 = now()

    a1_time = ms(t0, t1)

    stage_times["A1 Optical Flow + Homography"].append(a1_time)

    # --------------------------------------------------------
    # 4. A2 FRAME DIFFERENCE
    # --------------------------------------------------------

    t0 = now()

    a2 = ml._frame_diff(masked_frames)

    t1 = now()

    a2_time = ms(t0, t1)

    stage_times["A2 Frame Difference"].append(a2_time)

    # --------------------------------------------------------
    # 5. A3 HOG
    # --------------------------------------------------------

    t0 = now()

    a3 = ml._hog_features(
        frames,
        masks,
        boxes_list,
    )

    t1 = now()

    a3_time = ms(t0, t1)

    stage_times["A3 HOG"].append(a3_time)

    # --------------------------------------------------------
    # 6. A4 BACKGROUND SUBTRACTION
    # --------------------------------------------------------

    t0 = now()

    a4 = ml.bg_sub.extract(
        frames,
        masks,
    )

    t1 = now()

    a4_time = ms(t0, t1)

    stage_times["A4 Background Subtraction"].append(a4_time)

    # --------------------------------------------------------
    # 7. CONCAT + SANITIZE
    # --------------------------------------------------------

    t0 = now()

    features = np.concatenate(
        [
            np.asarray(a1, dtype=np.float32),
            np.asarray(a2, dtype=np.float32),
            np.asarray(a3, dtype=np.float32),
            np.asarray(a4, dtype=np.float32),
        ]
    )

    features = np.nan_to_num(
        features,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    t1 = now()

    concat_time = ms(t0, t1)

    stage_times["Concat + sanitize"].append(concat_time)

    # --------------------------------------------------------
    # TOTAL
    # --------------------------------------------------------

    total_end = now()

    total_time = ms(total_start, total_end)

    stage_times["TOTAL"].append(total_time)

    # --------------------------------------------------------
    # WINDOW REPORT
    # --------------------------------------------------------

    print(f"  YOLO + masks              : {yolo_time:8.2f} ms")
    print(f"  Mask application          : {mask_time:8.2f} ms")
    print(f"  A1 Optical Flow+Homography: {a1_time:8.2f} ms")
    print(f"  A2 Frame Difference       : {a2_time:8.2f} ms")
    print(f"  A3 HOG                   : {a3_time:8.2f} ms")
    print(f"  A4 Background Subtraction: {a4_time:8.2f} ms")
    print(f"  Concat + sanitize         : {concat_time:8.2f} ms")
    print(f"  -----------------------------------------")
    print(f"  TOTAL                     : {total_time:8.2f} ms")

    # --------------------------------------------------------
    # FEATURE VALIDATION
    # --------------------------------------------------------

    if window_idx == 0:

        print()
        print("Feature validation:")
        print(f"  A1 shape     : {np.asarray(a1).shape}")
        print(f"  A2 shape     : {np.asarray(a2).shape}")
        print(f"  A3 shape     : {np.asarray(a3).shape}")
        print(f"  A4 shape     : {np.asarray(a4).shape}")
        print(f"  Final shape  : {features.shape}")
        print(f"  Final dtype  : {features.dtype}")
        print(f"  NaN present  : {np.isnan(features).any()}")
        print(f"  Inf present  : {np.isinf(features).any()}")


# ============================================================
# SUMMARY
# ============================================================

print()
print()
print("=" * 70)
print("FINAL PROFILING SUMMARY")
print("=" * 70)

for name, values in stage_times.items():
    summarize(name, values)


# ============================================================
# BOTTLENECK ANALYSIS
# ============================================================

print()
print("=" * 70)
print("BOTTLENECK ANALYSIS")
print("=" * 70)

mean_total = np.mean(stage_times["TOTAL"])

stage_means = {}

for name, values in stage_times.items():

    if name == "TOTAL":
        continue

    stage_means[name] = np.mean(values)

sorted_stages = sorted(
    stage_means.items(),
    key=lambda x: x[1],
    reverse=True,
)

print()

for rank, (name, value) in enumerate(sorted_stages, start=1):

    percentage = (
        value / mean_total * 100.0
        if mean_total > 0
        else 0.0
    )

    print(
        f"{rank}. {name:30s} "
        f"{value:9.2f} ms "
        f"({percentage:6.2f}% of total)"
    )


# ============================================================
# DETECTION STATISTICS
# ============================================================

print()
print("=" * 70)
print("PERSON DETECTION CHECK")
print("=" * 70)

detection_count = 0
total_detection_frames = 0

for window_idx in range(actual_windows):

    start_idx = window_idx * WINDOW_STEP
    end_idx = start_idx + WINDOW_SIZE

    frames = all_frames[start_idx:end_idx]

    masks, person_flags, boxes_list = (
        ml.hme.get_mask_sequence(frames)
    )

    detection_count += sum(
        bool(x) for x in person_flags
    )

    total_detection_frames += len(person_flags)

if total_detection_frames > 0:

    detection_percentage = (
        detection_count
        / total_detection_frames
        * 100.0
    )

    print(
        f"Frames with detected person: "
        f"{detection_count}/{total_detection_frames}"
    )

    print(
        f"Detection rate: "
        f"{detection_percentage:.2f}%"
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 70)
print("PROFILING COMPLETE")
print("=" * 70)

print()
print("IMPORTANT:")
print("These timings are for the ML feature-extraction pipeline only.")
print("They do NOT yet include:")
print("  - DL inference")
print("  - AST inference")
print("  - GPU contention with DL/AST")
print("  - scaler/PCA/XGBoost inference in the ML wrapper")
print()
print("Do NOT change production code based on this result yet.")
print("Use the bottleneck result to decide the next profiling step.")
print()