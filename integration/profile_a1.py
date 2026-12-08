"""
profile_a1.py

Internal profiler for Stream A's A1 Optical Flow + Homography stage.

PURPOSE
-------
The previous real-video profiler showed:

    A1 Optical Flow + Homography ~= 2531 ms
    Total ML extraction             ~= 3573 ms

This script breaks A1 down further without modifying production code.

It profiles:
    1. Farneback optical flow
    2. Homography compensation
    3. goodFeaturesToTrack
    4. calcOpticalFlowPyrLK
    5. findHomography
    6. warpPerspective / warpAffine / remap, if used
    7. Total A1

IMPORTANT
---------
- Production files are NOT modified.
- Current STABILIZER_MODE must remain "homography".
- Uses real video.
- Uses the actual StreamAClassical implementation.
- Uses the actual HumanMaskExtractor.
- Does NOT switch to median stabilization.
- Does NOT change trained features/model parameters.
"""

import os
import sys
import time
import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = r"D:\integration_system\integration\sample3.mp4"

WINDOW_SIZE = 16

# Number of windows to profile.
NUM_WINDOWS = 10

# Non-overlapping windows for profiling only.
WINDOW_STEP = 16


# ============================================================
# PATH SETUP
# ============================================================

INTEGRATION_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

ML_PROJECT_ROOT = r"D:\ML-Violence Detection"

if ML_PROJECT_ROOT not in sys.path:
    sys.path.insert(0, ML_PROJECT_ROOT)


print("=" * 75)
print("A1 INTERNAL PROFILER")
print("=" * 75)

print(f"Integration root : {INTEGRATION_ROOT}")
print(f"ML project root  : {ML_PROJECT_ROOT}")
print(f"Video            : {VIDEO_PATH}")
print()


# ============================================================
# IMPORT
# ============================================================

try:
    from streams.stream_a_classical import StreamAClassical
except Exception as e:
    print("ERROR: Could not import StreamAClassical.")
    print(e)
    raise


# ============================================================
# HELPERS
# ============================================================

def timer():
    return time.perf_counter()


def elapsed_ms(start, end):
    return (end - start) * 1000.0


def print_stats(name, values):

    values = np.asarray(values, dtype=np.float64)

    print()
    print(name)
    print("-" * 75)
    print(f"Mean   : {np.mean(values):10.2f} ms")
    print(f"Median : {np.median(values):10.2f} ms")
    print(f"Min    : {np.min(values):10.2f} ms")
    print(f"Max    : {np.max(values):10.2f} ms")
    print(f"P95    : {np.percentile(values, 95):10.2f} ms")


# ============================================================
# CHECK VIDEO
# ============================================================

if not os.path.exists(VIDEO_PATH):

    raise FileNotFoundError(
        f"\nVideo not found:\n{VIDEO_PATH}\n\n"
        "Change VIDEO_PATH at the top of profile_a1.py."
    )


# ============================================================
# READ VIDEO
# ============================================================

print("=" * 75)
print("OPENING VIDEO")
print("=" * 75)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(
        f"Could not open video:\n{VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)
width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)
height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

required_frames = (
    (NUM_WINDOWS - 1) * WINDOW_STEP
    + WINDOW_SIZE
)

print(f"FPS              : {fps}")
print(f"Total frames     : {frame_count}")
print(f"Resolution       : {width} x {height}")
print(f"Frames required  : {required_frames}")

frames_all = []

for _ in range(required_frames):

    ret, frame = cap.read()

    if not ret:
        break

    frames_all.append(frame)

cap.release()

if len(frames_all) < WINDOW_SIZE:

    raise RuntimeError(
        f"Only {len(frames_all)} frames were read. "
        f"Need at least {WINDOW_SIZE}."
    )

actual_windows = min(
    NUM_WINDOWS,
    1 + (
        len(frames_all) - WINDOW_SIZE
    ) // WINDOW_STEP
)

print(f"Windows available: {actual_windows}")
print()


# ============================================================
# INITIALIZE STREAM A
# ============================================================

print("=" * 75)
print("INITIALIZING STREAM A")
print("=" * 75)

ml = StreamAClassical()

print("Initialization complete.")
print()


# ============================================================
# CHECK STABILIZER
# ============================================================

print("=" * 75)
print("STABILIZER CHECK")
print("=" * 75)

try:
    stabilizer_mode = ml.stabilizer.mode
except Exception:
    stabilizer_mode = "UNKNOWN"

print(
    f"Active stabilizer mode: {stabilizer_mode}"
)

if str(stabilizer_mode).lower() != "homography":

    raise RuntimeError(
        "\nThis profiler is intended for the current "
        "homography configuration.\n"
        f"Detected mode: {stabilizer_mode}\n\n"
        "Check config.py before continuing."
    )

print("Homography confirmed.")
print()


# ============================================================
# GET ONE WINDOW
# ============================================================

first_window = frames_all[:WINDOW_SIZE]


# ============================================================
# GET HUMAN MASKS
# ============================================================

print("=" * 75)
print("PREPARING FIRST WINDOW")
print("=" * 75)

print("Running YOLO/mask extraction once...")

mask_start = timer()

masks, person_flags, boxes_list = (
    ml.hme.get_mask_sequence(first_window)
)

mask_end = timer()

print(
    f"Mask extraction: "
    f"{elapsed_ms(mask_start, mask_end):.2f} ms"
)

print(
    f"Detected-person frames: "
    f"{sum(bool(x) for x in person_flags)}/{len(person_flags)}"
)


# ============================================================
# APPLY MASKS
# ============================================================

masked_frames = []

for frame, mask in zip(first_window, masks):

    masked = frame.copy()

    if mask is not None:
        masked[mask == 0] = 0

    masked_frames.append(masked)

print("Masked frames prepared.")
print()


# ============================================================
# WARM-UP
# ============================================================

print("=" * 75)
print("WARM-UP")
print("=" * 75)

print(
    "Running one complete A1 extraction "
    "before measurements..."
)

warmup_start = timer()

_ = ml._optical_flow(masked_frames)

warmup_end = timer()

print(
    f"Warm-up A1: "
    f"{elapsed_ms(warmup_start, warmup_end):.2f} ms"
)

print(
    "Warm-up is excluded from final statistics."
)

print()


# ============================================================
# CV2 CALL PROFILING
# ============================================================

"""
We temporarily wrap selected OpenCV functions.

This does NOT modify the source files.

The wrappers exist only during this script's execution.
"""

cv2_timings = {
    "calcOpticalFlowFarneback": [],
    "goodFeaturesToTrack": [],
    "calcOpticalFlowPyrLK": [],
    "findHomography": [],
    "warpPerspective": [],
    "warpAffine": [],
    "remap": [],
}


def make_timed_wrapper(original_function, name):

    def wrapper(*args, **kwargs):

        start = timer()

        result = original_function(
            *args,
            **kwargs
        )

        end = timer()

        cv2_timings[name].append(
            elapsed_ms(start, end)
        )

        return result

    return wrapper


# Save original functions.
original_cv2_functions = {}

for name in cv2_timings.keys():

    if hasattr(cv2, name):

        original_cv2_functions[name] = getattr(
            cv2,
            name
        )


# Install temporary wrappers.
for name, original in original_cv2_functions.items():

    setattr(
        cv2,
        name,
        make_timed_wrapper(
            original,
            name
        )
    )


# ============================================================
# HOMOGRAPHY COMPENSATION PROFILING
# ============================================================

"""
The entire stabilizer.compensate() call is also timed.

This is intentionally reported separately from the nested
OpenCV timings because the nested timings are INSIDE this
measurement.

Therefore:

    DO NOT add all nested OpenCV timings
    + compensate time.

That would double-count work.
"""

compensation_timings = []


original_compensate = (
    ml.stabilizer.compensate
)


def timed_compensate(*args, **kwargs):

    start = timer()

    result = original_compensate(
        *args,
        **kwargs
    )

    end = timer()

    compensation_timings.append(
        elapsed_ms(start, end)
    )

    return result


ml.stabilizer.compensate = timed_compensate


# ============================================================
# A1 TOTAL TIMINGS
# ============================================================

a1_total_timings = []

# Store the number of cv2 calls made by each A1 window.
calls_per_window = []


# ============================================================
# PROFILE REAL WINDOWS
# ============================================================

print("=" * 75)
print("A1 INTERNAL PROFILING")
print("=" * 75)

for window_idx in range(actual_windows):

    start_idx = (
        window_idx * WINDOW_STEP
    )

    end_idx = (
        start_idx + WINDOW_SIZE
    )

    frames = frames_all[
        start_idx:end_idx
    ]

    # --------------------------------------------------------
    # MASK EXTRACTION
    # --------------------------------------------------------

    mask_start = timer()

    masks, person_flags, boxes_list = (
        ml.hme.get_mask_sequence(frames)
    )

    mask_end = timer()

    # --------------------------------------------------------
    # MASK APPLICATION
    # --------------------------------------------------------

    masked_frames = []

    for frame, mask in zip(
        frames,
        masks
    ):

        masked = frame.copy()

        if mask is not None:
            masked[mask == 0] = 0

        masked_frames.append(masked)

    # --------------------------------------------------------
    # RECORD CV2 COUNTERS BEFORE
    # --------------------------------------------------------

    before_counts = {
        name: len(values)
        for name, values
        in cv2_timings.items()
    }

    before_compensation = (
        len(compensation_timings)
    )

    # --------------------------------------------------------
    # COMPLETE A1
    # --------------------------------------------------------

    a1_start = timer()

    _ = ml._optical_flow(
        masked_frames
    )

    a1_end = timer()

    a1_time = elapsed_ms(
        a1_start,
        a1_end
    )

    a1_total_timings.append(
        a1_time
    )

    # --------------------------------------------------------
    # COUNT CALLS GENERATED BY THIS WINDOW
    # --------------------------------------------------------

    window_calls = {}

    for name, values in cv2_timings.items():

        calls_now = (
            len(values)
            - before_counts[name]
        )

        window_calls[name] = calls_now

    calls_per_window.append(
        window_calls
    )

    compensation_calls = (
        len(compensation_timings)
        - before_compensation
    )

    # --------------------------------------------------------
    # REPORT WINDOW
    # --------------------------------------------------------

    print()
    print(
        f"Window {window_idx + 1}/{actual_windows} "
        f"(frames {start_idx} -> {end_idx - 1})"
    )

    print(
        f"  A1 TOTAL                  : "
        f"{a1_time:9.2f} ms"
    )

    print(
        f"  Homography compensate     : "
        f"{compensation_timings[-1]:9.2f} ms"
    )

    print(
        f"  Farneback calls           : "
        f"{window_calls['calcOpticalFlowFarneback']}"
    )

    print(
        f"  goodFeatures calls        : "
        f"{window_calls['goodFeaturesToTrack']}"
    )

    print(
        f"  LK calls                  : "
        f"{window_calls['calcOpticalFlowPyrLK']}"
    )

    print(
        f"  findHomography calls      : "
        f"{window_calls['findHomography']}"
    )

    print(
        f"  warpPerspective calls     : "
        f"{window_calls['warpPerspective']}"
    )

    print(
        f"  warpAffine calls          : "
        f"{window_calls['warpAffine']}"
    )

    print(
        f"  remap calls               : "
        f"{window_calls['remap']}"
    )


# ============================================================
# RESTORE ORIGINAL FUNCTIONS
# ============================================================

for name, original in original_cv2_functions.items():

    setattr(
        cv2,
        name,
        original
    )

ml.stabilizer.compensate = (
    original_compensate
)


# ============================================================
# FINAL A1 SUMMARY
# ============================================================

print()
print("=" * 75)
print("A1 TOTAL SUMMARY")
print("=" * 75)

print_stats(
    "A1 Optical Flow + Homography",
    a1_total_timings
)


# ============================================================
# HOMOGRAPHY COMPENSATION SUMMARY
# ============================================================

print_stats(
    "Homography compensate()",
    compensation_timings
)


# ============================================================
# OPEN-CV INTERNAL SUMMARY
# ============================================================

print()
print("=" * 75)
print("OPEN-CV INTERNAL TIMINGS")
print("=" * 75)

for name, values in cv2_timings.items():

    if len(values) == 0:

        print()
        print(
            f"{name}: NOT CALLED"
        )

        continue

    print_stats(
        name,
        values
    )


# ============================================================
# CALL COUNT SUMMARY
# ============================================================

print()
print("=" * 75)
print("OPEN-CV CALL COUNTS")
print("=" * 75)

for name, window_values in calls_per_window[0].items():

    all_counts = [
        window[name]
        for window
        in calls_per_window
    ]

    print(
        f"{name:35s}: "
        f"{all_counts}"
    )


# ============================================================
# PER-CALL AVERAGES
# ============================================================

print()
print("=" * 75)
print("AVERAGE TIME PER OPEN-CV CALL")
print("=" * 75)

for name, values in cv2_timings.items():

    if len(values) == 0:
        continue

    total_time = np.sum(
        np.asarray(
            values,
            dtype=np.float64
        )
    )

    call_count = len(values)

    average_time = (
        total_time / call_count
    )

    print(
        f"{name:35s}: "
        f"{average_time:10.3f} ms/call "
        f"({call_count} calls)"
    )


# ============================================================
# A1 VS HOMOGRAPHY
# ============================================================

mean_a1 = np.mean(
    np.asarray(
        a1_total_timings,
        dtype=np.float64
    )
)

mean_compensation = np.mean(
    np.asarray(
        compensation_timings,
        dtype=np.float64
    )
)

print()
print("=" * 75)
print("A1 BREAKDOWN")
print("=" * 75)

print(
    f"Mean A1 total              : "
    f"{mean_a1:.2f} ms"
)

print(
    f"Mean compensate()          : "
    f"{mean_compensation:.2f} ms"
)

if mean_a1 > 0:

    percentage = (
        mean_compensation
        / mean_a1
        * 100.0
    )

    print(
        f"Compensation percentage    : "
        f"{percentage:.2f}%"
    )

print()
print(
    "NOTE: compensate() contains the nested OpenCV "
    "operations above."
)

print(
    "Therefore compensate() and its nested OpenCV "
    "times must NOT be added together."
)


# ============================================================
# IMPORTANT INTERPRETATION
# ============================================================

print()
print("=" * 75)
print("INTERPRETATION")
print("=" * 75)

print(
    """
This script is diagnostic only.

It does NOT:
    - change STABILIZER_MODE
    - change homography parameters
    - change Farneback parameters
    - change feature definitions
    - change scaler/PCA/XGBoost
    - modify StreamAClassical
    - retrain anything
    - change production scheduling

The most important numbers are:

    1. A1 TOTAL
    2. Homography compensate()
    3. Farneback total/per-call time
    4. goodFeaturesToTrack total/per-call time
    5. LK total/per-call time
    6. findHomography total/per-call time
    7. warp/remap total/per-call time

We will use these measurements to decide the next
optimization step.
"""
)

print("=" * 75)
print("PROFILING COMPLETE")
print("=" * 75)