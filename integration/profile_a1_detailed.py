"""
profile_a1_corrected.py

Purpose:
    Measure Stream A A1 optical-flow latency correctly.

IMPORTANT:
    All reported timings are PER 16-FRAME WINDOW.

    A1 performs:
        15 Farneback calls
        15 CameraStabilizer.compensate() calls

    Nested stabilizer timings are reported separately and MUST NOT
    be added to stabilizer total, because they are inside compensate().
"""

import cv2
import time
import numpy as np
import statistics
import sys
ML_PROJECT_PATH = r"D:\ML-Violence Detection"

if ML_PROJECT_PATH not in sys.path:
    sys.path.insert(0, ML_PROJECT_PATH)
from streams.stream_a_classical import StreamAClassical


# ============================================================
# CONFIG
# ============================================================

VIDEO = r"D:\integration_system\integration\sample3.mp4"

WINDOW_SIZE = 16
NUM_WINDOWS = 10
WARMUP_WINDOWS = 1


# ============================================================
# TIMER
# ============================================================

def ms(t0, t1):
    return (t1 - t0) * 1000.0


# ============================================================
# VIDEO LOADING
# ============================================================

def load_windows(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    windows = []
    current = []

    while len(windows) < NUM_WINDOWS + WARMUP_WINDOWS:

        ok, frame = cap.read()

        if not ok:
            break

        current.append(frame)

        if len(current) == WINDOW_SIZE:
            windows.append(current)
            current = []

    cap.release()

    return windows


# ============================================================
# CORRECTED A1 PROFILER
# ============================================================

def profile_a1(model, masked_frames):

    # --------------------------------------------------------
    # Counters for THIS WINDOW
    # --------------------------------------------------------

    stats = {
        "grayscale": 0.0,
        "farneback": 0.0,
        "stabilizer": 0.0,

        # Nested stabilizer calls
        "gftt": 0.0,
        "pyrLK": 0.0,
        "findHomography": 0.0,

        "cart_to_polar_mag": 0.0,
        "flow_normalization": 0.0,
        "direction_polar": 0.0,
        "direction_histogram": 0.0,
        "divergence_curl": 0.0,
        "ego_motion": 0.0,

        "other": 0.0,
    }

    # --------------------------------------------------------
    # Save original OpenCV functions
    # --------------------------------------------------------

    orig_farneback = cv2.calcOpticalFlowFarneback
    orig_gftt = cv2.goodFeaturesToTrack
    orig_pyrLK = cv2.calcOpticalFlowPyrLK
    orig_homography = cv2.findHomography
    orig_cart_to_polar = cv2.cartToPolar

    # --------------------------------------------------------
    # Wrappers
    # --------------------------------------------------------

    def timed_farneback(*args, **kwargs):
        t0 = time.perf_counter()
        result = orig_farneback(*args, **kwargs)
        stats["farneback"] += ms(t0, time.perf_counter())
        return result

    def timed_gftt(*args, **kwargs):
        t0 = time.perf_counter()
        result = orig_gftt(*args, **kwargs)
        stats["gftt"] += ms(t0, time.perf_counter())
        return result

    def timed_pyrLK(*args, **kwargs):
        t0 = time.perf_counter()
        result = orig_pyrLK(*args, **kwargs)
        stats["pyrLK"] += ms(t0, time.perf_counter())
        return result

    def timed_homography(*args, **kwargs):
        t0 = time.perf_counter()
        result = orig_homography(*args, **kwargs)
        stats["findHomography"] += ms(t0, time.perf_counter())
        return result

    def timed_cart_to_polar(*args, **kwargs):
        t0 = time.perf_counter()
        result = orig_cart_to_polar(*args, **kwargs)

        elapsed = ms(t0, time.perf_counter())

        # We cannot know from the call itself whether this is
        # magnitude or direction. The total is accounted for later.
        stats["_cart_total"] = stats.get("_cart_total", 0.0) + elapsed

        return result

    # --------------------------------------------------------
    # Install wrappers
    # --------------------------------------------------------

    cv2.calcOpticalFlowFarneback = timed_farneback
    cv2.goodFeaturesToTrack = timed_gftt
    cv2.calcOpticalFlowPyrLK = timed_pyrLK
    cv2.findHomography = timed_homography
    cv2.cartToPolar = timed_cart_to_polar

    try:

        # ====================================================
        # A1 implementation
        # ====================================================

        t_a1_start = time.perf_counter()

        # ----------------------------------------------------
        # Grayscale
        # ----------------------------------------------------

        t0 = time.perf_counter()

        grays = [
            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            for f in masked_frames
        ]

        stats["grayscale"] = ms(t0, time.perf_counter())

        H, W = grays[0].shape[:2]
        DIAG = float(np.sqrt(H ** 2 + W ** 2))

        flows = []
        mag_series = []

        # ----------------------------------------------------
        # Farneback + stabilizer + magnitude
        # ----------------------------------------------------

        for i in range(len(grays) - 1):

            raw = cv2.calcOpticalFlowFarneback(
                grays[i],
                grays[i + 1],
                None,
                **model._FB
            )

            t_stab = time.perf_counter()

            flow = model.stabilizer.compensate(
                raw,
                grays[i],
                grays[i + 1]
            )

            stats["stabilizer"] += ms(
                t_stab,
                time.perf_counter()
            )

            flows.append(flow)

            mag, _ = cv2.cartToPolar(
                flow[..., 0],
                flow[..., 1]
            )

            mag = mag / DIAG
            mag_series.append(mag)

        if not flows:
            return None

        # ----------------------------------------------------
        # Normalize flows
        # ----------------------------------------------------

        t0 = time.perf_counter()

        flows_norm = []

        for flow in flows:

            fn = flow.copy()

            fn[..., 0] /= DIAG
            fn[..., 1] /= DIAG

            flows_norm.append(fn)

        stats["flow_normalization"] = ms(
            t0,
            time.perf_counter()
        )

        # ----------------------------------------------------
        # Magnitude stack
        # ----------------------------------------------------

        mag_stack = np.stack(mag_series)

        # ----------------------------------------------------
        # Global statistics
        # ----------------------------------------------------

        mean_mag = float(mag_stack.mean())
        std_mag = float(mag_stack.std())
        max_mag = float(mag_stack.max())

        mpf = mag_stack.mean(axis=(1, 2))

        # ----------------------------------------------------
        # Jerk / acceleration
        # ----------------------------------------------------

        if len(mpf) > 1:

            j = np.abs(np.diff(mpf))

            mean_jerk = float(j.mean())
            max_jerk = float(j.max())

        else:

            mean_jerk = 0.0
            max_jerk = 0.0

        mean_accel = (
            float(np.abs(np.diff(mpf, n=2)).mean())
            if len(mpf) > 2
            else 0.0
        )

        # ----------------------------------------------------
        # Direction calculation
        # ----------------------------------------------------

        t0 = time.perf_counter()

        all_angles = np.concatenate([
            cv2.cartToPolar(
                fn[..., 0],
                fn[..., 1]
            )[1].flatten()

            for fn in flows_norm
        ])

        stats["direction_polar"] = ms(
            t0,
            time.perf_counter()
        )

        # ----------------------------------------------------
        # Histogram
        # ----------------------------------------------------

        t0 = time.perf_counter()

        dir_hist, _ = np.histogram(
            all_angles,
            bins=8,
            range=(0, 2 * np.pi),
            density=True
        )

        dir_hist = dir_hist.astype(np.float32)

        stats["direction_histogram"] = ms(
            t0,
            time.perf_counter()
        )

        # ----------------------------------------------------
        # Entropy
        # ----------------------------------------------------

        hn = dir_hist / (dir_hist.sum() + 1e-9)

        # scipy entropy intentionally not separately timed here
        # because it is negligible compared with the main stages.

        # ----------------------------------------------------
        # Divergence + curl
        # ----------------------------------------------------

        t0 = time.perf_counter()

        div_list = []
        curl_list = []

        for fn in flows_norm:

            u = fn[..., 0]
            v = fn[..., 1]

            div = (
                np.gradient(u, axis=1)
                +
                np.gradient(v, axis=0)
            )

            curl = (
                np.gradient(v, axis=1)
                -
                np.gradient(u, axis=0)
            )

            div_list.append(
                float(np.abs(div).mean())
            )

            curl_list.append(
                float(np.abs(curl).mean())
            )

        stats["divergence_curl"] = ms(
            t0,
            time.perf_counter()
        )

        # ----------------------------------------------------
        # Active ratio
        # ----------------------------------------------------

        active_ratio = float(
            (mag_stack > 0.005).mean()
        )

        # ----------------------------------------------------
        # Ego motion
        # ----------------------------------------------------

        t0 = time.perf_counter()

        ego_mags = []

        for fn in flows_norm:

            c = fn.copy()

            c[..., 0] -= np.median(fn[..., 0])
            c[..., 1] -= np.median(fn[..., 1])

            m, _ = cv2.cartToPolar(
                c[..., 0],
                c[..., 1]
            )

            ego_mags.append(
                float(m.mean())
            )

        ego_mag = float(
            np.mean(ego_mags)
        )

        stats["ego_motion"] = ms(
            t0,
            time.perf_counter()
        )

        total_a1 = ms(
            t_a1_start,
            time.perf_counter()
        )

        return total_a1, stats

    finally:

        # ALWAYS restore OpenCV functions
        cv2.calcOpticalFlowFarneback = orig_farneback
        cv2.goodFeaturesToTrack = orig_gftt
        cv2.calcOpticalFlowPyrLK = orig_pyrLK
        cv2.findHomography = orig_homography
        cv2.cartToPolar = orig_cart_to_polar


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CORRECTED A1 PROFILER")
    print("=" * 70)

    print(f"Video: {VIDEO}")
    print(f"Window size: {WINDOW_SIZE}")
    print(f"Measured windows: {NUM_WINDOWS}")
    print()

    windows = load_windows(VIDEO)

    if len(windows) < NUM_WINDOWS + WARMUP_WINDOWS:

        raise RuntimeError(
            f"Only loaded {len(windows)} windows"
        )

    print(
        f"Loaded {len(windows)} windows"
    )

    print(
        f"Frame shape: {windows[0][0].shape}"
    )

    model = StreamAClassical()

    print(
        f"Stabilizer: "
        f"{model.stabilizer.mode}"
    )

    print(
        f"Farneback config: {model._FB}"
    )

    print()
    print("Preparing masked frames...")
    print()

    # --------------------------------------------------------
    # IMPORTANT:
    # We only measure A1 here.
    # YOLO/masking is NOT included in A1 timing.
    # --------------------------------------------------------

    masked_windows = []

    for idx, frames in enumerate(
        windows[:NUM_WINDOWS + WARMUP_WINDOWS]
    ):

        masks, flags, boxes = (
            model.hme.get_mask_sequence(frames)
        )

        masked = [
            model.hme.apply_mask(frame, mask)
            for frame, mask in zip(frames, masks)
        ]

        masked_windows.append(masked)

        print(
            f"Prepared window "
            f"{idx + 1}/"
            f"{NUM_WINDOWS + WARMUP_WINDOWS}"
        )

    # --------------------------------------------------------
    # Warmup
    # --------------------------------------------------------

    print()
    print("Running warmup...")

    profile_a1(
        model,
        masked_windows[0]
    )

    # --------------------------------------------------------
    # Measurements
    # --------------------------------------------------------

    results = []

    print()
    print("Running measurements...")
    print()

    for i in range(
        WARMUP_WINDOWS,
        WARMUP_WINDOWS + NUM_WINDOWS
    ):

        total, stats = profile_a1(
            model,
            masked_windows[i]
        )

        results.append(
            (total, stats)
        )

        print(
            f"Window {len(results):2d}: "
            f"{total:8.2f} ms"
        )

    # ========================================================
    # AGGREGATE
    # ========================================================

    totals = [
        x[0]
        for x in results
    ]

    def mean(key):
        return statistics.mean(
            x[1][key]
            for x in results
        )

    print()
    print("=" * 70)
    print("A1 WINDOW-LEVEL RESULTS")
    print("=" * 70)

    print(
        f"Mean   : {statistics.mean(totals):.2f} ms"
    )

    print(
        f"Median : {statistics.median(totals):.2f} ms"
    )

    print(
        f"Min    : {min(totals):.2f} ms"
    )

    print(
        f"Max    : {max(totals):.2f} ms"
    )

    print()

    # --------------------------------------------------------
    # Correct interpretation:
    # EVERYTHING below is PER WINDOW.
    # --------------------------------------------------------

    print("=" * 70)
    print("PER-WINDOW STAGE COST")
    print("=" * 70)

    rows = [
        ("Grayscale", mean("grayscale")),
        ("Farneback (15 calls)", mean("farneback")),
        ("Stabilizer (15 calls)", mean("stabilizer")),
        ("Flow normalization", mean("flow_normalization")),
        ("Direction polar", mean("direction_polar")),
        ("Direction histogram", mean("direction_histogram")),
        ("Divergence + curl", mean("divergence_curl")),
        ("Ego motion", mean("ego_motion")),
    ]

    for name, value in rows:

        print(
            f"{name:<28} "
            f"{value:9.2f} ms"
        )

    print()
    print("=" * 70)
    print("NESTED HOMOGRAPHY BREAKDOWN")
    print("=" * 70)

    print(
        "IMPORTANT: these are INSIDE "
        "Stabilizer total and must NOT be added again."
    )

    print()

    for key, label in [
        ("gftt", "GFTT"),
        ("pyrLK", "PyrLK"),
        ("findHomography", "findHomography"),
    ]:

        print(
            f"{label:<28} "
            f"{mean(key):9.2f} ms"
        )

    print()
    print("=" * 70)
    print("ACCOUNTING CHECK")
    print("=" * 70)

    measured_total = (
        mean("grayscale")
        + mean("farneback")
        + mean("stabilizer")
        + mean("flow_normalization")
        + mean("direction_polar")
        + mean("direction_histogram")
        + mean("divergence_curl")
        + mean("ego_motion")
    )

    measured_a1 = statistics.mean(totals)

    print(
        f"Measured A1 total       : "
        f"{measured_a1:.2f} ms"
    )

    print(
        f"Measured major stages   : "
        f"{measured_total:.2f} ms"
    )

    print(
        f"Uninstrumented residual : "
        f"{measured_a1 - measured_total:.2f} ms"
    )

    print()
    print("=" * 70)
    print("IMPORTANT")
    print("=" * 70)

    print(
        "Do NOT change StreamAClassical yet."
    )

    print(
        "Run this profiler first and send me "
        "the complete output."
    )


if __name__ == "__main__":
    main()