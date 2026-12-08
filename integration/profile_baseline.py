
"""
profile_latency_baseline.py

Purpose:
    Measure the real latency of the current ML pipeline and, where possible,
    DL/AST inference without modifying the production pipeline.

IMPORTANT:
    This is a BASELINE script.
    It does not change:
        - ML features
        - FRAME_SKIP
        - WINDOW_SIZE
        - YOLO settings
        - STABILIZER_MODE
        - scaler/PCA/XGBoost
        - integration scheduling

Run this first before making any optimization.

Expected output:
    - ML latency per 16-frame window
    - average / median / p95 / min / max
    - feature extraction latency
    - model prediction latency
"""

import sys
import time
import statistics
import traceback
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

# CHANGE THIS ONLY IF YOUR PROJECT PATH IS DIFFERENT
INTEGRATION_ROOT = Path(r"D:\integration_system\integration")

# Path containing the ML project
ML_PROJECT_ROOT = Path(r"D:\ML-Violence Detection")

# Number of measurements
WARMUP_RUNS = 3
MEASURE_RUNS = 10


# ============================================================
# PATH SETUP
# ============================================================

sys.path.insert(0, str(INTEGRATION_ROOT))
sys.path.insert(0, str(ML_PROJECT_ROOT))


# ============================================================
# IMPORT ML PIPELINE
# ============================================================

try:
    from streams.stream_a_classical import StreamAClassical
except Exception:
    print("\nERROR: Could not import StreamAClassical\n")
    traceback.print_exc()
    sys.exit(1)


# ============================================================
# CUDA SYNCHRONIZATION
# ============================================================

def cuda_sync():
    """
    Synchronize CUDA before/after timing when GPU work is involved.

    This prevents asynchronous CUDA execution from making timings
    look artificially small.
    """
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


# ============================================================
# STATISTICS
# ============================================================

def print_statistics(name, values):
    if not values:
        print(f"{name}: no measurements")
        return

    values = sorted(values)

    print(f"\n{name}")
    print("-" * 60)

    print(f"Count   : {len(values)}")
    print(f"Min     : {min(values):.2f} ms")
    print(f"Median  : {statistics.median(values):.2f} ms")
    print(f"Mean    : {statistics.mean(values):.2f} ms")
    print(f"Max     : {max(values):.2f} ms")

    if len(values) >= 2:
        p95_index = min(
            len(values) - 1,
            int(np.ceil(0.95 * len(values))) - 1
        )
        print(f"P95     : {values[p95_index]:.2f} ms")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("ML LATENCY BASELINE")
    print("=" * 70)

    print(f"Integration root : {INTEGRATION_ROOT}")
    print(f"ML project root  : {ML_PROJECT_ROOT}")

    # --------------------------------------------------------
    # Initialize model
    # --------------------------------------------------------

    print("\nInitializing StreamAClassical...")

    try:
        ml = StreamAClassical()
    except TypeError as e:
        print("\nStreamAClassical requires constructor arguments.")
        print("Exact error:")
        print(e)
        print("\nDo not modify the class yet.")
        print("Send me the constructor section of stream_a_classical.py.")
        return

    except Exception:
        print("\nFailed to initialize StreamAClassical:")
        traceback.print_exc()
        return

    print("Initialization complete.")

    # --------------------------------------------------------
    # Create representative 16-frame input
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # This is only for checking the raw computational latency.
    # It is NOT the final real-footage baseline.
    #
    # The real-footage test should be run afterward.
    #

    WINDOW_SIZE = 16

    frames = []

    for _ in range(WINDOW_SIZE):

        # Typical H x W x C image shape.
        # This is only a placeholder shape for initialization testing.
        frame = np.zeros(
            (240, 320, 3),
            dtype=np.uint8
        )

        frames.append(frame)

    print("\nCreated test window:")
    print(f"Frames : {len(frames)}")
    print(f"Shape  : {frames[0].shape}")
    print(f"Dtype  : {frames[0].dtype}")

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    print("\nRunning warm-up...")
    print(f"Warm-up runs: {WARMUP_RUNS}")

    for i in range(WARMUP_RUNS):

        try:
            cuda_sync()

            start = time.perf_counter()

            result = ml.extract(frames)

            cuda_sync()

            elapsed = (
                time.perf_counter() - start
            ) * 1000.0

            print(
                f"Warm-up {i + 1}/{WARMUP_RUNS}: "
                f"{elapsed:.2f} ms"
            )

        except Exception:
            print("\nWarm-up failed:")
            traceback.print_exc()
            return

    # --------------------------------------------------------
    # Measured runs
    # --------------------------------------------------------

    print("\nRunning measured ML windows...")
    print(f"Measured runs: {MEASURE_RUNS}")

    timings = []

    for i in range(MEASURE_RUNS):

        try:
            cuda_sync()

            start = time.perf_counter()

            result = ml.extract(frames)

            cuda_sync()

            elapsed = (
                time.perf_counter() - start
            ) * 1000.0

            timings.append(elapsed)

            print(
                f"Run {i + 1:02d}/{MEASURE_RUNS}: "
                f"{elapsed:.2f} ms"
            )

            # ------------------------------------------------
            # Check feature output
            # ------------------------------------------------

            if result is not None:

                try:
                    arr = np.asarray(result)

                    print(
                        f"    Output shape: {arr.shape}"
                    )

                except Exception:
                    print(
                        "    Output could not be converted "
                        "to numpy array."
                    )

        except Exception:
            print(f"\nRun {i + 1} failed:")
            traceback.print_exc()

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print_statistics(
        "ML extract() latency",
        timings
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("BASELINE SUMMARY")
    print("=" * 70)

    if timings:

        mean_ms = statistics.mean(timings)
        median_ms = statistics.median(timings)

        print(
            f"Mean ML latency   : {mean_ms:.2f} ms "
            f"({mean_ms / 1000:.3f} s)"
        )

        print(
            f"Median ML latency : {median_ms:.2f} ms "
            f"({median_ms / 1000:.3f} s)"
        )

        print(
            f"Throughput        : "
            f"{1000.0 / mean_ms:.3f} windows/sec"
        )

    print("\nIMPORTANT:")
    print(
        "This synthetic-window result is NOT the final baseline."
    )
    print(
        "Next we need the same measurement using REAL VIDEO "
        "frames while DL + AST are running."
    )

    print("\nNo production code was modified.")


if __name__ == "__main__":
    main()
