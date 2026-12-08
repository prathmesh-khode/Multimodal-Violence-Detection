# profile_ml_wrapper.py
"""
Diagnoses why MLWrapper.predict() is taking 1.5-3s per 16-frame window
(expected: well under 1s per your own README benchmarks for the
hybrid pipeline). Run this directly, as a file:

    python profile_ml_wrapper.py

It does NOT change any of your model code -- it only instruments one
call to each of: wrapper construction, and three separate predict()
calls, to separate "one-time setup cost" from "per-call cost" and to
check whether torch/CUDA is actually being used anywhere in the ML path.
"""

import time
import numpy as np

print("=" * 70)
print("ML WRAPPER PROFILING")
print("=" * 70)

# ---- 1. Check GPU visibility up front -------------------------------------
try:
    import torch
    print(f"\n[torch] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[torch] device: {torch.cuda.get_device_name(0)}")
except ImportError:
    print("\n[torch] not importable in this env (may not be used by ML path)")

try:
    import onnxruntime as ort
    print(f"[onnxruntime] available providers: {ort.get_available_providers()}")
except ImportError:
    print("[onnxruntime] not installed (fine if YOLO doesn't use it)")

try:
    from ultralytics import YOLO
    print("[ultralytics] importable")
except ImportError:
    print("[ultralytics] not importable in this env (may be named differently)")

# ---- 2. Time wrapper construction (should be the ONE-TIME cost: loading
#         scaler.pkl, pca.pkl, xgb_model.json, AND instantiating any
#         BlazePose/YOLO model objects) ------------------------------------
print("\n" + "-" * 70)
print("Timing MLWrapper() construction (should happen ONCE at startup)...")
t0 = time.time()
from wrappers.ml_wrapper import MLWrapper
import_time = time.time() - t0

t0 = time.time()
ml = MLWrapper()
construct_time = time.time() - t0
print(f"  import wrappers.ml_wrapper : {import_time*1000:.0f} ms")
print(f"  MLWrapper() construction   : {construct_time*1000:.0f} ms")

# ---- 3. Time three successive predict() calls on a fake 16-frame window --
print("\n" + "-" * 70)
print("Timing 3 successive predict() calls on a synthetic 16-frame window...")
fake_window = [np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(16)]

for i in range(3):
    t0 = time.time()
    score = ml.predict(fake_window)
    elapsed = time.time() - t0
    print(f"  call {i+1}: {elapsed*1000:.0f} ms  (score={score:.4f})")

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)
print("""
- If construct_time is near-zero but EVERY predict() call is still
  1.5-3s: the cost is genuinely per-window (feature extraction itself
  is slow) -- check which of Stream A/B/C dominates (add a print/timer
  around each _call_extractor() call inside predict()).

- If predict() call 1 is much slower than calls 2 and 3: something is
  being lazily initialized on FIRST USE rather than in __init__ (e.g. a
  YOLO/BlazePose model loaded on first call) -- the fix is to move that
  initialization into MLWrapper.__init__ so it happens once, not once
  per event.

- If ALL predict() calls stay slow and roughly EQUAL (not dropping like
  call 1 > call 2 > call 3): initialization is NOT the cause -- check
  cause 2 (CPU vs GPU) next. Re-run this script with
  CUDA_VISIBLE_DEVICES="" to force CPU and see if the timing changes;
  if it's already on CPU, that confirms it and GPU execution is the fix.

- If 'CUDA available: False' was printed above despite the PC having a
  GPU: the ML path's dependencies may be a CPU-only build (e.g. CPU-only
  onnxruntime instead of onnxruntime-gpu, or a YOLO export that defaults
  to CPU) -- reinstalling the GPU build is the fix.
""")