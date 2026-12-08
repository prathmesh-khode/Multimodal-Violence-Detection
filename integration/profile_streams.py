# profile_streams.py
"""
Narrows down WHICH of Stream A (classical CV), Stream B (BlazePose), or
Stream C (YOLOv8) is responsible for MLWrapper's ~2.3s/window cost.

Does not modify ml_wrapper.py -- it reaches into MLWrapper's already-
constructed stream objects (however they're named/stored) and times each
one's extraction call directly, on the SAME synthetic 16-frame window.

Run as a file from D:\\integration_system\\integration\\ :
    python profile_streams.py
"""

import time
import inspect
import numpy as np

from wrappers.ml_wrapper import MLWrapper

print("Constructing MLWrapper()...")
ml = MLWrapper()

# Find whatever stream objects MLWrapper actually stored as attributes
# (your README says the exact attribute/method names were only partially
# confirmed -- this introspects rather than assuming).
print("\nAttributes on the constructed MLWrapper instance:")
stream_like_attrs = []
for name, value in vars(ml).items():
    type_name = type(value).__name__
    print(f"  self.{name:20s} : {type_name}")
    if "stream" in name.lower() or "Stream" in type_name:
        stream_like_attrs.append(name)

if not stream_like_attrs:
    print("\nNo attribute name contains 'stream' -- can't auto-detect which "
          "ones are Stream A/B/C. Listing ALL attributes above; tell me "
          "which 2-3 are the feature-extraction stream objects and I'll "
          "point the timer at them directly instead of guessing.")
else:
    print(f"\nFound likely stream objects: {stream_like_attrs}")

fake_window = [np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(16)]

print("\n" + "-" * 70)
print("Timing each detected stream object's extraction call directly...")
print("-" * 70)

for attr_name in stream_like_attrs:
    stream_obj = getattr(ml, attr_name)
    # try the common method names your README flagged as unconfirmed
    candidate_methods = ["extract", "extract_features", "process", "__call__",
                         "run", "compute", "get_features"]
    method_name = None
    for cand in candidate_methods:
        if hasattr(stream_obj, cand) and callable(getattr(stream_obj, cand)):
            method_name = cand
            break

    if method_name is None:
        print(f"\n[{attr_name}] no recognizable extraction method found among "
              f"{candidate_methods}. Methods actually available: "
              f"{[m for m in dir(stream_obj) if not m.startswith('_')]}")
        continue

    method = getattr(stream_obj, method_name)
    try:
        t0 = time.time()
        result = method(fake_window)
        elapsed = time.time() - t0
        shape = getattr(result, "shape", f"len={len(result)}" if hasattr(result, "__len__") else type(result))
        print(f"\n[{attr_name}].{method_name}(window) : {elapsed*1000:.0f} ms   (output: {shape})")
    except Exception as e:
        print(f"\n[{attr_name}].{method_name}(window) : FAILED with {type(e).__name__}: {e}")

print("\n" + "=" * 70)
print("Whichever stream above is the slowest is almost certainly the one")
print("using MediaPipe/BlazePose (Stream B) if the earlier run printed")
print("'Created TensorFlow Lite XNNPACK delegate for CPU' -- that line")
print("means MediaPipe initialized a CPU delegate regardless of whether")
print("CUDA is available elsewhere in the process. If Stream B is the")
print("bottleneck, the fix is reducing MediaPipe's per-frame cost (fewer")
print("landmarks, lower model complexity setting, or processing fewer")
print("than all 16 frames per window) rather than a GPU fix, since")
print("MediaPipe's GPU delegate is unreliable on Windows in many builds.")
print("=" * 70)