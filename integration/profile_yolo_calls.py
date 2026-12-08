# profile_yolo_calls.py
"""
Confirms the hypothesis: StreamAClassical.extract() runs YOLO 32 times
per 16-frame window (16 in get_mask_sequence + 16 more in
_hog_features -> get_person_crops), not 16, and this accounts for the
4230ms "unaccounted" time profile_stream_a_internals.py found.

Patches HumanMaskExtractor.model.__call__ (the actual YOLO forward
pass) directly, which profile_stream_a_internals.py never touched --
it only patched cv2.HOGDescriptor / cv2.BackgroundSubtractor* / cv2
module-level functions, not ultralytics.

Run from D:\\integration_system\\integration\\ :
    python profile_yolo_calls.py
"""

import time
import numpy as np

from wrappers.ml_wrapper import MLWrapper

print("Constructing MLWrapper()...")
ml = MLWrapper()
stream_a = ml.stream_a
hme = stream_a.hme

yolo_model = hme.model
_orig_call = yolo_model.__call__

_yolo_stats = {"calls": 0, "total_s": 0.0}

def _timed_call(*args, **kwargs):
    t0 = time.time()
    r = _orig_call(*args, **kwargs)
    _yolo_stats["total_s"] += time.time() - t0
    _yolo_stats["calls"] += 1
    return r

yolo_model.__call__ = _timed_call
# ultralytics YOLO objects are callable via __call__; if this patch
# doesn't take (some versions route through .predict internally),
# this script will print 0 calls and say so explicitly below.

fake_window = [np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(16)]

print("\n" + "-" * 70)
print("Calling stream_a.extract(window) ONCE, with YOLO calls counted...")
t0 = time.time()
result = stream_a.extract(fake_window)
total = time.time() - t0
print(f"Total extract() time: {total*1000:.0f} ms")

print("\n" + "-" * 70)
print(f"YOLO (model.__call__) invocations during this ONE extract(): {_yolo_stats['calls']}")
print(f"Total time inside YOLO calls: {_yolo_stats['total_s']*1000:.0f} ms")
if _yolo_stats["calls"] > 0:
    print(f"Average per YOLO call: {_yolo_stats['total_s']*1000/_yolo_stats['calls']:.1f} ms")

if _yolo_stats["calls"] == 0:
    print("\n  Patch did not take effect (YOLO call routed around "
          "__call__, e.g. via .predict() directly). If so, patch "
          "yolo_model.predict instead and rerun.")
elif _yolo_stats["calls"] >= 2 * len(fake_window) - 2:
    print(f"\n  CONFIRMED: ~{_yolo_stats['calls']} calls for a "
          f"{len(fake_window)}-frame window is ~2x the expected "
          f"{len(fake_window)} -- get_mask_sequence() and "
          f"_hog_features()->get_person_crops() are both independently "
          f"running YOLO per frame. This duplicate detection pass is "
          f"the 4230ms 'unaccounted' time.")
else:
    print(f"\n  {_yolo_stats['calls']} calls for {len(fake_window)} frames "
          f"-- not the expected 2x pattern, re-examine.")

print(f"\nFraction of total extract() time spent inside YOLO: "
      f"{100*_yolo_stats['total_s']/total:.1f}%")