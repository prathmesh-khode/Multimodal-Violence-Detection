# profile_stream_a_internals.py
"""
Narrows down WHICH part of Stream A (optical flow, frame diff, HOG on
person crops, dual MOG2 -- per the project README) is costing ~4.7s for
a single 16-frame window.

This does NOT modify stream_a's source. It wraps cv2's own slow
functions (HOGDescriptor.compute, calcOpticalFlowFarneback,
BackgroundSubtractorMOG2.apply) with a timing decorator via monkeypatch,
calls stream_a.extract() once, and reports total time spent inside each
wrapped function -- so you see which OpenCV primitive is actually eating
the 4.7s, not just which "stream" owns it (we already know that part).

Run as a file from D:\\integration_system\\integration\\ :
    python profile_stream_a_internals.py
"""

import time
import numpy as np
import cv2

from wrappers.ml_wrapper import MLWrapper

_timers = {}

def _wrap(obj, method_name, label):
    """Monkeypatches obj.method_name to accumulate time in _timers[label]
    and count calls, without changing its behavior."""
    if not hasattr(obj, method_name):
        return
    original = getattr(obj, method_name)
    _timers[label] = {"total_s": 0.0, "calls": 0}

    def timed(*args, **kwargs):
        t0 = time.time()
        result = original(*args, **kwargs)
        _timers[label]["total_s"] += time.time() - t0
        _timers[label]["calls"] += 1
        return result

    try:
        setattr(obj, method_name, timed)
        return True
    except (AttributeError, TypeError):
        # some cv2 bound methods on C++ objects can't be monkeypatched this
        # way (read-only) -- report that rather than silently missing it
        return False


print("Constructing MLWrapper()...")
ml = MLWrapper()
stream_a = ml.stream_a

print(f"\nStream A object: {type(stream_a).__name__}")
print("Attributes on stream_a (to find its internal cv2 objects):")
patched_any = False
for name, value in vars(stream_a).items():
    type_name = type(value).__name__
    print(f"  self.{name:20s} : {type_name}")

    # Try to patch known-slow cv2 primitives wherever they appear as attrs
    if isinstance(value, cv2.HOGDescriptor):
        ok = _wrap(value, "compute", f"{name} (HOGDescriptor.compute)")
        patched_any = patched_any or ok
    if "BackgroundSubtractor" in type_name:
        ok = _wrap(value, "apply", f"{name} ({type_name}.apply)")
        patched_any = patched_any or ok

# Also patch the module-level cv2 functions most likely used for optical
# flow and HOG, in case stream_a calls cv2.xxx(...) directly rather than
# storing a persistent object (this also indirectly checks hypothesis #2:
# if a NEW BackgroundSubtractorMOG2 is constructed fresh every extract()
# call, createBackgroundSubtractorMOG2 below will show >1 call for a
# SINGLE extract() -- that is the bug if so).
_orig_create_mog2 = cv2.createBackgroundSubtractorMOG2
_mog2_create_calls = {"count": 0}
def _counted_create_mog2(*a, **kw):
    _mog2_create_calls["count"] += 1
    return _orig_create_mog2(*a, **kw)
cv2.createBackgroundSubtractorMOG2 = _counted_create_mog2

_orig_calc_flow = cv2.calcOpticalFlowFarneback
_wrap_module_fn = {"total_s": 0.0, "calls": 0}
def _timed_calc_flow(*a, **kw):
    t0 = time.time()
    r = _orig_calc_flow(*a, **kw)
    _wrap_module_fn["total_s"] += time.time() - t0
    _wrap_module_fn["calls"] += 1
    return r
cv2.calcOpticalFlowFarneback = _timed_calc_flow

fake_window = [np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(16)]

print("\n" + "-" * 70)
print("Calling stream_a.extract(window) ONCE, with internals timed...")
t0 = time.time()
result = stream_a.extract(fake_window)
total = time.time() - t0
print(f"Total extract() time: {total*1000:.0f} ms")

print("\n" + "-" * 70)
print("Breakdown:")
if not patched_any and not _timers:
    print("  (no cv2.HOGDescriptor / BackgroundSubtractor* objects found as "
        "direct attributes of stream_a -- it may construct them locally "
        "inside extract() each call, which the module-level patches below "
        "still catch for creation COUNT, or it may call cv2 functions "
        "directly without storing descriptor/subtractor objects at all.)")
for label, stats in _timers.items():
    print(f"  {label:45s}: {stats['total_s']*1000:7.0f} ms over {stats['calls']} call(s)")

print(f"  {'cv2.calcOpticalFlowFarneback (module-level)':45s}: "
     f"{_wrap_module_fn['total_s']*1000:7.0f} ms over {_wrap_module_fn['calls']} call(s)")
print(f"  {'cv2.createBackgroundSubtractorMOG2 calls':45s}: "
     f"{_mog2_create_calls['count']} call(s) during this ONE extract()")
if _mog2_create_calls["count"] > 0:
    print("\n  NOTE: createBackgroundSubtractorMOG2 was called during a SINGLE "
        "extract() call. If this number is > 0 here, it confirms the "
        "subtractor is (re)created fresh every call instead of persisting "
        "across calls in __init__ -- MOG2 re-learns its background model "
        "from scratch each time, which is slow AND statistically wrong "
        "(it needs several frames of history to be meaningful, which a "
        "fresh 16-frame window alone can't fully provide).")

unaccounted = total - sum(s["total_s"] for s in _timers.values()) - _wrap_module_fn["total_s"]
print(f"\n  Unaccounted time (not inside any patched function): {unaccounted*1000:.0f} ms")
print("  If this is most of the 4.7s, the slow part is something this "
     "script didn't patch (e.g. HOG computed via a different code path, "
     "frame-diff loops in pure Python/numpy, or per-frame person-crop "
     "logic) -- send me stream_a's actual source file and I'll point "
     "directly at the slow lines instead of guessing further.")