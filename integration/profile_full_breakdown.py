# profile_full_breakdown.py
"""
Combines everything learned so far into ONE run: patches YOLO (class
__call__, confirmed working), cv2.calcOpticalFlowFarneback,
cv2.createBackgroundSubtractorMOG2 (call count), and
BackgroundSubtractorMOG2.apply, all at once, so we get a single
complete time budget for one extract() call instead of piecing it
together across separate runs.

32 YOLO calls / 2374ms is confirmed. This finds out what the other
~2400ms is.

Run from D:\\integration_system\\integration\\ :
    python profile_full_breakdown.py
"""

import time
import numpy as np
import cv2

from wrappers.ml_wrapper import MLWrapper

print("Constructing MLWrapper()...")
ml = MLWrapper()
stream_a = ml.stream_a
hme = stream_a.hme
yolo_model = hme.model

stats = {}

def _mk(name):
    stats[name] = {"s": 0.0, "n": 0}

def _wrap_fn(container, attr, name, is_class=False):
    _mk(name)
    orig = getattr(container, attr)
    def timed(*a, **kw):
        t0 = time.time()
        r = orig(*a, **kw)
        stats[name]["s"] += time.time() - t0
        stats[name]["n"] += 1
        return r
    setattr(container, attr, timed)

# 1) YOLO -- patch at class level (confirmed working approach)
_mk("yolo_call")
_orig_yolo_call = type(yolo_model).__call__
def _timed_yolo(self, *a, **kw):
    t0 = time.time()
    r = _orig_yolo_call(self, *a, **kw)
    stats["yolo_call"]["s"] += time.time() - t0
    stats["yolo_call"]["n"] += 1
    return r
type(yolo_model).__call__ = _timed_yolo

# 2) optical flow (module-level)
_mk("calcOpticalFlowFarneback")
_orig_flow = cv2.calcOpticalFlowFarneback
def _timed_flow(*a, **kw):
    t0 = time.time()
    r = _orig_flow(*a, **kw)
    stats["calcOpticalFlowFarneback"]["s"] += time.time() - t0
    stats["calcOpticalFlowFarneback"]["n"] += 1
    return r
cv2.calcOpticalFlowFarneback = _timed_flow

# 3) stabilizer.compensate (homography/affine/median -- includes
#    goodFeaturesToTrack + calcOpticalFlowPyrLK + findHomography, any
#    of which could be slow and none of which were profiled before)
_wrap_fn(stream_a.stabilizer, "compensate", "stabilizer.compensate")

# 4) MOG2 creation count + .apply time. BackgroundSubtractorMOG2 is
#    also a C++-bound cv2 object (same read-only-instance-attribute
#    issue as HOGDescriptor above) -- patch .apply at the CLASS level
#    once, not per-instance, and just count creations separately.
_orig_create_mog2 = cv2.createBackgroundSubtractorMOG2
_mog2_creates = {"n": 0}
def _counted_create(*a, **kw):
    _mog2_creates["n"] += 1
    return _orig_create_mog2(*a, **kw)
cv2.createBackgroundSubtractorMOG2 = _counted_create

stats.setdefault("mog2.apply", {"s": 0.0, "n": 0})
try:
    _mog2_cls = cv2.BackgroundSubtractorMOG2
    _orig_mog2_apply = _mog2_cls.apply
    def _timed_mog2_apply(self, *a, **kw):
        t0 = time.time()
        r = _orig_mog2_apply(self, *a, **kw)
        stats["mog2.apply"]["s"] += time.time() - t0
        stats["mog2.apply"]["n"] += 1
        return r
    _mog2_cls.apply = _timed_mog2_apply
except (AttributeError, TypeError) as e:
    print(f"Could not patch BackgroundSubtractorMOG2.apply at class level: {e}")

# 5) HOG compute -- cv2.HOGDescriptor is a C++-bound object, instance
#    attributes are read-only (AttributeError on setattr), so patch the
#    CLASS method instead, same trick used for YOLO's __call__ above.
_mk("hog.compute")
_orig_hog_compute = cv2.HOGDescriptor.compute
def _timed_hog_compute(self, *a, **kw):
    t0 = time.time()
    r = _orig_hog_compute(self, *a, **kw)
    stats["hog.compute"]["s"] += time.time() - t0
    stats["hog.compute"]["n"] += 1
    return r
try:
    cv2.HOGDescriptor.compute = _timed_hog_compute
except (AttributeError, TypeError) as e:
    print(f"Could not patch cv2.HOGDescriptor.compute at class level either: {e}")

# 6) cv2.findContours (used in bg_sub._person_features, not yet profiled)
_mk("findContours")
_orig_fc = cv2.findContours
def _timed_fc(*a, **kw):
    t0 = time.time()
    r = _orig_fc(*a, **kw)
    stats["findContours"]["s"] += time.time() - t0
    stats["findContours"]["n"] += 1
    return r
cv2.findContours = _timed_fc

# 7) cv2.goodFeaturesToTrack / calcOpticalFlowPyrLK / findHomography /
#    estimateAffinePartial2D -- all used inside CameraStabilizer, not
#    yet individually profiled (compensate() wraps all of them, #3
#    above, but breaking them out tells us WHICH stabilizer step)
for fn_name in ("goodFeaturesToTrack", "calcOpticalFlowPyrLK",
                "findHomography", "estimateAffinePartial2D"):
    _mk(fn_name)
    _orig = getattr(cv2, fn_name)
    def make_timed(orig, key):
        def timed(*a, **kw):
            t0 = time.time()
            r = orig(*a, **kw)
            stats[key]["s"] += time.time() - t0
            stats[key]["n"] += 1
            return r
        return timed
    setattr(cv2, fn_name, make_timed(_orig, fn_name))

fake_window = [np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(16)]

print("\n" + "-" * 70)
print("Calling stream_a.extract(window) ONCE, full breakdown...")
t0 = time.time()
result = stream_a.extract(fake_window)
total = time.time() - t0
print(f"Total extract() time: {total*1000:.0f} ms\n")

print("-" * 70)
print(f"{'component':45s} {'ms':>8s}  {'calls':>6s}  {'%':>6s}")
accounted = 0.0
for name, s in sorted(stats.items(), key=lambda kv: -kv[1]["s"]):
    ms = s["s"] * 1000
    pct = 100 * s["s"] / total if total > 0 else 0
    print(f"{name:45s} {ms:8.0f}  {s['n']:6d}  {pct:5.1f}%")
    accounted += s["s"]

print(f"\nMOG2 createBackgroundSubtractorMOG2 calls: {_mog2_creates['n']}")
unaccounted = total - accounted
print(f"\n{'TOTAL accounted':45s} {accounted*1000:8.0f} ms  ({100*accounted/total:.1f}%)")
print(f"{'UNACCOUNTED':45s} {unaccounted*1000:8.0f} ms  ({100*unaccounted/total:.1f}%)")

if unaccounted / total > 0.15:
    print("\n  Still >15% unaccounted after patching YOLO, optical flow, "
          "stabilizer.compensate, MOG2, HOG, findContours, and all "
          "CameraStabilizer cv2 calls. Remaining cost is likely pure "
          "Python/numpy work: np.histogram, np.gradient (div/curl in "
          "_optical_flow), scipy_entropy, or the per-frame crop-resize "
          "loop in _hog_features. Those are cheap individually but run "
          "inside nested per-frame Python loops 15-16x per window.")
else:
    print("\n  Budget now fully explained. YOLO (32 calls) is the "
          "dominant single cost; the fix (crops_from_boxes, already "
          "sent) removes ~half of it.")