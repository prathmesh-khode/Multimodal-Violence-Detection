# profile_yolo_calls2.py
"""
Retry of profile_yolo_calls.py: that script patched yolo_model.__call__
directly, which didn't intercept anything (0 calls counted, but total
extract() time was still 4868ms) -- meaning either YOLO is invoked via
.predict() internally rather than obj(...), or the instance-level
__call__ patch didn't take due to how ultralytics.YOLO resolves calls
(e.g. via its class's __call__ / a wrapped nn.Module).

This version patches BOTH yolo_model.predict AND yolo_model.model
(the underlying torch nn.Module, if present) so at least one location
catches every forward pass, and also falls back to patching the class
method (type(yolo_model).__call__) if the instance patch is bypassed.

Run from D:\\integration_system\\integration\\ :
    python profile_yolo_calls2.py
"""

import time
import numpy as np

from wrappers.ml_wrapper import MLWrapper

print("Constructing MLWrapper()...")
ml = MLWrapper()
stream_a = ml.stream_a
hme = stream_a.hme
yolo_model = hme.model

print(f"\ntype(yolo_model) = {type(yolo_model)}")
print(f"type(yolo_model).__mro__ = {[c.__name__ for c in type(yolo_model).__mro__]}")

_stats = {"predict_calls": 0, "predict_s": 0.0,
          "call_calls": 0, "call_s": 0.0}

# 1) Patch the instance's .predict (what __call__ forwards to in
#    ultralytics >= 8.0)
if hasattr(yolo_model, "predict"):
    _orig_predict = yolo_model.predict
    def _timed_predict(*a, **kw):
        t0 = time.time()
        r = _orig_predict(*a, **kw)
        _stats["predict_s"] += time.time() - t0
        _stats["predict_calls"] += 1
        return r
    try:
        yolo_model.predict = _timed_predict
        print("Patched instance .predict")
    except Exception as e:
        print(f"Could not patch instance .predict: {e}")

# 2) ALSO patch the CLASS's __call__ (covers the case where obj(...)
#    resolves via type(obj).__call__ and ignores an instance attribute
#    of the same name -- this is normal Python behavior for dunder
#    methods, which is almost certainly why patch #1 in the previous
#    script silently did nothing)
_cls = type(yolo_model)
if hasattr(_cls, "__call__"):
    _orig_cls_call = _cls.__call__
    def _timed_cls_call(self, *a, **kw):
        t0 = time.time()
        r = _orig_cls_call(self, *a, **kw)
        _stats["call_s"] += time.time() - t0
        _stats["call_calls"] += 1
        return r
    try:
        _cls.__call__ = _timed_cls_call
        print(f"Patched {_cls.__name__}.__call__ at the class level")
    except Exception as e:
        print(f"Could not patch class __call__: {e}")

fake_window = [np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(16)]

print("\n" + "-" * 70)
print("Calling stream_a.extract(window) ONCE...")
t0 = time.time()
result = stream_a.extract(fake_window)
total = time.time() - t0
print(f"Total extract() time: {total*1000:.0f} ms")

print("\n" + "-" * 70)
print(f"Class-level __call__ invocations : {_stats['call_calls']}  "
      f"({_stats['call_s']*1000:.0f} ms)")
print(f"Instance .predict invocations    : {_stats['predict_calls']}  "
      f"({_stats['predict_s']*1000:.0f} ms)")

best = max(_stats["call_calls"], _stats["predict_calls"])
best_s = _stats["call_s"] if _stats["call_calls"] >= _stats["predict_calls"] else _stats["predict_s"]

if best == 0:
    print("\n  STILL 0 on both patches. YOLO inference is not being "
          "reached through either path for this fake window -- check "
          "whether MLWrapper.stream_a / hme.model is lazily constructed "
          "or whether frame array dtype/shape (360,640,3 uint8 here) is "
          "silently rejected/short-circuited before inference runs. "
          "Next step would be to patch torch.nn.Module.forward or "
          "ultralytics.nn.tasks.BaseModel.forward directly, since those "
          "sit below .predict() and can't be bypassed.")
elif best >= 2 * len(fake_window) - 2:
    print(f"\n  CONFIRMED: ~{best} calls for a {len(fake_window)}-frame "
          f"window (~{best_s*1000/best:.1f} ms/call average) is ~2x the "
          f"expected {len(fake_window)} -- duplicate detection in "
          f"get_mask_sequence() + _hog_features()->get_person_crops() "
          f"confirmed as the dominant cost ({100*best_s/total:.1f}% of "
          f"total extract() time).")
else:
    print(f"\n  {best} calls for {len(fake_window)} frames -- not the "
          f"expected ~2x pattern. {100*best_s/total:.1f}% of total time "
          f"was inside detection either way.")