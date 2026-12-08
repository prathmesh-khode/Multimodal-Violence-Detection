"""
test_ml_window.py  (run from the integration root:  python test_ml_window.py)

Checks the patched pipeline/stream_buffers.py WITHOUT any model or video:
  1. ML windows are exactly the training protocol: raw[e-45 : e+1 : 3]
  2. source interval = (first kept frame / fps, (last kept frame + 1) / fps)
  3. the same window is never handed out twice
  4. DL window is unchanged (16 consecutive frames)
  5. ML_WINDOW_SKIP=0 / ml_frame_skip=0 reproduces the old 16-consecutive window
"""
import os, sys
try:
    import torch  # noqa: F401  (Windows DLL load order: torch before cv2)
except Exception:
    pass
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from pipeline.stream_buffers import VideoBuffer

FPS = 30.0


def frame(i):
    f = np.zeros((8, 8, 3), np.uint8)
    f[0, 0, 0] = i % 256
    f[0, 0, 1] = (i // 256) % 256
    return f


def idx_of(f):
    return int(f[0, 0, 0]) + 256 * int(f[0, 0, 1])


def run(skip, n=400):
    vb = VideoBuffer(maxlen=16, fps=FPS, ml_frame_skip=skip)
    step = skip + 1
    span = 16 * step
    served, errors = [], []
    for i in range(n):
        vb.push(frame(i))
        w, iv = vb.get_raw_window()
        if w is None:
            continue
        ids = [idx_of(f) for f in w]
        e = ids[-1]
        exp = list(range(e - (16 - 1) * step, e + 1, step))
        if ids != exp:
            errors.append(f"push {i}: ids {ids[:3]}..{ids[-1]} != expected stride-{step}")
        if len(w) != 16:
            errors.append(f"push {i}: window has {len(w)} frames")
        want_iv = (ids[0] / FPS, (e + 1) / FPS)
        if abs(iv[0] - want_iv[0]) > 1e-9 or abs(iv[1] - want_iv[1]) > 1e-9:
            errors.append(f"push {i}: interval {iv} != {want_iv}")
        if vb.get_raw_window() != (None, None):
            errors.append(f"push {i}: same window served twice")
        served.append((i, ids[0], e))
    dw, div = vb.get_dl_window()
    return served, errors, span, dw, div


for skip in (2, 0):
    served, errors, span, dw, div = run(skip)
    first = served[0][0] if served else None
    print(f"skip={skip}: window spans {span} raw frames ({span / FPS:.2f}s); "
          f"first window after push #{first}; windows served: {len(served)}; errors: {len(errors)}")
    for e in errors[:5]:
        print("   ", e)
    assert not errors, "FAILED"
    assert len(dw) == 16 and abs(div[1] - div[0] - 16 / FPS) < 1e-9, "DL window changed!"
    if skip == 2:
        starts = {s % 3 for _, s, _ in served}
        assert starts == {0}, f"ML frames must stay on one phase, got {starts}"
        assert served[0][0] == 45, "first ML window should appear after 46 raw frames"

print("PASS: ML window == training protocol (every 3rd frame); DL window unchanged; "
      "no duplicate windows; skip=0 gives the old behaviour.")