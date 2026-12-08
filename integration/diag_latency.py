"""
diag_latency.py  --  READ-ONLY diagnostics for the ML latency work (Steps 0-1).
Changes nothing in the pipeline. Run from the project root, ideally while DL and
AST are running too (that is the condition you care about):

    python diag_latency.py --video path\\to\\real_clip.mp4 --reps 5

Answers, with numbers:
  1. Is YOLO really on the GPU, which torch build, what threads?
  2. Where do the ~160 ms per YOLO call go (preprocess / inference / postprocess
     / GPU->CPU box transfer)?
  3. How much does batching the 16 frames into one call save, and do the boxes
     stay the same?
  4. How do OpenCV thread counts change Farneback / stabiliser / MOG2 time?
     (128 logical CPUs -> OpenCV defaults to 128 threads on a 320x240 image)
"""
import argparse
import os
import statistics
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.getcwd())
from config import (ML_RESIZE_W, ML_RESIZE_H, ML_FRAME_SKIP, ML_WINDOW_SIZE,   # noqa: E402
                    ML_YOLO_DEVICE, ML_YOLO_CONF)


def med(xs):
    return statistics.median(xs)


def load_frames(path, n):
    cap, frames, i = cv2.VideoCapture(path), [], 0
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i % (ML_FRAME_SKIP + 1) == 0:
            frames.append(cv2.resize(f, (ML_RESIZE_W, ML_RESIZE_H)))
        i += 1
    cap.release()
    return frames


def hdr(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ──────────────────────────────────────────────────────────────────────
def env_report():
    hdr("1. ENVIRONMENT")
    print("python      :", sys.version.split()[0])
    print("opencv      :", cv2.__version__,
          "| threads:", cv2.getNumThreads(), "| optimized:", cv2.useOptimized())
    print("os.cpu_count:", os.cpu_count())
    try:
        import torch
        print("torch       :", torch.__version__, "| built for CUDA:",
              torch.version.cuda, "| cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("gpu         :", torch.cuda.get_device_name(0))
        print("torch intra-op threads:", torch.get_num_threads())
        if "+cpu" in torch.__version__ or torch.version.cuda is None:
            print("!! CPU-ONLY torch build: YOLO cannot be on the GPU")
    except Exception as e:                       # noqa: BLE001
        print("torch import failed:", e)
    try:
        import ultralytics
        print("ultralytics :", ultralytics.__version__)
    except Exception as e:                       # noqa: BLE001
        print("ultralytics import failed:", e)


# ──────────────────────────────────────────────────────────────────────
def _read_boxes(boxes):
    """Mirror what the pipeline does with each box (GPU->CPU per box)."""
    out = []
    if boxes is None or len(boxes) == 0:
        return out
    for b in boxes:
        out.append((b.xyxy[0].cpu().numpy().astype(int),
                    float(b.conf[0].cpu().numpy())))
    return out


def yolo_report(frames, reps, yolo_path):
    import torch
    from ultralytics import YOLO
    hdr("2. YOLO  (same call signature the pipeline uses)")
    model = YOLO(yolo_path)
    kw = dict(classes=[0], conf=ML_YOLO_CONF, device=ML_YOLO_DEVICE, verbose=False)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    def unbatched():
        res, boxes = [], []
        for f in frames:
            r = model(f, **kw)
            res.append(r[0])
            boxes.append(_read_boxes(r[0].boxes))
        return res, boxes

    def batched():
        r = model(list(frames), **kw)
        return r, [_read_boxes(x.boxes) for x in r]

    for _ in range(3):                      # warm-up (cudnn, allocator)
        unbatched(); batched()
    sync()

    print("model device :", next(model.model.parameters()).device)
    pa = model.predictor.args
    print("imgsz        :", getattr(pa, "imgsz", None),
          "| half:", getattr(pa, "half", None))

    t_u, t_b, sp = [], [], []
    for _ in range(reps):
        t0 = time.perf_counter(); res_u, box_u = unbatched(); sync()
        t_u.append((time.perf_counter() - t0) * 1000)
        sp.append([r.speed for r in res_u])
        t0 = time.perf_counter(); res_b, box_b = batched(); sync()
        t_b.append((time.perf_counter() - t0) * 1000)

    print(f"\n16 x single-frame calls : median {med(t_u):7.1f} ms / window "
          f"({med(t_u)/len(frames):.1f} ms per call)")
    flat = [s for run in sp for s in run]
    for k in ("preprocess", "inference", "postprocess"):
        print(f"   ultralytics {k:<11}: {np.mean([s[k] for s in flat]):6.2f} ms per call")
    print(f"1 x batched call (16)   : median {med(t_b):7.1f} ms / window")
    print(f"   speed-up from batching: {med(t_u)/med(t_b):.2f}x")

    # are the boxes the same?
    n_diff, max_d, max_c = 0, 0, 0.0
    for bu, bb in zip(box_u, box_b):
        if len(bu) != len(bb):
            n_diff += 1
            continue
        for (xu, cu), (xb, cb) in zip(bu, bb):
            max_d = max(max_d, int(np.abs(xu - xb).max()))
            max_c = max(max_c, abs(cu - cb))
    print(f"\nbatched vs single boxes : frames with different box COUNT = {n_diff}/16, "
          f"max pixel diff = {max_d}, max conf diff = {max_c:.4f}")
    print("   (any non-zero value => batching changes features slightly; "
          "run validate_features.py before adopting it)")

    # torch CPU thread count effect (letterbox/to-tensor/NMS bookkeeping)
    print("\ntorch intra-op threads vs unbatched time:")
    default_t = torch.get_num_threads()
    for n in sorted({default_t, 1, 4, 8}):
        torch.set_num_threads(n)
        ts = []
        for _ in range(max(2, reps // 2)):
            t0 = time.perf_counter(); unbatched(); sync()
            ts.append((time.perf_counter() - t0) * 1000)
        print(f"   threads={n:<3} : {med(ts):7.1f} ms / window")
    torch.set_num_threads(default_t)

    # cost of the per-box GPU->CPU transfers alone
    res_u, _ = unbatched()
    t0 = time.perf_counter()
    for r in res_u:
        _read_boxes(r.boxes)
    sync()
    print(f"\nper-box .cpu() transfers for 16 frames: "
          f"{(time.perf_counter()-t0)*1000:.1f} ms  (pipeline does this 2-3x)")


# ──────────────────────────────────────────────────────────────────────
import sys
from pathlib import Path

STREAMS_PARENT = Path(r"D:\ML-Violence Detection")
if str(STREAMS_PARENT) not in sys.path:
    sys.path.insert(0, str(STREAMS_PARENT))

def cv_thread_report(frames, reps):
    from streams.camera_stabilizer import CameraStabilizer
    hdr("3. OPENCV THREAD SWEEP  (per 16-frame window)")
    FB = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3,
              poly_n=5, poly_sigma=1.2, flags=0)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    stab = CameraStabilizer()
    default_n = cv2.getNumThreads()
    print(f"stabiliser mode = {stab.mode}   (trained model needs 'homography')")
    print(f"{'threads':>8} {'Farneback x15':>15} {'stabiliser x15':>15} {'MOG2 x32':>10}")
    for n in sorted({default_n, 0, 1, 2, 4, 8, 16}):
        cv2.setNumThreads(n)
        a, b, c = [], [], []
        for r in range(reps + 1):
            t0 = time.perf_counter()
            flows = [cv2.calcOpticalFlowFarneback(grays[i], grays[i + 1], None, **FB)
                     for i in range(len(grays) - 1)]
            t1 = time.perf_counter()
            for i, fl in enumerate(flows):
                stab.compensate(fl, grays[i], grays[i + 1])
            t2 = time.perf_counter()
            bgs = [cv2.createBackgroundSubtractorMOG2(history=h, varThreshold=v,
                                                      detectShadows=False)
                   for h, v in ((100, 40), (200, 60))]
            for bg in bgs:
                for f in frames:
                    bg.apply(f, learningRate=0.005)
            t3 = time.perf_counter()
            if r:                                  # skip first (warm-up)
                a.append((t1 - t0) * 1e3); b.append((t2 - t1) * 1e3)
                c.append((t3 - t2) * 1e3)
        tag = " (default)" if n == default_n else ""
        print(f"{n:>8} {med(a):13.1f}ms {med(b):13.1f}ms {med(c):8.1f}ms{tag}")
    cv2.setNumThreads(default_n)


# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--yolo", default="yolov8n.pt")
    ap.add_argument("--skip-yolo", action="store_true")
    a = ap.parse_args()

    frames = load_frames(a.video, ML_WINDOW_SIZE)
    if len(frames) < ML_WINDOW_SIZE:
        sys.exit(f"need {ML_WINDOW_SIZE} sampled frames, got {len(frames)}")

    env_report()
    if not a.skip_yolo:
        yolo_report(frames, a.reps, a.yolo)
    cv_thread_report(frames, a.reps)
    print("\nSend me this whole output.")