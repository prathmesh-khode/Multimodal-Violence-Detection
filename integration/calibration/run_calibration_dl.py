"""
calibration/run_calibration_dl.py

Calibrates the DL (R3D-18) model on your existing validation clips
(data/processed/val/0/, data/processed/val/1/ — same folders used by
your original test.py). Builds one 16-frame window per clip (uniform
sampling, matching validation-mode sampling in your dataset.py), scores
it with the DL model, and fits a Platt-scaling calibrator against the
folder label.

Run:
    python -m calibration.run_calibration_dl
"""

import os
import sys
import glob
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from wrappers.dl_wrapper import DLWrapper
from calibration.calibrator_utils import (
    fit_calibrator, save_calibrator, evaluate_calibration
)

# ── Point this at your existing val folders (same as test.py used) ──────
DL_VAL_DIR = os.environ.get(
    "DL_VAL_DIR",
    os.path.join(config.PROJECT_ROOT, "..", "violence", "data", "processed", "val")
)

MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
STD  = np.array([0.225, 0.225, 0.225], dtype=np.float32)


def load_clip_as_window(video_path, num_frames=16, img_size=224):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    indices = np.linspace(0, total - 1, num_frames).astype(int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            if frames:
                frames.append(frames[-1].copy())
            continue
        frame = cv2.resize(frame, (img_size, img_size))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        frame = (frame - MEAN) / STD
        frames.append(frame)
    cap.release()

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
    return frames[:num_frames]


def main():
    dl_model = DLWrapper()

    raw_scores, labels = [], []
    for label_str in ["0", "1"]:
        folder = os.path.join(DL_VAL_DIR, label_str)
        video_files = (
            glob.glob(os.path.join(folder, "*.mp4"))
            + glob.glob(os.path.join(folder, "*.avi"))
            + glob.glob(os.path.join(folder, "*.mov"))
        )
        print(f"[DL Calib] {folder}: {len(video_files)} clips")

        for vpath in video_files:
            window = load_clip_as_window(vpath, config.DL_NUM_FRAMES, config.DL_IMG_SIZE)
            if window is None:
                continue
            score = dl_model.predict(window)
            raw_scores.append(score)
            labels.append(int(label_str))

    raw_scores = np.array(raw_scores)
    labels = np.array(labels)
    print(f"[DL Calib] Total scored clips: {len(labels)}")

    method = config.CALIBRATION_METHOD["dl"]
    calibrator = fit_calibrator(raw_scores, labels, method=method)

    evaluate_calibration(raw_scores, labels, calibrator, model_name="DL (R3D-18)")

    save_calibrator(calibrator, config.CALIBRATOR_PATHS["dl"])


if __name__ == "__main__":
    main()
