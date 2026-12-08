"""
calibration/run_calibration_ast.py

Calibrates the AST audio model on the labeled audio dataset used for
training (5-fold CV was used, so there is no separate held-out val
split — see AST_VAL_DIR below). Data is organised as:
    <AST_VAL_DIR>/violence/*.wav
    <AST_VAL_DIR>/non_violence/*.wav

NOTE ON DATA LEAKAGE: because this folder was used for 5-fold CV during
training, most clips here were seen as TRAINING data in at least 4 of
the 5 folds. Calibrating on it is a fallback, not ideal — if the
training pipeline saved out-of-fold (OOF) predictions per clip, prefer
calibrating on those instead, since they reflect genuinely held-out
scores for every sample. Using the full merged set here will likely
make the calibration curve look somewhat more confident/optimistic
than true held-out performance.

Uses the FULL multi-window inference recipe (0.40*full_10s + 0.60*recent_2s)
so that the calibrator is fitted on exactly the score distribution that
will be seen live — not a simplified single-window score.

Run:
    python -m calibration.run_calibration_ast
"""

import os
import sys
import glob
import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from wrappers.ast_wrapper import ASTWrapper
from calibration.calibrator_utils import (
    fit_calibrator, save_calibrator, evaluate_calibration
)

# ── Point this at your merged, labeled audio folder (5-fold CV data — ───
# no separate val split exists, so we calibrate on the full merged set).
# Folder layout: <AST_VAL_DIR>/violence/*.wav, <AST_VAL_DIR>/non_violence/*.wav
AST_VAL_DIR = os.environ.get(
    "AST_VAL_DIR",
    r"D:\spectrogram-main\data\merged"
)

# Maps sub-folder name -> label int
LABEL_FOLDERS = {
    "non_violence": 0,
    "violence": 1,
}


def load_and_standardise(wav_path, sr=16000, duration_s=10.0):
    """
    Loads audio and reproduces your existing standardisation pipeline:
    resample to 16kHz mono, peak-normalise, pad/tile to exactly 10.0s.
    """
    y, orig_sr = librosa.load(wav_path, sr=sr, mono=True)

    target_len = int(sr * duration_s)

    if len(y) == 0:
        return None

    # Peak normalise
    peak = np.max(np.abs(y))
    if peak > 1e-6:
        y = y / peak

    if len(y) >= target_len:
        y = y[:target_len]
    elif len(y) >= int(sr * 3.0):
        # 3-10s: zero-pad
        padded = np.zeros(target_len, dtype=np.float32)
        padded[: len(y)] = y
        y = padded
    else:
        # < 3s: tile-repeat (per your technical reference, Section 9.2)
        n_tiles = int(np.ceil(target_len / len(y)))
        y = np.tile(y, n_tiles)[:target_len]

    return y.astype(np.float32)


def main():
    ast_model = ASTWrapper()

    raw_scores, labels = [], []
    for label_folder, label_int in LABEL_FOLDERS.items():
        folder = os.path.join(AST_VAL_DIR, label_folder)
        wav_files = glob.glob(os.path.join(folder, "*.wav"))
        print(f"[AST Calib] {folder}: {len(wav_files)} clips")

        for wpath in wav_files:
            waveform = load_and_standardise(wpath, sr=config.AST_SAMPLE_RATE,
                                            duration_s=config.AST_DURATION_S)
            if waveform is None:
                continue
            score = ast_model.predict(waveform)   # multi-window combined score
            raw_scores.append(score)
            labels.append(label_int)

    raw_scores = np.array(raw_scores)
    labels = np.array(labels)
    print(f"[AST Calib] Total scored clips: {len(labels)}")

    method = config.CALIBRATION_METHOD["ast"]
    calibrator = fit_calibrator(raw_scores, labels, method=method)

    evaluate_calibration(raw_scores, labels, calibrator, model_name="AST (Audio)")

    save_calibrator(calibrator, config.CALIBRATOR_PATHS["ast"])


if __name__ == "__main__":
    main()