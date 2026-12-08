"""
calibration/run_calibration_ml.py

Calibrates the ML (XGBoost) model using the validation set you already
generated during training: data/features/X_val.npy and y_val.npy
(these already exist per your ML project — see PROJECT_CONTEXT.md).

XGBoost tree-ensemble scores are frequently miscalibrated in a
non-sigmoidal way (clustered near 0 and 1, poor mid-range resolution),
so isotonic regression is used by default (see config.py).

Run:
    python -m calibration.run_calibration_ml
"""

import os
import sys
import joblib
import numpy as np
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from calibration.calibrator_utils import (
    fit_calibrator, save_calibrator, evaluate_calibration
)

# ── Point this at your existing ML project's saved validation features ──
ML_FEATURES_DIR = os.environ.get(
    "ML_FEATURES_DIR",
    os.path.join(config.PROJECT_ROOT, "..", "violence_detection_ml", "data", "features")
)


def main():
    x_val_path = os.path.join(ML_FEATURES_DIR, "X_val.npy")
    y_val_path = os.path.join(ML_FEATURES_DIR, "y_val.npy")

    if not (os.path.exists(x_val_path) and os.path.exists(y_val_path)):
        raise FileNotFoundError(
            f"Could not find X_val.npy / y_val.npy in {ML_FEATURES_DIR}\n"
            f"Set ML_FEATURES_DIR env var to your data/features/ directory."
        )

    X_val = np.load(x_val_path)   # (N, 208) — RAW features, pre-scaler/PCA
    y_val = np.load(y_val_path)   # (N,)
    print(f"[ML Calib] Loaded X_val {X_val.shape}, y_val {y_val.shape}")

    # ── Load the trained scaler, PCA, XGBoost (same as MLWrapper) ────────
    # scaler.pkl / pca.pkl were saved with joblib.dump() (sklearn's
    # recommended persistence method), so they must be loaded with
    # joblib.load() rather than plain pickle — see ml_wrapper.py.
    scaler = joblib.load(config.ML_SCALER_PATH)
    pca = joblib.load(config.ML_PCA_PATH)
    model = xgb.XGBClassifier()
    model.load_model(config.ML_XGB_PATH)

    # ── Compute raw (uncalibrated) violence probabilities ────────────────
    X_scaled = scaler.transform(X_val)
    X_reduced = pca.transform(X_scaled)
    raw_scores = model.predict_proba(X_reduced)[:, 1]

    # ── Fit calibrator ────────────────────────────────────────────────────
    method = config.CALIBRATION_METHOD["ml"]
    calibrator = fit_calibrator(raw_scores, y_val, method=method)

    evaluate_calibration(raw_scores, y_val, calibrator, model_name="ML (XGBoost)")

    save_calibrator(calibrator, config.CALIBRATOR_PATHS["ml"])


if __name__ == "__main__":
    main()