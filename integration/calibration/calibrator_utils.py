"""
calibration/calibrator_utils.py — Generic calibration fitting and I/O.

Two methods supported:
  - "platt"    : Fit a 1D logistic regression  P(y=1) = sigmoid(a*s + b)
                 Good default. Works well even with a few hundred samples.
  - "isotonic" : Fit a monotonic step function mapping raw score -> prob.
                 More flexible, captures non-sigmoidal miscalibration
                 (common with tree ensembles like XGBoost), but needs
                 more calibration data (~500+ samples) to avoid overfitting.

Usage:
    from calibration.calibrator_utils import fit_calibrator, save_calibrator

    calibrator = fit_calibrator(raw_scores, true_labels, method="platt")
    save_calibrator(calibrator, "calibrators/dl_calibrator.pkl")
"""

import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score


def fit_calibrator(raw_scores, true_labels, method="platt"):
    """
    raw_scores : 1D array of uncalibrated model outputs, shape (N,)
    true_labels: 1D array of {0,1} ground truth, shape (N,)
    method     : "platt" or "isotonic"
    """
    raw_scores = np.asarray(raw_scores).reshape(-1, 1)
    true_labels = np.asarray(true_labels)

    if method == "platt":
        calibrator = LogisticRegression()
        calibrator.fit(raw_scores, true_labels)

    elif method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(raw_scores.ravel(), true_labels)

    else:
        raise ValueError(f"Unknown calibration method: {method}")

    return {"method": method, "model": calibrator}


def apply_calibrator(calibrator_dict, raw_score):
    """raw_score: scalar or 1D array. Returns calibrated probability(ies)."""
    method = calibrator_dict["method"]
    model = calibrator_dict["model"]
    raw_score = np.atleast_1d(raw_score).reshape(-1, 1)

    if method == "platt":
        calibrated = model.predict_proba(raw_score)[:, 1]
    elif method == "isotonic":
        calibrated = model.predict(raw_score.ravel())
    else:
        raise ValueError(f"Unknown calibration method: {method}")

    return calibrated if len(calibrated) > 1 else float(calibrated[0])


def save_calibrator(calibrator_dict, path):
    with open(path, "wb") as f:
        pickle.dump(calibrator_dict, f)
    print(f"[Calibration] Saved calibrator -> {path}")


def load_calibrator(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def evaluate_calibration(raw_scores, true_labels, calibrator_dict, model_name=""):
    """
    Prints Brier score and AUC before/after calibration.
    Brier score should decrease (or stay similar) after calibration;
    AUC is rank-based so it should NOT change (calibration is monotonic
    for Platt, and non-decreasing for isotonic) — if AUC drops, something
    is wrong with the calibration fit.
    """
    raw_scores = np.asarray(raw_scores)
    true_labels = np.asarray(true_labels)
    calibrated = apply_calibrator(calibrator_dict, raw_scores)

    brier_before = brier_score_loss(true_labels, raw_scores)
    brier_after  = brier_score_loss(true_labels, calibrated)
    auc_before   = roc_auc_score(true_labels, raw_scores)
    auc_after    = roc_auc_score(true_labels, calibrated)

    print(f"\n[{model_name}] Calibration evaluation:")
    print(f"  Brier score  before: {brier_before:.4f}   after: {brier_after:.4f}")
    print(f"  ROC-AUC      before: {auc_before:.4f}   after: {auc_after:.4f}")
    print(f"  (AUC should be ~unchanged; Brier should improve or stay similar)")

    return {
        "brier_before": brier_before, "brier_after": brier_after,
        "auc_before": auc_before, "auc_after": auc_after,
    }
