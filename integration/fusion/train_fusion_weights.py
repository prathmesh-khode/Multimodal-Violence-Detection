"""
fusion/train_fusion_weights.py

Learns optimal fusion weights (or a stacked meta-model) from a
SYNCHRONISED multimodal calibration set: a set of clips for which you
have video, audio, AND a ground-truth label, all from the SAME incident.

WHY THIS MATTERS:
Your three models were trained/validated on different datasets
(DL on RLVS+RWF-2000 video, AST on RLVS+Kaggle+UrbanSound8K+ESC-50 audio,
ML on RWF-2000 video). Individually calibrated, each model's score is
now a genuine probability *for its own modality*. But to fuse them
correctly you need to know how much to trust each model RELATIVE to the
others — and that can only be learned from clips where all three models
saw the SAME event and you know the true outcome.

If you do not yet have such a synchronised set, start with a small
pilot: record ~50-100 short clips yourself (mix of staged/acted violence
and normal activity, with audio), label them, run all three wrappers on
each clip, and use that as your fusion training set. This does not need
to be large — you are only fitting 3 weights (or a tiny 3-input logistic
regression), so 100-200 labeled multimodal clips is a reasonable start.

Expected input CSV format (fusion_calibration_set.csv):
    clip_id, raw_dl, raw_ast, raw_ml, label
    clip001, 0.83,   0.91,    0.76,   1
    clip002, 0.05,   0.12,    0.09,   0
    ...

Run:
    python -m fusion.train_fusion_weights --csv fusion_calibration_set.csv --mode stacked
"""

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from calibration.calibrator_utils import load_calibrator, apply_calibrator


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True,
                   help="CSV with columns: clip_id, raw_dl, raw_ast, raw_ml, label")
    p.add_argument("--mode", default="weighted", choices=["weighted", "stacked"])
    return p.parse_args()


def optimise_weights(c_dl, c_ast, c_ml, labels):
    """Find w_dl, w_ast, w_ml (summing to 1) that minimise log-loss."""
    def neg_log_loss(w):
        w = np.abs(w)
        w = w / w.sum()
        fused = w[0] * c_dl + w[1] * c_ast + w[2] * c_ml
        fused = np.clip(fused, 1e-6, 1 - 1e-6)
        return -np.mean(labels * np.log(fused) + (1 - labels) * np.log(1 - fused))

    result = minimize(neg_log_loss, x0=[1/3, 1/3, 1/3], method="Nelder-Mead")
    w = np.abs(result.x)
    w = w / w.sum()
    return {"dl": float(w[0]), "ast": float(w[1]), "ml": float(w[2])}


def main():
    args = get_args()
    df = pd.read_csv(args.csv)
    print(f"[Fusion Train] Loaded {len(df)} synchronised multimodal clips")

    calibrators = {
        "dl":  load_calibrator(config.CALIBRATOR_PATHS["dl"]),
        "ast": load_calibrator(config.CALIBRATOR_PATHS["ast"]),
        "ml":  load_calibrator(config.CALIBRATOR_PATHS["ml"]),
    }

    c_dl  = apply_calibrator(calibrators["dl"],  df["raw_dl"].values)
    c_ast = apply_calibrator(calibrators["ast"], df["raw_ast"].values)
    c_ml  = apply_calibrator(calibrators["ml"],  df["raw_ml"].values)
    labels = df["label"].values

    print(f"[Fusion Train] Calibrated score ranges:")
    print(f"  DL : mean={c_dl.mean():.3f}  std={c_dl.std():.3f}")
    print(f"  AST: mean={c_ast.mean():.3f}  std={c_ast.std():.3f}")
    print(f"  ML : mean={c_ml.mean():.3f}  std={c_ml.std():.3f}")

    if args.mode == "weighted":
        weights = optimise_weights(c_dl, c_ast, c_ml, labels)
        fused = weights["dl"] * c_dl + weights["ast"] * c_ast + weights["ml"] * c_ml
        save_obj = {"mode": "weighted", "weights": weights}
        print(f"[Fusion Train] Optimised weights: {weights}")

    else:  # stacked
        X = np.stack([c_dl, c_ast, c_ml], axis=1)
        meta_model = LogisticRegression()
        meta_model.fit(X, labels)
        fused = meta_model.predict_proba(X)[:, 1]
        save_obj = {"mode": "stacked", "meta_model": meta_model}
        print(f"[Fusion Train] Stacked model coefficients: {meta_model.coef_}, "
              f"intercept: {meta_model.intercept_}")

    auc = roc_auc_score(labels, fused)
    acc = accuracy_score(labels, (fused > 0.5).astype(int))
    print(f"\n[Fusion Train] Fused score on training data: AUC={auc:.4f}  Acc={acc:.4f}")
    print(f"[Fusion Train] NOTE: this AUC is on the TRAINING set used to fit the\n"
          f"fusion weights — re-evaluate on a held-out multimodal test set before\n"
          f"trusting this number for deployment decisions.")

    with open(config.FUSION_WEIGHTS_PATH, "wb") as f:
        pickle.dump(save_obj, f)
    print(f"[Fusion Train] Saved -> {config.FUSION_WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
