"""
fusion/fusion_engine.py — Combines calibrated scores from DL, AST, ML
models into a single fused violence probability.

Two fusion modes:
  1. "weighted"  — weighted average of calibrated scores. Weights come from
                   config.DEFAULT_FUSION_WEIGHTS or a trained file.
  2. "stacked"   — logistic-regression meta-model on
                   [calibrated_dl, calibrated_ast, calibrated_ml].

IMPORTANT: every raw score MUST pass through its calibrator BEFORE fusion.

Change vs. the original: added fuse_available(), used by the live
orchestrator. It fuses only the models that currently have a FRESH score,
so a model whose input has ended (e.g. audio track over) or that has
stalled is left out instead of being fused with a stale/constant value.
The original fuse() / calibrate_scores() are unchanged (still used by the
calibration and weight-training scripts).
"""

import os
import pickle
import numpy as np

import config
from calibration.calibrator_utils import load_calibrator, apply_calibrator

MODEL_NAMES = ("dl", "ast", "ml")


class FusionEngine:
    def __init__(self):
        self.calibrators = {
            "dl":  load_calibrator(config.CALIBRATOR_PATHS["dl"]),
            "ast": load_calibrator(config.CALIBRATOR_PATHS["ast"]),
            "ml":  load_calibrator(config.CALIBRATOR_PATHS["ml"]),
        }

        self.mode = "weighted"
        self.weights = dict(config.DEFAULT_FUSION_WEIGHTS)
        self.meta_model = None

        if os.path.exists(config.FUSION_WEIGHTS_PATH):
            with open(config.FUSION_WEIGHTS_PATH, "rb") as f:
                saved = pickle.load(f)
            self.mode = saved["mode"]
            if self.mode == "weighted":
                self.weights = saved["weights"]
            elif self.mode == "stacked":
                self.meta_model = saved["meta_model"]
            print(f"[FusionEngine] Loaded trained fusion config: mode={self.mode}")
        else:
            print(f"[FusionEngine] No trained fusion weights found — "
                  f"using DEFAULT_FUSION_WEIGHTS from config.py: {self.weights}")

    def calibrate_scores(self, raw_dl, raw_ast, raw_ml):
        """Returns (calib_dl, calib_ast, calib_ml) on a common probability scale."""
        c_dl  = apply_calibrator(self.calibrators["dl"],  raw_dl)
        c_ast = apply_calibrator(self.calibrators["ast"], raw_ast)
        c_ml  = apply_calibrator(self.calibrators["ml"],  raw_ml)
        return float(c_dl), float(c_ast), float(c_ml)

    def fuse(self, raw_dl, raw_ast, raw_ml, return_components=False):
        """All three raw scores required. Returns fused probability in [0,1]."""
        c_dl, c_ast, c_ml = self.calibrate_scores(raw_dl, raw_ast, raw_ml)

        if self.mode == "weighted":
            fused = (self.weights["dl"]  * c_dl
                   + self.weights["ast"] * c_ast
                   + self.weights["ml"]  * c_ml)
        elif self.mode == "stacked":
            X = np.array([[c_dl, c_ast, c_ml]])
            fused = self.meta_model.predict_proba(X)[0, 1]
        else:
            raise ValueError(f"Unknown fusion mode: {self.mode}")

        fused = float(np.clip(fused, 0.0, 1.0))
        if return_components:
            return fused, {"dl": c_dl, "ast": c_ast, "ml": c_ml}
        return fused

    def fuse_available(self, raw_scores):
        """
        Fuse only the models present in `raw_scores` ({name: raw_score}).

        Returns (fused, calibrated, weights_used) or None when no available
        model carries a positive weight (nothing meaningful to fuse).
          calibrated   : {name: calibrated score} for every model supplied
          weights_used : {name: normalised weight} for models in the fused
                         score (models with weight 0 are shown, not used)

        Stacked mode needs all three models; if one is missing it falls back
        to the weighted rule with renormalised weights.
        """
        calibrated = {n: float(apply_calibrator(self.calibrators[n], raw_scores[n]))
                      for n in MODEL_NAMES if n in raw_scores}
        if not calibrated:
            return None

        if self.mode == "stacked" and self.meta_model is not None and len(calibrated) == 3:
            X = np.array([[calibrated["dl"], calibrated["ast"], calibrated["ml"]]])
            fused = float(self.meta_model.predict_proba(X)[0, 1])
            return float(np.clip(fused, 0.0, 1.0)), calibrated, {"stacked": 1.0}

        positive = {n: float(self.weights.get(n, 0.0)) for n in calibrated
                    if float(self.weights.get(n, 0.0)) > 0.0}
        total = sum(positive.values())
        if total <= 0.0:
            return None
        weights_used = {n: w / total for n, w in positive.items()}
        fused = sum(weights_used[n] * calibrated[n] for n in weights_used)
        return float(np.clip(fused, 0.0, 1.0)), calibrated, weights_used


class EMASmoother:
    """Shared smoother for the fused score stream."""
    def __init__(self, alpha=None):
        self.alpha = alpha or config.EMA_ALPHA
        self.state = None

    def update(self, value):
        self.state = value if self.state is None else \
            self.alpha * value + (1 - self.alpha) * self.state
        return self.state

    def reset(self):
        self.state = None
