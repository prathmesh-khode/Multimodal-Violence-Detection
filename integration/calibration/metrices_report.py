# fusion/calibration/generate_metrics_report.py
"""
Generates the three standard calibration-evaluation deliverables for the
three violence-detection models (DL/R3D-18, ML/hybrid XGBoost, AST audio):

  1. Distribution plots of RAW violence scores on validation data, split by
     violent / non-violent ground truth, one subplot per model.
  2. Reliability diagrams (calibration curves) for each model, BEFORE vs.
     AFTER calibration, with the dashed y=x diagonal marking perfect
     calibration.
  3. A Brier score + Expected Calibration Error (ECE) table, before and
     after calibration, for all three models — printed and saved as CSV.

Reads the SAME files calibration/collect_raw_scores.py and
calibration/fit_calibrators.py already produce:
  logs/raw_scores_{r3d,hybrid,ast}.csv   (clip_id, label, p_{col}_raw)
  calibration/calibrators/{audio,hybrid,r3d}_calibrator.pkl

Does NOT re-run any model or refit any calibrator — this is a reporting
script only, so its numbers are exactly consistent with whatever
fit_calibrators.py already produced.

Usage:
    python generate_metrics_report.py
    python generate_metrics_report.py --n-bins 15 --out-dir report_figures
"""

import sys
import os
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss

sys.path.insert(0, "..")
import config

MODEL_SPECS = [
    # (internal name, display name, raw-score csv, raw-score column, calibrator file stem)
    ("r3d",    "DL (R3D-18)",    config.RAW_SCORES_R3D_CSV,    "p_r3d_raw",    "r3d"),
    ("hybrid", "ML (Hybrid/XGB)", config.RAW_SCORES_HYBRID_CSV, "p_hybrid_raw", "hybrid"),
    ("audio",  "AST (Audio)",     config.RAW_SCORES_AST_CSV,    "p_audio_raw",  "audio"),
]


# ─────────────────────────── data loading ───────────────────────────

def load_model_data(raw_csv, raw_col, calibrator_stem):
    """Returns (raw_scores, labels, calibrated_scores, calibrator_method) or
    None if the file/calibrator is missing (so the report can still be
    built for the other models instead of crashing)."""
    if not os.path.exists(raw_csv):
        print(f"  SKIP: {raw_csv} not found. Run collect_raw_scores.py first.")
        return None

    df = pd.read_csv(raw_csv).dropna(subset=[raw_col, "label"])
    if len(df) == 0:
        print(f"  SKIP: {raw_csv} has no usable rows (all {raw_col} were NaN).")
        return None

    raw = df[raw_col].values.astype(float)
    labels = df["label"].values.astype(int)

    cal_path = os.path.join(config.CALIBRATORS_DIR, f"{calibrator_stem}_calibrator.pkl")
    if not os.path.exists(cal_path):
        print(f"  SKIP calibrated side for this model: {cal_path} not found. "
              f"Run fit_calibrators.py first. Raw-only plots will still be produced.")
        return raw, labels, None, None

    saved = joblib.load(cal_path)
    method, cal = saved["method"], saved["calibrator"]
    if method == "platt":
        calibrated = cal.predict_proba(raw.reshape(-1, 1))[:, 1]
    else:
        calibrated = cal.predict(raw)

    return raw, labels, calibrated, method


# ─────────────────────────── metric: ECE ───────────────────────────

def expected_calibration_error(scores, labels, n_bins=10):
    """
    Standard equal-width-bin ECE: partitions [0,1] into n_bins, and for
    each bin with at least one sample, accumulates
        (bin_count / N) * |mean_predicted_prob - mean_true_frequency|
    This matches the binning sklearn's calibration_curve (strategy='uniform')
    uses, so the ECE number printed is consistent with the reliability
    diagram's plotted points, not computed on a different binning.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(scores, bin_edges[1:-1], right=True), 0, n_bins - 1)

    ece = 0.0
    n = len(scores)
    for b in range(n_bins):
        mask = bin_idx == b
        count = mask.sum()
        if count == 0:
            continue
        bin_confidence = scores[mask].mean()
        bin_accuracy = labels[mask].mean()
        ece += (count / n) * abs(bin_confidence - bin_accuracy)
    return float(ece)


def reliability_points(scores, labels, n_bins=10):
    """Equal-width bins -> (mean_predicted, mean_observed, bin_count) per
    non-empty bin, for plotting. Same binning as expected_calibration_error."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(scores, bin_edges[1:-1], right=True), 0, n_bins - 1)

    mean_pred, mean_obs, counts = [], [], []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        mean_pred.append(scores[mask].mean())
        mean_obs.append(labels[mask].mean())
        counts.append(int(mask.sum()))
    return np.array(mean_pred), np.array(mean_obs), np.array(counts)


# ─────────────────────────── deliverable 1 ───────────────────────────

def plot_score_distributions(model_data, out_path):
    """One row of histograms, one subplot per model, violent vs
    non-violent raw score distributions overlaid."""
    n = len(model_data)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.2), squeeze=False)
    axes = axes[0]

    for ax, (name, display_name, raw, labels, *_rest) in zip(axes, model_data):
        violent = raw[labels == 1]
        non_violent = raw[labels == 0]

        bins = np.linspace(0, 1, 31)
        ax.hist(non_violent, bins=bins, alpha=0.55, label=f"Non-violent (n={len(non_violent)})",
               color="#4C72B0", density=True)
        ax.hist(violent, bins=bins, alpha=0.55, label=f"Violent (n={len(violent)})",
               color="#C44E52", density=True)
        ax.set_title(display_name)
        ax.set_xlabel("Raw violence score")
        ax.set_ylabel("Density")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("Distribution of raw violence scores on validation data, by class", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────── deliverable 2 ───────────────────────────

def plot_reliability_diagrams(model_data, out_path, n_bins=10):
    """One row per model, two panels each (before / after calibration),
    reliability curve + dashed y=x diagonal + bin-count bars underneath."""
    rows = [d for d in model_data if d[4] is not None]   # only models with a calibrated side
    skipped = [d[1] for d in model_data if d[4] is None]
    if skipped:
        print(f"  NOTE: no calibrator found for: {', '.join(skipped)} — "
              f"their 'after' panel is omitted from this figure.")
    if not rows:
        print("  SKIP: no model has a calibrator yet; nothing to plot for deliverable 2.")
        return

    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 4.3 * len(rows)), squeeze=False)

    for row_i, (name, display_name, raw, labels, calibrated, method) in enumerate(rows):
        for col_i, (scores, title) in enumerate([(raw, "Before calibration"),
                                                  (calibrated, f"After calibration ({method})")]):
            ax = axes[row_i][col_i]
            mean_pred, mean_obs, counts = reliability_points(scores, labels, n_bins=n_bins)

            ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Perfect calibration")
            ax.plot(mean_pred, mean_obs, "o-", color="#C44E52", markersize=5,
                   label=f"{display_name}")

            ece = expected_calibration_error(scores, labels, n_bins=n_bins)
            ax.annotate(f"ECE = {ece:.4f}", xy=(0.03, 0.93), xycoords="axes fraction",
                       fontsize=9, va="top")

            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Observed frequency of violence")
            ax.set_title(f"{display_name} — {title}")
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(alpha=0.25)
            ax.set_aspect("equal")

    fig.suptitle("Reliability diagrams: before vs. after calibration "
                f"(dashed diagonal = perfect calibration, {n_bins} equal-width bins)", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────── deliverable 3 ───────────────────────────

def build_metrics_table(model_data, n_bins=10):
    rows = []
    for name, display_name, raw, labels, calibrated, method in model_data:
        row = {
            "model": display_name,
            "n_samples": len(raw),
            "n_violent": int(labels.sum()),
            "n_non_violent": int((labels == 0).sum()),
            "brier_before": brier_score_loss(labels, raw),
            "ece_before": expected_calibration_error(raw, labels, n_bins=n_bins),
        }
        if calibrated is not None:
            row["calibration_method"] = method
            row["brier_after"] = brier_score_loss(labels, calibrated)
            row["ece_after"] = expected_calibration_error(calibrated, labels, n_bins=n_bins)
            row["brier_improvement"] = row["brier_before"] - row["brier_after"]
            row["ece_improvement"] = row["ece_before"] - row["ece_after"]
        else:
            row["calibration_method"] = "N/A (no calibrator found)"
            row["brier_after"] = None
            row["ece_after"] = None
            row["brier_improvement"] = None
            row["ece_improvement"] = None
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────── main ───────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bins", type=int, default=10,
                        help="number of equal-width bins for reliability diagrams and ECE")
    parser.add_argument("--out-dir", default="report_figures",
                        help="directory to write figures and the metrics CSV into")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading raw scores + calibrators for each model...")
    model_data = []
    for name, display_name, raw_csv, raw_col, cal_stem in MODEL_SPECS:
        print(f"[{display_name}]")
        result = load_model_data(raw_csv, raw_col, cal_stem)
        if result is None:
            continue
        raw, labels, calibrated, method = result
        model_data.append((name, display_name, raw, labels, calibrated, method))
        n_v, n_nv = int(labels.sum()), int((labels == 0).sum())
        print(f"  Loaded {len(raw)} samples (violent={n_v}, non_violent={n_nv})"
              f"{', calibrated' if calibrated is not None else ', NO calibrator found'}")

    if not model_data:
        print("\nNo model data could be loaded. Run collect_raw_scores.py "
              "(and fit_calibrators.py) first.")
        return

    print("\n--- Deliverable 1: raw score distributions ---")
    plot_score_distributions(model_data, os.path.join(args.out_dir, "score_distributions.png"))

    print("\n--- Deliverable 2: reliability diagrams ---")
    plot_reliability_diagrams(model_data, os.path.join(args.out_dir, "reliability_diagrams.png"),
                              n_bins=args.n_bins)

    print("\n--- Deliverable 3: Brier score + ECE table ---")
    table = build_metrics_table(model_data, n_bins=args.n_bins)
    csv_path = os.path.join(args.out_dir, "brier_ece_table.csv")
    table.to_csv(csv_path, index=False)
    print(table.to_string(index=False,
                          float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)))
    print(f"\n  Saved: {csv_path}")

    print(f"\nAll outputs written to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()