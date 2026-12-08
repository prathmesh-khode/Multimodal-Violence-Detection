r"""
scen_metrics.py -- per-scenario metrics (Table VII) from per_clip.csv + scen_tags.csv. No retraining.

  python scen_metrics.py --per-clip "xd_eval\xd_run2\per_clip.csv" --tags scen_tags.csv

* Thresholds are fixed ONCE on all clips (Youden) and never re-tuned per scenario. Because the subsets are
  drawn from the same clips, the numbers are slightly optimistic -- state this in the paper.
* Baselines use the time-averaged model scores (mean_dl / mean_ast / mean_ml): the per-clip MAX saturates
  (ML max takes ~8 distinct values, AST max ~0.9987 on most clips) and is not a usable score.
* 'Fused' uses the sustained fused score (what the alert rule acts on).
* Intervals: Wilson 95% for accuracy / recall / false-alarm rate, bootstrap 95% for F1 and AUC.
* A subset is skipped (and the reason printed) unless it has >= --min-per-class clips of each class.
"""
import argparse, csv
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

SYS = {"ML": "mean_ml", "DL Video": "mean_dl", "AST": "mean_ast", "Fused": "sustained"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0, c - h), 100 * min(1, c + h))


def metrics(y, sc, th):
    p = (sc >= th).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    tn = int(((p == 0) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    sd = lambda a, b: 100 * a / b if b else np.nan
    pr, rc = sd(tp, tp + fp), sd(tp, tp + fn)
    f1 = 2 * pr * rc / (pr + rc) if not (np.isnan(pr) or np.isnan(rc)) and pr + rc else np.nan
    return {"acc": sd(tp + tn, len(y)), "pr": pr, "rc": rc, "f1": f1, "far": sd(fp, fp + tn),
            "auc": roc_auc_score(y, sc) if len(set(y)) == 2 else np.nan,
            "ci_acc": wilson(tp + tn, len(y)), "ci_rc": wilson(tp, tp + fn), "ci_far": wilson(fp, fp + tn)}


def boot(y, sc, th, n=1000, seed=0):
    rng = np.random.default_rng(seed); f1s, aucs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        m = metrics(y[i], sc[i], th); f1s.append(m["f1"]); aucs.append(m["auc"])
    q = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5])) if v else (np.nan, np.nan)
    return q(f1s), q(aucs)


def fmt(v, d=1):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", required=True)
    ap.add_argument("--tags", required=True)
    ap.add_argument("--min-per-class", type=int, default=5)
    ap.add_argument("--out", default="scen_table.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.per_clip); t = pd.read_csv(a.tags)
    d = d.merge(t[["clip", "blur", "compressed", "noisy", "occlusion"]], on="clip", how="left")
    y_all = d.label.values
    TH = {}
    for k, c in SYS.items():
        f, tp, th = roc_curve(y_all, d[c].values); TH[k] = th[(tp - f).argmax()]
    print(f"% thresholds fixed on all {len(d)} clips (Youden): " + ", ".join(f"{k} {v:.3f}" for k, v in TH.items()))
    SCEN = {"All clips": d.index == d.index,
            "Blur (lowest-sharpness quartile)": d.blur == 1,
            "Heavy compression (lowest-bitrate quartile)": d.compressed == 1,
            "Background noise (highest noise-floor quartile)": d.noisy == 1}
    if d.occlusion.notna().any():
        SCEN["Occlusion (manual)"] = d.occlusion.fillna(0).astype(float) == 1
    out = []
    for name, mask in SCEN.items():
        sub = d[mask]; nv, nn = int((sub.label == 1).sum()), int((sub.label == 0).sum())
        if min(nv, nn) < a.min_per_class:
            print(f"% {name}: skipped ({nv}V/{nn}N, need >= {a.min_per_class} of each class)"); continue
        y = sub.label.values
        for i, (k, c) in enumerate(SYS.items()):
            sc = sub[c].values; m = metrics(y, sc, TH[k]); cf, ca = boot(y, sc, TH[k])
            lead = f"\\multirow{{4}}{{*}}{{{name} ({nv}V/{nn}N)}}" if i == 0 else ""
            b = (lambda s: f"\\textbf{{{s}}}") if k == "Fused" else (lambda s: s)
            print(f"{lead} & {b(k)} & {fmt(m['acc'])} & {fmt(m['pr'])} & {fmt(m['rc'])} & {fmt(m['f1'])} & {fmt(m['auc'], 3)} & {fmt(m['far'])} \\\\")
            out.append({"scenario": name, "V": nv, "N": nn, "system": k, **{x: m[x] for x in ("acc", "pr", "rc", "f1", "auc", "far")},
                        "acc_lo": m["ci_acc"][0], "acc_hi": m["ci_acc"][1], "rc_lo": m["ci_rc"][0], "rc_hi": m["ci_rc"][1],
                        "far_lo": m["ci_far"][0], "far_hi": m["ci_far"][1], "f1_lo": 100 * cf[0], "f1_hi": 100 * cf[1],
                        "auc_lo": ca[0], "auc_hi": ca[1]})
        print("\\midrule")
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(f"% intervals and counts saved to {a.out}")


if __name__ == "__main__":
    main()