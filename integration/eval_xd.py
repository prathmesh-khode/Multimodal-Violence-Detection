r"""
eval_xd.py -- evaluate the full integration system (DL + AST + ML, live mode) on
two labelled folders of clips (e.g. XD-Violence: one folder of violent clips, one
of non-violent) and report clip-level metrics.

  # 1) check how long the run will take (no models are run)
  python eval_xd.py --violent "D:\xd\violent" --nonviolent "D:\xd\nonviolent" --scan-only
  # 2) run everything (resumable: clips already done are skipped)
  python eval_xd.py --violent "D:\xd\violent" --nonviolent "D:\xd\nonviolent" --name xd
  # 3) re-score the saved per-clip CSVs with other settings (no models re-run)
  python eval_xd.py --violent ... --nonviolent ... --name xd --reanalyse --min-danger-s 1.5

Run from the integration root with ML_PROJECT_PATH set in the window.
Each clip is run in its own process:  python -m pipeline.orchestrator --source <clip>
--fusion-mode live --live-csv <csv>  (real-time playback, clean state per clip).

DEFINITIONS (clip level; folder = ground truth)
  predicted positive  = the clip raised at least one ALERT: state DANGER lasting
                        >= --min-danger-s seconds (then an 8 s cooldown), after
                        the first --skip-start seconds.
  ROC-AUC             = from a per-clip "sustained score": the highest smoothed
                        fused score that was held for >= --min-danger-s seconds
                        (with 0 s this is simply the clip's max smoothed score).
  false alarm rate    = FP / (FP + TN) over non-violent clips; also alerts per
                        non-violent clip and per hour of non-violent footage.
Outputs (in <out>\<name>\): per_clip.csv, report.txt, metrics.json, roc.png
"""
import argparse, csv, glob, json, math, os, random, statistics, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import config
except Exception:
    config = None
COOLDOWN = float(getattr(config, "ALERT_COOLDOWN_S", 8))


# ───────────────────────────── helpers ─────────────────────────────
def clip_seconds(path):
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return n / fps if fps and fps > 0 and n > 0 else None
    except Exception:
        return None


def list_clips(folder, patterns):
    out = []
    for p in patterns.split(","):
        out += glob.glob(os.path.join(folder, p.strip()))
    return sorted(set(out))


def fnum(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "", "nan") else None


def alerts_from_rows(rows, min_danger, skip_start):
    """Same rule as AlertLogger: DANGER for >= min_danger s, then cooldown."""
    alerts, last, since = [], -1e9, None
    for r in rows:
        t = fnum(r, "emitted_at_s")
        if t < skip_start:
            since = None
            continue
        if r["state"] == "DANGER":
            since = t if since is None else since
            if t - since >= min_danger and t - last > COOLDOWN:
                alerts.append(t); last = t
        else:
            since = None
    return alerts


def sustained_score(ts, ss, T):
    """Highest value v such that smoothed >= v for a continuous stretch of >= T seconds."""
    if len(ss) == 0:
        return 0.0
    if T <= 0:
        return float(max(ss))
    best, lo = None, 0
    for i in range(len(ts)):
        while ts[i] - ts[lo] > T:
            lo += 1
        if ts[i] - ts[0] >= T - 1e-9:                      # window fully inside the clip
            m = min(ss[lo:i + 1])
            best = m if best is None else max(best, m)
    return float(best if best is not None else min(ss))   # clip shorter than T: be conservative


def analyse_csv(path, min_danger, skip_start):
    rows = list(csv.DictReader(open(path, newline="")))
    rows = [r for r in rows if fnum(r, "emitted_at_s") is not None]
    if not rows:
        return None
    use = [r for r in rows if fnum(r, "emitted_at_s") >= skip_start] or rows
    ts = [fnum(r, "emitted_at_s") for r in use]
    ss = [fnum(r, "smoothed") for r in use]
    al = alerts_from_rows(rows, min_danger, skip_start)
    mx = lambda k: max([fnum(r, k) or 0.0 for r in use])
    def mean(k):
        v = [fnum(r, k) for r in use if fnum(r, k) is not None]
        return sum(v) / len(v) if v else 0.0
    thr_hi = float(getattr(config, "FUSION_THRESHOLD", 0.55))
    return {"events": len(rows), "max_smoothed": max(ss), "sustained": sustained_score(ts, ss, min_danger),
            "alerts": len(al), "first_alert_s": al[0] if al else None,
            "mean_smoothed": mean("smoothed"), "mean_dl": mean("dl_score"), "mean_ast": mean("ast_score"),
            "mean_ml": mean("ml_score"),
            "frac_high": sum(1 for x in ss if x >= thr_hi) / len(ss),
            "max_dl": mx("dl_score"), "max_ast": mx("ast_score"), "max_ml": mx("ml_score"),
            "ml_present_pct": 100.0 * sum(fnum(r, "ml_score") is not None for r in rows) / len(rows),
            "ast_present_pct": 100.0 * sum(fnum(r, "ast_score") is not None for r in rows) / len(rows),
            "span_s": max(ts) - min(ts)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def confusion(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return tp, fp, tn, fn


def prf(tp, fp, tn, fn):
    sd = lambda a, b: a / b if b else float("nan")
    prec, rec = sd(tp, tp + fp), sd(tp, tp + fn)
    f1 = sd(2 * prec * rec, prec + rec) if not (math.isnan(prec) or math.isnan(rec)) else float("nan")
    return {"accuracy": sd(tp + tn, tp + fp + tn + fn), "precision": prec, "recall": rec,
            "specificity": sd(tn, tn + fp), "f1": f1, "false_alarm_rate": sd(fp, fp + tn),
            "miss_rate": sd(fn, fn + tp),
            "balanced_accuracy": (sd(tp, tp + fn) + sd(tn, tn + fp)) / 2 if (tp + fn) and (tn + fp) else float("nan")}


def auc_safe(y, score):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, score)) if len(set(y.tolist())) == 2 else float("nan")


def boot_ci(y, score, pred, n=1000, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y); score = np.asarray(score); pred = np.asarray(pred)
    aucs, f1s, accs = [], [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        aucs.append(auc_safe(yy, score[idx]))
        m = prf(*confusion(yy, pred[idx])); f1s.append(m["f1"]); accs.append(m["accuracy"])
    q = lambda v: tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5])) if v else (float("nan"),) * 2
    return {"auc": q(aucs), "f1": q(f1s), "accuracy": q(accs)}


# ───────────────────────────── main ─────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--violent", required=True)
    ap.add_argument("--nonviolent", required=True)
    ap.add_argument("--glob", default="*.mp4,*.avi,*.mkv,*.mov,*.webm", help="comma-separated patterns")
    ap.add_argument("--name", default="xd")
    ap.add_argument("--out", default=os.path.join(HERE, "xd_eval"))
    ap.add_argument("--max-clips", type=int, default=0, help="per class; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-danger-s", type=float, default=None,
                    help="seconds DANGER must persist before an ALERT (default: config.ALERT_MIN_DANGER_S or 0)")
    ap.add_argument("--skip-start", type=float, default=0.0, help="ignore the first N seconds of each clip (cold start)")
    ap.add_argument("--trim-seconds", type=float, default=0.0,
                    help="run only the first N seconds of each clip (needs ffmpeg); 0 = whole clip")
    ap.add_argument("--scan-only", action="store_true", help="only measure clip lengths and estimate the run time")
    ap.add_argument("--reanalyse", action="store_true", help="do not run clips; re-score saved CSVs")
    ap.add_argument("--extra", default="", help='extra orchestrator args, e.g. "--align-skew 0.5"')
    ap.add_argument("--overhead-s", type=float, default=15.0, help="per-clip start-up estimate used by --scan-only")
    a = ap.parse_args()

    min_danger = a.min_danger_s if a.min_danger_s is not None else float(getattr(config, "ALERT_MIN_DANGER_S", 0.0))
    base = os.path.join(a.out, a.name)
    dirs = {1: os.path.join(base, "violent"), 0: os.path.join(base, "nonviolent")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    clips = []   # (label, path)
    for label, folder in ((1, a.violent), (0, a.nonviolent)):
        lst = list_clips(folder, a.glob)
        if not lst:
            sys.exit(f"No clips matching '{a.glob}' in {folder}")
        random.Random(a.seed).shuffle(lst)
        if a.max_clips:
            lst = lst[: a.max_clips]
        clips += [(label, p) for p in lst]
    clips.sort(key=lambda x: (x[0], x[1]))
    print(f"{sum(1 for l, _ in clips if l == 1)} violent + {sum(1 for l, _ in clips if l == 0)} non-violent clips")

    # ── scan ──
    durs = {}
    if a.scan_only or not a.reanalyse:
        print("measuring clip lengths ...")
        for _, p in clips:
            durs[p] = clip_seconds(p)
        known = [d for d in durs.values() if d]
        if known:
            run_s = a.trim_seconds if a.trim_seconds else None
            tot = sum(min(d, run_s) if run_s else d for d in known)
            est = tot + a.overhead_s * len(known) + 3 * len(known)
            print(f"clip length: min {min(known):.1f}s  median {statistics.median(known):.1f}s  max {max(known):.1f}s;"
                  f" total {sum(known) / 3600:.2f} h")
            print(f"estimated run time (real-time playback + ~{a.overhead_s:.0f}s model loading per clip): {est / 3600:.1f} h")
        if a.scan_only:
            return

    # ── run ──
    if not a.reanalyse:
        if not os.environ.get("ML_PROJECT_PATH"):
            sys.exit("ML_PROJECT_PATH is not set in this window (see the setup steps) -- stopping before a long run.")
        t_start = time.time(); done = 0
        todo = [(l, p) for l, p in clips if not os.path.exists(os.path.join(dirs[l], os.path.splitext(os.path.basename(p))[0] + ".csv"))]
        print(f"{len(clips) - len(todo)} already done (resume), {len(todo)} to run\n")
        for i, (label, path) in enumerate(todo, 1):
            name = os.path.splitext(os.path.basename(path))[0]
            csv_path = os.path.join(dirs[label], name + ".csv"); log_path = os.path.join(dirs[label], name + ".log")
            src, tmp = path, None
            if a.trim_seconds and (durs.get(path) or 1e9) > a.trim_seconds:
                tmp = os.path.join(base, "_trim_" + os.path.basename(path))
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-t", str(a.trim_seconds), "-c", "copy", tmp])
                if os.path.exists(tmp):
                    src = tmp
            dur = min(durs.get(path) or 120, a.trim_seconds) if a.trim_seconds else (durs.get(path) or 120)
            cmd = [sys.executable, "-m", "pipeline.orchestrator", "--source", src, "--fusion-mode", "live",
                   "--live-csv", csv_path] + a.extra.split()
            try:
                with open(log_path, "w", encoding="utf-8", errors="replace") as lg:
                    subprocess.run(cmd, cwd=HERE, stdout=lg, stderr=subprocess.STDOUT, timeout=dur + 240)
            except subprocess.TimeoutExpired:
                print(f"  {name}: TIMEOUT")
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
            done += 1
            el = time.time() - t_start
            eta = el / done * (len(todo) - done)
            ok = os.path.exists(csv_path)
            print(f"[{i}/{len(todo)}] {'V ' if label else 'NV'} {name:<28} {'ok' if ok else 'NO OUTPUT'}   "
                  f"elapsed {el / 60:.0f} min, ETA {eta / 60:.0f} min", flush=True)

    # ── analyse ──
    rows_out, failed = [], []
    for label, path in clips:
        name = os.path.splitext(os.path.basename(path))[0]
        csv_path = os.path.join(dirs[label], name + ".csv")
        res = analyse_csv(csv_path, min_danger, a.skip_start) if os.path.exists(csv_path) else None
        if res is None:
            failed.append(name); continue
        res.update({"clip": name, "label": label, "duration_s": durs.get(path) or res["span_s"]})
        rows_out.append(res)
    if not rows_out:
        sys.exit("No usable results.")

    y = [r["label"] for r in rows_out]
    pred = [1 if r["alerts"] > 0 else 0 for r in rows_out]
    score = [r["sustained"] for r in rows_out]
    nv = [r for r in rows_out if r["label"] == 0]
    tp, fp, tn, fn = confusion(y, pred)
    m = prf(tp, fp, tn, fn)
    ci = boot_ci(y, score, pred)
    rec_ci, far_ci, acc_ci = wilson(tp, tp + fn), wilson(fp, fp + tn), wilson(tp + tn, len(y))
    nv_hours = sum(r["duration_s"] for r in nv) / 3600
    nv_alerts = sum(r["alerts"] for r in nv)
    metrics = {"n_violent": tp + fn, "n_nonviolent": fp + tn, "failed_clips": len(failed),
               "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}, **m,
               "roc_auc_sustained": auc_safe(y, score),
               "roc_auc_max_smoothed": auc_safe(y, [r["max_smoothed"] for r in rows_out]),
               "roc_auc_dl": auc_safe(y, [r["max_dl"] for r in rows_out]),
               "roc_auc_ast": auc_safe(y, [r["max_ast"] for r in rows_out]),
               "roc_auc_ml": auc_safe(y, [r["max_ml"] for r in rows_out]),
               "roc_auc_mean_fused": auc_safe(y, [r["mean_smoothed"] for r in rows_out]),
               "roc_auc_frac_high": auc_safe(y, [r["frac_high"] for r in rows_out]),
               "roc_auc_mean_dl": auc_safe(y, [r["mean_dl"] for r in rows_out]),
               "roc_auc_mean_ast": auc_safe(y, [r["mean_ast"] for r in rows_out]),
               "roc_auc_mean_ml": auc_safe(y, [r["mean_ml"] for r in rows_out]),
               "alerts_per_nonviolent_clip": nv_alerts / len(nv) if nv else float("nan"),
               "alerts_per_hour_nonviolent": nv_alerts / nv_hours if nv_hours > 0 else float("nan"),
               "nonviolent_hours": nv_hours,
               "ci95": {"auc": ci["auc"], "f1": ci["f1"], "accuracy": acc_ci, "recall": rec_ci, "false_alarm_rate": far_ci},
               "settings": {"min_danger_s": min_danger, "skip_start_s": a.skip_start, "cooldown_s": COOLDOWN,
                            "fusion_weights": getattr(config, "DEFAULT_FUSION_WEIGHTS", None),
                            "fusion_threshold": getattr(config, "FUSION_THRESHOLD", None),
                            "ema_alpha": getattr(config, "EMA_ALPHA", None),
                            "live_align_skew_s": getattr(config, "LIVE_ALIGN_SKEW_S", 0.0)}}

    # threshold sweep on the sustained score
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, score)
    best_j = int(np.argmax(tpr - fpr))
    f1s = []
    for t in thr:
        mm = prf(*confusion(y, [1 if s >= t else 0 for s in score])); f1s.append(mm["f1"])
    best_f = int(np.nanargmax(f1s))
    def recall_at(max_fpr):
        ok = [i for i in range(len(fpr)) if fpr[i] <= max_fpr]
        return (float(tpr[ok[-1]]), float(thr[ok[-1]])) if ok else (float("nan"), float("nan"))
    sweep = []
    for T in (0.0, 0.5, 1.0, 1.5, 2.0):
        p2 = [1 if alerts_from_rows(list(csv.DictReader(open(os.path.join(dirs[r["label"]], r["clip"] + ".csv"), newline=""))), T, a.skip_start) else 0
              for r in rows_out]
        mm = prf(*confusion(y, p2)); mm["T"] = T; sweep.append(mm)

    pct = lambda v: "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f}%"
    L = []
    L.append("=" * 72)
    L.append(f"EVALUATION  ({a.name})   violent {tp + fn}, non-violent {fp + tn}"
             + (f", {len(failed)} clips produced no output (excluded)" if failed else ""))
    L.append(f"ALERT rule: DANGER >= {min_danger:.1f}s (cooldown {COOLDOWN:.0f}s), first {a.skip_start:.0f}s ignored")
    L.append("=" * 72)
    L.append(f"Confusion matrix      TP {tp}   FN {fn}   |   FP {fp}   TN {tn}")
    L.append(f"Accuracy              {pct(m['accuracy'])}   (95% CI {pct(acc_ci[0])} - {pct(acc_ci[1])})")
    L.append(f"Precision             {pct(m['precision'])}")
    L.append(f"Recall (sensitivity)  {pct(m['recall'])}   (95% CI {pct(rec_ci[0])} - {pct(rec_ci[1])})")
    L.append(f"F1-score              {pct(m['f1'])}   (95% CI {pct(ci['f1'][0])} - {pct(ci['f1'][1])})")
    L.append(f"Specificity           {pct(m['specificity'])}")
    L.append(f"False alarm rate      {pct(m['false_alarm_rate'])}   (FP / non-violent clips; 95% CI {pct(far_ci[0])} - {pct(far_ci[1])})")
    L.append(f"Miss rate             {pct(m['miss_rate'])}      Balanced accuracy {pct(m['balanced_accuracy'])}")
    L.append(f"ROC-AUC (fused)       {metrics['roc_auc_sustained']:.3f}   (95% CI {ci['auc'][0]:.3f} - {ci['auc'][1]:.3f})"
             f"   [max-smoothed score: {metrics['roc_auc_max_smoothed']:.3f}]")
    L.append(f"ROC-AUC per model     DL {metrics['roc_auc_dl']:.3f}   AST {metrics['roc_auc_ast']:.3f}   ML {metrics['roc_auc_ml']:.3f}"
             "   (clip max of each model's calibrated score)")
    L.append("  (clip MAX scores saturate on long clips -- one spike gives ~1.0 -- so also look at the time-averaged ones:)")
    L.append(f"ROC-AUC, mean score   fused {metrics['roc_auc_mean_fused']:.3f}   DL {metrics['roc_auc_mean_dl']:.3f}   "
             f"AST {metrics['roc_auc_mean_ast']:.3f}   ML {metrics['roc_auc_mean_ml']:.3f}   "
             f"[fraction of time fused >= threshold: {metrics['roc_auc_frac_high']:.3f}]")
    L.append(f"False alarms          {nv_alerts} alerts on non-violent footage = {metrics['alerts_per_nonviolent_clip']:.2f} per clip"
             + (f", {metrics['alerts_per_hour_nonviolent']:.1f} per hour ({nv_hours:.2f} h)" if nv_hours >= 0.1 else
                f" ({nv_hours * 60:.0f} min of footage: too little for a per-hour rate)"))
    L.append("")
    L.append("Operating points on the ROC curve (score = sustained fused score):")
    L.append(f"  best Youden J   threshold {thr[best_j]:.2f}:  recall {pct(tpr[best_j])}, false alarm rate {pct(fpr[best_j])}")
    L.append(f"  best F1         threshold {thr[best_f]:.2f}:  F1 {pct(f1s[best_f])}")
    for mf in (0.01, 0.05, 0.10):
        r_, t_ = recall_at(mf)
        L.append(f"  false alarm rate <= {int(mf * 100):>2}%:  recall {pct(r_)} at threshold {t_:.2f}")
    L.append("")
    L.append("Persistence sweep (how long DANGER must last before an ALERT):")
    L.append("   T(s)   accuracy  precision  recall    F1      false-alarm-rate")
    for s in sweep:
        L.append(f"   {s['T']:<5}  {pct(s['accuracy']):>7}   {pct(s['precision']):>7}   {pct(s['recall']):>6}  {pct(s['f1']):>6}   {pct(s['false_alarm_rate']):>7}")
    fp_names = [r["clip"] for r in rows_out if r["label"] == 0 and r["alerts"] > 0]
    fn_names = [r["clip"] for r in rows_out if r["label"] == 1 and r["alerts"] == 0]
    L.append("")
    L.append(f"False-alarm clips ({len(fp_names)}): " + (", ".join(fp_names[:40]) + (" ..." if len(fp_names) > 40 else "")))
    L.append(f"Missed clips ({len(fn_names)}): " + (", ".join(fn_names[:40]) + (" ..." if len(fn_names) > 40 else "")))
    if failed:
        L.append(f"No output: {', '.join(failed[:40])}")
    rep = "\n".join(L)
    print("\n" + rep)

    with open(os.path.join(base, "report.txt"), "w", encoding="utf-8") as f:
        f.write(rep + "\n")
    with open(os.path.join(base, "metrics.json"), "w") as f:
        json.dump({**metrics, "sweep": sweep}, f, indent=2, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else str(o))
    keys = ["clip", "label", "duration_s", "events", "max_smoothed", "sustained", "alerts", "first_alert_s",
            "mean_smoothed", "frac_high", "mean_dl", "mean_ast", "mean_ml", "max_dl", "max_ast", "max_ml", "ml_present_pct", "ast_present_pct"]
    with open(os.path.join(base, "per_clip.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows_out)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(5, 5)); plt.plot(fpr, tpr, lw=2, label=f"fused (AUC {metrics['roc_auc_sustained']:.3f})")
        for nm, k in (("DL", "max_dl"), ("AST", "max_ast"), ("ML", "max_ml")):
            f_, t_, _ = roc_curve(y, [r[k] for r in rows_out]); plt.plot(f_, t_, lw=1, alpha=.7, label=f"{nm} (AUC {metrics['roc_auc_' + nm.lower()]:.3f})")
        plt.plot([0, 1], [0, 1], "k--", lw=.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
        plt.title(f"ROC - {a.name}"); plt.legend(loc="lower right"); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(base, "roc.png"), dpi=150); plt.close()
    except Exception as e:
        print(f"(ROC plot skipped: {e})")
    print(f"\nFiles written to {base}:  report.txt, metrics.json, per_clip.csv, roc.png")


if __name__ == "__main__":
    main()