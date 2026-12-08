r"""
fit_fusion_xd.py -- fit fusion weights, alert threshold and persistence on saved XD runs,
and report HONEST (held-out) performance. Works offline from the per-event CSVs that
eval_xd.py saved (no models are run).

  python fit_fusion_xd.py --eval-dir "xd_eval\xd_run2" --objective f1
  python fit_fusion_xd.py --eval-dir "xd_eval\xd_run2" --objective f1 --far-budget 0.10

What it does
 1. SELF-CHECK: re-computes fused/smoothed/state from the saved dl/ast/ml scores with the
    settings recorded in metrics.json and compares with what the live system wrote. If they
    do not agree, it stops (otherwise the fit would describe a system you do not have).
 2. Splits the clips (stratified, seeded) into a FIT half and a TEST half.
 3. Grid-searches weights (simplex), threshold and persistence on the FIT half only.
 4. Reports baseline vs fitted on the untouched TEST half, plus repeated k-fold CV.
 5. Fits on ALL clips for the final recommended settings and prints the config.py lines.
    (Numbers for that final fit on the same clips are optimistic; quote the TEST/CV numbers.)
 6. Writes test_clips.txt / fit_clips.txt so the real pipeline can be re-run on the TEST
    clips only:  eval_xd.py ... --only-list <eval-dir>\fit_fusion\test_clips.txt
Decision rule being fitted (clip level): the clip is positive if the smoothed fused score stays
above THRESHOLD for >=2 consecutive updates (DANGER) and the DANGER stretch lasts >= T seconds.
"""
import argparse, csv, glob, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import config
except Exception:
    config = None


def load(eval_dir):
    clips = []
    for label, sub in ((1, "violent"), (0, "nonviolent")):
        for p in sorted(glob.glob(os.path.join(eval_dir, sub, "*.csv"))):
            rows = list(csv.DictReader(open(p, newline="")))
            rows = [r for r in rows if r.get("emitted_at_s") not in (None, "")]
            if not rows:
                continue
            f = lambda k: np.array([float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan for r in rows])
            clips.append({"name": os.path.splitext(os.path.basename(p))[0], "label": label,
                          "t": f("emitted_at_s"), "dl": f("dl_score"), "ast": f("ast_score"), "ml": f("ml_score"),
                          "fused": f("fused"), "smoothed": f("smoothed"), "state": [r["state"] for r in rows]})
    return clips


def fuse(c, w):
    S = np.vstack([c["dl"], c["ast"], c["ml"]])
    W = np.asarray(w, float)[:, None] * ~np.isnan(S)
    den = W.sum(0)
    num = (W * np.nan_to_num(S)).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return out                      # NaN where no model present


def ema(x, alpha):
    out = np.empty_like(x); prev = None
    for i, v in enumerate(x):
        if np.isnan(v):
            out[i] = np.nan if prev is None else prev
            continue
        prev = v if prev is None else alpha * v + (1 - alpha) * prev
        out[i] = prev
    return out


def ema_fast(x, alpha):
    """vectorised EMA (first valid value initialises) for x without NaN gaps after the first valid."""
    from scipy.signal import lfilter
    x = x.copy()
    ok = ~np.isnan(x)
    if not ok.any():
        return x
    first = np.argmax(ok)
    # forward-fill gaps with the previous value (state unchanged when no new score)
    idx = np.where(ok, np.arange(len(x)), 0); np.maximum.accumulate(idx, out=idx)
    x = x[idx]; x[:first] = np.nan
    y = np.full_like(x, np.nan)
    seg = x[first:]
    zi = [(1 - alpha) * seg[0]]
    y[first:], _ = lfilter([alpha], [1, -(1 - alpha)], seg, zi=zi)
    return y


def states(sm, thr):
    """MONITORING <=0.35, WATCH <=thr, WARNING >thr (1st update), DANGER >thr (2nd+ consecutive)."""
    hi = sm > thr
    out, run = [], 0
    for s, h in zip(sm, hi):
        run = run + 1 if h else 0
        out.append("DANGER" if run >= 2 else "WARNING" if run == 1 else ("WATCH" if s > 0.35 else "MONITORING"))
    return out


def danger_span_max(t, sm, thr):
    """longest DANGER stretch in seconds (DANGER starts at the 2nd consecutive high update)."""
    hi = (sm > thr) & ~np.isnan(sm)
    best, i, n = 0.0, 0, len(hi)
    while i < n:
        if hi[i]:
            j = i
            while j + 1 < n and hi[j + 1]:
                j += 1
            if j - i >= 1:
                best = max(best, t[j] - t[i + 1])
            i = j + 1
        else:
            i += 1
    return best


def simplex(step):
    k = int(round(1 / step)); out = []
    for a in range(k + 1):
        for b in range(k + 1 - a):
            out.append((a * step, b * step, (k - a - b) * step))
    return out


def prf(y, p):
    y = np.asarray(y); p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    sd = lambda a, b: a / b if b else 0.0
    prec, rec = sd(tp, tp + fp), sd(tp, tp + fn)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "acc": sd(tp + tn, len(y)), "prec": prec, "rec": rec,
            "far": sd(fp, fp + tn), "f1": sd(2 * prec * rec, prec + rec),
            "bal": (rec + sd(tn, tn + fp)) / 2}


def objective(m, kind, budget):
    if m["far"] > budget + 1e-12:
        return -1 - m["far"]            # infeasible: prefer lower false alarm rate
    return {"f1": m["f1"], "balanced": m["bal"], "accuracy": m["acc"], "recall": m["rec"] + 1e-3 * (1 - m["far"])}[kind]


class Grid:
    """Pre-computes the per-clip max DANGER span for every (weights, alpha, threshold)."""
    def __init__(self, clips, step, thrs, alphas, weights=None):
        self.W = [tuple(weights)] if weights else simplex(step); self.thrs = thrs; self.alphas = alphas
        n = len(clips)
        self.span = np.zeros((len(self.W), len(alphas), len(thrs), n))
        self.maxsm = np.zeros((len(self.W), len(alphas), n))
        self.meansm = np.zeros((len(self.W), len(alphas), n))
        for wi, w in enumerate(self.W):
            for ci, c in enumerate(clips):
                fz = fuse(c, w)
                for ai, a in enumerate(alphas):
                    sm = ema_fast(fz, a)
                    self.maxsm[wi, ai, ci] = np.nanmax(sm) if np.any(~np.isnan(sm)) else 0
                    self.meansm[wi, ai, ci] = np.nanmean(sm) if np.any(~np.isnan(sm)) else 0
                    for ti, th in enumerate(thrs):
                        self.span[wi, ai, ti, ci] = danger_span_max(c["t"], sm, th)

    def predict(self, wi, ai, ti, T, idx):
        s = self.span[wi, ai, ti, idx]
        return (s >= T) & (s > 0)         # span 0 with T=0 means a 2-update DANGER: s>0 needed only if run exists

    def best(self, y, idx, Ts, kind, budget, base):
        y = np.asarray(y)[idx]; best = (-9, None)
        for wi, w in enumerate(self.W):
            for ai in range(len(self.alphas)):
                for ti in range(len(self.thrs)):
                    for T in Ts:
                        p = self.span[wi, ai, ti, idx] >= max(T, 1e-9)
                        sc = objective(prf(y, p), kind, budget)
                        # tie-break: stay close to the current settings
                        dist = sum(abs(a - b) for a, b in zip(w, base))
                        key = (round(sc, 6), -dist)
                        if best[1] is None or key > best[0]:
                            best = (key, (wi, ai, ti, T))
        return best[1]


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help=r"e.g. xd_eval\xd_run2 (contains violent\, nonviolent\, metrics.json)")
    ap.add_argument("--objective", default="f1", choices=["f1", "balanced", "accuracy", "recall"])
    ap.add_argument("--far-budget", type=float, default=1.0, help="max clip-level false alarm rate allowed (1.0 = no limit)")
    ap.add_argument("--step", type=float, default=0.05, help="weight grid step")
    ap.add_argument("--freeze-weights", action="store_true",
                    help="keep the recorded weights fixed; fit only threshold (and persistence): isolates what the weights add")
    ap.add_argument("--fix-T", type=float, default=None,
                    help="force the persistence (seconds DANGER must last) instead of fitting it, e.g. 1.0")
    ap.add_argument("--fit-alpha", action="store_true", help="also fit the EMA alpha (0.2/0.3/0.4/0.6)")
    ap.add_argument("--test-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cv-repeats", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="continue even if the self-check fails")
    a = ap.parse_args()

    clips = load(a.eval_dir)
    if not clips:
        sys.exit("no per-event CSVs found under " + a.eval_dir)
    y = np.array([c["label"] for c in clips])
    print(f"{int((y == 1).sum())} violent, {int((y == 0).sum())} non-violent clips loaded")

    st = {}
    try:
        st = json.load(open(os.path.join(a.eval_dir, "metrics.json")))["settings"]
    except Exception:
        pass
    wd = st.get("fusion_weights") or getattr(config, "DEFAULT_FUSION_WEIGHTS", {"dl": .4, "ast": .4, "ml": .2})
    base_w = (wd["dl"], wd["ast"], wd["ml"])
    base_thr = float(st.get("fusion_threshold") or getattr(config, "FUSION_THRESHOLD", 0.55))
    base_alpha = float(st.get("ema_alpha") or getattr(config, "EMA_ALPHA", 0.4))
    base_T = float(st.get("min_danger_s", 1.0))
    print(f"recorded settings: weights dl/ast/ml = {base_w}, threshold {base_thr}, alpha {base_alpha}, min_danger {base_T}s")

    # ── 1. self-check ──
    e_f, e_s, agree, tot = [], [], 0, 0
    for c in clips:
        fz = fuse(c, base_w); sm = ema(fz, base_alpha)
        ok = ~np.isnan(c["fused"]) & ~np.isnan(fz)
        e_f.append(np.abs(fz[ok] - c["fused"][ok]))
        ok2 = ~np.isnan(c["smoothed"]) & ~np.isnan(sm)
        e_s.append(np.abs(sm[ok2] - c["smoothed"][ok2]))
        stt = states(np.nan_to_num(sm), base_thr)
        agree += sum(1 for x, z in zip(stt, c["state"]) if x == z); tot += len(stt)
    e_f, e_s = np.concatenate(e_f), np.concatenate(e_s)
    print(f"SELF-CHECK  fused: mean |err| {e_f.mean():.4f}, 99th pct {np.percentile(e_f, 99):.4f}"
          f"   smoothed: mean |err| {e_s.mean():.4f}   state agreement {100 * agree / tot:.1f}%")
    if (np.percentile(e_f, 99) > 0.02 or e_s.mean() > 0.02 or agree / tot < 0.97) and not a.force:
        sys.exit("SELF-CHECK FAILED: the offline re-computation does not match what the live system wrote, so a fit "
                 "would not describe your system. Send me fusion_engine.py and alert_logger.py (or re-run with --force "
                 "to continue anyway).")
    print("self-check passed\n")

    # ── 2-3. grid ──
    thrs = [round(x, 3) for x in np.arange(0.30, 0.951, 0.025)]
    alphas = [0.2, 0.3, 0.4, 0.6] if a.fit_alpha else [base_alpha]
    Ts = [0.0, 0.5, 1.0, 1.5, 2.0] if a.fix_T is None else [a.fix_T]
    print(f"building grid: {1 if a.freeze_weights else len(simplex(a.step))} weight sets x {len(alphas)} alpha x {len(thrs)} thresholds ...")
    G = Grid(clips, a.step, thrs, alphas, weights=base_w if a.freeze_weights else None)
    bi = (min(range(len(G.W)), key=lambda i: sum(abs(p - q) for p, q in zip(G.W[i], base_w))),
          alphas.index(min(alphas, key=lambda z: abs(z - base_alpha))),
          min(range(len(thrs)), key=lambda i: abs(thrs[i] - base_thr)))

    def report(tag, idx, cfg, extra=""):
        wi, ai, ti, T = cfg
        p = G.span[wi, ai, ti, idx] >= max(T, 1e-9)
        m = prf(y[idx], p)
        au = auc(y[idx], G.maxsm[wi, ai, idx])
        print(f"  {tag:<22} acc {100 * m['acc']:5.1f}%  prec {100 * m['prec']:5.1f}%  recall {100 * m['rec']:5.1f}%  "
              f"F1 {100 * m['f1']:5.1f}%  FAR {100 * m['far']:5.1f}%  AUC(max) {au:.3f}   TP{m['tp']} FP{m['fp']} TN{m['tn']} FN{m['fn']} {extra}")
        return m, au

    rng = np.random.default_rng(a.seed)
    def split():
        te = []
        for lab in (0, 1):
            ids = np.where(y == lab)[0]; rng.shuffle(ids); te += list(ids[:int(round(len(ids) * a.test_frac))])
        te = np.array(sorted(te)); fi = np.array([i for i in range(len(y)) if i not in set(te.tolist())])
        return fi, te

    fi, te = split()
    cfg = G.best(y, fi, Ts, a.objective, a.far_budget, base_w)
    base_cfg = (bi[0], bi[1], bi[2], base_T)
    w = G.W[cfg[0]]
    desc = f"weights dl/ast/ml = {w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}, threshold {thrs[cfg[2]]}, alpha {alphas[cfg[1]]}, min_danger {cfg[3]}s"
    print(f"\n=== SINGLE SPLIT: fit on {len(fi)} clips, test on {len(te)} clips (objective {a.objective}, FAR budget {a.far_budget}) ===")
    print(f"fitted on FIT half: {desc}")
    print("FIT half:"); report("baseline (current)", fi, base_cfg); report("fitted", fi, cfg)
    print("TEST half (untouched):"); mb, ab = report("baseline (current)", te, base_cfg); mf, af = report("fitted", te, cfg)

    # ── 4. repeated stratified CV ──
    print(f"\n=== REPEATED 5-FOLD CV x {a.cv_repeats} (fit on 4/5, score on held-out 1/5, pooled) ===")
    res = {"base": [], "fit": []}
    for rep in range(a.cv_repeats):
        folds = [[] for _ in range(5)]
        for lab in (0, 1):
            ids = np.where(y == lab)[0]; rng.shuffle(ids)
            for k, i in enumerate(ids):
                folds[k % 5].append(i)
        pb, pf = np.zeros(len(y), bool), np.zeros(len(y), bool)
        for k in range(5):
            tst = np.array(sorted(folds[k])); trn = np.array(sorted(set(range(len(y))) - set(folds[k])))
            c2 = G.best(y, trn, Ts, a.objective, a.far_budget, base_w)
            pf[tst] = G.span[c2[0], c2[1], c2[2], tst] >= max(c2[3], 1e-9)
            pb[tst] = G.span[base_cfg[0], base_cfg[1], base_cfg[2], tst] >= max(base_T, 1e-9)
        res["fit"].append(prf(y, pf)); res["base"].append(prf(y, pb))
    for k, nm in (("base", "baseline (current)"), ("fit", "fitted (nested CV)")):
        g = lambda f: (100 * np.mean([r[f] for r in res[k]]), 100 * np.std([r[f] for r in res[k]]))
        print(f"  {nm:<22} acc {g('acc')[0]:.1f}±{g('acc')[1]:.1f}%  prec {g('prec')[0]:.1f}%  recall {g('rec')[0]:.1f}%  "
              f"F1 {g('f1')[0]:.1f}±{g('f1')[1]:.1f}%  FAR {g('far')[0]:.1f}±{g('far')[1]:.1f}%")

    # ── 5. final fit on everything ──
    allidx = np.arange(len(y))
    fcfg = G.best(y, allidx, Ts, a.objective, a.far_budget, base_w)
    fw = G.W[fcfg[0]]
    print("\n=== FINAL FIT ON ALL CLIPS (optimistic on these clips; quote the TEST/CV numbers above) ===")
    report("baseline (current)", allidx, base_cfg); report("final", allidx, fcfg)
    print(f"\nRECOMMENDED config.py values:\n  DEFAULT_FUSION_WEIGHTS = {{\"dl\": {fw[0]:.2f}, \"ast\": {fw[1]:.2f}, \"ml\": {fw[2]:.2f}}}\n"
          f"  FUSION_THRESHOLD = {thrs[fcfg[2]]}\n  ALERT_MIN_DANGER_S = {fcfg[3]}\n"
          + (f"  EMA_ALPHA = {alphas[fcfg[1]]}\n" if a.fit_alpha else ""))
    print("CAUTION: if alert_logger.py has its own hard-coded 0.55/0.35 state thresholds, changing FUSION_THRESHOLD alone "
          "may not change when DANGER fires. Validate end-to-end by re-running the TEST clips with the real pipeline.")

    outd = os.path.join(a.eval_dir, "fit_fusion"); os.makedirs(outd, exist_ok=True)
    open(os.path.join(outd, "test_clips.txt"), "w").write("\n".join(clips[i]["name"] for i in te))
    open(os.path.join(outd, "fit_clips.txt"), "w").write("\n".join(clips[i]["name"] for i in fi))
    json.dump({"objective": a.objective, "far_budget": a.far_budget, "split_fit_choice": desc,
               "final_weights": fw, "final_threshold": thrs[fcfg[2]], "final_min_danger_s": fcfg[3],
               "test_baseline": mb, "test_fitted": mf, "test_auc_baseline": ab, "test_auc_fitted": af,
               "cv_baseline": res["base"], "cv_fitted": res["fit"]}, open(os.path.join(outd, "fit_result.json"), "w"), indent=1, default=float)
    print(f"\nsaved {outd}\\fit_result.json, test_clips.txt, fit_clips.txt")


if __name__ == "__main__":
    main()  