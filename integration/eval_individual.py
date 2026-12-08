#!/usr/bin/env python
"""
eval_individual.py  -  run DL, AST and ML ALONE (no calibration, no fusion) on
the same 400 XD-Violence clips, each with ITS OWN NATIVE, FIXED threshold and
parameters, then compare with the fused system.

Place this file in the INT root (next to config.py, wrappers/, pipeline/).

STAGE 1 (slow, resumable)  : score every clip with each wrapper, cache raw
                             per-window scores to <out>/scores/<clip>.json
STAGE 2 (instant)          : apply each model's native decision rule to the
                             cached scores and print the comparison table.

NATIVE SETTINGS USED (sources: project docs)
  DL  (SYSTEM_DOCUMENTATION.md sec.10-12): 16-frame windows, stride 4 frames,
      EMA alpha 0.4, window violent if smoothed >= 0.70 (recommended
      deployment threshold), clip = VIOLENT if > 30 % of windows violent
      (quick_test.py verdict rule).
  ML  (README_ML_DETAILED.md sec.10.2): window = 16 raw frames (= step 8 after
      FRAME_SKIP 2 -> stride 16 raw frames), window violent if raw prob >= 0.50,
      clip = VIOLENT if v_fraction >= 0.30 (clip-level threshold 0.30).
      NOTE: the ML project's veto rules (single person x0.30 etc.) live in its
      own predict code, not in MLWrapper.predict(); they are NOT applied here.
  AST (AST_Violence_Detection_Technical_Reference.md sec.5): inference every
      0.5 s on the 10 s buffer, EMA 0.4, adaptive threshold = mean + 2.5*std of
      calm frames (raw < 0.40, last 120, >= 10 needed; clipped to [0.45, 0.70];
      cold start 0.70), DANGER = max(last 3 raw) > threshold for >= 2 consecutive
      frames (or smoothed > 0.55 for > 20 s), cooldown 8 s,
      clip = VIOLENT if any DANGER alert fired.
      ASSUMPTION: ASTWrapper.predict(waveform) returns the raw violence prob
      (if it already applies the 0.4 full-10s / 0.6 recent-2s mix, that is
      what the doc's raw_prob is, so the rule below is still correct).

USAGE (PowerShell, from $INT)
  & $PY eval_individual.py score  --clips-dir <folder with the 400 videos> --out indiv_run
  & $PY eval_individual.py report --out indiv_run
Options for score: --models dl,ast,ml   --limit N   --ml-stride 16   --dl-stride 4
"""
import argparse, collections, json, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.getcwd())
VEXT = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".webm", ".mpg", ".mpeg"}

# ------------------------------------------------------------------ native rules
DL_THR, DL_ALPHA, DL_CLIP_FRAC = 0.70, 0.4, 0.30
ML_WIN_THR, ML_CLIP_FRAC = 0.50, 0.30
AST_ALPHA, AST_COOLDOWN = 0.4, 8.0


def ema(x, a):
    out, s = [], None
    for v in x:
        s = v if s is None else a * v + (1 - a) * s
        out.append(s)
    return np.array(out)


def dl_native(scores):
    if len(scores) == 0:
        return 0, 0.0
    sm = ema(scores, DL_ALPHA)
    frac = float((sm >= DL_THR).mean())
    return int(frac > DL_CLIP_FRAC), frac


def ml_native(scores):
    if len(scores) == 0:
        return 0, 0.0
    frac = float((np.asarray(scores) >= ML_WIN_THR).mean())
    return int(frac >= ML_CLIP_FRAC), frac


def ast_native(ts, probs):
    """returns (n_alerts, max_raw)"""
    if len(probs) == 0:
        return 0, 0.0
    sm = None; hist = []; base = collections.deque(maxlen=120)
    consec = 0; warn_start = None; last = -1e9; alerts = 0
    for t, p in zip(ts, probs):
        sm = p if sm is None else AST_ALPHA * p + (1 - AST_ALPHA) * sm
        hist.append(p); hist = hist[-10:]
        if p < 0.40:
            base.append(p)
        thr = float(np.clip(np.mean(base) + 2.5 * np.std(base), 0.45, 0.70)) if len(base) >= 10 else 0.70
        consec = consec + 1 if max(hist[-3:]) > thr else 0
        danger = consec >= 2
        if sm > 0.55:
            warn_start = t if warn_start is None else warn_start
            if t - warn_start > 20.0:
                danger = True
        else:
            warn_start = None
        if danger and t - last >= AST_COOLDOWN:
            alerts += 1; last = t
    return alerts, float(np.max(probs))


# ------------------------------------------------------------------ clip table
def clip_table(a, names=None):
    """per_clip.csv if given, else build (clip,label) from names: Normal* -> 0, else 1."""
    import pandas as pd
    if a.per_clip:
        return pd.read_csv(a.per_clip)
    if names is None:
        names = sorted(find_videos(a.clips_dir))
    return pd.DataFrame({"clip": names, "label": [0 if n.startswith("Normal") else 1 for n in names]})


# ------------------------------------------------------------------ stage 1
def find_videos(root):
    idx = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            s, e = os.path.splitext(f)
            if e.lower() in VEXT:
                idx.setdefault(s, os.path.join(dp, f))
    return idx


def read_audio(path):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return np.frombuffer(p.stdout, dtype=np.float32)


def stage_score(a):
    import pandas as pd
    import torch  # noqa: F401  (torch BEFORE xgboost - DLL order)
    from pipeline.stream_buffers import VideoBuffer, AudioBuffer
    import cv2
    want = set(a.models.split(","))
    vids = find_videos(a.clips_dir)
    d = clip_table(a, sorted(vids))
    print(f"{len(d)} clips: {int((d.label==1).sum())} violent, {int((d.label==0).sum())} non-violent")
    miss = [c for c in d["clip"] if c not in vids]
    if miss:
        print(f"[warn] {len(miss)} clips not found under {a.clips_dir}, e.g. {miss[:3]}")
    clips = [c for c in d["clip"] if c in vids]
    if a.limit:
        clips = clips[:a.limit]
    os.makedirs(os.path.join(a.out, "scores"), exist_ok=True)

    dl = ast = ml = None
    if "dl" in want:
        from wrappers.dl_wrapper import DLWrapper; dl = DLWrapper()
    if "ast" in want:
        from wrappers.ast_wrapper import ASTWrapper; ast = ASTWrapper()
    if "ml" in want:
        from wrappers.ml_wrapper import MLWrapper; ml = MLWrapper()

    _vb = VideoBuffer(16, 25.0)
    print(f"[info] VideoBuffer(16): raw_buffer.maxlen={_vb.raw_buffer.maxlen}, dl buffer.maxlen={_vb.buffer.maxlen}")
    t_start = time.time()
    for i, c in enumerate(clips, 1):
        fp = os.path.join(a.out, "scores", c + ".json")
        rec = json.load(open(fp)) if os.path.exists(fp) else {}
        todo = [m for m in want if m not in rec]
        if not todo:
            continue
        path = vids[c]
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if "dl" in todo or "ml" in todo:
            vb = VideoBuffer(16, fps)
            dls, mls = [], []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                vb.push(fr)
                n = vb.get_frame_count()
                if n < 16:
                    continue
                if "dl" in todo and n % a.dl_stride == 0:
                    w, iv = vb.get_dl_window()
                    if w is None:          # buffer not full yet (version-dependent size)
                        continue
                    dls.append((iv[1], float(dl.predict(w))))
                if "ml" in todo and n % a.ml_stride == 0:
                    w, iv = vb.get_raw_window()
                    if w is None:
                        continue
                    mls.append((iv[1], float(ml.predict(w))))
            rec["duration_s"] = vb.get_frame_count() / fps
            if ("dl" in todo and not dls) or ("ml" in todo and not mls):
                print(f"  [warn] {c}: no DL/ML windows produced ({vb.get_frame_count()} frames, "
                      f"raw buffer maxlen {vb.raw_buffer.maxlen}, dl buffer maxlen {vb.buffer.maxlen})")
            if "dl" in todo: rec["dl"] = dls
            if "ml" in todo: rec["ml"] = mls
        cap.release()
        if "ast" in todo:
            wav = read_audio(path)
            ab = AudioBuffer(16000, 10.0); out = []
            step = 8000                                     # 0.5 s
            for k in range(0, len(wav), step):
                ab.push(wav[k:k + step])
                if ab.is_ready(2.0):
                    w, iv = ab.get_window()
                    out.append((iv[1], float(ast.predict(w))))
            rec["ast"] = out
            rec["has_audio"] = bool(len(wav))
        json.dump(rec, open(fp, "w"))
        el = time.time() - t_start
        print(f"[{i}/{len(clips)}] {c[:60]}  elapsed {el/60:.1f} min", flush=True)
    if ml is not None:
        ml.close()


# ------------------------------------------------------------------ stage 2
def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    tn = int(((p == 0) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y); pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0; f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, acc=acc, pr=pr, rc=rc, f1=f1, far=far)


def boot(y, p, key, n=1000, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); v.append(metrics(y[i], p[i])[key])
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def stage_report(a):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    names = sorted(f[:-5] for f in os.listdir(os.path.join(a.out, "scores")) if f.endswith(".json"))
    d = clip_table(a, names)
    rows = {"DL": [], "AST": [], "ML": []}; sc = {"DL": [], "AST": [], "ML": []}
    ys = {"DL": [], "AST": [], "ML": []}; ids = {"DL": [], "AST": [], "ML": []}
    alerts_ast = 0; hours_ast = 0.0
    for _, r in d.iterrows():
        fp = os.path.join(a.out, "scores", r["clip"] + ".json")
        if not os.path.exists(fp):
            continue
        rec = json.load(open(fp))
        if "dl" in rec:
            s = [x[1] for x in rec["dl"]]; p, f = dl_native(s)
            rows["DL"].append(p); sc["DL"].append(f); ys["DL"].append(r.label); ids["DL"].append(r["clip"])
        if "ml" in rec:
            s = [x[1] for x in rec["ml"]]; p, f = ml_native(s)
            rows["ML"].append(p); sc["ML"].append(f); ys["ML"].append(r.label); ids["ML"].append(r["clip"])
        if "ast" in rec:
            n, mx = ast_native([x[0] for x in rec["ast"]], [x[1] for x in rec["ast"]])
            rows["AST"].append(int(n > 0)); sc["AST"].append(mx); ys["AST"].append(r.label); ids["AST"].append(r["clip"])
            if r.label == 0:
                alerts_ast += n; hours_ast += rec.get("duration_s", 0) / 3600.0
    # fused reference, same clips
    fused = {"rows": [], "y": [], "score": []}
    if "alerts" in d.columns:
        fused = {"rows": (d.alerts > 0).astype(int).tolist(), "y": d.label.tolist(), "score": d.max_smoothed.tolist()}
    print("=" * 96)
    print("INDIVIDUAL MODELS (native fixed settings, raw scores, no calibration, no fusion) vs FUSED")
    print("=" * 96)
    print(f"{'System':<30}{'N':>5}{'Acc%':>7}{'Prec%':>7}{'Rec%':>7}{'F1%':>7}{'FAR%':>7}{'AUC':>7}   TP/FP/TN/FN")
    out = []
    def line(name, y, p, s):
        m = metrics(y, p); auc = roc_auc_score(y, s) if len(set(y)) == 2 else float("nan")
        lo_a, hi_a = boot(y, p, "acc"); lo_f, hi_f = boot(y, p, "far")
        print(f"{name:<30}{len(y):>5}{m['acc']*100:>7.1f}{m['pr']*100:>7.1f}{m['rc']*100:>7.1f}{m['f1']*100:>7.1f}"
              f"{m['far']*100:>7.1f}{auc:>7.3f}   {m['tp']}/{m['fp']}/{m['tn']}/{m['fn']}"
              f"   acc CI {lo_a*100:.1f}-{hi_a*100:.1f}  FAR CI {lo_f*100:.1f}-{hi_f*100:.1f}")
        out.append(dict(system=name, n=len(y), **m, auc=auc))
    for k, rule in (("DL", "DL  (thr .70, >30% windows)"), ("AST", "AST (adaptive, DANGER alert)"),
                    ("ML", "ML  (win .50, v_frac>=.30)")):
        if ys[k]:
            line(rule, ys[k], rows[k], sc[k])
    if fused["y"]:
        line("FUSED (0.55, 1.0 s, w .4/.4/.2)", fused["y"], fused["rows"], fused["score"])
    if hours_ast:
        print(f"\nAST standalone false alerts on non-violent clips: {alerts_ast} in {hours_ast:.2f} h = {alerts_ast/hours_ast:.1f}/h")
    print("\nAUC scores used: DL = fraction of windows >= thr, ML = v_fraction, AST = max raw prob, FUSED = max smoothed.")
    print("Clips with no audio produce no AST score -> counted as no alert (check has_audio in the JSONs).")
    pd.DataFrame(out).to_csv(os.path.join(a.out, "individual_vs_fused.csv"), index=False)
    print(f"saved {os.path.join(a.out, 'individual_vs_fused.csv')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["score", "report"])
    ap.add_argument("--per-clip", default=None, help="optional xd_run2 per_clip.csv; without it labels come from file names and the FUSED row is skipped")
    ap.add_argument("--clips-dir", help="folder containing the 400 videos (searched recursively)")
    ap.add_argument("--out", default="indiv_run")
    ap.add_argument("--models", default="dl,ast,ml")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dl-stride", type=int, default=4)
    ap.add_argument("--ml-stride", type=int, default=16, help="16 raw frames = native step 8 x FRAME_SKIP 2")
    args = ap.parse_args()
    if args.mode == "score":
        if not args.clips_dir:
            ap.error("--clips-dir is required for score")
        stage_score(args)
    else:
        stage_report(args)