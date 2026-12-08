r"""
batch_live_eval.py  -- run many clips through the LIVE-mode orchestrator and
summarise alert behaviour. Run from the integration root (same place you run
`python -m pipeline.orchestrator`), with ML_PROJECT_PATH set in the window.

  python batch_live_eval.py --folder "<clips folder>" --label nonviolent --max-clips 15
  python batch_live_eval.py --folder "<clips folder>" --label violent    --max-clips 10

For each clip it runs:  python -m pipeline.orchestrator --source <clip>
                        --fusion-mode live --live-csv <out>\<clip>.csv
(clips play in REAL TIME, plus ~6 s model loading per clip), then applies the
same alert rule the system uses: an ALERT is a DANGER state that has lasted
at least --min-danger-s seconds (default: config.ALERT_MIN_DANGER_S, else 0),
with an 8 s cooldown (config.ALERT_COOLDOWN_S).

Re-score saved CSVs WITHOUT re-running the models (to try another persistence
value on clips you already ran):
  python batch_live_eval.py --folder "<clips folder>" --label nonviolent --reanalyse --min-danger-s 1.0

Outputs: <out>\<label>\<clip>.csv / .log, <out>\summary_<label>.csv, and a
printed table + totals. Nothing in the pipeline is modified.
"""
import argparse, csv, glob, os, random, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import config
    COOLDOWN = float(getattr(config, "ALERT_COOLDOWN_S", 8))
except Exception:
    COOLDOWN = 8.0


def clip_seconds(path):
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return n / fps if fps and fps > 0 else None
    except Exception:
        return None


def analyse(csv_path, min_danger=0.0):
    rows = list(csv.DictReader(open(csv_path, newline="")))
    if not rows:
        return None
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else None
    n = len(rows)
    alerts, last, since = [], -1e9, None      # same rule as AlertLogger
    for r in rows:
        t = f(r, "emitted_at_s")
        if r["state"] == "DANGER":
            since = t if since is None else since
            if t - since >= min_danger and t - last > COOLDOWN:
                alerts.append(t); last = t
        else:
            since = None
    ml_present = sum(1 for r in rows if f(r, "ml_score") is not None)
    return {
        "events": n,
        "max_smoothed": max(f(r, "smoothed") for r in rows),
        "pct_watch_plus": 100.0 * sum(r["state"] != "MONITORING" for r in rows) / n,
        "danger_ticks": sum(r["state"] == "DANGER" for r in rows),
        "alerts": len(alerts),
        "first_alert_s": alerts[0] if alerts else None,
        "ml_present_pct": 100.0 * ml_present / n,
        "max_dl": max((f(r, "dl_score") or 0) for r in rows),
        "max_ml": max((f(r, "ml_score") or 0) for r in rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--label", required=True, choices=["violent", "nonviolent"])
    ap.add_argument("--max-clips", type=int, default=15)
    ap.add_argument("--glob", default="*.mp4")
    ap.add_argument("--seed", type=int, default=0, help="random sample of clips (same seed = same clips)")
    ap.add_argument("--out", default=os.path.join(HERE, "batch_out"))
    ap.add_argument("--min-danger-s", type=float, default=None,
                    help="seconds DANGER must persist before an ALERT (default: config.ALERT_MIN_DANGER_S or 0)")
    ap.add_argument("--reanalyse", action="store_true",
                    help="do not run clips; re-score the CSVs already in <out>/<label>")
    ap.add_argument("--extra", default="", help='extra orchestrator args, e.g. "--align-skew 0.5"')
    a = ap.parse_args()

    min_danger = a.min_danger_s if a.min_danger_s is not None else float(getattr(config, "ALERT_MIN_DANGER_S", 0.0))
    outdir = os.path.join(a.out, a.label)
    os.makedirs(outdir, exist_ok=True)
    if a.reanalyse:
        clips = sorted(glob.glob(os.path.join(outdir, "*.csv")))
        if not clips:
            sys.exit(f"No saved CSVs in {outdir}")
    else:
        clips = sorted(glob.glob(os.path.join(a.folder, a.glob)))
        if not clips:
            sys.exit(f"No clips matching {a.glob} in {a.folder}")
        random.Random(a.seed).shuffle(clips)
        clips = clips[: a.max_clips]
    print(f"{len(clips)} clips ({a.label}); cooldown {COOLDOWN:.0f}s; ALERT needs DANGER for >= {min_danger:.1f}s; "
          f"{'re-scoring saved CSVs' if a.reanalyse else 'running clips'}; output in {outdir}\n")

    results = []
    for i, clip in enumerate(clips, 1):
        name = os.path.splitext(os.path.basename(clip))[0]
        csv_path = os.path.join(outdir, name + ".csv")
        log_path = os.path.join(outdir, name + ".log")
        if a.reanalyse:
            orig = os.path.join(a.folder, name + os.path.splitext(a.glob)[1])
            dur = clip_seconds(orig) if os.path.exists(orig) else None
        else:
            if os.path.exists(csv_path):
                os.remove(csv_path)
            dur = clip_seconds(clip)
        cmd = [sys.executable, "-m", "pipeline.orchestrator", "--source", clip,
               "--fusion-mode", "live", "--live-csv", csv_path] + a.extra.split()
        t0 = time.time()
        if not a.reanalyse:
            try:
                with open(log_path, "w", encoding="utf-8", errors="replace") as lg:
                    subprocess.run(cmd, cwd=HERE, stdout=lg, stderr=subprocess.STDOUT,
                                   timeout=(dur or 120) + 120)
            except subprocess.TimeoutExpired:
                print(f"[{i}/{len(clips)}] {name}: TIMEOUT")
        res = analyse(csv_path, min_danger) if os.path.exists(csv_path) else None
        if res is None:
            print(f"[{i}/{len(clips)}] {name}: no output (see {log_path})")
            results.append({"clip": name, "duration_s": dur, "failed": True})
            continue
        res.update({"clip": name, "duration_s": dur, "failed": False})
        results.append(res)
        print(f"[{i}/{len(clips)}] {name:<22} {dur or 0:5.1f}s  max_smoothed {res['max_smoothed']:.2f}  "
              f"WATCH+ {res['pct_watch_plus']:4.0f}%  DANGER ticks {res['danger_ticks']:3d}  "
              f"ALERTS {res['alerts']}  ML in {res['ml_present_pct']:3.0f}%  ({time.time() - t0:.0f}s wall)")

    ok = [r for r in results if not r["failed"]]
    summ = os.path.join(a.out, f"summary_{a.label}.csv")
    keys = ["clip", "duration_s", "events", "max_smoothed", "pct_watch_plus", "danger_ticks",
            "alerts", "first_alert_s", "ml_present_pct", "max_dl", "max_ml", "failed"]
    with open(summ, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(results)

    print("\n" + "=" * 70)
    print(f"TOTALS ({a.label}): {len(ok)} clips analysed, {len(results) - len(ok)} failed")
    if ok:
        hit = [r for r in ok if r["alerts"] > 0]
        tot_s = sum(r["duration_s"] or 0 for r in ok)
        n_alerts = sum(r["alerts"] for r in ok)
        if a.label == "nonviolent":
            print(f"  clips with at least one ALERT (false alarms): {len(hit)} of {len(ok)}")
            print(f"  total alerts: {n_alerts} in {tot_s:.0f} s of footage"
                  + (f"  (= {3600 * n_alerts / tot_s:.1f} per hour)" if tot_s >= 600 else
                     "  (clips are short, so a per-hour rate is not meaningful; use the clip counts)"))
            print(f"  worst max_smoothed: {max(r['max_smoothed'] for r in ok):.2f}"
                  f"; median max_smoothed: {statistics.median(r['max_smoothed'] for r in ok):.2f}")
        else:
            print(f"  clips detected (>=1 ALERT): {len(hit)} of {len(ok)}")
            ft = [r["first_alert_s"] for r in hit]
            if ft:
                print(f"  time to first alert from clip start: median {statistics.median(ft):.1f} s, max {max(ft):.1f} s")
            miss = [r["clip"] for r in ok if r["alerts"] == 0]
            if miss:
                print("  missed clips:", ", ".join(miss))
    print(f"  summary file: {summ}")


if __name__ == "__main__":
    main()