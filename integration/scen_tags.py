r"""
scen_tags.py -- tag the evaluated clips by OBJECTIVE, measurable conditions (no scores used).

  python scen_tags.py --per-clip "xd_eval\xd_run2\per_clip.csv" ^
      --violent "...\dataset\violence" --nonviolent "...\dataset\nonviolence" --out scen_tags.csv

Only the 'clip' and 'label' columns of per_clip.csv are read (to know WHICH clips were evaluated);
no score column is touched, so tagging cannot be influenced by results.

Per clip it measures
  sharpness  = median variance of the Laplacian over ~30 frames resized to 480 px wide (LOW = blurry)
  bpp        = video bits per pixel per frame (LOW = heavily compressed); from ffprobe, else file size
  noise_db   = audio noise floor: 10th-percentile 50 ms frame level in dBFS (HIGH = constant background noise)
and tags the worst 25% of each as  blur / compressed / noisy.
By default the 25% is taken WITHIN each class (violent / non-violent), so every subset has a balanced
class mix and the tag cannot just mean "YouTube riot footage vs movie scene".
Occlusion cannot be measured automatically: tag it by hand if you need it (column 'occlusion' stays empty).
"""
import argparse, csv, glob, json, os, subprocess, sys, tempfile
import numpy as np
import cv2


def find(folders, stem, patterns):
    for fo in folders:
        for p in patterns:
            for f in glob.glob(os.path.join(fo, p)):
                if os.path.splitext(os.path.basename(f))[0] == stem:
                    return f
    return None


def probe(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height,bit_rate,avg_frame_rate,duration:format=duration,size",
                              "-of", "json", path], capture_output=True, text=True, timeout=60).stdout
        j = json.loads(out); s = j["streams"][0]; fm = j.get("format", {})
        num, den = (s.get("avg_frame_rate", "0/1") + "/1").split("/")[:2]
        fps = float(num) / float(den) if float(den) else 0
        dur = float(s.get("duration") or fm.get("duration") or 0)
        br = float(s["bit_rate"]) if s.get("bit_rate") not in (None, "N/A") else (float(fm.get("size", 0)) * 8 / dur if dur else 0)
        return int(s["width"]), int(s["height"]), fps, dur, br
    except Exception:
        return None


def sharpness(path, n=30):
    cap = cv2.VideoCapture(path); tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if tot <= 0:
        return float("nan")
    vals = []
    for i in np.linspace(0, tot - 1, min(n, tot)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]; fr = cv2.resize(fr, (480, max(1, int(h * 480 / w))))
        vals.append(cv2.Laplacian(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    cap.release()
    return float(np.median(vals)) if vals else float("nan")


def noise_floor(path):
    tmp = tempfile.mktemp(suffix=".raw")
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", tmp],
                           capture_output=True, timeout=300)
        if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) < 16000:
            return float("nan")
        x = np.fromfile(tmp, dtype=np.int16).astype(np.float64) / 32768.0
        k = 800; n = len(x) // k
        if n < 10:
            return float("nan")
        rms = np.sqrt((x[: n * k].reshape(n, k) ** 2).mean(1) + 1e-12)
        return float(20 * np.log10(np.percentile(rms, 10) + 1e-9))
    except Exception:
        return float("nan")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", required=True)
    ap.add_argument("--violent", required=True)
    ap.add_argument("--nonviolent", required=True)
    ap.add_argument("--glob", default="*.mp4,*.avi,*.mkv,*.mov,*.webm")
    ap.add_argument("--quantile", type=float, default=0.25, help="fraction of clips tagged per condition")
    ap.add_argument("--pooled", action="store_true", help="take the quantile over all clips instead of within each class")
    ap.add_argument("--out", default="scen_tags.csv")
    a = ap.parse_args()
    pats = [p.strip() for p in a.glob.split(",")]

    rows = list(csv.DictReader(open(a.per_clip, newline="")))
    items = []
    for r in rows:                                   # only 'clip' and 'label' are used
        stem, lab = r["clip"], int(r["label"])
        path = find([a.violent if lab else a.nonviolent], stem, pats)
        if path is None:
            print(f"  not found: {stem}"); continue
        items.append({"clip": stem, "label": lab, "path": path})
    print(f"{len(items)} clips to measure")
    for i, it in enumerate(items, 1):
        pr = probe(it["path"]); it["sharpness"] = sharpness(it["path"])
        if pr and pr[0] and pr[2] and pr[4]:
            it["bpp"] = pr[4] / (pr[0] * pr[1] * pr[2])
        else:
            it["bpp"] = float("nan")
        it["noise_db"] = noise_floor(it["path"])
        print(f"[{i}/{len(items)}] {it['clip'][:50]:<50} sharp {it['sharpness']:.0f}  bpp {it['bpp']:.3f}  noise {it['noise_db']:.1f} dB", flush=True)

    groups = [items] if a.pooled else [[x for x in items if x["label"] == l] for l in (0, 1)]
    for it in items:
        it["blur"] = it["compressed"] = it["noisy"] = 0
    for g in groups:
        for key, tag, low in (("sharpness", "blur", True), ("bpp", "compressed", True), ("noise_db", "noisy", False)):
            v = np.array([x[key] for x in g]); ok = ~np.isnan(v)
            if ok.sum() < 8:
                continue
            cut = np.nanpercentile(v, 100 * a.quantile if low else 100 * (1 - a.quantile))
            for x in g:
                if not np.isnan(x[key]) and ((x[key] <= cut) if low else (x[key] >= cut)):
                    x[tag] = 1
    keys = ["clip", "label", "sharpness", "bpp", "noise_db", "blur", "compressed", "noisy", "occlusion"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for it in items:
            it["occlusion"] = ""; w.writerow(it)
    for tag in ("blur", "compressed", "noisy"):
        s = [x for x in items if x[tag]]
        print(f"{tag:<11}: {len(s)} clips ({sum(x['label'] for x in s)} violent / {sum(1 - x['label'] for x in s)} non-violent)")
    print(f"saved {a.out}  (no score column was read)")


if __name__ == "__main__":
    main()