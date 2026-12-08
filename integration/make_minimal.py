"""
make_minimal.py -- build a minimal, self-contained copy of the project by OBSERVING a real run.

What it does
  1. Runs the real pipeline once (default: pipeline.orchestrator on a short clip) in a child process with a Python
     audit hook, and records every file the process reads (source files, model files, calibrators, weights ...).
  2. Adds local modules that are imported lazily (e.g. live_display / web_dashboard) by scanning the imports of
     every traced .py file, plus anything passed with --extra.
  3. Copies exactly those files to  <dest>\\integration  and  <dest>\\ml  (same relative layout as the originals),
     writes MANIFEST.txt, requirements_freeze.txt, RUN.ps1 and README.txt.
  4. Re-runs the same clip FROM THE COPY and reports PASS/FAIL. (Uses the same Python / venv you run this with.)

Nothing in the original folders is modified or deleted.

Usage (PowerShell, from anywhere):
  & $PY make_minimal.py --int "$INT" --ml "$ML" --dest "D:\\violence_detection_final" --clip "D:\\some_clip_with_audio.mp4"
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, textwrap, ast, time

TRACE_CODE = r'''
import sys, os, json, runpy, threading, atexit
out_path, entry = sys.argv[1], sys.argv[2]
argv = sys.argv[3:]
seen, lock = set(), threading.Lock()
def hook(event, args):
    if event == "open":
        try:
            p, mode, flags = args
            if isinstance(p, bytes): p = os.fsdecode(p)
            if not isinstance(p, str): return
            m = mode if isinstance(mode, str) else ""
            wr = any(c in m for c in "wax+")
            if isinstance(flags, int) and (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND)):
                wr = True
            if not wr:
                with lock: seen.add(os.path.abspath(p))
        except Exception:
            pass
sys.addaudithook(hook)
def dump():
    mods = set()
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f: mods.add(os.path.abspath(f))
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"opened": sorted(seen), "modules": sorted(mods), "prefix": sys.prefix, "base_prefix": sys.base_prefix}, fh)
atexit.register(dump)
sys.argv = [entry] + argv
sys.path.insert(0, os.getcwd())      # same as "python -m": project folder first on the path
try:
    runpy.run_module(entry, run_name="__main__", alter_sys=True)
except SystemExit:
    pass
'''

def norm(p): return os.path.normcase(os.path.abspath(p))
def under(p, root):
    p, root = norm(p), norm(root)
    return p == root or p.startswith(root + os.sep)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def run_child(python, code_or_args, cwd, env, timeout, label):
    t0 = time.time()
    r = subprocess.run(code_or_args, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    print(f"      {label}: exit code {r.returncode}, {time.time() - t0:.0f} s")
    return r

def local_imports(py_file, roots):
    """Local .py files that py_file imports (any import, including inside functions)."""
    try:
        tree = ast.parse(open(py_file, encoding="utf-8", errors="replace").read())
    except Exception:
        return set()
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names: names.add(a.name)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            names.add(n.module)
            for a in n.names: names.add(n.module + "." + a.name)
    found = set()
    for nm in names:
        rel = nm.replace(".", os.sep)
        for root in roots:
            for cand in (os.path.join(root, rel + ".py"), os.path.join(root, rel, "__init__.py")):
                if os.path.isfile(cand): found.add(cand)
    return found

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--int", dest="int_dir", required=True, help="integration project folder (contains config.py, pipeline\\, wrappers\\ ...)")
    ap.add_argument("--ml", dest="ml_dir", required=True, help="ML project folder (value of ML_PROJECT_PATH)")
    ap.add_argument("--dest", required=True, help="new folder to create (must not exist)")
    ap.add_argument("--clip", required=True, help="a short video file WITH an audio track (10-40 s is plenty)")
    ap.add_argument("--entry", default="pipeline.orchestrator", help="module to run (default pipeline.orchestrator)")
    ap.add_argument("--extra", nargs="*", default=[], help="extra files/folders (relative to --int or --ml, prefixed int: or ml:) to include")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()

    I, M, D = [os.path.abspath(x) for x in (a.int_dir, a.ml_dir, a.dest)]
    clip = os.path.abspath(a.clip)
    for p, n in ((I, "--int"), (M, "--ml"), (clip, "--clip")):
        if not os.path.exists(p): sys.exit(f"{n} not found: {p}")
    if os.path.exists(D) and os.listdir(D): sys.exit(f"--dest must not exist or be empty: {D}")
    py = sys.executable
    env = dict(os.environ, ML_PROJECT_PATH=M, PYTHONIOENCODING="utf-8")
    entry_args = ["--source", clip]

    print("[1/5] Tracing a real run (this loads all models; takes about as long as a normal start + the clip)...")
    tmp = tempfile.mkdtemp()
    trace_py, trace_json = os.path.join(tmp, "trace_child.py"), os.path.join(tmp, "trace.json")
    open(trace_py, "w", encoding="utf-8").write(TRACE_CODE)
    r = run_child(py, [py, "-X", "utf8", trace_py, trace_json, a.entry] + entry_args, I, env, a.timeout, "traced run")
    if not os.path.isfile(trace_json):
        print(r.stdout[-3000:]); print(r.stderr[-3000:]); sys.exit("trace failed - the pipeline did not run; fix that first")
    bad = [w for w in ("Traceback", "ModuleNotFoundError", "FileNotFoundError") if w in r.stdout + r.stderr]
    if r.returncode != 0 or bad:
        print((r.stdout + r.stderr)[-3000:]); sys.exit("the traced run reported errors; fix them first (see above)")
    T = json.load(open(trace_json, encoding="utf-8"))
    venv_roots = [T["prefix"], T["base_prefix"]]

    print("[2/5] Working out the file list...")
    def is_noise(p):
        low = norm(p)
        return ("__pycache__" in low or low.endswith((".pyc", ".pyo")) or "site-packages" in low
                or any(under(p, v) for v in venv_roots)
                or os.path.isfile(os.path.join(os.path.dirname(p), "pyvenv.cfg")))
    # venv living inside the project folder (e.g. <INT>\integration\Scripts) must never be copied
    venv_inside = set()
    for root in (I, M):
        for dp, dn, fn in os.walk(root):
            if "pyvenv.cfg" in fn:
                venv_inside.add(dp); dn[:] = []
    def in_venv_inside(p): return any(under(p, v) for v in venv_inside)

    files = {}                     # abs path -> (root_tag)
    external = []
    for p in set(T["opened"]) | set(T["modules"]):
        if not os.path.isfile(p) or is_noise(p) or in_venv_inside(p): continue
        if under(p, I): files[os.path.abspath(p)] = "integration"
        elif under(p, M): files[os.path.abspath(p)] = "ml"
        else:
            ext = os.path.splitext(p)[1].lower()
            if ext in (".pt", ".pth", ".pkl", ".json", ".onnx", ".safetensors", ".bin", ".tflite", ".npy", ".yaml", ".yml", ".csv", ".txt") \
               and not under(p, tempfile.gettempdir()) and "windows" not in norm(p).split(os.sep):
                external.append(p)
    # Hugging Face style model folders: native libraries (safetensors) read files without Python's open -> take the whole folder
    for p in list(files):
        d = os.path.dirname(p)
        if os.path.isfile(os.path.join(d, "config.json")) and not p.endswith(".py"):
            for dp, _dn, fn in os.walk(d):
                for f in fn:
                    files[os.path.abspath(os.path.join(dp, f))] = files[p]
    # lazily imported local modules (closure over every traced .py)
    queue = [p for p in files if p.endswith(".py")]
    while queue:
        p = queue.pop()
        for q in local_imports(p, [I, M]):
            q = os.path.abspath(q)
            if q not in files and not in_venv_inside(q):
                files[q] = "integration" if under(q, I) else "ml"; queue.append(q)
    # package __init__.py for every directory that holds a copied .py (keeps imports identical)
    for p in list(files):
        if p.endswith(".py"):
            d, root = os.path.dirname(p), (I if files[p] == "integration" else M)
            while norm(d) != norm(root) and under(d, root):
                ini = os.path.join(d, "__init__.py")
                if os.path.isfile(ini): files.setdefault(ini, files[p])
                d = os.path.dirname(d)
    for e in a.extra:
        tag, _, rel = e.partition(":")
        root = I if tag == "int" else M
        src = os.path.join(root, rel)
        if os.path.isdir(src):
            for dp, _dn, fn in os.walk(src):
                for f in fn:
                    if "__pycache__" not in dp: files[os.path.abspath(os.path.join(dp, f))] = "integration" if tag == "int" else "ml"
        elif os.path.isfile(src): files[os.path.abspath(src)] = "integration" if tag == "int" else "ml"
        else: print(f"      --extra not found: {e}")

    print(f"[3/5] Copying {len(files)} files to {D} ...")
    manifest, total = [], 0
    for p, tag in sorted(files.items()):
        root = I if tag == "integration" else M
        rel = os.path.relpath(p, root)
        dst = os.path.join(D, tag, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
        sz = os.path.getsize(p); total += sz
        manifest.append(f"{tag}\\{rel}\t{sz}\t{sha(p)[:16]}")
    os.makedirs(os.path.join(D, "integration", "logs"), exist_ok=True)
    with open(os.path.join(D, "MANIFEST.txt"), "w", encoding="utf-8") as f:
        f.write("# path\tbytes\tsha256[:16]\n" + "\n".join(manifest) + "\n")
    fr = subprocess.run([py, "-m", "pip", "freeze"], capture_output=True, text=True)
    open(os.path.join(D, "requirements_freeze.txt"), "w", encoding="utf-8").write(fr.stdout)
    open(os.path.join(D, "RUN.ps1"), "w", encoding="utf-8").write(textwrap.dedent(f'''\
        # Run from PowerShell:  .\\RUN.ps1 -Source "rtsp://..."   (extra flags can be appended after -Source)
        param([string]$Source = "0", [Parameter(ValueFromRemainingArguments=$true)]$Rest)
        $ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path
        $env:ML_PROJECT_PATH = Join-Path $ROOT "ml"
        $env:OPENCV_FFMPEG_CAPTURE_OPTIONS = "rtsp_transport;tcp"
        Set-Location (Join-Path $ROOT "integration")
        & "{py}" -m {a.entry} --source $Source @Rest
        '''))
    open(os.path.join(D, "README.txt"), "w", encoding="utf-8").write(textwrap.dedent(f'''\
        Minimal project copy built by make_minimal.py
        integration\\   the integration system (config.py, pipeline\\, fusion\\, wrappers\\, calibration\\, models\\ ...)
        ml\\            the ML project files the ML wrapper needs (ML_PROJECT_PATH points here)
        MANIFEST.txt   every copied file with size and SHA256 prefix
        requirements_freeze.txt   exact package versions of the Python environment used for the trace
        RUN.ps1        starts the pipeline (sets ML_PROJECT_PATH for you)
        The Python environment (venv) is NOT copied: recreate it with  pip install -r requirements_freeze.txt
        (torch needs the CUDA build for your GPU - install torch first from pytorch.org, then the rest).
        Verified with clip: {clip}
        '''))
    print(f"      {total / 1e6:.1f} MB, manifest written")

    ok = None
    if not a.no_verify:
        print("[4/5] Verifying: running the same clip from the COPY ...")
        env2 = dict(env, ML_PROJECT_PATH=os.path.join(D, "ml"))
        r2 = run_child(py, [py, "-X", "utf8", "-m", a.entry] + entry_args, os.path.join(D, "integration"), env2, a.timeout, "copy run")
        out = r2.stdout + r2.stderr
        errs = [w for w in ("Traceback", "ModuleNotFoundError", "FileNotFoundError", "ImportError") if w in out]
        ran = ("Fusion #" in out) or ("fusion" in out.lower() and r2.returncode == 0)
        ok = (r2.returncode == 0 and not errs and ran)
        if not ok:
            print(out[-3500:])
    print("[5/5] Summary")
    if external:
        print("      Files read from OUTSIDE both project folders (not copied; make sure they exist on any other machine):")
        for p in sorted(set(external))[:25]: print("        ", p)
    if ok is None: print("      verification skipped")
    else: print("      VERIFY: " + ("PASS - the copy runs on its own" if ok else "FAIL - see output above; add the missing file with --extra and re-run"))
    print(f"      Folder: {D}")

if __name__ == "__main__":
    main()