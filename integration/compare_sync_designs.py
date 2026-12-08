# compare_sync_designs.py
"""
Runs BOTH synchronization designs on the SAME video and diffs the
results, so you can compare:

  1. orchestrator_event_sync.py  -- fixed 1-second grid + ML fan-out
     (ML throttled to ML_TRIGGER_INTERVAL_S=6.0s, one score reused
     across every 1s event in that gap)
  2. orchestrator_ml_paced.py    -- no grid, no throttle, no fan-out
     (ML runs back-to-back; one fusion event per real ML completion,
     using DL/AST's freshest score at that moment)

Both write CSVs with the IDENTICAL FIELDNAMES schema (confirmed against
the real pipeline/event_logger.py), so this script can load both with
pandas (or the csv module, if pandas isn't available) and compare
directly: event counts, failure counts/reasons, fused_score traces,
alert_state transitions, and overall wall-clock run time.

USAGE (run from D:\\integration_system\\integration\\):
    python compare_sync_designs.py --video path\\to\\clip.mp4

This runs each orchestrator as a SEPARATE subprocess (not imported
in-process), because both define a main() with sys.argv-based
argparse and both spin up real threads/GPU models -- running them
back-to-back as subprocesses avoids any state leaking between the two
runs (e.g. CUDA context, thread pools, file handles) that could bias
the comparison.
"""

import argparse
import csv
import os
import subprocess
import sys
import time


def run_orchestrator(module: str, video: str, csv_path: str, extra_args=None):
    """Runs one orchestrator module as a subprocess, capturing wall time
    and stdout/stderr. Returns (wall_seconds, returncode, stdout_tail)."""
    cmd = [sys.executable, "-m", module, "--source", video, "--event-csv", csv_path]
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n{'=' * 70}\nRunning: {' '.join(cmd)}\n{'=' * 70}")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = time.time() - t0

    # Print the tail of stdout so you can see per-event lines, run summary
    tail_lines = result.stdout.strip().splitlines()[-25:]
    print("\n".join(tail_lines))
    if result.returncode != 0:
        print(f"\n!!! {module} exited with code {result.returncode}")
        print("stderr tail:")
        print("\n".join(result.stderr.strip().splitlines()[-25:]))

    return wall_s, result.returncode


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows, label):
    total = len(rows)
    completed = [r for r in rows if r["event_status"] == "COMPLETED"]
    failed = [r for r in rows if r["event_status"] == "FAILED"]

    print(f"\n--- {label} ---")
    print(f"  Total rows (events)     : {total}")
    print(f"  Completed               : {len(completed)}")
    print(f"  Failed                  : {len(failed)}")
    if failed:
        reasons = {}
        for r in failed:
            # bucket by a short prefix of the error so similar errors group
            key = (r["error"] or "")[:40]
            reasons[key] = reasons.get(key, 0) + 1
        print("  Failure reasons:")
        for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"    [{count:>3}x] {reason}")

    if completed:
        spans = [float(r["end_time"]) - float(r["start_time"]) for r in completed]
        fused = [float(r["fused_score"]) for r in completed if r["fused_score"]]
        print(f"  Event span (s)          : min={min(spans):.2f} "
             f"max={max(spans):.2f} mean={sum(spans)/len(spans):.2f}")
        if fused:
            print(f"  fused_score             : min={min(fused):.3f} "
                 f"max={max(fused):.3f} mean={sum(fused)/len(fused):.3f}")
        violent = [r for r in completed if r.get("event_decision") == "violent"]
        print(f"  'violent' decisions      : {len(violent)} / {len(completed)} "
             f"({100*len(violent)/len(completed):.0f}%)")

        # unique ml_score values -- the key signature of fan-out (few
        # unique values reused many times) vs ml-paced (every completed
        # event has its OWN unique ml_score, one per row)
        ml_scores = [r["ml_score"] for r in completed if r["ml_score"]]
        unique_ml = len(set(ml_scores))
        print(f"  Unique ml_score values   : {unique_ml} / {len(ml_scores)} rows "
             f"({'fan-out: ML reused across multiple events' if unique_ml < len(ml_scores) * 0.9 else 'ml-paced: ~1 unique ml_score per event, as expected'})")

    return {
        "total": total, "completed": len(completed), "failed": len(failed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--fanout-csv", default="logs/compare_fanout.csv")
    ap.add_argument("--mlpaced-csv", default="logs/compare_mlpaced.csv")
    args = ap.parse_args()

    fanout_wall_s, fanout_rc = run_orchestrator(
        "pipeline.orchestrator_event_sync", args.video, args.fanout_csv)

    mlpaced_wall_s, mlpaced_rc = run_orchestrator(
        "pipeline.orchestrator_ml_paced", args.video, args.mlpaced_csv)

    fanout_rows = load_csv(args.fanout_csv)
    mlpaced_rows = load_csv(args.mlpaced_csv)

    print("\n" + "#" * 70)
    print("# COMPARISON SUMMARY")
    print("#" * 70)

    print(f"\nWall-clock run time:")
    print(f"  Fixed-grid + fan-out : {fanout_wall_s:.1f}s (exit code {fanout_rc})")
    print(f"  ML-paced             : {mlpaced_wall_s:.1f}s (exit code {mlpaced_rc})")

    fanout_stats = summarize(fanout_rows, "Fixed-grid + fan-out (orchestrator_event_sync.py)")
    mlpaced_stats = summarize(mlpaced_rows, "ML-paced (orchestrator_ml_paced.py)")

    print("\n" + "-" * 70)
    print("Interpretation guide:")
    print("  - Fixed-grid should show MANY rows (~1 per second of video),")
    print("    with ml_score repeating across runs of ~4-6 consecutive rows.")
    print("  - ML-paced should show FEWER rows (~1 per ML inference, so")
    print("    video_duration / ~1.5-3.5s), each with a UNIQUE ml_score.")
    print("  - Both should show 0 'missing ml' failures. Fixed-grid's only")
    print("    expected failure is event 0 (ast needs ~10s context to")
    print("    produce its first score). ML-paced's only expected failure")
    print("    (if any) is its own first event, for the same ast-warmup")
    print("    reason, via the 'missing dl/ast at time of ML completion'")
    print("    message.")
    print("  - Compare mean fused_score and 'violent' decision rate between")
    print("    the two -- they should be in the same ballpark (same video,")
    print("    same underlying model scores) even though event boundaries")
    print("    and counts differ structurally.")


if __name__ == "__main__":
    main()