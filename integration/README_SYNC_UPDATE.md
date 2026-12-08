# Per-second synchronization update

Adds a `--fusion-mode per_second` option alongside the existing live
(anchor-based) fusion loop. Replace these two files in `integration/`:

    integration/pipeline/stream_buffers.py
    integration/pipeline/orchestrator.py

`pipeline/rtsp_capture.py` and `fusion/fusion_engine.py` are unchanged
from the previous patch; included for completeness.

## What this adds

`--fusion-mode live` (default): unchanged. Fuses as soon as a fresh,
source-interval-overlapping prediction appears. Lowest latency — use for
RTSP / live alerting.

`--fusion-mode per_second`: walks the video second-by-second and produces
exactly ONE fused result per second, built from whichever DL/ML/AST window
best overlaps that second (most source-interval overlap wins). AST's 10s
context window naturally resolves to "the most recent AST score available
by that second," which is the right read for a model whose output is
"violence given context so far," not "violence in exactly this second."

```
python -m pipeline.orchestrator --source clip.mp4 --fusion-mode per_second --per-second-csv results.csv
```

Each CSV row: `second, fused, smoothed, state, {model}_score, {model}_window`
for dl/ast/ml — one row per second, ready for a report or for comparing
against ground-truth per-second labels.

## The trade-off, stated plainly

A second's result can only be finalized once the SLOWEST relevant model has
plausibly produced a window covering it — by default `lag_seconds=1.5`
(tunable via `config.PER_SECOND_LAG_S`). That means results for the live
edge of a stream are always ~1-2s behind, by design: the alternative is
leaving a model out, which per_second mode intentionally avoids in favor of
a deterministic one-row-per-second record. Don't use this mode where alert
latency matters — use `live` (the default) there instead.

**End-of-file tail:** the last `lag_seconds` of a finite clip can never
satisfy the lag requirement (there's no future data coming), so those
seconds are finalized at end-of-file using whatever coverage already
exists, marked `(tail)` in the console output. Verified this covers every
second of an 8s test clip with no seconds silently dropped.

## Verified in this session (sandboxed, stand-in models only)

- Per-second binning logic tested directly against ~50 synthetic,
  randomized DL windows: correctly selects the best-overlapping window
  per second from among 6-10 candidates, no repeated/stuck values.
- Full run on an 8s test clip: 8/8 seconds produced a result (2 via the
  tail-finalization path), CSV output correct, process exits cleanly
  (code 0), no hang.
- `--fusion-mode live` regression-checked unaffected (same ~55 fusion
  events as before this change) — the SharedScoreState history addition
  needed for per_second mode doesn't alter live mode's behavior.
- NOT tested: your real DLWrapper/ASTWrapper/MLWrapper, calibrators, or
  AlertLogger. Only fast/fixed stand-ins were exercised.

## Suggested check on your side

Run `--fusion-mode per_second` on a longer real clip (30s+) with
`--per-second-csv out.csv` and open the CSV: confirm `*_window` columns
show plausible, non-overlapping-with-themselves time ranges advancing
second by second, and that AST's score changes meaningfully across rows
rather than looking frozen (if it's frozen, that points back to the
AST/audio issue from earlier in this session, not this fusion logic).
