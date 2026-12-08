# test_ml_paced.py
"""
Standalone test for EventManagerMLPaced. No real models/fusion_engine
needed -- uses stand-in fuse_fn/on_event_resolved. Run directly:

    python test_ml_paced.py
"""

import sys
sys.path.insert(0, ".")

from pipeline.event_manager_ml_paced import EventManagerMLPaced, FusionEvent


def make_fuse_fn():
    def fuse_fn(event: FusionEvent):
        event.fused_score = (event.dl.score + event.ml.score + event.ast.score) / 3.0
    return fuse_fn


resolved = []

def on_event_resolved(event: FusionEvent):
    resolved.append(event)


def test_basic_cycle():
    """DL/AST update several times; one ML completion should fuse using
    the FRESHEST dl/ast at that moment, and cover [0, ml_end)."""
    resolved.clear()
    em = EventManagerMLPaced(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved)

    em.update_latest("dl", 0.1, 0.0, 1.0, 20.0)
    em.update_latest("ast", 0.2, 0.0, 1.0, 80.0)
    em.update_latest("dl", 0.3, 1.0, 2.0, 20.0)   # freshest dl by the time ml completes
    em.update_latest("ast", 0.4, 1.0, 2.0, 80.0)   # freshest ast by the time ml completes

    em.submit_ml_result(0.9, 0.0, 3.4, 3400.0)

    assert len(resolved) == 1, f"expected 1 event, got {len(resolved)}"
    ev = resolved[0]
    assert ev.status == "COMPLETED"
    assert ev.event_id == 0
    assert ev.start_time == 0.0 and ev.end_time == 3.4
    assert ev.dl.score == 0.3, f"should use FRESHEST dl (0.3), got {ev.dl.score}"
    assert ev.ast.score == 0.4, f"should use FRESHEST ast (0.4), got {ev.ast.score}"
    assert ev.ml.score == 0.9
    assert abs(ev.fused_score - (0.3 + 0.9 + 0.4) / 3.0) < 1e-9
    assert len(ev.dl_samples_in_span) == 2, "both dl samples should be logged for diagnostics"
    assert len(ev.ast_samples_in_span) == 2
    print("test_basic_cycle: PASS")


def test_second_cycle_starts_where_first_ended():
    """Two consecutive ML completions should produce two CONTIGUOUS
    events with no gap/overlap in start_time/end_time."""
    resolved.clear()
    em = EventManagerMLPaced(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved)

    em.update_latest("dl", 0.1, 0.0, 1.0, 20.0)
    em.update_latest("ast", 0.1, 0.0, 1.0, 80.0)
    em.submit_ml_result(0.5, 0.0, 3.4, 3400.0)

    em.update_latest("dl", 0.2, 3.4, 4.4, 20.0)
    em.update_latest("ast", 0.2, 3.4, 4.4, 80.0)
    em.submit_ml_result(0.6, 3.4, 6.9, 3500.0)

    assert len(resolved) == 2
    ev0, ev1 = resolved
    assert ev0.start_time == 0.0 and ev0.end_time == 3.4
    assert ev1.start_time == 3.4 and ev1.end_time == 6.9, \
        f"second event should start exactly where first ended, got {ev1.start_time}"
    assert ev1.event_id == 1
    print("test_second_cycle_starts_where_first_ended: PASS")


def test_ml_never_waits_missing_dl_ast_fails_cleanly():
    """If ML completes before DL/AST have EVER produced anything, the
    event should FAIL cleanly (not crash, not hang)."""
    resolved.clear()
    em = EventManagerMLPaced(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved)

    em.submit_ml_result(0.5, 0.0, 2.0, 2000.0)  # no dl/ast ever submitted

    assert len(resolved) == 1
    ev = resolved[0]
    assert ev.status == "FAILED"
    assert "dl" in ev.error and "ast" in ev.error
    print("test_ml_never_waits_missing_dl_ast_fails_cleanly: PASS")


def test_diagnostic_samples_reset_each_cycle():
    """dl_samples_in_span / ast_samples_in_span should only contain
    samples since the LAST ml completion, not accumulate across cycles."""
    resolved.clear()
    em = EventManagerMLPaced(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved)

    em.update_latest("dl", 0.1, 0.0, 1.0, 20.0)
    em.update_latest("ast", 0.1, 0.0, 1.0, 80.0)
    em.submit_ml_result(0.5, 0.0, 3.0, 3000.0)

    em.update_latest("dl", 0.2, 3.0, 4.0, 20.0)
    em.update_latest("ast", 0.2, 3.0, 4.0, 80.0)
    em.submit_ml_result(0.6, 3.0, 5.0, 2000.0)

    ev0, ev1 = resolved
    assert len(ev0.dl_samples_in_span) == 1
    assert len(ev1.dl_samples_in_span) == 1, \
        f"second event should only see samples since the first ml completion, got {len(ev1.dl_samples_in_span)}"
    print("test_diagnostic_samples_reset_each_cycle: PASS")


def test_fusion_error_marks_failed_not_crash():
    """If fuse_fn raises, the event should be marked FAILED, not crash
    the caller."""
    resolved.clear()

    def bad_fuse_fn(event):
        raise ValueError("simulated fusion bug")

    em = EventManagerMLPaced(fuse_fn=bad_fuse_fn, on_event_resolved=on_event_resolved)
    em.update_latest("dl", 0.1, 0.0, 1.0, 20.0)
    em.update_latest("ast", 0.1, 0.0, 1.0, 80.0)
    em.submit_ml_result(0.5, 0.0, 2.0, 2000.0)

    assert len(resolved) == 1
    assert resolved[0].status == "FAILED"
    assert "simulated fusion bug" in resolved[0].error
    print("test_fusion_error_marks_failed_not_crash: PASS")


if __name__ == "__main__":
    test_basic_cycle()
    test_second_cycle_starts_where_first_ended()
    test_ml_never_waits_missing_dl_ast_fails_cleanly()
    test_diagnostic_samples_reset_each_cycle()
    test_fusion_error_marks_failed_not_crash()
    print("\nAll tests passed.")