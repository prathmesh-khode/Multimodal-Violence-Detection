# test_ml_fanout.py
"""
Standalone test for EventManager's ML fan-out fix (event_manager_FULL_fixed.py).
No dependency on real models/fusion_engine -- uses stand-in fuse_fn/
on_event_resolved so this can run anywhere, including right here, before
you ever touch the real pipeline.

Run from the directory containing the fixed event_manager.py:
    python test_ml_fanout.py
"""

import sys
sys.path.insert(0, ".")

from pipeline.event_manager import EventManager, EventRecord, EventStatus


def make_fuse_fn():
    def fuse_fn(event: EventRecord):
        # trivial stand-in: average whatever raw scores are present
        scores = [p.score for p in event.predictions.values()]
        event.fused_score = sum(scores) / len(scores)
    return fuse_fn


resolved_order = []

def on_event_resolved(event: EventRecord):
    resolved_order.append((event.event_id, event.status.value,
                           sorted(event.predictions.keys())))


def test_basic_fanout():
    """One wide ML window should satisfy ml for every 1s event it spans,
    and events should resolve once dl/ast ALSO arrive for each of them."""
    resolved_order.clear()
    em = EventManager(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved,
                      required_models=("dl", "ml", "ast"))

    # dl and ast submit normally, once per 1s event, for events 0..5
    for eid in range(6):
        em.submit_prediction("dl", 0.1, float(eid), float(eid + 1), 50.0)
        em.submit_prediction("ast", 0.1, float(eid), float(eid + 1), 80.0)

    # before ml arrives, nothing should be resolved yet
    assert len(resolved_order) == 0, f"expected nothing resolved yet, got {resolved_order}"

    # ONE wide ml submission spanning the whole 6-second gap
    em.submit_prediction("ml", 0.9, 0.0, 6.64, 4900.0)

    # all six events (0..5) should now be resolved, in chronological order
    ids = [r[0] for r in resolved_order]
    assert ids == [0, 1, 2, 3, 4, 5], f"expected [0..5] resolved in order, got {ids}"
    for eid, status, models in resolved_order:
        assert status == "COMPLETED", f"event {eid} was {status}, expected COMPLETED"
        assert models == ["ast", "dl", "ml"], f"event {eid} missing a model: {models}"

    print("test_basic_fanout: PASS")


def test_continuous_across_calls():
    """Two consecutive wide ML windows should cover a continuous run of
    events with no gaps and no overlaps."""
    resolved_order.clear()
    em = EventManager(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved,
                      required_models=("dl", "ml", "ast"))

    for eid in range(12):
        em.submit_prediction("dl", 0.1, float(eid), float(eid + 1), 50.0)
        em.submit_prediction("ast", 0.1, float(eid), float(eid + 1), 80.0)

    em.submit_prediction("ml", 0.9, 0.0, 6.64, 4900.0)
    em.submit_prediction("ml", 0.9, 6.64, 12.70, 4900.0)

    ids = [r[0] for r in resolved_order]
    assert ids == list(range(12)), f"expected 0..11 continuous, got {ids}"
    print("test_continuous_across_calls: PASS")


def test_short_ml_window_not_fanned_out():
    """A normal-cadence ml submission (span <= threshold) should behave
    EXACTLY like the original single-event logic -- no fan-out.

    NOTE: _drain_chronological only emits starting from event 0 onward
    (self._next_to_emit starts at 0) -- it will NOT emit event 5 until
    events 0-4 have also resolved, by design (Section 5's chronological
    ordering guarantee). So this test must populate events 0..5, not
    jump straight to event 5 in isolation -- caught by actually running
    this test (see conversation) rather than assumed.
    """
    resolved_order.clear()
    em = EventManager(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved,
                      required_models=("dl", "ml", "ast"))

    for eid in range(5):
        em.submit_prediction("dl", 0.1, float(eid), float(eid + 1), 50.0)
        em.submit_prediction("ast", 0.1, float(eid), float(eid + 1), 80.0)
        em.submit_prediction("ml", 0.1, float(eid) + 0.3, float(eid + 1), 300.0)

    resolved_order.clear()  # only care about event 5 itself below

    em.submit_prediction("dl", 0.1, 5.0, 6.0, 50.0)
    em.submit_prediction("ast", 0.1, 5.0, 6.0, 80.0)
    em.submit_prediction("ml", 0.1, 5.3, 6.0, 300.0)  # normal short window, same event as dl/ast

    assert len(resolved_order) == 1, f"expected exactly 1 event resolved, got {resolved_order}"
    eid, status, models = resolved_order[0]
    assert eid == 5, f"expected event 5, got {eid}"
    assert status == "COMPLETED"
    print("test_short_ml_window_not_fanned_out: PASS")


def test_missing_ml_still_fails_without_fanout():
    """Sanity: if ml NEVER submits at all, events still correctly fail at
    finalize_end_of_video -- the fix doesn't accidentally make ml optional."""
    resolved_order.clear()
    em = EventManager(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved,
                      required_models=("dl", "ml", "ast"))

    for eid in range(3):
        em.submit_prediction("dl", 0.1, float(eid), float(eid + 1), 50.0)
        em.submit_prediction("ast", 0.1, float(eid), float(eid + 1), 80.0)

    em.finalize_end_of_video(last_event_id=2)

    ids_statuses = [(r[0], r[1]) for r in resolved_order]
    assert all(s == "FAILED" for _, s in ids_statuses), \
        f"expected all FAILED (missing ml), got {ids_statuses}"
    print("test_missing_ml_still_fails_without_fanout: PASS")


def test_fanout_skips_already_terminal_event():
    """If one event in the gap already FAILED (e.g. dl errored on it),
    the ml fan-out should skip writing into it, not resurrect it."""
    resolved_order.clear()
    em = EventManager(fuse_fn=make_fuse_fn(), on_event_resolved=on_event_resolved,
                      required_models=("dl", "ml", "ast"))

    for eid in range(4):
        em.submit_prediction("dl", 0.1, float(eid), float(eid + 1), 50.0)
        em.submit_prediction("ast", 0.1, float(eid), float(eid + 1), 80.0)

    # event 2 fails independently (e.g. dl threw on that window in reality;
    # here we simulate by marking it directly)
    em.mark_submission_error("dl", 2, "simulated failure")

    em.submit_prediction("ml", 0.9, 0.0, 4.5, 4900.0)  # spans events 0..3

    statuses = {eid: status for eid, status, _ in resolved_order}
    assert statuses[2] == "FAILED", f"event 2 should stay FAILED, got {statuses[2]}"
    assert statuses[0] == "COMPLETED" and statuses[1] == "COMPLETED"
    assert statuses[3] == "COMPLETED"
    print("test_fanout_skips_already_terminal_event: PASS")


if __name__ == "__main__":
    test_basic_fanout()
    test_continuous_across_calls()
    test_short_ml_window_not_fanned_out()
    test_missing_ml_still_fails_without_fanout()
    test_fanout_skips_already_terminal_event()
    print("\nAll tests passed.")