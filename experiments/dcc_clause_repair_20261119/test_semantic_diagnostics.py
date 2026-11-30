import json

import pytest

from slime_plugins.stackplanner.semantic_diagnostics import native_semantic_event, semantic_review_counts


def event(status, attempt=1, **extra):
    return native_semantic_event("custom", {"type": "clause_semantic_review", "diagnostic": {
        "status": status, "attempt": attempt, "candidate_items": 3, **extra}})


def test_semantic_review_telemetry_never_exports_source_or_model_content():
    secret = "private document or model content"
    result = event("requested", scope=secret, source=secret, candidate_kind="raw_final", reason=secret)
    assert secret not in json.dumps(result)
    assert result["diagnostic"] == {"status": "requested", "attempt": 1,
                                    "candidate_items": 3, "candidate_kind": "raw_final"}
    assert native_semantic_event("values", {"type": "clause_semantic_review"}) is None
    assert event("model_claimed_verified") is None


@pytest.mark.parametrize("fields", [
    {"attempt": True}, {"attempt": 2}, {"candidate_items": -1}, {"candidate_items": True},
])
def test_invalid_native_counter_values_are_rejected(fields):
    assert event("requested", **fields) is None


def test_review_event_counts_distinguish_model_completion_and_missing_source():
    rows = [event("requested"), event("completed"),
            event("exhausted", attempt=0, reason="complete_original_read_unavailable"),
            event("requested"), event("exhausted", reason="no_qualified_candidate_after_request")]
    counts = semantic_review_counts(rows)
    assert counts == {"semantic_review_events": 5, "semantic_review_requests": 2,
                      "semantic_review_completed": 1, "semantic_review_exhausted": 2,
                      "semantic_review_unavailable": 1, "semantic_review_pending": 0}
    assert event("completed", attempt=0) is None
    assert semantic_review_counts([event("requested")])["semantic_review_pending"] == 1
