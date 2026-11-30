"""Grammar observations retain counts without copying arbitrary native data."""

import json

import pytest

from slime_plugins.stackplanner.syntax_diagnostics import native_syntax_event, syntax_grammar_counts


def test_grammar_telemetry_never_copies_source_prediction_or_arbitrary_metadata():
    secret = "private source and prediction"
    event = native_syntax_event("custom", {"type": "clause_syntax_grammar", "action_id": secret,
        "diagnostic": {"status": "applied", "attempt": 1, "backend": "sglang", "scope": secret,
                       "reason": secret, "source": secret, "prediction": secret}})
    assert event == {"type": "clause_syntax_grammar", "diagnostic": {
        "status": "applied", "attempt": 1, "backend": "sglang"}}
    assert secret not in json.dumps(event)


@pytest.mark.parametrize("change", [{"status": "model_claim"}, {"attempt": True}, {"attempt": -1},
                                     {"backend": "private endpoint"}])
def test_malformed_grammar_observations_do_not_enter_metric_counts(change):
    payload = {"type": "clause_syntax_grammar", "diagnostic": {
        "status": "applied", "attempt": 1, "backend": "sglang", **change}}
    assert native_syntax_event("custom", payload) is None


def test_grammar_response_receipt_is_distinct_from_constraint_application():
    events = [native_syntax_event("custom", {"type": "clause_syntax_grammar", "diagnostic": {
        "status": status, "attempt": 1, "backend": "sglang"}})
        for status in ("guard_skip", "applied", "response_received")]
    assert syntax_grammar_counts(events) == {"syntax_grammar_events": 3,
        "syntax_grammar_applied": 1, "syntax_grammar_guard_skip": 1, "syntax_grammar_response_received": 1}


@pytest.mark.parametrize("reason", ("source_not_visible", "stale_nomination", "stopped"))
def test_guard_diagnostic_keeps_only_the_enumerated_reason(reason):
    event = native_syntax_event("custom", {"type": "clause_syntax_grammar", "diagnostic": {
        "status": "guard_skip", "attempt": 1, "backend": "none", "reason": reason}})
    assert event["diagnostic"]["reason"] == reason


@pytest.mark.parametrize("phase", ("format", "semantic", "quote"))
def test_existing_review_phase_reaches_observations_without_arbitrary_fields(phase):
    event = native_syntax_event("custom", {"type": "clause_syntax_grammar", "diagnostic": {
        "status": "response_received", "attempt": 1, "backend": "sglang", "phase": phase,
        "source": "private source", "prediction": "private prediction"}})
    assert event == {"type": "clause_syntax_grammar", "diagnostic": {
        "status": "response_received", "attempt": 1, "backend": "sglang", "phase": phase}}


def test_unrecognized_phase_is_not_copied_to_observations():
    event = native_syntax_event("custom", {"type": "clause_syntax_grammar", "diagnostic": {
        "status": "applied", "attempt": 1, "backend": "sglang", "phase": "private text"}})
    assert "phase" not in event["diagnostic"]
