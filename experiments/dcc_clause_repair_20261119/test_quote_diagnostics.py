import json

from slime_plugins.stackplanner.quote_diagnostics import native_quote_event, quote_review_counts


def test_native_quote_telemetry_never_copies_model_or_tool_contents():
    secret = "private tool content must never enter diagnostic output"
    payload = {"type": "clause_quote_review", "action_id": secret,
               "content": secret, "diagnostic": {"status": "checked", "checked_items": 2,
               "unmatched_indices": [0, secret, True, -1], "attempt": 1,
               "feedback": True, "exhausted": False, "reason": secret, "source": secret}}
    event = native_quote_event("custom", payload)
    assert secret not in json.dumps(event)
    assert event["diagnostic"]["unmatched_indices"] == [0]
    assert native_quote_event("custom", {"type": "tool_result", "content": secret}) is None
    assert native_quote_event("values", payload) is None
    assert native_quote_event("custom", {"type": "clause_quote_review", "diagnostic": {"status": secret}}) is None


def test_native_quote_counts_distinguish_feedback_exhaustion_and_missing_evidence():
    events = [native_quote_event("custom", {"type": "clause_quote_review", "diagnostic": value})
              for value in [{"status": "checked", "feedback": True},
                            {"status": "checked", "exhausted": True},
                            {"status": "unavailable"}]]
    assert quote_review_counts(events) == {
        "quote_review_events": 3, "quote_review_checked": 2,
        "quote_review_feedback_requests": 1, "quote_review_exhausted": 1,
        "quote_review_unavailable": 1, "quote_review_flagged_items": 0,
        "quote_issue_unmatched_outer_wrapper": 0, "quote_issue_unmatched_line_prefix": 0,
        "quote_issue_not_verbatim_source": 0,
    }


def test_native_issue_reasons_are_content_free_bound_to_flagged_indices_and_counted():
    secret = "private document or model content"
    event = native_quote_event("custom", {"type": "clause_quote_review", "diagnostic": {
        "status": "checked", "unmatched_indices": [0, 2], "issues": [
            {"index": 0, "reason": "unmatched_outer_wrapper", "replacement": secret},
            {"index": 0, "reason": "unmatched_outer_wrapper"},
            {"index": 2, "reason": "not_verbatim_source"},
            {"index": 1, "reason": "unmatched_line_prefix"},
            {"index": True, "reason": "unmatched_outer_wrapper"},
            {"index": 2, "reason": secret},
        ]}})
    assert secret not in json.dumps(event)
    assert event["diagnostic"]["issues"] == [
        {"index": 0, "reason": "unmatched_outer_wrapper"},
        {"index": 2, "reason": "not_verbatim_source"}]
    counts = quote_review_counts([event])
    assert counts["quote_review_flagged_items"] == 2
    assert counts["quote_issue_unmatched_outer_wrapper"] == 1
    assert counts["quote_issue_not_verbatim_source"] == 1
    assert counts["quote_issue_unmatched_line_prefix"] == 0
