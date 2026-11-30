"""Allowlisted native quote telemetry; graph/tool contents must never be copied."""

from __future__ import annotations

from collections.abc import Mapping

ISSUE_REASONS = ("unmatched_outer_wrapper", "unmatched_line_prefix", "not_verbatim_source")
SOURCE_FAILURE_REASONS = ("complete_original_read_unavailable", "conflicting_original_reads")


def native_quote_event(kind, payload):
    if kind != "custom" or not isinstance(payload, Mapping) or payload.get("type") != "clause_quote_review":
        return None
    raw = payload.get("diagnostic")
    if not isinstance(raw, Mapping) or raw.get("status") not in {"checked", "unavailable"}:
        return None
    diagnostic = {"status": raw["status"]}
    for key in ("checked_items", "attempt"):
        value = raw.get(key)
        if type(value) is int and value >= 0:
            diagnostic[key] = value
    for key in ("feedback", "exhausted"):
        if type(raw.get(key)) is bool:
            diagnostic[key] = raw[key]
    indices = raw.get("unmatched_indices")
    if isinstance(indices, list):
        diagnostic["unmatched_indices"] = [index for index in indices if type(index) is int and index >= 0]
    if raw.get("reason") in SOURCE_FAILURE_REASONS:
        diagnostic["reason"] = raw["reason"]
    issues = raw.get("issues")
    if isinstance(issues, list):
        allowed_indices = set(diagnostic.get("unmatched_indices", []))
        diagnostic["issues"] = []
        for item in issues:
            if (isinstance(item, Mapping) and type(item.get("index")) is int
                    and item["index"] in allowed_indices and item.get("reason") in ISSUE_REASONS):
                entry = {"index": item["index"], "reason": item["reason"]}
                if entry not in diagnostic["issues"]:
                    diagnostic["issues"].append(entry)
    return {"type": "clause_quote_review", "diagnostic": diagnostic}


def quote_review_counts(events):
    return {
        "quote_review_events": len(events),
        "quote_review_checked": sum(event["diagnostic"]["status"] == "checked" for event in events),
        "quote_review_feedback_requests": sum(event["diagnostic"].get("feedback", False) for event in events),
        "quote_review_exhausted": sum(event["diagnostic"].get("exhausted", False) for event in events),
        "quote_review_unavailable": sum(event["diagnostic"]["status"] == "unavailable" for event in events),
        "quote_review_flagged_items": sum(len(event["diagnostic"].get("unmatched_indices", [])) for event in events),
        **{"quote_issue_" + reason: sum(
            item["reason"] == reason for event in events
            for item in event["diagnostic"].get("issues", [])
        ) for reason in ISSUE_REASONS},
    }
