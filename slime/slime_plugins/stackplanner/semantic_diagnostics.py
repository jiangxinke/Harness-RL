"""Content-free telemetry for the native optional one-pass semantic review."""

from collections.abc import Mapping

STATUSES = ("requested", "completed", "exhausted")
CANDIDATE_KINDS = ("raw_final", "write_file", "file_receipt", "artifact_content")
REASONS = ("complete_original_read_unavailable", "conflicting_original_reads",
           "no_qualified_candidate_after_request", "file_not_rewritten_after_request")


def native_semantic_event(kind, payload):
    if kind != "custom" or not isinstance(payload, Mapping) or payload.get("type") != "clause_semantic_review":
        return None
    raw = payload.get("diagnostic")
    if not isinstance(raw, Mapping) or raw.get("status") not in STATUSES:
        return None
    attempt, count = raw.get("attempt"), raw.get("candidate_items")
    if type(attempt) is not int or attempt not in (0, 1) or type(count) is not int or count < 0:
        return None
    if raw["status"] in ("requested", "completed") and attempt != 1:
        return None
    diagnostic = {"status": raw["status"], "attempt": attempt, "candidate_items": count}
    if raw.get("candidate_kind") in CANDIDATE_KINDS:
        diagnostic["candidate_kind"] = raw["candidate_kind"]
    if raw.get("reason") in REASONS:
        diagnostic["reason"] = raw["reason"]
    return {"type": "clause_semantic_review", "diagnostic": diagnostic}


def semantic_review_counts(events):
    requests = sum(event["diagnostic"]["status"] == "requested" for event in events)
    completed = sum(event["diagnostic"]["status"] == "completed" for event in events)
    exhausted = sum(event["diagnostic"]["status"] == "exhausted" for event in events)
    terminal_after_request = sum(event["diagnostic"]["status"] in ("completed", "exhausted")
                                 and event["diagnostic"]["attempt"] == 1 for event in events)
    return {
        "semantic_review_events": len(events), "semantic_review_requests": requests,
        "semantic_review_completed": completed, "semantic_review_exhausted": exhausted,
        "semantic_review_unavailable": sum(event["diagnostic"].get("reason") in REASONS[:2] for event in events),
        "semantic_review_pending": max(0, requests - terminal_after_request),
    }
