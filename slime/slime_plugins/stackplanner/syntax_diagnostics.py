"""Content-free observations of opt-in native syntax grammar requests.

An applied request is not proof that a serving backend enforced its grammar.
"""

from collections.abc import Mapping

STATUSES = ("applied", "guard_skip", "response_received")
PHASES = ("format", "semantic", "quote")
REASONS = ("unsupported_provider", "source_not_visible", "pending_tools",
           "existing_constraint", "context_unverified", "already_used",
           "stale_nomination", "stopped")


def native_syntax_event(kind, payload):
    if kind != "custom" or not isinstance(payload, Mapping) or payload.get("type") != "clause_syntax_grammar":
        return None
    raw = payload.get("diagnostic")
    if not isinstance(raw, Mapping) or raw.get("status") not in STATUSES:
        return None
    attempt = raw.get("attempt")
    if type(attempt) is not int or attempt < 0 or raw.get("backend") not in ("sglang", "none"):
        return None
    diagnostic = {"status": raw["status"], "attempt": attempt, "backend": raw["backend"]}
    if raw.get("phase") in PHASES:
        diagnostic["phase"] = raw["phase"]
    if raw.get("reason") in REASONS:
        diagnostic["reason"] = raw["reason"]
    return {"type": "clause_syntax_grammar", "diagnostic": diagnostic}


def syntax_grammar_counts(events):
    return {
        "syntax_grammar_events": len(events),
        **{"syntax_grammar_" + status: sum(event["diagnostic"]["status"] == status for event in events)
           for status in STATUSES},
    }
