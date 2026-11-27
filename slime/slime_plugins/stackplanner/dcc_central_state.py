"""Recover the Central control state from the effective model request."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

_CONTEXT = "sp_task_memory_context"
_CONTROLS = {
    "sp_artifact_finalization_required": "sp-artifact-finalization-required",
    "sp_artifact_recovery_required": "sp-artifact-recovery-required",
    "sp_clarification_required": "sp-clarification-required",
    "sp_conversational_finalization_required": "sp-conversational-finalization-required",
    "sp_delegate_recovery_exhausted": "sp-delegate-recovery-exhausted",
    "sp_direct_answer_required": "sp-direct-answer-required",
    "sp_report_finalization_required": "sp-report-finalization-required",
    "sp_report_recovery_exhausted": "sp-report-recovery-exhausted",
}
_LABEL = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_HASH = re.compile(r"[a-f0-9]{64}")
_VOLATILE_ID = re.compile(
    r"\b(?:(?:spact|spmem|spart|call)_[a-z0-9_-]{8,}|"
    r"(?:run|thread|sp-recovery)-[0-9a-f-]{8,}|"
    r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\b",
    re.IGNORECASE,
)
_RUNTIME_COUNT = re.compile(r"\b[0-9][0-9,]*(?=\s+(?:tokens?|attempts?)\b)", re.IGNORECASE)
_OBSERVE = re.compile(r"^- id=\S+ \(observe, actor=([\w-]+)([^\n]*?)\): (.*)$")
_OBSERVE_STATUS = re.compile(r"(?:^|, )completion_status=(complete|partial|blocked)(?:, |$)")
_RECOVERY_GAP = re.compile(
    r"(?:The previous ([\w-]+) result is (partial|blocked): |"
    r"The previous report attempt cannot be finalized because the current report is incomplete: )"
    r"(.*?)\. Call sp_delegate exactly once"
)
_REQUIRED_ARTIFACT = re.compile(r'\brequired_artifact_type="([a-z][a-z0-9_-]{0,63})"')
_TRUNCATED = "...<truncated>"


def _label(value):
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else ""


def _semantic_text(value):
    if isinstance(value, str):
        text = _VOLATILE_ID.sub("<id>", value)
        return " ".join(_RUNTIME_COUNT.sub("<count>", text).split())
    return ""


def _fingerprint(value):
    text = _semantic_text(value)
    return hashlib.sha256(text.encode()).hexdigest() if text else ""


def _json(value):
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        return None


def _recent_observations(lines):
    observations = {}
    start = next((i + 1 for i, line in enumerate(lines) if line == "recent_task_memory:"), len(lines))
    for line in lines[start:]:
        if not line.startswith("- id="):
            break
        if match := _OBSERVE.fullmatch(line):
            actor, metadata, summary = match.groups()
            status = _OBSERVE_STATUS.search(metadata)
            if not _label(actor) or status is None:
                continue
            gap = _semantic_text(metadata.partition(", failure=")[2])
            observations.setdefault(actor, (status[1], _fingerprint(summary), gap))
    return tuple(sorted(observations.items()))


def _artifact_rows(raw):
    # A long context footer may end midway through the duplicated current
    # reference, even when it has already exposed a complete history record.
    payload = _json(raw)
    if isinstance(payload, dict):
        history = payload.get("_history")
        if isinstance(history, list):
            yield from history
        yield from (row for key, row in payload.items() if not key.startswith("_") and isinstance(row, dict))
        return
    prefix = re.match(r'^\{\s*"_history"\s*:\s*\[\s*', raw)
    if prefix is None or not raw.endswith(_TRUNCATED):
        return
    remaining = raw[prefix.end() :]
    decoder = json.JSONDecoder()
    while remaining.startswith("{"):
        try:
            row, end = decoder.raw_decode(remaining)
        except (ValueError, RecursionError):
            break
        yield row
        remaining = remaining[end:].lstrip()
        if not remaining.startswith(","):
            break
        remaining = remaining[1:].lstrip()


def _artifact_keys(raw):
    artifacts = set()
    for row in _artifact_rows(raw):
        if not isinstance(row, dict) or row.get("is_current") is False or not (kind := _label(row.get("type"))):
            continue
        metadata = row.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        progress = _label(metadata.get("completion_status") or row.get("completion_status"))
        digest = row.get("content_hash")
        content = digest if isinstance(digest, str) and _HASH.fullmatch(digest) else _fingerprint(row.get("summary"))
        gaps = metadata.get("evidence_gaps")
        gaps = tuple(sorted({_semantic_text(gap) for gap in gaps} - {""})) if isinstance(gaps, list) else ()
        artifacts.add((kind, progress, content, gaps))
    return tuple(sorted(artifacts))


def _context_fields(body):
    lines = body.splitlines()
    controls = dict(line.split(": ", 1) for line in lines if line and line[0].isalpha() and ": " in line)
    fields = {}
    if stage := _label(controls.get("current_stage")):
        fields["stage"] = stage
    workflow = _json(controls.get("workflow_status", "null"))
    if isinstance(workflow, dict):
        fields["workflow"] = tuple(sorted((key, value) for key, value in workflow.items() if _label(key) and type(value) is int and value >= 0))
    if observations := _recent_observations(lines):
        fields["observations"] = observations
    if artifacts := _artifact_keys(controls.get("current_artifact_refs", "{}")):
        fields["artifacts"] = artifacts
    for name in ("summarization_needed", "correction_review_required"):
        if controls.get(name) == "true":
            fields[name] = True
    if (active_delegate := controls.get("active_delegate_id")) and active_delegate != "none":
        fields["active_delegate"] = True
    return fields


def _workflow_mode(tag, body):
    if tag == "sp-artifact-recovery-required" and (match := _RECOVERY_GAP.match(body)):
        return tag, match[1] or "reporter", match[2] or "partial", _semantic_text(match[3])
    if tag in {"sp-artifact-finalization-required", "sp-report-finalization-required"} and (artifact := _REQUIRED_ARTIFACT.search(body)):
        return tag, artifact[1], "", ""
    gap = ""
    if tag in {"sp-delegate-recovery-exhausted", "sp-report-recovery-exhausted"}:
        gap = _semantic_text(body.partition("Unresolved gap: ")[2])
    return tag, "", "", gap


def _tool_choice(value):
    if isinstance(value, str):
        return (_label(value),)
    if isinstance(value, Mapping):
        function = value.get("function")
        name = function.get("name") if isinstance(function, Mapping) else value.get("name")
        return _label(value.get("type")), _label(name)
    return ()


def central_workflow(request: Mapping[str, Any]) -> tuple:
    """Return immutable workflow fields supported by the recorded request."""
    fields = {}
    tools = request.get("tools")
    if isinstance(tools, (list, tuple)) and all(_label(name) for name in tools):
        fields["tools"] = tuple(sorted(set(tools)))
    conditions = request.get("conditions")
    if isinstance(conditions, Mapping):
        if isinstance(permissions := conditions.get("tool_permissions"), str) and _HASH.fullmatch(permissions):
            fields["tool_permissions"] = permissions
        if any(choice := _tool_choice(conditions.get("tool_choice"))):
            fields["tool_choice"] = choice
    if isinstance(pending := request.get("pending_calls"), (list, tuple)) and pending:
        fields["pending_calls"] = True

    modes = set()
    for message in request.get("messages") or ():
        if not isinstance(message, Mapping) or message.get("framework_message") is not True or message.get("type") not in {"human", "user"}:
            continue
        name = message.get("name")
        tag = "sp-task-context" if name == _CONTEXT else _CONTROLS.get(name) if isinstance(name, str) else None
        content = message.get("content")
        if tag is None or not isinstance(content, str):
            continue
        opening, closing = f"<{tag}>\n", f"\n</{tag}>"
        if not (content.startswith(opening) and content.endswith(closing)):
            continue
        body = content[len(opening) : -len(closing)]
        if name == _CONTEXT:
            fields.update(_context_fields(body))
        else:
            modes.add(_workflow_mode(tag, body))
    if modes:
        fields["modes"] = tuple(sorted(modes))
    return tuple(sorted(fields.items()))
