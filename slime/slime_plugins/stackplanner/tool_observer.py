"""Observe native task_running messages without retaining arguments or message content."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

_TOOLS = frozenset(
    {
        "bash",
        "read_file",
        "write_file",
        "str_replace",
        "ls",
        "glob",
        "grep",
        "web_search",
        "web_fetch",
        "ragflow_retrieve",
    }
)
_STATUSES = frozenset({"success", "error", "partial_success"})
_ORIGIN = datetime.now(timezone.utc)


def _event_offset(value: Any) -> float | None:
    # Synchronous graph nodes can deliver a whole stream at once. Arrival
    # times would make slow tools look instantaneous.
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.removesuffix("Z") + "+00:00" if value.endswith("Z") else value)
        return (stamp - _ORIGIN).total_seconds() if stamp.tzinfo else None
    except (ValueError, OverflowError):
        return None


def _message_time(event: Mapping) -> tuple[str | None, float | None]:
    if "message_observed_at" in event:
        value = event["message_observed_at"]
        if type(value) in (int, float) and math.isfinite(value):
            return "executor_capture", float(value)
        return None, None
    # Legacy messages have only parent-poll timestamps; retain their existing
    # observation semantics without treating a missing new clock as zero.
    value = _event_offset(event.get("occurred_at"))
    return ("parent_delivery", value) if value is not None else (None, None)


def _hash(kind: str, *parts: str) -> str:
    value = json.dumps((kind, *parts), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


@dataclass(slots=True)
class _Call:
    task_hash: str
    call_hash: str
    names: set[str] = field(default_factory=set)
    statuses: set[str] = field(default_factory=set)
    exit_codes: set[int] = field(default_factory=set)
    request_count: int = 0
    result_count: int = 0
    invalid_name: bool = False
    requested_at: float | None = None
    returned_at: float | None = None
    requested_clock: str | None = None
    returned_clock: str | None = None

    def evidence(self) -> tuple[str, int | None, bool]:
        statuses = self.statuses | {"success" if code == 0 else "error" for code in self.exit_codes}
        conflict = self.invalid_name or len(self.names) > 1 or len(statuses) > 1 or len(self.exit_codes) > 1
        paired = self.request_count == self.result_count == 1
        status = next(iter(statuses)) if paired and len(self.names) == 1 and len(statuses) == 1 and not conflict else "unknown"
        if status == "success" and self.exit_codes != {0}:
            status = "unknown"
        exit_code = next(iter(self.exit_codes)) if len(self.exit_codes) == 1 else None
        return status, exit_code, conflict


class ToolObserver:
    """Count paired calls in one episode; no I/O, framework imports, tool execution or reward changes.

    Feed only raw native custom events, not compact UI step payloads. Snapshot status is conservative:
    ToolMessage's default success and metadata derived from content analysis never establish success.
    """

    def __init__(self, episode_id: str, *, allowed_tools: Collection[str] = _TOOLS):
        if not _identifier(episode_id):
            raise ValueError("episode_id must be a nonempty string")
        self.episode_hash = _hash("episode", episode_id)
        self._allowed_tools = frozenset(allowed_tools)
        if any(not _identifier(name) for name in self._allowed_tools):
            raise ValueError("allowed_tools must contain nonempty trusted tool names")
        self._calls: dict[tuple[str, str], _Call] = {}

    def _call(self, task_hash: str, call_id: Any) -> _Call | None:
        if not _identifier(call_id):
            return None
        call_hash = _hash("call", task_hash, call_id)
        key = (task_hash, call_hash)
        if key not in self._calls:
            self._calls[key] = _Call(task_hash, call_hash)
        return self._calls[key]

    def _name(self, call: _Call, name: Any, *, required: bool = False) -> None:
        if name is None and not required:
            return
        if isinstance(name, str) and name in self._allowed_tools:
            call.names.add(name)
        else:
            call.invalid_name = True

    def observe(self, event: Any) -> None:
        """Consume a task_running event, retaining only hashed identity and whitelisted evidence."""
        event = _mapping(event)
        if event.get("type") != "task_running" or not _identifier(event.get("task_id")):
            return
        task_hash = _hash("task", self.episode_hash, event["task_id"])
        message = _mapping(event.get("message"))
        if message.get("type") == "ai":
            calls = message.get("tool_calls")
            if not isinstance(calls, list):
                return
            for value in calls:
                value = _mapping(value)
                call = self._call(task_hash, value.get("id"))
                if call is not None:
                    if not call.request_count:
                        call.requested_clock, call.requested_at = _message_time(event)
                    call.request_count = 1
                    self._name(call, value.get("name"), required=True)
            return
        if message.get("type") != "tool":
            return
        call = self._call(task_hash, message.get("tool_call_id"))
        if call is None:
            return
        if not call.result_count:
            call.returned_clock, call.returned_at = _message_time(event)
        call.result_count = 1
        self._name(call, message.get("name"))
        if message.get("status") == "error":
            call.statuses.add("error")
        metadata = _mapping(_mapping(message.get("additional_kwargs")).get("deerflow_tool_meta"))
        source, status = metadata.get("source"), metadata.get("status")
        if isinstance(status, str) and status in _STATUSES:
            if source == "tool_return" or (source == "exception" and status == "error"):
                call.statuses.add(status)
        evidence = [message, _mapping(message.get("artifact"))]
        if source is None or source in ("tool_return", "exception"):
            evidence.append(metadata)
        for value in evidence:
            code = value.get("exit_code")
            if type(code) is int and -(2**31) <= code < 2**31:
                call.exit_codes.add(code)

    def snapshot(self) -> dict[str, Any]:
        """Return detached JSON-safe records and distinct-call counts, including incomplete pairs."""
        counts = dict.fromkeys(
            (
                "requested",
                "returned",
                "paired",
                "success",
                "error",
                "partial_success",
                "unknown",
                "pending",
                "unmatched_results",
                "conflicts",
            ),
            0,
        )
        calls = []
        intervals = []
        clocks = set()
        for key in sorted(self._calls):
            call = self._calls[key]
            status, exit_code, conflict = call.evidence()
            paired = call.request_count == call.result_count == 1
            counts["requested"] += call.request_count
            counts["returned"] += call.result_count
            counts["paired"] += paired
            counts["conflicts"] += conflict
            counts["pending"] += call.request_count == 1 and call.result_count == 0
            counts["unmatched_results"] += call.request_count == 0 and call.result_count == 1
            if paired:
                counts[status] += 1
            start, end = call.requested_at, call.returned_at
            elapsed = None
            if paired and not conflict and start is not None and end is not None and end >= start and call.requested_clock == call.returned_clock:
                intervals.append((start, end))
                clocks.add(call.requested_clock)
                elapsed = end - start
            calls.append(
                {
                    "episode_hash": self.episode_hash,
                    "task_hash": call.task_hash,
                    "call_hash": call.call_hash,
                    "tool_name": next(iter(call.names)) if len(call.names) == 1 else None,
                    "request_count": call.request_count,
                    "result_count": call.result_count,
                    "native_status": status,
                    "exit_code": exit_code,
                    "conflict_count": int(conflict),
                    "observed_seconds": elapsed,
                    "timing_source": call.requested_clock if elapsed is not None else None,
                }
            )
        # Overlapping tools occupy one interval of episode wall time.
        covered = 0.0
        previous = float("-inf")
        for start, end in sorted(intervals):
            covered += max(0.0, end - max(start, previous))
            previous = max(previous, end)
        return {
            "episode_hash": self.episode_hash,
            "counts": counts,
            "calls": calls,
            "observed_tool_seconds": covered if intervals and len(clocks) == 1 else None,
            "timing_source": next(iter(clocks)) if len(clocks) == 1 else None,
        }
