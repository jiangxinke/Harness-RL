from __future__ import annotations

import pytest

from slime_plugins.stackplanner.tool_observer import ToolObserver


def events(start, end):
    # Both cached messages are forwarded together at the next parent poll.
    common = dict(
        type="task_running", task_id="task", occurred_at="2025-01-01T00:00:10Z"
    )
    return [
        dict(
            common,
            message_observed_at=start,
            message={"type": "ai", "tool_calls": [{"id": "call", "name": "web_fetch"}]},
        ),
        dict(
            common,
            message_observed_at=end,
            message={
                "type": "tool",
                "tool_call_id": "call",
                "name": "web_fetch",
                "exit_code": 0,
            },
        ),
    ]


@pytest.mark.parametrize("start,end", [(1.0, 6.0), (-6.0, -1.0)])
def test_buffered_delivery_preserves_capture_elapsed_time(start, end):
    observer = ToolObserver("episode")
    for event in events(start, end):
        observer.observe(event)
    snapshot = observer.snapshot()
    assert snapshot["counts"]["success"] == 1
    assert snapshot["calls"][0]["observed_seconds"] == 5.0
    assert snapshot["observed_tool_seconds"] == 5.0
    assert snapshot["timing_source"] == "executor_capture"
    for event in reversed(events(start + 100, end + 100)):
        observer.observe(event)
    assert observer.snapshot() == snapshot


@pytest.mark.parametrize("end", [None, -1.0, float("nan"), float("inf"), "6", True])
def test_invalid_capture_clock_never_falls_back_to_poll_time(end):
    observer = ToolObserver("episode")
    for event in events(1.0, end):
        observer.observe(event)
    snapshot = observer.snapshot()
    assert snapshot["counts"]["success"] == 1
    assert snapshot["calls"][0]["observed_seconds"] is None
    assert snapshot["observed_tool_seconds"] is None


def test_mixed_clocks_cannot_form_one_call_duration():
    sent, returned = events(1.0, 6.0)
    sent.pop("message_observed_at")
    observer = ToolObserver("episode")
    observer.observe(sent)
    observer.observe(returned)
    assert observer.snapshot()["calls"][0]["observed_seconds"] is None


def test_mixed_clock_calls_keep_individual_spans_and_reject_aggregate():
    observer = ToolObserver("episode")
    for event in events(1.0, 6.0):
        observer.observe(event)
    sent, returned = events(1.0, 6.0)
    for event, stamp in zip(
        [sent, returned], ["2025-01-01T00:00:01Z", "2025-01-01T00:00:03Z"], strict=True
    ):
        event.pop("message_observed_at")
        event["occurred_at"] = stamp
        event["task_id"] = "legacy"
        observer.observe(event)
    snapshot = observer.snapshot()
    assert sorted(call["observed_seconds"] for call in snapshot["calls"]) == [2.0, 5.0]
    assert snapshot["observed_tool_seconds"] is None
    assert snapshot["timing_source"] is None
