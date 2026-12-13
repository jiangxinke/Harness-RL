"""Native SP delegate timestamps must use the observer's monotonic clock."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from deerflow.sp import runtime as native
from deerflow.sp.subagents import SPSubagentTask
from deerflow.subagents.config import SubagentConfig


@pytest.mark.parametrize("end", ["2025-01-01T00:00:11Z", "2025-01-01T00:05:11Z", "2025-01-01T00:00:09Z"])
@pytest.mark.parametrize("failed", [False, True])
def test_native_delegate_capture_survives_wall_clock_changes_and_replay(monkeypatch, end, failed):
    events = []
    messages = [
        {"type": "ai", "tool_calls": [{"id": "call", "name": "web_fetch", "args": {}}]},
        {"type": "tool", "tool_call_id": "call", "name": "web_fetch", "exit_code": 0},
    ]
    wall = iter(["2025-01-01T00:00:09Z", "2025-01-01T00:00:10Z", end, "2025-01-01T00:05:12Z"])
    captured = iter([1.0, 6.0])
    config = SubagentConfig(name="sp-researcher", description="test", model="inherit", internal=True)

    class InertExecutor:
        def __init__(self, **kwargs):
            self.observe = kwargs["step_observer"]

        def execute(self, _prompt):
            for index, message in enumerate(messages, 1):
                self.observe(message, index)
            if failed:
                raise RuntimeError("synthetic delegate failure")
            return SimpleNamespace(
                status="completed",
                result='{"summary":"done"}',
                error=None,
                stop_reason=None,
                task_id="inner",
                token_usage_records=[],
                ai_messages=[],
            )

    monkeypatch.setattr("deerflow.subagents.get_subagent_config", lambda *a, **k: config)
    monkeypatch.setattr("deerflow.subagents.SubagentExecutor", InertExecutor)
    monkeypatch.setattr(native, "utc_now_iso", lambda: next(wall))
    # Replace only this module's clock reference; never alter process clocks.
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=lambda: next(captured)), raising=False)
    provider = native.DR2SPExecutorProvider(app_config=SimpleNamespace(), parent_model="test", runnable_config={})
    provider._tools = []
    executor = provider({}, SimpleNamespace(context={}, stream_writer=events.append))
    task = SPSubagentTask(action_id="delegate", subagent_type="researcher", task="test", description="test")
    if failed:
        with pytest.raises(RuntimeError, match="synthetic delegate failure"):
            executor.execute(task)
    else:
        assert executor.execute(task).is_success
    steps = [event for event in events if event["type"] == "task_running"]
    assert [event.get("message_observed_at") for event in steps] == [1.0, 6.0]
    assert all("message_observed_at" not in message for message in messages)
    assert events[-1]["type"] == ("task_failed" if failed else "task_completed")
