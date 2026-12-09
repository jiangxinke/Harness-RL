"""Passive capture forwards the exact native request to the handler."""

from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from deerflow.sp import training_trace


def test_passive_model_request_bypasses_training_overrides(monkeypatch):
    events = []
    scope = training_trace.SPTrainingTraceScope(observer=events.append, scope="central", role="central", passive=True)
    monkeypatch.setattr(training_trace, "_step_budget", lambda: 8)
    request = SimpleNamespace(
        model=SimpleNamespace(metadata={"sp_context_window": 8, "stackplanner_actor": True}),
        messages=[ToolMessage(content="receipt beyond an actor training budget", tool_call_id="call")],
        system_message=None,
        state={},
        tools=[],
        tool_choice=None,
        model_settings={"temperature": 0.7},
    )
    decision, forwarded = scope.begin_model(request)
    assert forwarded is request
    assert events[0]["decision_id"] == decision
    assert events[0]["messages"][0]["content"] == request.messages[0].content
    assert events[0]["first_visible_receipts"][0]["origin_decision_id"] is None
    assert forwarded.model_settings == {"temperature": 0.7}
