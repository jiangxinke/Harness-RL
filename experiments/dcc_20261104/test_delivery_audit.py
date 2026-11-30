"""Delivery observation preserves native execution and excludes private fields."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from delivery_audit import observe_delivery, public_candidate_event
from langchain_core.messages import AIMessage


def result():
    return SimpleNamespace(
        artifact_metadata={
            "completion_status": "partial",
            "evidence_gaps": ["One source remains unread."],
        },
        completion_status="partial",
        stop_reason=None,
    )


def test_public_candidate_is_bounded_and_excludes_reasoning_tool_bodies_and_credentials():
    text = 'Public final. api_key="NEVER_LOG_CREDENTIAL" ' + "x" * 70000
    raw = SimpleNamespace(
        result=text,
        ai_messages=[
            {"type": "tool", "content": "NEVER_LOG_TOOL_BODY"},
            {
                "type": "ai",
                "content": text,
                "additional_kwargs": {"reasoning_content": "NEVER_LOG_REASONING"},
            },
        ],
    )
    original = raw.ai_messages[1]["content"]
    event = public_candidate_event(
        raw, result(), SimpleNamespace(subagent_type="researcher")
    )
    encoded = json.dumps(event)
    assert event["content_truncated"] is True
    assert len(event["ordinary_final_content"]) <= 65536
    assert "NEVER_LOG" not in encoded and "[redacted credential]" in encoded
    assert raw.ai_messages[1]["content"] == original
    assert event["raw_result_matches_final"] is True
    for content in (
        "<think>NEVER_LOG_REASONING</think>Public final",
        "<analysis>NEVER_LOG_REASONING</analysis>",
    ):
        raw.ai_messages = [{"type": "ai", "content": content}]
        assert public_candidate_event(raw, result())["ordinary_final_content"] is None
    raw.ai_messages = [
        {
            "type": "ai",
            "content": "NEVER_LOG_TOOL_THOUGHT",
            "tool_calls": [{"name": "read_file"}],
        }
    ]
    assert public_candidate_event(raw, result())["ordinary_final_content"] is None
    raw.ai_messages = [
        {
            "type": "ai",
            "content": [
                {"type": "reasoning", "text": "NEVER_LOG_REASONING"},
                {"type": "text", "text": "Visible final"},
            ],
        }
    ]
    assert (
        public_candidate_event(raw, result())["ordinary_final_content"]
        == "Visible final"
    )


def test_observer_returns_original_objects_records_actual_gaps_and_restores_hooks(
    monkeypatch, tmp_path
):
    from deerflow.sp.actions.handlers import delegate as delegate_handler
    from deerflow.sp.agent_tools import SPFinishAvailabilityMiddleware
    from deerflow.sp.subagents import dr2_adapter
    from slime_plugins.stackplanner.benchmark_training import BenchmarkTrainingModel

    normalized = result()
    raw = SimpleNamespace(
        result="Public final", ai_messages=[{"type": "ai", "content": "Public final"}]
    )
    model_result = SimpleNamespace(
        generations=[
            SimpleNamespace(
                message=AIMessage(
                    content="Public final",
                    additional_kwargs={"reasoning_content": "NEVER_LOG_REASONING"},
                    response_metadata={
                        "finish_reason": "stop",
                        "token_usage": {"prompt_tokens": 9},
                    },
                )
            )
        ]
    )
    handled, update = object(), {"jump_to": "model"}

    def normalize(actual, *, task=None):
        assert actual is raw
        return normalized

    async def generate(self, messages, **kwargs):
        return model_result

    def complete(self, action, context, entry, actual, **kwargs):
        assert actual is normalized
        actual.artifact_metadata["evidence_gaps"] = ["Actual native schema rejection."]
        return handled

    monkeypatch.setattr(dr2_adapter, "normalize_dr2_subagent_result", normalize)
    monkeypatch.setattr(BenchmarkTrainingModel, "_agenerate", generate)
    monkeypatch.setattr(delegate_handler.DelegateHandler, "_handle_success", complete)
    monkeypatch.setattr(
        SPFinishAvailabilityMiddleware,
        "_output_contract_update",
        classmethod(lambda cls, state: update),
    )
    with pytest.raises(RuntimeError, match="test cleanup"), observe_delivery(tmp_path):
        assert dr2_adapter.normalize_dr2_subagent_result(raw) is normalized
        model = SimpleNamespace(_registration=lambda: (None, "central"))
        assert asyncio.run(BenchmarkTrainingModel._agenerate(model, [])) is model_result
        action = SimpleNamespace(target_agent="researcher", stage="research")
        assert (
            delegate_handler.DelegateHandler._handle_success(
                None, action, None, None, normalized
            )
            is handled
        )
        state = {
            "messages": [AIMessage(content='"Plain text"')],
            "sp_task_contract": {
                "output_parse_mode": "text",
                "output_schema": {"type": "string", "enum": ["Plain text"]},
            },
        }
        assert SPFinishAvailabilityMiddleware._output_contract_update(state) is update
        assert state["messages"][0].content == '"Plain text"'
        raise RuntimeError("test cleanup")
    assert dr2_adapter.normalize_dr2_subagent_result is normalize
    assert BenchmarkTrainingModel._agenerate is generate
    assert delegate_handler.DelegateHandler._handle_success is complete
    assert SPFinishAvailabilityMiddleware._output_contract_update({}) is update
    events = [
        json.loads(line)
        for line in (tmp_path / "tool-audit.jsonl").read_text().splitlines()
    ]
    assert events[0]["ordinary_final_content"] == "Public final"
    assert next(event for event in events if event["event"] == "delegate_completion")[
        "evidence_gaps"
    ] == ["Actual native schema rejection."]
    assert "NEVER_LOG" not in json.dumps(events)


def test_train_probe_still_rejects_held_out_tasks_without_reading_gold(
    monkeypatch, tmp_path
):
    import sys

    import diagnose_delivery
    from dcc_harness import data

    task = SimpleNamespace(id="held-out", split="test")
    manifest = tmp_path / "probe.json"
    manifest.write_text(
        json.dumps(
            {"jobs": [{"source": "public", "task_ids": [task.id], "name": "guard"}]}
        )
    )
    monkeypatch.setattr(data, "load_tasks", lambda _: [task])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "diagnose_delivery.py",
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="public training rows with no gold"):
        diagnose_delivery.main()
    assert not (tmp_path / "out").exists()


def test_observer_keeps_real_native_source_and_format_gates(tmp_path):
    from deerflow.agents.thread_state import ThreadState
    from deerflow.sp.agent_tools import (
        SPFinishAvailabilityMiddleware,
        SPThinkLabelMiddleware,
    )
    from deerflow.sp.memory import TaskMemoryStack
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langchain_core.messages import HumanMessage

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    stack = TaskMemoryStack()
    stack.append_delegate(
        "Audit", run_id="run", metadata={"target_agent": "researcher"}
    )
    stack.append_observe(
        "Audit complete",
        actor="researcher",
        run_id="run",
        metadata={"completion_status": "complete", "evidence_gaps": []},
    )
    contract = {
        "delivery_mode": "inline",
        "output_parse_mode": "text",
        "output_schema": {"type": "string", "enum": ["Accepted", "Needs review"]},
        "source_requirements": {"audit_agent": "researcher", "files": []},
    }
    state = {
        "sp_loop_run_id": "run",
        "sp_non_interactive": True,
        "sp_task_memory": stack.to_dict(),
        "sp_task_contract": contract,
        "messages": [HumanMessage(content="Use the completed public audit.")],
    }
    graph = create_agent(
        model=Model(
            responses=[
                AIMessage(content='"Needs review"'),
                AIMessage(content="Needs review"),
            ]
        ),
        tools=[],
        middleware=[SPFinishAvailabilityMiddleware(), SPThinkLabelMiddleware()],
        state_schema=ThreadState,
    )
    with observe_delivery(tmp_path):
        output = graph.invoke(state)
        missing = {
            **state,
            "sp_task_memory": TaskMemoryStack().to_dict(),
            "messages": [AIMessage(content="Needs review")],
        }
        correction = SPFinishAvailabilityMiddleware._after_model_update(missing, None)
    assert output["messages"][-1].content == "Needs review"
    assert [
        message.content
        for message in output["messages"]
        if isinstance(message, AIMessage)
    ] == ['"Needs review"', "Needs review"]
    assert (
        correction["messages"][0].tool_calls[0]["args"]["target_agent"] == "researcher"
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "tool-audit.jsonl").read_text().splitlines()
    ]
    format_events = [
        event for event in events if event["event"] == "public_format_repair"
    ]
    assert len(format_events) == 1
    assert format_events[0]["candidate_delivery"] == '"Needs review"'
    assert format_events[0]["revision_reasons"]
