from __future__ import annotations

import asyncio
import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from deerflow.subagents.step_events import capture_new_step_messages
from slime.utils.types import Sample
from slime_plugins.stackplanner import generate as generate_module
from slime_plugins.stackplanner.config import TrainingConfig
from slime_plugins.stackplanner.tool_observer import ToolObserver
from test_sp_training_generate_lifecycle import base_sample, install_harness


ENV = "SP_TRAINING_TOOL_OBSERVATION_DIR"


def events():
    messages = [
        AIMessage(
            content="PRIVATE_MODEL",
            tool_calls=[{"id": "private-call", "name": "bash", "args": {"command": "PRIVATE_COMMAND"}}],
        ),
        ToolMessage(content="PRIVATE_OUTPUT Exit Code: 0", tool_call_id="private-call", name="bash"),
    ]
    captured = []
    capture_new_step_messages(messages, captured, set(), 0)
    return [{"type": "task_running", "task_id": "private-task", "message": message} for message in captured]


def observed_harness(monkeypatch, stream_behavior, *, config=None):
    harness = install_harness(monkeypatch, config=config or TrainingConfig(max_iterations=4))
    runtime = sys.modules["deerflow.sp.runtime"]

    original = runtime.make_sp_agent
    probes = {"ainvoke": 0, "astream": 0, "closed": False}
    final_state = {"messages": [AIMessage(content="right")], "private_state": "PRIVATE_STATE"}

    def make_graph(*args, **kwargs):
        probes["runtime"] = args[0]["configurable"]
        graph = original(*args, **kwargs)

        async def invoke(inputs, **invoke_kwargs):
            probes["ainvoke"] += 1
            probes["invoke_kwargs"] = invoke_kwargs
            await graph.ainvoke(inputs, **invoke_kwargs)
            return final_state

        async def stream(inputs, **stream_kwargs):
            probes["astream"] += 1
            probes["stream_kwargs"] = stream_kwargs
            await graph.ainvoke(inputs)
            try:
                async for chunk in stream_behavior(final_state):
                    yield chunk
            finally:
                probes["closed"] = True

        return SimpleNamespace(ainvoke=invoke, astream=stream)

    monkeypatch.setattr(runtime, "make_sp_agent", make_graph)
    reward = MagicMock(wraps=generate_module._reward_result)
    monkeypatch.setattr(generate_module, "_reward_result", reward)
    return harness, probes, final_state, reward


def read_observation(directory):
    files = list(directory.glob("*.json"))
    assert len(files) == 1
    assert re.fullmatch(r"[0-9a-f]{64}-[0-9a-f]{16}\.json", files[0].name)
    assert files[0].stat().st_mode & 0o777 == 0o600
    assert not list(directory.glob("*.tmp"))
    text = files[0].read_text()
    assert "PRIVATE" not in text and "private-task" not in text and "private-call" not in text
    return json.loads(text)


@pytest.mark.parametrize("enabled", [False, True])
def test_generate_opt_in_preserves_exact_final_state_reward_and_budget(monkeypatch, tmp_path, enabled):
    monkeypatch.setenv(ENV, str(tmp_path)) if enabled else monkeypatch.delenv(ENV, raising=False)

    async def stream(state):
        yield "values", {"messages": [AIMessage(content="wrong")]}
        for event in events():
            yield "custom", event
        yield "values", state
        yield "custom", {"type": "task_completed", "result": "PRIVATE_FINAL"}

    harness, probes, state, reward = observed_harness(monkeypatch, stream)
    [sample] = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert reward.call_args.kwargs["state"] is state
    assert sample.reward == 1.0 and not sample.remove_sample
    assert set(harness.adapter.finished) == set(harness.adapter.opened)
    assert probes["astream"] == int(enabled) and probes["ainvoke"] == int(not enabled)
    kwargs = probes["stream_kwargs" if enabled else "invoke_kwargs"]
    assert kwargs["config"]["recursion_limit"] == 512
    assert probes["runtime"]["sp_max_actions"] == probes["runtime"]["sp_max_loop_iterations"] == 4
    assert probes["runtime"]["non_interactive"] and probes["runtime"]["sp_skip_empty_memory_preflight"]
    assert probes["runtime"]["sp_dedup_duplicate_query"]
    assert set(kwargs["context"]) == {"episode_id", "thread_id", "run_id", "__run_abort_event"}
    assert kwargs["context"]["__run_abort_event"].is_set()
    if enabled:
        assert kwargs["stream_mode"] == ["values", "custom"]
        assert probes["closed"]
        snapshot = read_observation(tmp_path)
        assert snapshot["counts"]["paired"] == 1 and snapshot["counts"]["success"] == 0
        assert snapshot["counts"]["unknown"] == 1
    else:
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("ending", ["cancel", "failure", "timeout", "missing_values"])
def test_stream_failure_cancel_and_timeout_keep_cleanup_and_partial_observation(monkeypatch, tmp_path, ending):
    monkeypatch.setenv(ENV, str(tmp_path))

    async def stream(_state):
        yield "custom", events()[0]
        if ending == "cancel":
            raise asyncio.CancelledError
        if ending == "failure":
            raise RuntimeError("original graph failure")
        if ending == "timeout":
            await asyncio.Future()

    config = TrainingConfig(episode_timeout_seconds=0.05 if ending == "timeout" else 300)
    harness, probes, _state, reward = observed_harness(monkeypatch, stream, config=config)

    async def scenario():
        call = generate_module.generate(harness.args, base_sample(), {})
        if ending == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await call
        else:
            [sample] = await call
            assert sample.status == Sample.Status.ABORTED and sample.remove_sample
            if ending == "failure":
                assert "original graph failure" in sample.metadata["infrastructure_failure"]["kind"]

    asyncio.run(scenario())
    assert probes["closed"] and probes["ainvoke"] == 0 and probes["astream"] == 1
    assert probes["stream_kwargs"]["context"]["__run_abort_event"].is_set()
    assert set(harness.adapter.dropped) == set(harness.adapter.opened)
    reward.assert_not_called()
    snapshot = read_observation(tmp_path)
    assert snapshot["counts"]["pending"] == 1 and snapshot["counts"]["success"] == 0


def test_cancel_signals_only_the_current_episode_worker(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)

    async def scenario():
        workers = {}
        ready = asyncio.Event()
        shared = {}

        async def invoke(name, *, context, config):
            stop = context["__run_abort_event"]
            workers[name] = stop
            if len(workers) == 2:
                ready.set()
            await asyncio.to_thread(stop.wait, 5)

        graph = SimpleNamespace(ainvoke=invoke)
        tasks = [
            asyncio.create_task(
                generate_module._invoke_episode(graph, name, invoke_config={}, context=shared, episode_id=name)
            )
            for name in ("first", "second")
        ]
        try:
            await asyncio.wait_for(ready.wait(), timeout=2)
            tasks[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[0]
            assert workers["first"].is_set()
            assert not workers["second"].is_set()
            assert shared == {}
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert workers["second"].is_set()

    asyncio.run(scenario())


def test_external_cancellation_closes_same_stream_and_aborts_existing_sessions(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, str(tmp_path))

    async def scenario():
        started = asyncio.Event()

        async def stream(_state):
            yield "custom", events()[0]
            started.set()
            await asyncio.Future()

        harness, probes, _, reward = observed_harness(monkeypatch, stream)
        task = asyncio.create_task(generate_module.generate(harness.args, base_sample(), {}))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert probes["closed"] and probes["astream"] == 1
        assert set(harness.adapter.dropped) == set(harness.adapter.opened)
        reward.assert_not_called()

    asyncio.run(scenario())
    assert read_observation(tmp_path)["counts"]["pending"] == 1


@pytest.mark.parametrize("fault", ["observe", "snapshot", "sink"])
def test_optional_observation_fault_does_not_change_final_state_or_reward(monkeypatch, tmp_path, caplog, fault):
    path = tmp_path / "observations"
    if fault == "sink":
        path.write_text("PRIVATE_PATH_CONTENT")
    monkeypatch.setenv(ENV, str(path))
    if fault != "sink":

        def fail(*_args, **_kwargs):
            raise RuntimeError("PRIVATE_OBSERVER_EXCEPTION")

        monkeypatch.setattr(ToolObserver, fault, fail)

    async def stream(state):
        for event in events():
            yield "custom", event
        yield "values", state

    harness, probes, state, reward = observed_harness(monkeypatch, stream)
    [sample] = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert sample.reward == 1.0 and not sample.remove_sample
    assert reward.call_args.kwargs["state"] is state and probes["closed"]
    assert "PRIVATE_OBSERVER_EXCEPTION" not in caplog.text
    assert "PRIVATE_PATH_CONTENT" not in caplog.text


def test_real_langgraph_values_and_custom_stream_reaches_optional_observer(monkeypatch, tmp_path):
    from langgraph.config import get_stream_writer
    from langgraph.graph import END, START, StateGraph

    monkeypatch.setenv(ENV, str(tmp_path))

    async def node(state):
        writer = get_stream_writer()
        for event in events():
            writer(event)
        return {"result": state["result"] + 1}

    builder = StateGraph(dict)
    builder.add_node("native_event_fixture", node)
    builder.add_edge(START, "native_event_fixture")
    builder.add_edge("native_event_fixture", END)
    graph = builder.compile()
    state = asyncio.run(
        generate_module._invoke_episode(
            graph, {"result": 3}, invoke_config={}, context={}, episode_id="private-episode"
        )
    )
    assert state == {"result": 4}
    assert read_observation(tmp_path)["counts"]["paired"] == 1


def test_observation_env_is_selected_by_existing_native_worker_helper(monkeypatch, tmp_path):
    from slime.ray.utils import add_default_ray_env_vars
    from slime_plugins.stackplanner.cli import _harness_environment

    monkeypatch.setenv(ENV, str(tmp_path))
    settings = _harness_environment(TrainingConfig.from_mapping({"run_id": "observer"}))
    assert add_default_ray_env_vars(settings)[ENV] == str(tmp_path)


def test_cancel_with_failed_snapshot_write_preserves_cancellation_and_factory_cleanup(monkeypatch, tmp_path):
    path = tmp_path / "not-a-directory"
    path.write_text("PRIVATE_PATH_CONTENT")
    monkeypatch.setenv(ENV, str(path))

    async def stream(_state):
        yield "custom", events()[0]
        raise asyncio.CancelledError

    harness, probes, _, reward = observed_harness(monkeypatch, stream)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert probes["closed"] and probes["astream"] == 1
    assert set(harness.adapter.dropped) == set(harness.adapter.opened)
    reward.assert_not_called()


def test_failed_atomic_snapshot_publish_removes_temporary_file_without_changing_reward(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, str(tmp_path))

    def fail_publish(*_args):
        raise OSError("PRIVATE_PUBLISH_ERROR")

    monkeypatch.setattr(generate_module.os, "replace", fail_publish)

    async def stream(state):
        for event in events():
            yield "custom", event
        yield "values", state

    harness, _, state, reward = observed_harness(monkeypatch, stream)
    [sample] = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert sample.reward == 1.0 and reward.call_args.kwargs["state"] is state
    assert list(tmp_path.iterdir()) == []
