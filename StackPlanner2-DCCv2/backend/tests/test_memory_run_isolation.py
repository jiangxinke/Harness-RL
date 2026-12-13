"""Exercise per-run memory settings through the real graph and message reducer."""

import asyncio
import contextvars
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.graph.message import add_messages
from pydantic import Field

from deerflow.agents import memory
from deerflow.agents.lead_agent import prompt
from deerflow.agents.middlewares import dynamic_context_middleware as dynamic
from deerflow.agents.middlewares import memory_middleware as writer
from deerflow.config import memory_config
from deerflow.config.app_config import AppConfig


class RecordingModel(BaseChatModel):
    seen: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "recording"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # Do not use the executor under test for model inference.
        return self._generate(messages)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    deny = Mock(side_effect=AssertionError("unexpected network access"))
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(memory_config, "_memory_config", memory_config.MemoryConfig(enabled=True, injection_enabled=True))
    yield
    deny.assert_not_called()


def app(enabled=False, injection=True):
    return AppConfig.model_validate(
        {
            "models": [{"name": "synthetic", "use": "langchain_openai:ChatOpenAI", "model": "synthetic", "context_window": 8192}],
            "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
            "memory": {"enabled": enabled, "injection_enabled": injection, "token_counting": "char"},
        }
    )


def restored(date=None):
    date = date or datetime.now().strftime("%Y-%m-%d, %A")
    return dynamic.DynamicContextMiddleware._make_reminder_and_user_messages(
        HumanMessage(content="current task", id="task"),
        f"<current_date>{date}</current_date>",
        "<memory>private marker</memory>",
        reminder_date=date,
    )


@pytest.mark.parametrize("mode", ["enabled", "master", "injection", "middleware", "global"])
@pytest.mark.parametrize("path", ["sync", "async", "queued", "running"])
def test_restore_at_model_and_checkpoint(monkeypatch, mode, path):
    config = app(enabled=mode != "master", injection=mode != "injection")
    if mode == "global":
        monkeypatch.setattr(memory_config, "_memory_config", app().memory)
        config = None
    middleware = dynamic.DynamicContextMiddleware(app_config=config, inject_memory=mode != "middleware")
    model = RecordingModel()
    graph = create_agent(model=model, tools=[], middleware=[middleware])
    original = [*restored(), HumanMessage(content="<memory>literal</memory>", id="next")]
    state = {"messages": original}
    read = Mock(side_effect=AssertionError("restore must not read storage"))
    monkeypatch.setattr(prompt, "_get_memory_context", read)

    async def run():
        if path == "async":
            return await graph.ainvoke(state)
        started, release = Event(), Event()
        inject = middleware._inject

        def slow_inject(state):
            started.set()
            release.wait(5)
            return inject(state)

        monkeypatch.setattr(middleware, "_inject", slow_inject)
        monkeypatch.setattr(dynamic, "_INJECT_TIMEOUT_SECONDS", 0.05)
        injection_executor = None
        if path == "queued":
            loop = asyncio.get_running_loop()
            injection_executor = ThreadPoolExecutor(max_workers=1)
            loop.run_in_executor(injection_executor, release.wait, 5)

            async def offload_injection(func, state):
                return await loop.run_in_executor(injection_executor, contextvars.copy_context().run, func, state)

            # Keep wrapper tracing runnable while the injection offload queues.
            monkeypatch.setattr(dynamic, "asyncio", SimpleNamespace(to_thread=offload_injection, wait_for=asyncio.wait_for))
        try:
            result = await asyncio.wait_for(graph.ainvoke(state), 2)
            assert started.is_set() is (path == "running")
            return result
        finally:
            release.set()
            if injection_executor is not None:
                injection_executor.shutdown(wait=True, cancel_futures=True)

    result = graph.invoke(state) if path == "sync" else asyncio.run(run())
    assert model.seen
    for messages in [*model.seen, result["messages"]]:
        content = [m.content for m in messages]
        assert original[0].content in content and "current task" in content and "<memory>literal</memory>" in content
        assert any("private marker" in str(text) for text in content) is (mode == "enabled")
    assert original[1].content == "<memory>private marker</memory>"
    read.assert_not_called()


def test_restore_also_updates_date_and_preserves_task_state():
    date, hidden, user = restored("2020-01-01, Wednesday")
    del date.additional_kwargs["reminder_date"]  # Legacy hidden system date.
    latest = HumanMessage(content="next task", id="latest")
    task_state = {"entries": ["episode"]}
    state = {"messages": [date, AIMessage(content="interleaved"), hidden, user, latest], "sp_task_memory": task_state}
    update = dynamic.DynamicContextMiddleware(app_config=app()).before_agent(state, None)
    final = {m.id: m for m in add_messages(state["messages"], update["messages"])}
    assert hidden.id not in final and final[user.id] == user and final[date.id] == date
    assert isinstance(final["latest"], SystemMessage) and final["latest__user"].content == latest.content
    assert state["sp_task_memory"] is task_state and "sp_task_memory" not in update


@pytest.mark.parametrize("missing", ["dynamic_context_reminder", "hide_from_ui", "date", "user", "suffix"])
def test_similar_user_memory_is_not_removed(missing):
    date, candidate, user = restored()
    candidate.content = "user <memory>literal</memory>"
    if missing == "suffix":
        candidate.id = "task__notes"
    else:
        candidate.additional_kwargs.pop(missing, None)
    messages = [m for key, m in [("date", date), ("candidate", candidate), ("user", user)] if key != missing] + [AIMessage(content="reply")]
    update = dynamic.DynamicContextMiddleware(app_config=app()).before_agent({"messages": messages}, None)
    assert candidate in add_messages(messages, (update or {}).get("messages", []))


def test_disabled_app_and_child_do_not_read_global_memory(monkeypatch, tmp_path):
    from deerflow.agents.memory import storage
    from deerflow.agents.middlewares.tool_error_handling_middleware import build_subagent_runtime_middlewares

    path = tmp_path / "memory.json"
    data = storage.create_empty_memory()
    data["facts"] = [{"id": "sample", "content": "private marker", "category": "knowledge", "confidence": 0.99}]
    path.write_text(json.dumps(data))
    provider = storage.FileMemoryStorage()
    monkeypatch.setattr(provider, "_get_memory_file_path", lambda *args, **kwargs: path)
    monkeypatch.setattr(storage, "_storage_instance", provider)
    assert "private marker" in prompt._get_memory_context(app_config=app(enabled=True))

    read = Mock(side_effect=AssertionError("disabled run cannot read storage"))
    monkeypatch.setattr(memory, "get_memory_data", read)
    for config in [app(), app(injection=False), app(enabled=True, injection=False)]:
        assert prompt._get_memory_context(app_config=config) == ""
    config = app()
    config.summarization.enabled = False
    chain = build_subagent_runtime_middlewares(app_config=config, agent_name="sp-memory-recaller")
    child = next(m for m in chain if isinstance(m, dynamic.DynamicContextMiddleware))
    assert child._app_config is config and not any(isinstance(m, writer.MemoryMiddleware) for m in chain)
    assert len(child.before_agent({"messages": [HumanMessage(content="task", id="task")]}, None)["messages"]) == 2
    read.assert_not_called()


def test_disabled_compressor_does_not_register_memory_hook(monkeypatch):
    from deerflow.agents.memory.summarization_hook import memory_flush_hook
    from deerflow.agents.middlewares import summarization_middleware as module

    monkeypatch.setattr(module, "create_chat_model", lambda **kwargs: RecordingModel())
    config = app()
    config.summarization.enabled = True
    summary = module.create_summarization_middleware(app_config=config)
    assert summary is not None and memory_flush_hook not in summary._before_summarization_hooks


def test_disabled_writer_leaves_other_runs_pending(monkeypatch):
    queue = memory.MemoryUpdateQueue()
    monkeypatch.setattr(queue, "_reset_timer", lambda: None)
    queue.add("prior", [HumanMessage(content="prior task"), AIMessage(content="done")])
    get_queue = Mock(return_value=queue)
    update = Mock(return_value=True)
    monkeypatch.setattr(writer, "get_memory_queue", get_queue)
    monkeypatch.setattr(memory.MemoryUpdater, "update_memory", update)
    state = {"messages": [HumanMessage(content="new task"), AIMessage(content="done")]}
    writer.MemoryMiddleware(memory_config=app().memory).after_agent(state, SimpleNamespace(context={"thread_id": "new"}))
    get_queue.assert_not_called()
    queue._process_queue()
    update.assert_called_once()
    assert update.call_args.kwargs["thread_id"] == "prior"


def test_sp_factory_forwards_memory_config(monkeypatch):
    from deerflow.agents.lead_agent import agent as lead
    from deerflow.sp import runtime
    from deerflow.sp.central.runtime_context import SPCentralRuntimeContext

    config = app()
    build = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(runtime, "build_sp_central_runtime_context", lambda *args, **kwargs: SPCentralRuntimeContext())
    monkeypatch.setattr(lead, "_make_lead_agent", build)
    runtime.make_sp_agent({"configurable": {"thread_id": "test", "non_interactive": True}}, app_config=config)
    options = build.call_args.kwargs
    assert options["app_config"] is config and options["inject_long_term_memory"] is False
    chain = options["extra_middlewares"]
    controls = next(m for m in chain if isinstance(m, runtime.SPControlActionMiddleware))
    assert controls._executor_provider.app_config is config
    middleware = next(m for m in chain if isinstance(m, writer.MemoryMiddleware))
    assert middleware._memory_config is config.memory
    assert middleware.after_agent({"messages": [HumanMessage(content="task"), AIMessage(content="done")]}, None) is None


@pytest.mark.parametrize("async_run", [False, True])
@pytest.mark.parametrize("legacy_date", [False, True])
@pytest.mark.parametrize("mode", ["master", "injection", "middleware", "enabled"])
@pytest.mark.parametrize("coalesce", [False, True])
def test_model_node_checkpoint_resume_honors_memory_isolation(monkeypatch, async_run, legacy_date, mode, coalesce):
    import asyncio

    from langgraph.checkpoint.memory import InMemorySaver

    from deerflow.agents.lead_agent import prompt
    from deerflow.agents.middlewares.system_message_coalescing_middleware import SystemMessageCoalescingMiddleware

    date = datetime.now().strftime("%Y-%m-%d, %A")
    messages = dynamic.DynamicContextMiddleware._make_reminder_and_user_messages(
        HumanMessage(content="current task", id="task"),
        f"<current_date>{date}</current_date>",
        "private marker",
        reminder_date=None if legacy_date else date,
    )
    saver = InMemorySaver()
    model = RecordingModel()
    first = create_agent(model=model, tools=[], middleware=[dynamic.DynamicContextMiddleware(app_config=app(enabled=True))], checkpointer=saver, interrupt_before=["model"])
    config = {"configurable": {"thread_id": "synthetic-model-resume"}}
    restored_model = RecordingModel()
    middlewares = [dynamic.DynamicContextMiddleware(app_config=app(enabled=mode != "master", injection=mode != "injection"), inject_memory=mode != "middleware")]
    if coalesce:
        middlewares.insert(0, SystemMessageCoalescingMiddleware())
    second = create_agent(model=restored_model, tools=[], middleware=middlewares, checkpointer=saver)

    def assert_interrupted(interrupted, snapshot):
        assert not model.seen
        assert any("private marker" in str(m.content) for m in interrupted["messages"])
        assert snapshot.next == ("model",)
        read = Mock(side_effect=AssertionError("model-node resume cannot read memory"))
        monkeypatch.setattr(prompt, "_get_memory_context", read)
        return read

    async def invoke():
        interrupted = await first.ainvoke({"messages": messages}, config)
        read = assert_interrupted(interrupted, await first.aget_state(config))
        result = await second.ainvoke(None, config)
        return result, await second.aget_state(config), read

    if async_run:
        result, snapshot, read = asyncio.run(invoke())
    else:
        interrupted = first.invoke({"messages": messages}, config)
        read = assert_interrupted(interrupted, first.get_state(config))
        result = second.invoke(None, config)
        snapshot = second.get_state(config)
    assert restored_model.seen
    assert any(m.content == "current task" for m in restored_model.seen[0])
    expected_memory = mode == "enabled"
    for observed in [restored_model.seen[0], result["messages"], snapshot.values["messages"]]:
        assert any("private marker" in str(m.content) for m in observed) is expected_memory
        assert any(m.id == "task__user" for m in observed)
    assert any("private marker" in str(m.content) for m in messages)
    read.assert_not_called()


@pytest.mark.parametrize("async_run", [False, True])
def test_model_boundary_filters_state_and_request_without_mutation(async_run):
    import asyncio

    from langchain.agents.middleware.types import ModelRequest, ModelResponse

    def triplet(identifier):
        return dynamic.DynamicContextMiddleware._make_reminder_and_user_messages(
            HumanMessage(content="current task", id=identifier),
            "<current_date>synthetic-date</current_date>",
            "private marker",
            reminder_date="synthetic-date",
        )

    stored = triplet("stored")
    transient = triplet("transient")
    literal = HumanMessage(content="user <memory>literal</memory>", id="literal")
    state = {"messages": stored, "task_memory": {"synthetic": "preserved"}}
    request = ModelRequest(model=RecordingModel(), messages=[stored[1], *transient, literal], state=state, runtime=None)
    response = ModelResponse(result=[AIMessage(content="synthetic-response")], structured_response={"synthetic": "preserved"})

    def handle(isolated):
        assert all("private marker" not in str(m.content) for m in isolated.messages)
        assert all("private marker" not in str(m.content) for m in isolated.state["messages"])
        assert literal in isolated.messages
        assert isolated.state["task_memory"] == state["task_memory"]
        return response

    async def ahandle(isolated):
        return handle(isolated)

    middleware = dynamic.DynamicContextMiddleware(app_config=app(enabled=False, injection=False))
    result = asyncio.run(middleware.awrap_model_call(request, ahandle)) if async_run else middleware.wrap_model_call(request, handle)
    assert result.model_response is response
    assert [m.id for m in result.command.update["messages"]] == ["stored__memory"]
    assert result.model_response.structured_response is response.structured_response
    assert len(response.result) == 1
    assert request.state is state
    assert state["messages"] is stored
    assert any("private marker" in str(m.content) for m in request.messages)
    assert any("private marker" in str(m.content) for m in state["messages"])


@pytest.mark.parametrize("async_run", [False, True])
def test_model_node_failure_resume_rechecks_disabled_memory(async_run):
    import asyncio

    from langgraph.checkpoint.memory import InMemorySaver

    class FailingOnceModel(RecordingModel):
        attempts: int = 0

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                self.seen.append(list(messages))
                raise ValueError("synthetic model failure")
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    saver = InMemorySaver()
    first = create_agent(model=RecordingModel(), tools=[], middleware=[dynamic.DynamicContextMiddleware(app_config=app(enabled=True))], checkpointer=saver, interrupt_before=["model"])
    model = FailingOnceModel()
    second = create_agent(model=model, tools=[], middleware=[dynamic.DynamicContextMiddleware(app_config=app(enabled=False, injection=False))], checkpointer=saver)
    config = {"configurable": {"thread_id": "synthetic-model-failure"}}
    state = {"messages": restored()}

    async def invoke():
        await first.ainvoke(state, config)
        with pytest.raises(ValueError, match="synthetic model failure"):
            await second.ainvoke(None, config)
        pending = await second.aget_state(config)
        assert any("private marker" in str(m.content) for m in pending.values["messages"])
        return await second.ainvoke(None, config)

    if async_run:
        result = asyncio.run(invoke())
    else:
        first.invoke(state, config)
        with pytest.raises(ValueError, match="synthetic model failure"):
            second.invoke(None, config)
        assert any("private marker" in str(m.content) for m in second.get_state(config).values["messages"])
        result = second.invoke(None, config)
    assert len(model.seen) == 2
    for messages in [*model.seen, result["messages"]]:
        assert all("private marker" not in str(m.content) for m in messages)
        assert any(m.content == "current task" for m in messages)


@pytest.mark.parametrize("async_run", [False, True])
@pytest.mark.parametrize("case", ["invalid_tool_repair", "provider_fallback", "circuit_fallback"])
def test_model_node_history_repair_and_error_fallback_are_isolated(monkeypatch, async_run, case):
    from langchain_core.messages import RemoveMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from deerflow.agents.middlewares.input_sanitization_middleware import InputSanitizationMiddleware
    from deerflow.agents.middlewares.llm_error_handling_middleware import LLMErrorHandlingMiddleware
    from deerflow.agents.middlewares.system_message_coalescing_middleware import SystemMessageCoalescingMiddleware

    class FailingModel(RecordingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            raise RuntimeError("synthetic provider failure")

    read = Mock(side_effect=AssertionError("model-node restore cannot read storage"))
    monkeypatch.setattr(prompt, "_get_memory_context", read)
    saver = InMemorySaver()
    initial_model = RecordingModel()
    first = create_agent(model=initial_model, tools=[], middleware=[dynamic.DynamicContextMiddleware(app_config=app(enabled=True))], checkpointer=saver, interrupt_before=["model"])
    original = restored()
    if case == "invalid_tool_repair":
        original.append(AIMessage(content="synthetic invalid request", id="invalid", invalid_tool_calls=[{"name": "synthetic_tool", "args": '{"x":', "id": "invalid-call", "error": "synthetic invalid json", "type": "invalid_tool_call"}]))
    # Freeze an independent native reference before either graph can edit messages.
    reference_input = {"messages": [m.model_copy(deep=True) for m in original if m.id != "task__memory"]}
    model = FailingModel() if case == "provider_fallback" else RecordingModel()
    config = app(injection=False)
    errors = LLMErrorHandlingMiddleware(app_config=config)
    if case == "circuit_fallback":
        for _ in range(errors.circuit_failure_threshold):
            errors._record_failure()
    chain = [InputSanitizationMiddleware(), errors, dynamic.DynamicContextMiddleware(app_config=config), SystemMessageCoalescingMiddleware()]
    second = create_agent(model=model, tools=[], middleware=chain, checkpointer=saver)
    thread = {"configurable": {"thread_id": "synthetic-history-repair"}}

    async def invoke():
        await first.ainvoke({"messages": original}, thread)
        assert (await first.aget_state(thread)).next == ("model",)
        result = await second.ainvoke(None, thread)
        return result, (await second.aget_state(thread)).values

    if async_run:
        result, snapshot = asyncio.run(invoke())
    else:
        first.invoke({"messages": original}, thread)
        assert first.get_state(thread).next == ("model",)
        result = second.invoke(None, thread)
        snapshot = second.get_state(thread).values
    assert not initial_model.seen
    assert len(model.seen) == (0 if case == "circuit_fallback" else 1)
    for messages in [*model.seen, result["messages"], snapshot["messages"]]:
        assert not any("private marker" in str(m.content) for m in messages)
        assert any("current task" in str(m.content) for m in messages)
        assert not any(isinstance(m, RemoveMessage) for m in messages)
    assert any("private marker" in str(m.content) for m in original)
    if case == "invalid_tool_repair":
        # Preserve the installed factory's repair behavior, including versions
        # that leave invalid calls untouched. All inputs are synthetic.
        reference = create_agent(model=RecordingModel(), tools=[])
        expected = asyncio.run(reference.ainvoke(reference_input)) if async_run else reference.invoke(reference_input)

        def repaired_ids(messages):
            return [m.tool_call_id for m in messages if getattr(m, "tool_call_id", None) is not None]

        assert repaired_ids(snapshot["messages"]) == repaired_ids(expected["messages"])

        def invalid_request(messages):
            return [m.model_dump(include={"content", "tool_calls", "invalid_tool_calls"}) for m in messages if m.id == "invalid"]

        assert invalid_request(snapshot["messages"]) == invalid_request(expected["messages"])
    read.assert_not_called()
