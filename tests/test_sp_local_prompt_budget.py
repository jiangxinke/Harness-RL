"""Explicit frozen-provider local template budgets, without a model service."""

import asyncio
import copy
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from deerflow.config.app_config import AppConfig
from deerflow.models import create_chat_model
from deerflow.models.vllm_provider import VllmChatModel
from deerflow.sp import source_prefetch
from slime_plugins.stackplanner import benchmark_training as training
from slime_plugins.stackplanner.config import TrainingConfig
from slime_plugins.stackplanner.model_factory import (
    EpisodeModelFactory,
    make_openai_model_builder,
)


class Tokenizer:
    def __init__(self):
        self.inputs = []

    def apply_chat_template(self, messages, *, tools, **kwargs):
        self.inputs.append((copy.deepcopy(messages), copy.deepcopy(tools), kwargs))
        return list(
            range(
                sum(len(row.get("content") or "") for row in messages)
                + len(json.dumps(tools))
                + 8
            )
        )


@pytest.fixture
def local_models(monkeypatch):
    tokenizer = Tokenizer()
    sent = []
    monkeypatch.setattr(source_prefetch, "_cached_tokenizer", lambda _: tokenizer)

    def generate(self, messages, **kwargs):
        sent.append(copy.deepcopy(messages))
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="summary"))]
        )

    async def agenerate(self, messages, **kwargs):
        return generate(self, messages, **kwargs)

    monkeypatch.setattr(VllmChatModel, "_generate", generate)
    monkeypatch.setattr(VllmChatModel, "_agenerate", agenerate)
    builder = make_openai_model_builder(
        base_url="http://provider.invalid/v1",
        recover_qwen_tool_calls=True,
        model_kwargs={
            "max_tokens": 256,
            "max_retries": 0,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    )
    config = TrainingConfig(max_context_tokens=4096, max_response_tokens=256)
    factory = EpisodeModelFactory(
        config=config,
        episode_id="budget",
        policy_roles={"coder"},
        adapter=SimpleNamespace(),
        actor_model_builder=builder,
        frozen_model_builder=builder,
        model_version="synthetic",
    )

    @contextmanager
    def models(declared=True, roles=None):
        payload = {
            "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
            "models": [
                {
                    "name": "base",
                    "model": "synthetic",
                    "use": "langchain_openai:ChatOpenAI",
                    "context_window": 4096,
                }
            ],
            "summarization": {
                "enabled": True,
                "context_safety_margin": 16,
                "output_token_reserve": 256,
            },
        }
        if declared:
            payload["benchmark_prompt_tokenizers"] = roles or {
                "coder": {"tokenizer": "synthetic-tokenizer", "template": "qwen3"},
                "summarizer": {"tokenizer": "synthetic-tokenizer", "template": "qwen3"},
            }
        app = AppConfig.model_validate(payload)
        with training.model_aliases(
            app, factory, {"coder": "sp-coder"}, thread_id="t", run_id="r"
        ) as routed:
            name = routed.subagents.agents["sp-coder"].model
            model = create_chat_model(name, app_config=routed, attach_tracing=False)
            yield model, routed

    return models, tokenizer, sent, factory


def test_preflight_stops_oversized_completed_tool_without_request(local_models):
    models, _, sent, factory = local_models
    messages = [
        HumanMessage(content="keep complete task"),
        AIMessage(
            content="", tool_calls=[{"id": "x", "name": "read_file", "args": {}}]
        ),
        ToolMessage(content="1 " * 3000, tool_call_id="x", name="read_file"),
    ]
    original = copy.deepcopy(messages)
    with models() as (model, _):
        with pytest.raises(training.EpisodeStopped):
            model.invoke(messages)
        with pytest.raises(training.EpisodeStopped):
            model.invoke(messages)
    assert not sent and messages == original
    assert factory._local_prompt_budget_failed


@pytest.mark.parametrize("asynchronous", [False, True])
def test_schema_and_full_reply_reserve_are_counted(local_models, asynchronous):
    models, tokenizer, sent, _ = local_models
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "x" * 4000,
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    with models() as (model, _):
        bound = model.bind_tools(tools)
        with pytest.raises(training.EpisodeStopped):
            if asynchronous:
                asyncio.run(bound.ainvoke([HumanMessage(content="short")]))
            else:
                bound.invoke([HumanMessage(content="short")])
    assert tokenizer.inputs[-1][1] == tools and not sent


def test_default_unconfigured_preserves_provider_behavior(local_models):
    models, tokenizer, sent, _ = local_models
    with models(declared=False) as (model, _):
        assert model.invoke([HumanMessage(content="1 " * 3000)]).content == "summary"
        counter = getattr(model, "local_prompt_token_counter", lambda: None)()
        assert counter is None
    assert len(sent) == 1 and not tokenizer.inputs


def test_wire_system_merge_and_template_options_are_used(local_models):
    models, tokenizer, sent, _ = local_models
    messages = [
        SystemMessage(content="first"),
        HumanMessage(content="task"),
        SystemMessage(content="date"),
    ]
    with models() as (model, _):
        counter = model.local_prompt_token_counter()
        assert counter(messages) > 0
        model.invoke(messages)
    rows, _, opts = tokenizer.inputs[-1]
    assert rows[0]["content"] == "first\n\ndate" and len(rows) == 2
    assert opts == {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    assert len(sent) == 1 and len(messages) == 3


@pytest.mark.parametrize("kind", ["reasoning", "multimodal", "template"])
def test_unsupported_wire_is_fail_closed(local_models, kind):
    models, _, sent, _ = local_models
    with models() as (model, _):
        messages = [HumanMessage(content="task")]
        kwargs = {}
        if kind == "reasoning":
            messages.append(
                AIMessage(
                    content="answer", additional_kwargs={"reasoning_content": "hidden"}
                )
            )
        elif kind == "multimodal":
            messages[0] = HumanMessage(
                content=[
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA=="},
                    }
                ]
            )
        else:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False, "custom": True}
            }
        with pytest.raises(training.EpisodeStopped):
            model.invoke(messages, **kwargs)
    assert not sent


def test_actor_cannot_borrow_frozen_tokenizer_declaration(local_models):
    models, _, _, _ = local_models
    with pytest.raises(ValueError, match="explicit frozen"):
        with models(roles={"central": {"tokenizer": "synthetic", "template": "qwen3"}}):
            pass


def test_declared_counter_drives_native_summary_factory(local_models, monkeypatch):
    from deerflow.agents.middlewares import summarization_middleware as sm

    models, tokenizer, sent, _ = local_models
    with models() as (model, routed):
        name = routed.subagents.agents["sp-coder"].model
        middleware = sm.create_summarization_middleware(
            app_config=routed,
            main_model_name=name,
            output_token_limit=256,
            preserve_initial_system_messages=True,
        )
        messages = [
            HumanMessage(content="1 " * 800),
            AIMessage(content="answer"),
            HumanMessage(content="continue"),
        ]
        assert middleware.token_counter(messages) > 1500
        assert middleware._partial_token_counter(messages) == middleware.token_counter(
            messages
        )
        assert tokenizer.inputs
        assert not sent


def test_alias_expiry_removes_local_tokenizer_state(local_models):
    models, _, _, _ = local_models
    with models() as (model, _):
        key = model.provider_key
        assert key in training._PROMPT_TOKENIZERS
    assert key not in training._PROMPT_TOKENIZERS
    with pytest.raises(RuntimeError, match="expired"):
        model.invoke([HumanMessage(content="no request")])


@pytest.mark.parametrize("asynchronous", [False, True])
def test_real_agent_tool_result_stops_without_tool_replay(
    local_models, monkeypatch, asynchronous
):
    from langchain.agents import create_agent
    from langgraph.errors import NodeCancelledError
    from deerflow.agents.middlewares.llm_error_handling_middleware import (
        LLMErrorHandlingMiddleware,
    )

    models, _, _, factory = local_models
    calls, tools = [], []

    def generate(self, messages, **kwargs):
        calls.append(1)
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "only-call",
                                "name": "read_fixture",
                                "args": {},
                            }
                        ],
                    )
                )
            ]
        )

    async def agenerate(self, messages, **kwargs):
        return generate(self, messages, **kwargs)

    def read_fixture() -> str:
        """Read the complete synthetic evidence once."""
        tools.append(1)
        return "1 " * 3000

    monkeypatch.setattr(VllmChatModel, "_generate", generate)
    monkeypatch.setattr(VllmChatModel, "_agenerate", agenerate)
    with models() as (model, routed):
        graph = create_agent(
            model=model,
            tools=[read_fixture],
            middleware=[LLMErrorHandlingMiddleware(app_config=routed)],
        )
        with pytest.raises(NodeCancelledError) as error:
            if asynchronous:
                asyncio.run(
                    graph.ainvoke({"messages": [HumanMessage(content="read evidence")]})
                )
            else:
                graph.invoke({"messages": [HumanMessage(content="read evidence")]})
    assert isinstance(error.value.__cause__, training.EpisodeStopped)
    assert len(calls) == len(tools) == 1
    assert factory._local_prompt_budget_failed


@pytest.mark.parametrize("policy", ["fail", "remove"])
def test_local_failure_is_not_retryable(local_models, monkeypatch, policy):
    from slime.utils.types import Sample

    _, _, _, factory = local_models
    calls = []

    async def abort(*args, **kwargs):
        calls.append("abort")

    monkeypatch.setattr(training, "_abort_factory", abort)
    monkeypatch.setattr(
        training, "_persist_failure", lambda *args: calls.append("persist")
    )
    operation = training._finish_local_prompt_failure(
        SimpleNamespace(infrastructure_failure_policy=policy),
        factory,
        Sample(prompt="synthetic"),
        "episode",
        None,
    )
    if policy == "fail":
        with pytest.raises(RuntimeError, match="local prompt budget"):
            asyncio.run(operation)
    else:
        samples = asyncio.run(operation)
        assert samples[0].metadata["infrastructure_failure"]["retryable"] is False
        assert samples[0].remove_sample
    assert calls == ["abort", "persist"]


def test_tool_protocol_recovery_prompt_is_also_reserved(local_models):
    from deerflow.models.vllm_provider import _TOOL_PROTOCOL_CORRECTION

    models, tokenizer, sent, _ = local_models
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    with models() as (model, _):
        model.bind_tools(tools).invoke([HumanMessage(content="short")])
    assert len(tokenizer.inputs) == 2
    assert tokenizer.inputs[1][0][-1] == {
        "content": _TOOL_PROTOCOL_CORRECTION,
        "role": "user",
    }
    assert len(sent) == 1


def test_failed_summary_keeps_body_and_final_preflight_stops(local_models):
    from langchain_core.language_models import BaseChatModel
    from deerflow.agents.middlewares.summarization_middleware import (
        DeerFlowSummarizationMiddleware,
    )

    class FailedSummary(BaseChatModel):
        @property
        def _llm_type(self):
            return "synthetic-failed-summary"

        def _generate(self, messages, **kwargs):
            raise RuntimeError("synthetic summary failure")

    models, _, sent, _ = local_models
    with models() as (model, _):
        rows = [
            HumanMessage(content="first task"),
            AIMessage(content="first answer"),
            HumanMessage(content="1 " * 3000),
        ]
        original = [row.content for row in rows]
        middleware = DeerFlowSummarizationMiddleware(
            model=FailedSummary(),
            trigger=("tokens", 100),
            keep=("messages", 1),
            token_counter=model.local_prompt_token_counter(),
        )
        assert (
            middleware.before_model({"messages": rows}, SimpleNamespace(context={}))
            is None
        )
        assert [row.content for row in rows] == original
        with pytest.raises(training.EpisodeStopped):
            model.invoke(rows)
    assert not sent


@pytest.mark.parametrize("external_cancel", [False, True])
def test_episode_budget_marker_does_not_swallow_external_cancel(
    local_models, monkeypatch, tmp_path, external_cancel
):
    from contextlib import nullcontext
    from dcc_harness.datasets import benchmark_plugins
    from deerflow.sp import runtime
    from slime.utils.types import Sample
    from slime_plugins.stackplanner import benchmark_data

    _, _, _, factory = local_models
    app = AppConfig.model_validate(
        {
            "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
            "models": [
                {
                    "name": "base",
                    "model": "synthetic",
                    "use": "langchain_openai:ChatOpenAI",
                }
            ],
            "memory": {"enabled": False, "injection_enabled": False},
        }
    )
    task = SimpleNamespace(
        split="train", files=(), public_input=lambda: SimpleNamespace()
    )
    monkeypatch.setattr(benchmark_data, "task_from_sample", lambda _: task)
    monkeypatch.setattr(benchmark_data, "training_plugin", lambda _: SimpleNamespace())
    monkeypatch.setattr(
        benchmark_data, "training_bundle_scope", lambda *args: nullcontext()
    )
    monkeypatch.setattr(benchmark_plugins, "configure_dataset_app", lambda app, _: app)
    monkeypatch.setattr(benchmark_plugins, "build_inputs", lambda *args, **kwargs: {})
    monkeypatch.setattr(AppConfig, "from_file", classmethod(lambda cls, _: app))
    monkeypatch.setattr(training, "_check_native_imports", lambda _: None)
    monkeypatch.setattr(
        training,
        "_adapter_service",
        lambda *args: SimpleNamespace(adapter=None, app_handle=SimpleNamespace(port=1)),
    )
    monkeypatch.setattr(training, "make_openai_model_builder", lambda **kwargs: None)
    monkeypatch.setattr(training, "EpisodeModelFactory", lambda **kwargs: factory)
    monkeypatch.setattr(training, "native_scope", lambda *args: nullcontext())
    owner = None

    def graph(*args, **kwargs):
        class Graph:
            async def astream(self, *args, **kwargs):
                factory._local_prompt_budget_failed = True
                if external_cancel:
                    owner.cancel()
                raise training.EpisodeStopped("synthetic local budget stop")
                yield  # This is the native streaming interface, with no tool work.

        return Graph()

    monkeypatch.setattr(runtime, "make_sp_agent", graph)
    config = TrainingConfig(
        run_id="budget-cancel",
        output_root=str(tmp_path),
        deer_flow_config_path=str(tmp_path / "unused.yaml"),
    )

    async def run():
        nonlocal owner
        owner = asyncio.current_task()
        return await training._generate_episode(
            SimpleNamespace(hf_checkpoint="synthetic"),
            Sample(prompt="synthetic", metadata={}),
            False,
            config,
        )

    if external_cancel:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(run())
    else:
        samples = asyncio.run(run())
        assert samples[0].metadata["infrastructure_failure"]["retryable"] is False
    assert not training._PROVIDERS and not training._PROMPT_TOKENIZERS


def test_async_local_counter_yields_to_same_loop(local_models, monkeypatch):
    import threading

    models, tokenizer, sent, _ = local_models
    entered, progressed, release, finished = (threading.Event() for _ in range(4))
    timing = {}
    original_count = tokenizer.apply_chat_template

    def slow_count(*args, **kwargs):
        timing["counter_thread"] = threading.get_ident()
        entered.set()
        try:
            assert release.wait(2), "finite synthetic counter release timed out"
            return original_count(*args, **kwargs)
        finally:
            finished.set()

    def release_counter():
        if entered.wait(2):
            timing["same_loop_progressed_before_release"] = progressed.wait(0.5)
        release.set()

    monkeypatch.setattr(tokenizer, "apply_chat_template", slow_count)
    controller = threading.Thread(target=release_counter)
    controller.start()

    async def run(model):
        timing["loop_thread"] = threading.get_ident()
        request = asyncio.create_task(model.ainvoke([HumanMessage(content="short")]))
        while not entered.is_set():
            await asyncio.sleep(0)
        if not finished.is_set():
            assert not sent
            progressed.set()
        return await asyncio.wait_for(request, 3)

    try:
        with models() as (model, _):
            assert asyncio.run(run(model)).content == "summary"
        assert timing["same_loop_progressed_before_release"]
        assert timing["counter_thread"] != timing["loop_thread"]
        assert len(sent) == 1
    finally:
        release.set()
        controller.join(timeout=3)
        assert not controller.is_alive() and finished.is_set()


@pytest.mark.parametrize("stop_kind", ["external_cancel", "episode_abort"])
def test_async_preflight_stop_never_creates_model_request(
    local_models, monkeypatch, stop_kind
):
    import threading

    models, tokenizer, sent, _ = local_models
    entered, release, finished = (threading.Event() for _ in range(3))
    original_count = tokenizer.apply_chat_template
    created_requests = []
    original_create_task = asyncio.create_task

    def record_request(coroutine, *args, **kwargs):
        frame = getattr(coroutine, "cr_frame", None)
        if frame is not None and isinstance(frame.f_locals.get("self"), VllmChatModel):
            created_requests.append(1)
        return original_create_task(coroutine, *args, **kwargs)

    def slow_count(*args, **kwargs):
        entered.set()
        try:
            assert release.wait(2), "finite synthetic counter release timed out"
            return original_count(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(tokenizer, "apply_chat_template", slow_count)
    monkeypatch.setattr(asyncio, "create_task", record_request)

    async def run(model):
        request = asyncio.create_task(model.ainvoke([HumanMessage(content="short")]))
        try:
            async with asyncio.timeout(3):
                while not entered.is_set():
                    await asyncio.sleep(0)
                assert not finished.is_set() and not sent and not created_requests
                if stop_kind == "external_cancel":
                    request.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await request
                    # The real coroutine exited while its CPU thread is still owned
                    # by the default executor. Cancellation must not send a request.
                    assert not finished.is_set()
                else:
                    model._registration()[-1].set()
                release.set()
                if stop_kind == "episode_abort":
                    with pytest.raises(training.EpisodeStopped):
                        await request
                while not finished.is_set():
                    await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not sent and not created_requests
        finally:
            release.set()
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)

    with models() as (model, _):
        asyncio.run(run(model))
    assert finished.is_set() and not sent and not created_requests


def test_record_native_provider_once_without_alias_or_budget_regression(local_models, monkeypatch, tmp_path):
    models, _, sent, _ = local_models
    monkeypatch.setenv("SP_RECORD_INTERFACE_CALLS", "1")
    monkeypatch.setenv("SP_INTERFACE_CALLS_DIR", str(tmp_path))
    with models() as (model, _):
        assert type(model) is training.BenchmarkTrainingModel
        model.invoke([HumanMessage(content="count")])
    assert len(sent) == 1
    rows = [json.loads(line) for path in tmp_path.rglob("interface_calls.jsonl") for line in path.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["role"] == "sp-coder"
    assert rows[0]["request"]["messages"][-1]["content"] == "count"
