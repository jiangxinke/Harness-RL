from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import json
import traceback
from uuid import uuid4

import httpx
import openai
import pytest
from langchain_core.callbacks import BaseCallbackHandler, CallbackManager
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from slime_plugins.stackplanner import generate as generate_module
from slime_plugins.stackplanner.config import TrainingConfig, TrainingMode
from slime_plugins.stackplanner.model_factory import EpisodeModelFactory, make_openai_model_builder
from test_sp_training_generate_lifecycle import RecordingAdapter, base_sample, install_harness


def provider_error(status=None):
    request = httpx.Request("POST", "http://unused.invalid/private-url")
    if status is None:
        return openai.APIConnectionError(message="private exception text", request=request)
    response = httpx.Response(status, request=request)
    error_class = openai.BadRequestError if status == 400 else openai.APIStatusError
    return error_class("private exception text", response=response, body={"private": "body"})


def build_model(factory, role="researcher"):
    return factory(
        role=role,
        model_name="configured-model",
        episode_id=factory.episode_id,
        thread_id="thread-1",
        run_id="episode-run-1",
        action_id=None,
        task_id=None,
        continuation_attempt=0,
        app_config=None,
    )


@pytest.fixture
def provider_harness(monkeypatch):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected HTTP request")))
    monkeypatch.setattr("slime_plugins.stackplanner.model_factory._loop_local_async_client", lambda **_: client)

    def install(*, behavior, error, policy="fail", config=None, failing_role="researcher", qwen_recovery=False):
        def generate(model, *_, **__):
            if model.metadata["stackplanner_role"] == failing_role:
                failure = error() if callable(error) else error
                if failure is not None:
                    raise failure
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="answer"))])

        async def agenerate(model, *args, **kwargs):
            return generate(model, *args, **kwargs)

        monkeypatch.setattr(ChatOpenAI, "_generate", generate)
        monkeypatch.setattr(ChatOpenAI, "_agenerate", agenerate)
        harness = install_harness(
            monkeypatch,
            behavior=behavior,
            config=config or TrainingConfig(
                infrastructure_failure_policy=policy,
                frozen_base_url="http://unused.invalid/v1",
            ),
        )

        def builder(**options):
            return make_openai_model_builder(**{**options, "recover_qwen_tool_calls": qwen_recovery})

        monkeypatch.setattr(generate_module, "make_openai_model_builder", builder)
        return harness

    yield install
    asyncio.run(client.aclose())


@pytest.mark.parametrize("policy", ["fail", "remove"])
@pytest.mark.parametrize("ending", ["policy_state", "policy_exception"])
def test_swallowed_frozen_connection_error_obeys_failure_policy(provider_harness, policy, ending):
    error = provider_error()

    async def behavior(_inputs, factory):
        try:
            build_model(factory).invoke("private prompt")
        except openai.APIConnectionError:
            if ending == "policy_exception":
                raise type("GraphRecursionError", (RuntimeError,), {})("native recovery exhausted")
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    harness = provider_harness(behavior=behavior, error=error, policy=policy)
    call = generate_module.generate(harness.args, base_sample(), {})
    if policy == "fail":
        with pytest.raises(RuntimeError, match="frozen.*provider") as caught:
            asyncio.run(call)
        [record] = caught.value.provider_errors
        assert record["route"]["backend"] == "frozen"
        assert record["error_type"] == "APIConnectionError"
        assert "private exception text" not in "".join(traceback.format_exception(caught.value))
    else:
        [sample] = asyncio.run(call)
        assert sample.remove_sample
        assert sample.loss_mask == [0]
        assert "infrastructure_failure" in sample.metadata
    assert harness.adapter.finished == []
    assert set(harness.adapter.dropped) == set(harness.adapter.opened)


def test_native_qwen_provider_preserves_inherited_error_callbacks(provider_harness):
    async def behavior(_inputs, factory):
        model = build_model(factory)
        assert type(model).__name__ == "VllmChatModel"
        try:
            model.invoke("private prompt")
        except openai.APIConnectionError:
            pass
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    harness = provider_harness(behavior=behavior, error=provider_error(), qwen_recovery=True)
    with pytest.raises(generate_module.FrozenProviderInfrastructureError):
        asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert harness.adapter.finished == []


@pytest.mark.parametrize("error", [
    provider_error(),
    openai.APITimeoutError(request=httpx.Request("POST", "http://unused.invalid")),
    httpx.ConnectError("private exception text"),
    httpx.ReadTimeout("private exception text"),
    httpx.HTTPStatusError("private exception text", request=httpx.Request("POST", "http://unused.invalid"),
                          response=httpx.Response(503)),
    *(provider_error(status) for status in (408, 429, 500, 503, 599)),
])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_typed_service_errors_are_observed_before_native_swallow(provider_harness, error, asynchronous):
    async def behavior(_inputs, factory):
        model = build_model(factory)
        try:
            if asynchronous:
                await model.ainvoke("private prompt")
            else:
                model.invoke("private prompt")
        except Exception:
            pass
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    harness = provider_harness(behavior=behavior, error=error, policy="remove")
    [sample] = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert sample.remove_sample and sample.loss_mask == [0]
    [record] = sample.metadata["infrastructure_failure"]["provider_errors"]
    assert record["route"] == {"role": "researcher", "backend": "frozen", "trainable": False}
    assert record["run_id"] != "episode-run-1"
    assert record["error_type"] == type(error).__name__
    serialized = json.dumps(record)
    for private in ("private exception text", "private prompt", "private-url", "private", "body"):
        assert private not in serialized
    assert len(harness.factories[0].provider_calls()) == 1


@pytest.mark.parametrize("error", [
    *(provider_error(status) for status in (400, 401, 403, 409, 422, 600)),
    ValueError("HTTP 503 connection timeout"),
    FileNotFoundError("source unavailable"),
    json.JSONDecodeError("source format invalid", "", 0),
    TimeoutError("episode deadline"),
    asyncio.CancelledError(),
    concurrent.futures.CancelledError(),
])
def test_unknown_source_and_cancellation_errors_do_not_become_provider_infra(provider_harness, error):
    async def behavior(_inputs, factory):
        try:
            build_model(factory).invoke("private prompt")
        except BaseException:
            pass
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    harness = provider_harness(behavior=behavior, error=error)
    [sample] = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert not sample.remove_sample
    assert sample.reward == 0.0 and sample.loss_mask == [1]
    assert "infrastructure_failure" not in sample.metadata
    [record] = harness.factories[0].provider_calls()
    assert record.state in {"unknown", "cancelled"}
    if isinstance(error, openai.APIStatusError):
        assert record.status_code == error.status_code


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_valid_delivery_keeps_real_reward_despite_historical_provider_error(provider_harness, score):
    async def behavior(_inputs, factory):
        try:
            build_model(factory).invoke("private prompt")
        except openai.APIConnectionError:
            pass
        return {"messages": [AIMessage(content="right" if score else "wrong")]}

    harness = provider_harness(behavior=behavior, error=provider_error())
    [sample] = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert not sample.remove_sample
    assert sample.reward == score and sample.loss_mask == [1]
    assert "infrastructure_failure" not in sample.metadata
    assert harness.factories[0].provider_calls()[0].state == "service_error"
    assert harness.adapter.dropped == []


def test_later_success_on_same_model_does_not_invent_cross_run_retry(provider_harness):
    outcomes = iter([provider_error(), None])

    async def behavior(_inputs, factory):
        model = build_model(factory)
        try:
            model.invoke("private prompt")
        except openai.APIConnectionError:
            pass
        model.invoke("another private prompt")
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    harness = provider_harness(behavior=behavior, error=lambda: next(outcomes))
    with pytest.raises(generate_module.FrozenProviderInfrastructureError):
        asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    first, second = harness.factories[0].provider_calls()
    assert first.state == "service_error" and second.state == "completed"
    assert first.run_id != second.run_id
    assert harness.adapter.finished == []


def test_retry_policy_preserves_removed_sample_without_replaying(provider_harness):
    calls = []

    async def behavior(_inputs, factory):
        calls.append(factory.episode_id)
        try:
            build_model(factory).invoke("private prompt")
        except openai.APIConnectionError:
            pass
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    harness = provider_harness(behavior=behavior, error=provider_error(), policy="retry")
    [sample] = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert sample.remove_sample and sample.loss_mask == [0]
    assert sample.metadata["infrastructure_failure"]["retryable"] is True
    assert calls == [harness.factories[0].episode_id]


def test_actual_actor_route_is_not_reclassified_as_frozen(provider_harness):
    async def behavior(_inputs, factory):
        try:
            build_model(factory).invoke("private prompt")
        except openai.APIConnectionError:
            pass
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    config = TrainingConfig(mode=TrainingMode.SHARED_ALL_AGENTS, infrastructure_failure_policy="fail")
    harness = provider_harness(behavior=behavior, error=provider_error(), config=config)
    samples = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert all(not sample.remove_sample and sample.reward == 0.0 for sample in samples)
    [record] = harness.factories[0].provider_calls()
    assert record.route.backend.value == "actor"
    assert record.route.trainable


def test_frozen_override_is_observed_even_when_role_is_central(provider_harness):
    async def behavior(_inputs, factory):
        try:
            build_model(factory, "central").invoke("private prompt")
        except openai.APIConnectionError:
            pass
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    config = TrainingConfig(
        infrastructure_failure_policy="fail", frozen_base_url="http://unused.invalid/v1",
        role_overrides={"central": {"backend": "frozen", "trainable": False}},
    )
    harness = provider_harness(behavior=behavior, error=provider_error(), config=config, failing_role="central")
    with pytest.raises(generate_module.FrozenProviderInfrastructureError):
        asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    [record] = harness.factories[0].provider_calls()
    assert record.route.backend.value == "frozen" and record.route.role == "central"
    assert record.route.trainable is False


@pytest.mark.parametrize("manager", [False, True])
def test_existing_callbacks_and_bind_tools_preserve_observation(provider_harness, monkeypatch, manager):
    class Recorder(BaseCallbackHandler):
        def __init__(self):
            self.errors = []

        def on_llm_error(self, error, *, run_id, **kwargs):
            self.errors.append(run_id)

    recorder = Recorder()
    existing = CallbackManager([recorder]) if manager else [recorder]
    original_model_kwargs = generate_module._model_kwargs
    monkeypatch.setattr(
        generate_module, "_model_kwargs", lambda *a, **k: {**original_model_kwargs(*a, **k), "callbacks": existing},
    )

    async def behavior(_inputs, factory):
        model = build_model(factory).bind_tools([
            {"type": "function", "function": {"name": "probe", "parameters": {"type": "object"}}},
        ])
        try:
            model.invoke("private prompt")
        except openai.APIConnectionError:
            pass
        return {"sp_last_handler_result": {"termination": "recovery_exhausted"}}

    harness = provider_harness(behavior=behavior, error=provider_error(), policy="remove")
    [sample] = asyncio.run(generate_module.generate(harness.args, base_sample(), {}))
    assert sample.remove_sample
    assert list(existing.handlers if manager else existing) == [recorder]
    [record] = harness.factories[0].provider_calls()
    assert [str(run_id) for run_id in recorder.errors] == [record.run_id]


def standalone_factory(episode_id="episode-1"):
    builder = make_openai_model_builder(base_url="http://unused.invalid/v1")
    return EpisodeModelFactory(
        config=TrainingConfig(), episode_id=episode_id, policy_roles={"researcher"}, adapter=RecordingAdapter(),
        actor_model_builder=builder, frozen_model_builder=builder,
    )


@pytest.mark.parametrize("finish", [False, True])
def test_threaded_callback_identity_terminal_dedup_and_sealing(provider_harness, finish):
    factory = standalone_factory()
    callback = build_model(factory).callbacks[0]
    parent = uuid4()

    def complete(index):
        run_id = uuid4()
        callback.on_chat_model_start({}, [], run_id=run_id, parent_run_id=parent)
        if index % 2:
            callback.on_llm_error(provider_error(), run_id=run_id)
        else:
            callback.on_llm_end(None, run_id=run_id)
        callback.on_llm_error(provider_error(503), run_id=run_id)
        callback.on_llm_end(None, run_id=run_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(complete, range(40)))
    records = factory.provider_calls()
    assert len(records) == len({record.run_id for record in records}) == 40
    assert sum(record.state == "service_error" for record in records) == 20
    assert sum(record.state == "completed" for record in records) == 20
    assert {record.parent_run_id for record in records} == {str(parent)}
    pending = uuid4()
    callback.on_chat_model_start({}, [], run_id=pending)
    if finish:
        asyncio.run(factory.finish(base_sample=base_sample(), rollout_id=7, group_index=2, reward=0.0))
    else:
        asyncio.run(factory.abort())
    snapshot = factory.provider_calls()
    callback.on_llm_error(provider_error(), run_id=pending)
    callback.on_chat_model_start({}, [], run_id=uuid4())
    assert factory.provider_calls() == snapshot
    assert snapshot[-1].state == "pending"
    assert "private" not in json.dumps([dataclasses.asdict(record) for record in snapshot])


def test_factory_ledger_is_episode_local(provider_harness):
    first = standalone_factory("first")
    second = standalone_factory("second")
    callback = build_model(first).callbacks[0]
    run_id = uuid4()
    callback.on_chat_model_start({}, [], run_id=run_id)
    callback.on_llm_error(provider_error(), run_id=run_id)
    assert len(first.provider_calls(seal=True)) == 1
    assert second.provider_calls() == ()


@pytest.mark.parametrize("ending", ["cancel", "deadline"])
def test_episode_shutdown_does_not_apply_provider_failure_policy(provider_harness, ending):
    async def behavior(_inputs, factory):
        try:
            build_model(factory).invoke("private prompt")
        except openai.APIConnectionError:
            pass
        if ending == "cancel":
            raise asyncio.CancelledError
        raise TimeoutError("episode deadline")

    harness = provider_harness(behavior=behavior, error=provider_error())
    call = generate_module.generate(harness.args, base_sample(), {})
    if ending == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(call)
    else:
        [sample] = asyncio.run(call)
        assert sample.remove_sample
        assert "provider_errors" not in sample.metadata["infrastructure_failure"]
    assert harness.adapter.finished == []
    assert set(harness.adapter.dropped) == set(harness.adapter.opened)


def test_sdk_hidden_retry_success_has_one_completed_callback_record(provider_harness):
    requests = []

    def respond(request):
        requests.append(request.method)
        if len(requests) == 1:
            return httpx.Response(503, json={"error": {"message": "test service unavailable"}})
        return httpx.Response(200, json={
            "id": "test-completion", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "answer"},
                         "finish_reason": "stop"}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        builder = make_openai_model_builder(
            base_url="http://unused.invalid/v1", model_kwargs={"http_client": client, "max_retries": 1},
        )
        factory = EpisodeModelFactory(
            config=TrainingConfig(), episode_id="episode-1", policy_roles={"researcher"}, adapter=RecordingAdapter(),
            actor_model_builder=builder, frozen_model_builder=builder,
        )
        assert build_model(factory).invoke("private prompt").content == "answer"
    assert requests == ["POST", "POST"]
    [record] = factory.provider_calls()
    assert record.state == "completed" and record.error_type is None
