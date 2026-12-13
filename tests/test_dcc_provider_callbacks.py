from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest


if os.environ.get("SP_DCC_PROVIDER_TEST_CHILD") != "1":

    def test_dcc_provider_callbacks_in_isolated_process():
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--noconftest", str(Path(__file__).resolve()), "-q"],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "SP_DCC_PROVIDER_TEST_CHILD": "1", "PYTHONUTF8": "1"},
            capture_output=True, text=True, timeout=120, check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

else:
    ROOT = Path(__file__).resolve().parents[1]
    NATIVE = ROOT / "StackPlanner2-DCCv2"
    for source in (ROOT / "slime", NATIVE, NATIVE / "backend/packages/harness"):
        sys.path.insert(0, str(source))

    import httpx
    import openai
    from langchain_core.callbacks import BaseCallbackHandler, CallbackManager
    from langchain_core.messages import AIMessage, HumanMessage

    from slime.utils.types import Sample
    from slime_plugins.stackplanner import benchmark_training as training
    from slime_plugins.stackplanner.config import TrainingConfig
    from slime_plugins.stackplanner.generate import FrozenProviderInfrastructureError
    from slime_plugins.stackplanner.model_factory import EpisodeModelFactory, make_openai_model_builder
    from slime_plugins.stackplanner.rewards import RewardResult

    class Recorder(BaseCallbackHandler):
        def __init__(self):
            self.started = []
            self.completed = []
            self.failed = []
            self.tags = {}
            self.metadata = {}

        def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
            self.started.append((str(run_id), str(parent_run_id) if parent_run_id is not None else None))
            self.tags[str(run_id)] = kwargs.get("tags", [])
            self.metadata[str(run_id)] = kwargs.get("metadata", {})

        def on_llm_end(self, response, *, run_id, **kwargs):
            self.completed.append(str(run_id))

        def on_llm_error(self, error, *, run_id, **kwargs):
            self.failed.append(str(run_id))

    class Adapter:
        def __init__(self):
            self.opened = []
            self.finished = []
            self.dropped = []

        def open_session(self, sid, **kwargs):
            self.opened.append(sid)

        async def finish_session(self, sid, **kwargs):
            self.finished.append(sid)
            return [Sample(tokens=[1, 2], response_length=1, loss_mask=[1], rollout_log_probs=[-0.1])]

        async def drop_session(self, sid, **kwargs):
            self.dropped.append(sid)

    @pytest.fixture
    def provider_env(monkeypatch):
        environment = SimpleNamespace(status=200, requests=[], adapter=Adapter(), recorder=Recorder())

        def endpoint(request):
            environment.requests.append(request.url.host)
            status = environment.status if request.url.host == "frozen.invalid" else 200
            if status != 200:
                error = getattr(environment, "error", {"message": "private provider failure text"})
                return httpx.Response(status, json={"error": error})
            return httpx.Response(200, json={
                "id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "fixture answer"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
                          "prompt_tokens_details": {"cached_tokens": 1}},
            })

        with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
            async_client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
            monkeypatch.setattr(
                "slime_plugins.stackplanner.model_factory._loop_local_async_client", lambda **_: async_client,
            )
            environment.model_kwargs = {"http_client": client, "max_retries": 0,
                                        "callbacks": [environment.recorder]}
            yield environment
            asyncio.run(async_client.aclose())

    def make_factory(environment):
        builder = make_openai_model_builder(
            base_url="http://frozen.invalid/v1", model="fixture", model_kwargs=environment.model_kwargs,
        )
        return EpisodeModelFactory(
            config=TrainingConfig(), episode_id="episode", policy_roles={"researcher"},
            adapter=environment.adapter, actor_model_builder=builder, frozen_model_builder=builder,
        )

    @contextmanager
    def registered_proxy(factory):
        key = uuid4().hex
        abort = threading.Event()
        with training._PROVIDER_LOCK:
            training._PROVIDERS[key] = (factory, "researcher", "thread", "episode-run", "fixture", abort)
        try:
            yield training.BenchmarkTrainingModel(provider_key=key)
        finally:
            with training._PROVIDER_LOCK:
                training._PROVIDERS.pop(key, None)

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("status", [200, 503])
    def test_real_proxy_own_observer_records_provider_without_child_forwarding(provider_env, asynchronous, status):
        provider_env.status = status
        factory = make_factory(provider_env)
        recorder = Recorder()
        local_recorder = Recorder()
        callbacks = CallbackManager([recorder], inheritable_handlers=[recorder])
        callbacks.add_handler(local_recorder, inherit=False)
        outer_id = uuid4()

        async def run():
            with registered_proxy(factory) as proxy:
                bound = proxy.bind_tools([])
                config = {"callbacks": callbacks, "run_id": outer_id, "tags": ["test-parent-tag"],
                          "metadata": {"test_marker": "inherited"}}
                if asynchronous:
                    return await bound.ainvoke([HumanMessage(content="private prompt")], config=config)
                return bound.invoke([HumanMessage(content="private prompt")], config=config)

        if status == 503:
            with pytest.raises(openai.APIStatusError):
                asyncio.run(run())
        else:
            assert asyncio.run(run()).content == "fixture answer"
        [record] = factory.provider_calls()
        assert record.parent_run_id is None
        assert record.run_id != str(outer_id)
        assert recorder.started == [(str(outer_id), None)]
        assert len(recorder.failed if status == 503 else recorder.completed) == 1
        assert len(provider_env.recorder.started) == 1
        assert local_recorder.started == [(str(outer_id), None)]
        assert "test-parent-tag" in recorder.tags[str(outer_id)]
        assert recorder.metadata[str(outer_id)]["test_marker"] == "inherited"
        assert record.route.backend.value == "frozen"
        assert record.state == ("service_error" if status == 503 else "completed")
        assert provider_env.requests == ["frozen.invalid"]

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_proxy_direct_generate_without_run_manager_remains_supported(provider_env, asynchronous):
        factory = make_factory(provider_env)

        async def run():
            with registered_proxy(factory) as proxy:
                if asynchronous:
                    return await proxy._agenerate([HumanMessage(content="fixture")])
                return proxy._generate([HumanMessage(content="fixture")])

        result = asyncio.run(run())
        assert result.generations[0].message.content == "fixture answer"
        [record] = factory.provider_calls()
        assert record.parent_run_id is None and record.state == "completed"

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_native_token_collector_counts_one_provider_response_once(provider_env, asynchronous):
        from deerflow.subagents.token_collector import SubagentTokenCollector

        collector = SubagentTokenCollector("fixture-researcher")
        factory = make_factory(provider_env)
        outer_id = uuid4()

        async def run():
            with registered_proxy(factory) as proxy:
                config = {"callbacks": [collector], "run_id": outer_id}
                if asynchronous:
                    return await proxy.ainvoke("fixture", config=config)
                return proxy.invoke("fixture", config=config)

        message = asyncio.run(run())
        records = collector.snapshot_records()
        assert len(records) == 1
        assert records[0]["source_run_id"] == str(outer_id)
        assert records[0]["input_tokens"] == 3 and records[0]["output_tokens"] == 2
        assert records[0]["total_tokens"] == message.usage_metadata["total_tokens"] == 5
        assert records[0]["cache_read_tokens"] == 1
        assert provider_env.requests == ["frozen.invalid"]

    @pytest.mark.parametrize("limits,window", [
        ({}, 12000), ({"context_window": 16000}, 12000),
        ({"context_window": 9000}, 9000), ({"profile": {"max_input_tokens": 7000}}, 7000),
    ])
    def test_aliases_bound_native_compression_to_rollout_window(provider_env, limits, window):
        from deerflow.config.app_config import AppConfig

        app = AppConfig.model_validate({
            "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
            "models": [{"name": "fixture", "model": "fixture", "use": "langchain_openai:ChatOpenAI", **limits}],
            "summarization": {"enabled": True},
        })
        factory = make_factory(provider_env)
        factory.config.max_context_tokens = 12000
        factory.config.max_response_tokens = 900
        with training.model_aliases(app, factory, {"researcher": "sp-researcher"}, thread_id="t", run_id="r") as routed:
            assert len(routed.models) == 3
            assert all(alias.context_window == window and alias.max_tokens == 900 for alias in routed.models)
            summary = routed.summarization
            assert summary.enabled and summary.output_token_reserve + summary.context_safety_margin < window
        assert app.models[0].context_window == limits.get("context_window")
        assert not training._PROVIDERS

    @pytest.fixture
    def episode_harness(tmp_path, monkeypatch, provider_env):
        from deerflow.config import paths
        from deerflow.config.paths import Paths
        from deerflow.sp import runtime
        from slime_plugins.stackplanner.benchmark_data import prepare_training_rows
        from test_sp_benchmark_data import task

        row = prepare_training_rows([task()])[0]
        sample = Sample(index=1, prompt=row["prompt"], label=row["label"], metadata=row["metadata"])
        native_config = tmp_path / "native.json"
        native_config.write_text(json.dumps({
            "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
            "models": [{"name": "fixture", "model": "fixture", "use": "langchain_openai:ChatOpenAI"}],
        }))
        config = TrainingConfig(
            stackplanner_path=str(NATIVE), deer_flow_config_path=str(native_config), output_root=str(tmp_path),
            run_id="provider-test", frozen_base_url="http://frozen.invalid/v1", infrastructure_failure_policy="fail",
        )
        monkeypatch.setattr(training, "_load_training_config", lambda: config)
        monkeypatch.setattr(paths, "get_paths", lambda: Paths(str(tmp_path / "sandbox")))
        monkeypatch.setattr(training, "_adapter_service", lambda *_: SimpleNamespace(
            adapter=provider_env.adapter, app_handle=SimpleNamespace(port=1),
        ))
        original_kwargs = training._model_kwargs
        monkeypatch.setattr(training, "_model_kwargs", lambda *a, **k: {
            **original_kwargs(*a, **k), **provider_env.model_kwargs,
        })
        environment = SimpleNamespace(config=config, sample=sample, factories=[], ending="policy_state", score=0.0)

        def factory(**kwargs):
            result = EpisodeModelFactory(**kwargs)
            environment.factories.append(result)
            return result

        monkeypatch.setattr(training, "EpisodeModelFactory", factory)
        monkeypatch.setattr(training, "_load_function", lambda _: lambda *_: RewardResult(environment.score, {}))

        def graph(runtime_config, *, app_config):
            async def stream(*args, **kwargs):
                from deerflow.models.factory import create_chat_model
                from langgraph.errors import GraphRecursionError

                central = create_chat_model(app_config.models[0].name, app_config=app_config, attach_tracing=False)
                await central.ainvoke([HumanMessage(content="fixture actor input")])
                researcher = create_chat_model(
                    app_config.subagents.agents["sp-researcher"].model, app_config=app_config, attach_tracing=False,
                )
                try:
                    await researcher.ainvoke([HumanMessage(content="private prompt")])
                except openai.APIStatusError:
                    if environment.ending == "propagate":
                        raise
                if environment.ending == "policy_exception":
                    raise GraphRecursionError("policy budget exhausted")
                if environment.ending == "valid":
                    yield "values", {
                        "messages": [AIMessage(content="accepted native answer", id="answer")],
                        "sp_loop_run_id": runtime_config["context"]["run_id"], "sp_loop_iteration": 1,
                        "sp_max_loop_iterations": 20,
                        "sp_last_handler_result": {"next_step": "continue", "action_type": "THINK",
                                                   "action_id": "answer"},
                    }
                else:
                    yield "values", {"sp_recovery_exhausted": {"target_agent": "researcher", "attempts": 1}}

            return SimpleNamespace(astream=stream)

        monkeypatch.setattr(runtime, "make_sp_agent", graph)
        environment.run = lambda: asyncio.run(training.generate(
            SimpleNamespace(hf_checkpoint="fixture-checkpoint"), sample, {},
        ))
        return environment

    @pytest.mark.parametrize("ending", ["policy_state", "policy_exception", "propagate"])
    @pytest.mark.parametrize("error", [
        {"message": "The input (990 tokens) is longer than the model's context length (800 tokens)."},
        {"message": "The input 990 tokens is longer than model context 800"},
        {"message": "private provider failure text", "code": "context_length_exceeded"},
    ])
    def test_context_overflow_is_removed_without_reward_or_retry(episode_harness, provider_env, ending, error):
        episode_harness.ending = ending
        episode_harness.config.infrastructure_failure_policy = "retry"
        provider_env.status = 400
        provider_env.error = error
        [sample] = episode_harness.run()
        assert sample.remove_sample and sample.loss_mask == [0]
        failure = sample.metadata["infrastructure_failure"]
        assert failure["kind"] == "context_overflow" and failure["retryable"] is False
        assert failure["provider_errors"][0]["route"]["backend"] == "frozen"
        assert provider_env.requests == ["127.0.0.1", "frozen.invalid"]
        assert not provider_env.adapter.finished
        assert set(provider_env.adapter.dropped) == set(provider_env.adapter.opened)
        [path] = list(episode_harness.config.run_dir.rglob("failure.json"))
        assert error["message"] not in path.read_text()
        assert not list(episode_harness.config.run_dir.rglob("reward.json"))

    @pytest.mark.parametrize("ending", ["policy_state", "valid"])
    def test_context_failure_respects_fail_policy_and_recovered_deliveries(episode_harness, provider_env, ending):
        episode_harness.ending = ending
        episode_harness.score = 0.75
        provider_env.status = 400
        provider_env.error = {"code": "context_length_exceeded", "message": "private failure"}
        if ending == "valid":
            [sample] = episode_harness.run()
            assert not sample.remove_sample and sample.reward == 0.75
        else:
            with pytest.raises(RuntimeError, match="provider context overflow"):
                episode_harness.run()
            assert set(provider_env.adapter.dropped) == set(provider_env.adapter.opened)

    @pytest.mark.parametrize("ending", ["policy_state", "policy_exception"])
    def test_real_episode_propagates_frozen_fail_marker(episode_harness, provider_env, ending):
        episode_harness.ending = ending
        provider_env.status = 503
        with pytest.raises(FrozenProviderInfrastructureError) as caught:
            episode_harness.run()
        assert caught.value.provider_errors[0]["status_code"] == 503
        assert provider_env.adapter.finished == []
        assert set(provider_env.adapter.dropped) == set(provider_env.adapter.opened)
        assert not training._PROVIDERS
        [failure_path] = list(episode_harness.config.run_dir.rglob("failure.json"))
        failure = json.loads(failure_path.read_text())
        assert failure["status"] == "infrastructure_error"
        assert failure["kind"] == "FrozenProviderInfrastructureError"
        assert failure["diagnostics"]["provider_errors"] == caught.value.provider_errors
        assert "private provider failure text" not in failure_path.read_text()
        assert "private prompt" not in failure_path.read_text()

    @pytest.mark.parametrize("ending", ["policy_state", "policy_exception"])
    @pytest.mark.parametrize("policy", ["remove", "retry"])
    def test_service_error_remove_and_retry_keep_existing_removed_sample(episode_harness, provider_env, ending, policy):
        episode_harness.ending = ending
        episode_harness.config.infrastructure_failure_policy = policy
        provider_env.status = 503
        [sample] = episode_harness.run()
        assert sample.remove_sample and sample.loss_mask == [0] and sample.reward == 0.0
        [error] = sample.metadata["infrastructure_failure"]["provider_errors"]
        assert error["route"]["backend"] == "frozen" and error["status_code"] == 503
        assert len(episode_harness.factories[0].provider_calls()) == 2
        assert provider_env.requests == ["127.0.0.1", "frozen.invalid"]
        assert provider_env.adapter.finished == []
        assert set(provider_env.adapter.dropped) == set(provider_env.adapter.opened)

    @pytest.mark.parametrize("ending", ["policy_state", "policy_exception"])
    @pytest.mark.parametrize("status", [200, 400])
    def test_unconfirmed_provider_fault_does_not_replace_native_policy_zero(
        episode_harness, provider_env, ending, status,
    ):
        episode_harness.ending = ending
        provider_env.status = status
        [sample] = episode_harness.run()
        assert not sample.remove_sample and sample.loss_mask == [1] and sample.reward == 0.0
        assert "infrastructure_failure" not in sample.metadata
        assert provider_env.adapter.finished == provider_env.adapter.opened
        assert provider_env.adapter.dropped == []
        frozen = [call for call in episode_harness.factories[0].provider_calls() if call.route.backend.value == "frozen"]
        assert len(frozen) == 1
        assert frozen[0].state == ("unknown" if status == 400 else "completed")

    @pytest.mark.parametrize("score", [0.0, 1.0])
    def test_native_valid_delivery_keeps_real_score_after_historical_service_error(episode_harness, provider_env, score):
        episode_harness.ending = "valid"
        episode_harness.score = score
        provider_env.status = 503
        [sample] = episode_harness.run()
        assert not sample.remove_sample and sample.loss_mask == [1] and sample.reward == score
        assert "infrastructure_failure" not in sample.metadata
        assert any(call.state == "service_error" for call in episode_harness.factories[0].provider_calls())
        assert provider_env.adapter.finished == provider_env.adapter.opened
        assert provider_env.adapter.dropped == []

    def test_proxy_abort_does_not_turn_into_provider_service_failure(provider_env, monkeypatch):
        async def run():
            entered, closed = asyncio.Event(), asyncio.Event()
            requests = []

            async def endpoint(request):
                requests.append(request.method)
                entered.set()
                try:
                    await asyncio.Future()
                finally:
                    closed.set()

            async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as client:
                monkeypatch.setattr(
                    "slime_plugins.stackplanner.model_factory._loop_local_async_client", lambda **_: client,
                )
                factory = make_factory(provider_env)
                with registered_proxy(factory) as proxy:
                    recorder = Recorder()
                    task = asyncio.create_task(proxy.ainvoke("fixture", config={"callbacks": [recorder]}))
                    await asyncio.wait_for(entered.wait(), 1)
                    training._PROVIDERS[proxy.provider_key][-1].set()
                    with pytest.raises(training.EpisodeStopped):
                        await asyncio.wait_for(task, 1)
                await asyncio.wait_for(closed.wait(), 1)
                [record] = factory.provider_calls()
                assert record.state != "service_error" and record.status_code is None
                assert record.parent_run_id is None
                assert requests == ["POST"]

        asyncio.run(run())
