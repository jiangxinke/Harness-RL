"""Benchmark-derived configs must not read or persist user history."""

import socket
from types import SimpleNamespace

import pytest
from deerflow.agents.middlewares import memory_middleware
from deerflow.config.app_config import AppConfig
from langchain_core.messages import AIMessage, HumanMessage

from dcc_harness.datasets.benchmark_plugins import (
    BenchmarkPlugin,
    configure_dataset_app,
)
from dcc_harness.evaluation import benchmark_runner


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("network is forbidden in memory isolation tests")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    monkeypatch.delenv("DCC_MODEL_API_KEY", raising=False)


def app_and_plugin(tmp_path, enabled, injection):
    app = AppConfig.model_validate(
        {
            "models": [
                {
                    "name": "fixture",
                    "use": "langchain_openai:ChatOpenAI",
                    "model": "fixture",
                }
            ],
            "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
            "memory": {
                "enabled": enabled,
                "injection_enabled": injection,
                "storage_path": str(tmp_path / "unused-memory.json"),
                "token_counting": "char",
            },
        }
    )
    plugin = BenchmarkPlugin(
        name="fixture",
        prepare_task=lambda _: "task",
        prepare_inputs=lambda *_: {},
        skills_path=tmp_path / "skills",
    )
    return app, plugin


@pytest.mark.parametrize(
    "enabled,injection", [(True, True), (True, False), (False, True), (False, False)]
)
def test_dataset_app_disables_user_history_without_mutating_input(
    tmp_path, monkeypatch, enabled, injection
):
    app, plugin = app_and_plugin(tmp_path, enabled, injection)
    before = app.model_dump(mode="python")
    derived = configure_dataset_app(app, plugin)
    assert derived.memory.enabled is False
    assert derived.memory.injection_enabled is False
    assert derived.memory.storage_path == app.memory.storage_path
    assert derived.memory is not app.memory
    assert app.model_dump(mode="python") == before
    assert not (tmp_path / "unused-memory.json").exists()

    def no_queue():
        raise AssertionError("a benchmark must not create a delayed memory queue")

    monkeypatch.setattr(memory_middleware, "get_memory_queue", no_queue)
    monkeypatch.setattr(
        memory_middleware, "get_memory_config", lambda: SimpleNamespace(enabled=True)
    )
    middleware = memory_middleware.MemoryMiddleware(memory_config=derived.memory)
    assert (
        middleware.after_agent(
            {
                "messages": [
                    HumanMessage(content="synthetic user"),
                    AIMessage(content="synthetic answer"),
                ]
            },
            SimpleNamespace(context={"thread_id": "fixture-thread"}),
        )
        is None
    )


@pytest.mark.parametrize(
    "enabled,injection", [(True, True), (True, False), (False, True), (False, False)]
)
@pytest.mark.parametrize("benchmark", [None, "fixture"])
def test_effective_eval_app_is_isolated_with_or_without_dataset(
    tmp_path, monkeypatch, enabled, injection, benchmark
):
    app, plugin = app_and_plugin(tmp_path, enabled, injection)
    before = app.model_dump(mode="python")
    monkeypatch.setattr(AppConfig, "from_file", classmethod(lambda cls, _: app))
    monkeypatch.setattr(benchmark_runner, "resolve_dataset_plugin", lambda *_: plugin)
    settings = benchmark_runner.Settings(
        config="unused.yaml", base_url="http://fixture.invalid/v1", model="fixture"
    )
    derived = benchmark_runner.effective_app(settings, benchmark)
    assert derived.memory.enabled is False
    assert derived.memory.injection_enabled is False
    assert derived.models[0].model == "fixture"
    assert app.model_dump(mode="python") == before
    assert not (tmp_path / "unused-memory.json").exists()
