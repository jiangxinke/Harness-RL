import asyncio
from contextlib import asynccontextmanager
from types import MappingProxyType, SimpleNamespace

import pytest

from slime_plugins.stackplanner import benchmark_training
from slime_plugins.stackplanner.config import TrainingConfig

NUM_GPUS = 0


@pytest.mark.parametrize("argument,request_top_p", [(0.8, 1.0), (1.0, 0.8), (0.8, 0.9)])
def test_benchmark_rejects_nucleus_before_worker_or_tool_execution(monkeypatch, argument, request_top_p):
    @asynccontextmanager
    async def forbidden_gate():
        raise AssertionError("worker admitted before sampling validation")
        yield

    monkeypatch.setattr(benchmark_training, "worker_gate", forbidden_gate)
    with pytest.raises(ValueError, match="requires top_p=1.0"):
        asyncio.run(
            benchmark_training.generate(SimpleNamespace(rollout_top_p=argument), None, {"top_p": request_top_p})
        )


@pytest.mark.parametrize("evaluation,top_p", [(False, 1.0), (True, 0.8)])
def test_benchmark_preserves_dispatch_and_sampling_for_supported_calls(monkeypatch, evaluation, top_p):
    calls = []
    result = object()

    @asynccontextmanager
    async def gate():
        calls.append("gate")
        yield

    async def episode(args, sample, is_eval):
        assert is_eval is evaluation
        calls.append("episode")
        return result

    monkeypatch.setattr(benchmark_training, "worker_gate", gate)
    monkeypatch.setattr(benchmark_training, "_generate_episode", episode)
    sampling = MappingProxyType({"top_p": top_p, "temperature": 0.7})
    returned = asyncio.run(
        benchmark_training.generate(SimpleNamespace(rollout_top_p=top_p), None, sampling, evaluation=evaluation)
    )
    assert returned is result
    assert calls == ["gate", "episode"]
    assert dict(sampling) == {"top_p": top_p, "temperature": 0.7}


@pytest.mark.parametrize(
    "path",
    [
        "slime_plugins.stackplanner.benchmark_training.generate",
        "slime_plugins.stackplanner.benchmark_training:generate",
    ],
)
def test_benchmark_config_rejects_unsupported_nucleus(path):
    with pytest.raises(ValueError, match="requires top_p=1.0"):
        TrainingConfig.from_mapping(
            {"run_id": "sampling-guard", "experiment": "BENCHMARK", "custom_generate_function": path, "top_p": 0.8}
        )
