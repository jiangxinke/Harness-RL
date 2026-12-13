import asyncio
from concurrent.futures import ThreadPoolExecutor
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

    monkeypatch.setattr(benchmark_training, "_load_training_config", lambda: pytest.fail("config loaded before validation"))
    monkeypatch.setattr(benchmark_training, "worker_gate", forbidden_gate)
    with pytest.raises(ValueError, match="requires top_p=1.0"):
        asyncio.run(
            benchmark_training.generate(
                SimpleNamespace(rollout_top_p=argument), SimpleNamespace(index=7), {"top_p": request_top_p}
            )
        )


@pytest.mark.parametrize("evaluation,top_p", [(False, 1.0), (True, 0.8)])
@pytest.mark.parametrize("isolated", [False, True])
def test_benchmark_preserves_dispatch_and_sampling_for_supported_calls(monkeypatch, evaluation, top_p, isolated):
    calls = []
    sample = SimpleNamespace(index=7)
    args = SimpleNamespace(rollout_top_p=top_p, hf_checkpoint="actor")
    result = [sample]
    config = TrainingConfig.from_mapping({
        "experiment": "BENCHMARK",
        "run_id": "sampling-guard",
        "custom_generate_function": "slime_plugins.stackplanner.benchmark_training.generate",
        "isolate_benchmark_episodes": isolated,
        "eval_top_p": top_p,
    })

    def load():
        calls.append("load")
        return config

    @asynccontextmanager
    async def gate():
        calls.append("gate")
        yield

    async def episode(received_args, received_sample, is_eval, received_config):
        assert received_args.hf_checkpoint == args.hf_checkpoint
        assert received_sample is sample and received_config is config
        assert is_eval is evaluation
        calls.append("episode")
        return result

    monkeypatch.setattr(benchmark_training, "_load_training_config", load)
    monkeypatch.setattr(benchmark_training, "worker_gate", gate)
    monkeypatch.setattr(benchmark_training, "_generate_episode", episode)
    sampling = MappingProxyType({"top_p": top_p, "temperature": 0.7})
    # Exercise the actual worker entry point in a fresh event loop. Only
    # the Ray transport is replaced, so its config reload and gate still run.
    with ThreadPoolExecutor(max_workers=1) as executor:
        def submit(*inputs):
            calls.append("submit")
            future = executor.submit(benchmark_training._run_isolated, *inputs)
            return SimpleNamespace(future=lambda: future)

        monkeypatch.setattr(benchmark_training, "_isolated_worker", lambda: SimpleNamespace(remote=submit))
        returned = asyncio.run(benchmark_training.generate(args, sample, sampling, evaluation=evaluation))

    assert returned is result
    assert calls == (["load", "submit", "load", "gate", "episode"] if isolated else ["load", "gate", "episode"])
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
