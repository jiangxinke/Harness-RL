"""CPU coverage of the native continuous entrypoint and worker placement guard."""

import ast
import asyncio
import dataclasses
import logging
import threading
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from slime.rollout import fully_async_rollout as rollout
from slime.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig, SglangConfig
from slime.utils.misc import load_function
from slime.utils.types import Sample

NUM_GPUS = 0
ENTRYPOINT = "slime.rollout.fully_async_rollout.generate_rollout_fully_async"
ROOT = Path(__file__).resolve().parents[1]


def args(**options):
    return SimpleNamespace(
        **{
            "colocate": False,
            "offload_rollout": False,
            "offload_train": False,
            "release_train": False,
            "rollout_global_dataset": True,
            "rollout_batch_size": 1,
            "sglang_server_concurrency": 2,
            "n_samples_per_prompt": 1,
            **options,
        }
    )


@pytest.mark.parametrize(
    "options,flag",
    [
        ({"colocate": True}, "--colocate"),
        ({"colocate": True, "offload_rollout": False}, "--colocate"),
        ({"colocate": True, "offload_rollout": True}, "--colocate"),
        ({"colocate": True, "offload": True}, "--colocate"),
        ({"release_train": True, "colocate": True}, "--colocate"),
        ({"release_train": True, "colocate": True, "offload_rollout": True}, "--colocate"),
    ],
)
@pytest.mark.parametrize("entry", ["native-hook", "constructor", "existing-worker"])
def test_unsafe_placement_fails_before_state_or_worker_admission(monkeypatch, options, flag, entry):
    def forbidden(*_args, **_kwargs):
        pytest.fail("placement must fail before engine discovery, generation state, or prompt admission")

    monkeypatch.setattr(rollout, "GenerateState", forbidden)
    monkeypatch.setattr(rollout, "get_rollout_num_engines", forbidden)
    source = SimpleNamespace(get_samples=forbidden, register_consumer=forbidden)
    if entry == "existing-worker":
        source.consumers = {"fully_async": object()}
    config = args(**options)

    with pytest.raises(ValueError, match="Continuous rollout cannot use") as error:
        if entry == "constructor":
            rollout.AsyncRolloutWorker(config, source)
        elif entry == "existing-worker":
            rollout._get_global_worker(config, source)
        else:
            load_function(ENTRYPOINT)(config, 0, source)

    assert flag in str(error.value)
    assert "separate resident rollout GPUs" in str(error.value)
    assert hasattr(source, "consumers") is (entry == "existing-worker")
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"offload_train": True},
        {"release_train": True},
        {"offload": True},
        {"offload_rollout": True},
        {"offload_rollout": True, "release_train": True},
        {"offload_train": True, "release_train": True},
    ],
)
def test_separate_resident_constructor_keeps_actor_memory_options(monkeypatch, options):
    monkeypatch.setattr(rollout, "GenerateState", lambda config: SimpleNamespace(sampling_params={}))
    worker = rollout.AsyncRolloutWorker(args(**options), SimpleNamespace(), concurrency=2)
    assert worker.worker_thread is None
    assert worker.concurrency == 2
    worker.close()


def native_server_namespace():
    path = ROOT / "slime/slime/ray/rollout.py"
    tree = ast.parse(path.read_text())
    functions = {"_compute_rollout_offset", "_compute_megatron_num_gpus", "start_rollout_servers"}
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in functions]
    for name, methods in (("ServerGroup", {"engines", "nodes_per_engine", "offload"}), ("RolloutServer", {"offload"})):
        definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
        definition.body = [
            node
            for node in definition.body
            if isinstance(node, ast.AnnAssign) or isinstance(node, ast.FunctionDef) and node.name in methods
        ]
        body.append(definition)
    namespace = {
        "Any": Any,
        "dataclasses": dataclasses,
        "logger": logging.getLogger(__name__),
        "ray": SimpleNamespace(get=lambda refs: refs),
        "_start_router": lambda *_args, **_kwargs: ("127.0.0.1", 30000),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("release_train", [False, True])
@pytest.mark.parametrize("colocate", [False, True])
def test_native_group_overlap_controls_memory_release(colocate, release_train):
    native = native_server_namespace()
    calls = []

    def start_engines(group, cursors):
        group.all_engines = [
            SimpleNamespace(release_memory_occupation=SimpleNamespace(remote=lambda: calls.append(group.gpu_offset)))
            for _ in group.all_engines
        ]
        return [], cursors

    native["ServerGroup"].start_engines = start_engines
    native["_resolve_sglang_config"] = lambda config: SglangConfig(
        models=[
            ModelConfig(
                name="default",
                server_groups=[
                    ServerGroupConfig(worker_type="regular", num_gpus=2),
                    ServerGroupConfig(worker_type="regular", num_gpus=2),
                ],
            )
        ]
    )
    config = args(
        colocate=colocate,
        release_train=release_train,
        offload_rollout=True,
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        rollout_num_gpus_per_engine=1,
        num_gpus_per_node=8,
        hf_checkpoint="/model",
        rollout_external=False,
        debug_train_only=False,
        debug_rollout_only=False,
    )
    servers, handles = native["start_rollout_servers"](config, pg=(None, [], []))
    server = servers["default"]
    assert handles == []
    assert [group.needs_offload for group in server.server_groups] == [colocate, False]
    server.offload()
    assert calls == ([0, 0] if colocate else [])
    if colocate:
        with pytest.raises(ValueError, match="--colocate"):
            rollout.AsyncRolloutWorker(config, SimpleNamespace())
    else:
        rollout._validate_continuous_placement(config)
        assert all(group.sglang_overrides["enable_memory_saver"] is False for group in server.server_groups)


@pytest.mark.parametrize("release_train", [False, True])
def test_native_hook_keeps_live_tools_across_batches_on_resident_rollout(monkeypatch, release_train):
    monkeypatch.setattr(rollout, "GenerateState", lambda config: SimpleNamespace(sampling_params={}))
    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda config: 1)
    entered, finish = threading.Event(), threading.Event()
    tool_calls = Counter()
    pending = deque([[Sample(index=index, group_index=index, status=Sample.Status.PENDING)] for index in range(2)])
    source = SimpleNamespace(get_samples=lambda count: [pending.popleft()] if pending else [])

    async def generate(config, samples, **kwargs):
        index = samples[0].index
        tool_calls[index] += 1
        if index == 0:
            entered.set()
            while not finish.is_set():
                await asyncio.sleep(0.001)
        samples[0].response = f"tool-result-{index}"
        samples[0].status = Sample.Status.COMPLETED
        samples[0].reward = 1.0
        return samples

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    config = args(release_train=release_train, offload_train=True, offload_rollout=True)
    hook = load_function(ENTRYPOINT)
    worker = None
    try:
        first = hook(config, 0, source)
        worker = source.consumers["fully_async"]
        assert entered.wait(1)
        assert first[0][0].index == 1
        assert not finish.is_set()
        assert worker.running
        finish.set()
        second = hook(config, 1, source)
        assert second[0][0].index == 0
        assert source.consumers["fully_async"] is worker
        assert tool_calls == {0: 1, 1: 1}
        assert not torch.cuda.is_initialized()
    finally:
        finish.set()
        if worker is None:
            worker = getattr(source, "consumers", {}).get("fully_async")
        if worker is not None:
            worker.close()


def test_native_evaluation_rejection_is_unchanged():
    with pytest.raises(ValueError, match="doesn't support evaluation mode"):
        load_function(ENTRYPOINT)(args(), 0, SimpleNamespace(), evaluation=True)
