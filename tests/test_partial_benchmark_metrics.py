"""CPU accounting fixtures, never model or training throughput measurements."""

import asyncio
import contextlib
import importlib.util
import json
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from slime.rollout import fully_async_rollout as worker_module
from slime.rollout import sglang_rollout as native_rollout
from slime.rollout.data_source import RolloutDataSource
from slime.utils.data import Dataset
from slime.utils.types import Sample

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark_partial_rollout.py"
SPEC = importlib.util.spec_from_file_location("partial_benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def workload(buckets):
    return [
        dict(id=f"task-{i}", bucket=bucket, prompt_tokens=i + 2, prompt_sha256=f"fixture-{i}")
        for i, bucket in enumerate(buckets)
    ]


def completed(gid, index=None, count=2, versions=()):
    return Sample(
        group_index=gid,
        index=gid if index is None else index,
        tokens=[100] + list(range(count)),
        response_length=count,
        loss_mask=[1] * count,
        weight_versions=list(versions),
        status=Sample.Status.COMPLETED,
        reward=1.0,
    )


def finite_source(args, metrics):
    dataset = object.__new__(Dataset)
    dataset.samples = [Sample(prompt=row["id"]) for row in metrics.workload]
    native = object.__new__(RolloutDataSource)
    native.args = args
    native.dataset = dataset
    native.sample_offset = native.epoch_id = native.sample_group_index = native.sample_index = 0
    native.consumers = {}
    native._restored_consumers = {}
    return benchmark.FiniteSource(native, metrics)


@pytest.fixture
def native_boundary(monkeypatch):
    args = SimpleNamespace(
        n_samples_per_prompt=2,
        rollout_batch_size=2,
        sglang_server_concurrency=4,
        fully_async_group_prefetch_factor=1,
        custom_generate_function_path=None,
        partial_rollout=False,
        group_rm=False,
        rollout_shuffle=False,
    )
    state = SimpleNamespace(
        sampling_params={"max_new_tokens": 9, "top_p": 1.0},
        semaphore=asyncio.Semaphore(4),
        dp_rank_context=contextlib.nullcontext,
        aborted=False,
    )
    monkeypatch.setattr(native_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(worker_module, "GenerateState", lambda args: state)
    calls = []
    original = native_rollout.generate_and_rm_group

    async def group(*args, **kwargs):
        calls.append((args, kwargs))
        return await original(*args, **kwargs)

    monkeypatch.setattr(native_rollout, "generate_and_rm_group", group)
    monkeypatch.setattr(worker_module, "generate_and_rm_group", group)
    return args, state, calls


def test_finite_adapter_calls_native_source_once_per_group_without_epoch_wrap():
    args = SimpleNamespace(n_samples_per_prompt=2, rollout_shuffle=False)
    metrics = benchmark.Metrics(workload(["long", "short", "short"]))
    source = finite_source(args, metrics)

    first = source.get_samples(2)
    last = source.get_samples(100)
    assert source.get_samples(1) == source.get_samples(9) == []

    assert [[sample.index for sample in group] for group in first + last] == [[0, 1], [2, 3], [4, 5]]
    assert [group[0].group_index for group in first + last] == [0, 1, 2]
    assert source.native.epoch_id == 0
    assert source.native.sample_offset == 3
    assert source.remaining == 0
    with pytest.raises(RuntimeError, match="cannot replay"):
        source.add_samples(first)


def test_accounting_preserves_versions_unknown_recompute_and_prefix_selection():
    now = [0.0]
    metrics = benchmark.Metrics(workload(["long", "short"]), clock=lambda: now[0])
    for gid in range(2):
        metrics.admit([Sample(group_index=gid, index=gid)])
    now[0] = 2.0
    short = completed(1, count=3, versions=("published-7",))
    short.prefix_cache_info.cached_tokens = 999
    metrics.complete(1, [short])
    now[0] = 3.0
    metrics.deliver([1], 3.0, 0, 0)
    partial = metrics.report()

    assert not partial["conserved"]
    assert partial["missing_group_ids"] == [0]
    assert partial["batches"][0]["prefix_selection"]["bucket_share_delta"] == {"long": -0.5, "short": 0.5}
    assert partial["groups"][1]["complete_to_delivery_seconds"] == 1.0
    now[0] = 7.0
    metrics.complete(0, [completed(0, count=4)])
    now[0] = 8.0
    metrics.deliver([0], 5.0, 1, 0)
    report = metrics.report()

    assert report["conserved"]
    assert (report["admitted_groups"], report["complete_groups"], report["delivered_groups"]) == (2, 2, 2)
    assert report["response_tokens"] == report["effective_response_tokens"] == 7
    assert report["rollout_wall_seconds"] == 8.0
    assert report["recompute_tokens"] is report["server_retry_count"] is None
    assert report["groups"][0]["output_samples"][0]["weight_versions"] == []
    assert report["groups"][1]["output_samples"][0]["weight_versions"] == ["published-7"]
    assert report["batches"][-1]["prefix_selection"]["bucket_share_delta"] == {"long": 0.0, "short": 0.0}
    assert report["input_bucket_counts"] == report["completed_bucket_counts"] == report["delivered_bucket_counts"]


def test_fanout_counts_one_group_and_retained_tokens_once_per_output():
    metrics = benchmark.Metrics(workload(["long"]))
    metrics.admit([Sample(group_index=0, index=8), Sample(group_index=0, index=9)])
    left = completed(0, index=8, count=3)
    left.loss_mask = [0, 1, 1]
    metrics.complete(0, [[left, completed(0, index=8, count=1)], [completed(0, index=9, count=0)]])
    metrics.deliver([0], 0.0, 0, 0)
    report = metrics.report()
    assert report["conserved"]
    assert report["complete_groups"] == 1
    assert report["response_tokens"] == 4
    assert report["effective_response_tokens"] == 3
    assert len(report["groups"][0]["output_samples"]) == 3


@pytest.mark.parametrize("identities", [[], ["same", "same"], [""]])
def test_duplicate_or_empty_dataset_ids_are_rejected(identities):
    with pytest.raises(ValueError, match="benchmark IDs"):
        benchmark.Metrics([dict(id=value) for value in identities])


@pytest.mark.parametrize("status", [Sample.Status.PENDING, Sample.Status.ABORTED, Sample.Status.FAILED])
def test_incomplete_or_failed_groups_cannot_be_counted_as_completed(status):
    metrics = benchmark.Metrics(workload(["long"]))
    metrics.admit([Sample(group_index=0, index=0)])
    sample = completed(0)
    sample.status = status
    with pytest.raises(ValueError, match="requires complete groups"):
        metrics.complete(0, [sample])
    assert metrics.report()["complete_groups"] == 0


def test_identity_changes_and_duplicate_events_fail():
    metrics = benchmark.Metrics(workload(["short"]))
    group = [Sample(group_index=0, index=0)]
    metrics.admit(group)
    with pytest.raises(ValueError, match="Duplicate.*admitted"):
        metrics.admit(group)
    with pytest.raises(ValueError, match="identities"):
        metrics.complete(0, [completed(0, index=99)])
    metrics.complete(0, [completed(0)])
    with pytest.raises(ValueError, match="Duplicate completed"):
        metrics.complete(0, [completed(0)])
    metrics.deliver([0], 0.0, 0, 0)
    with pytest.raises(ValueError, match="duplicate delivery"):
        metrics.deliver([0], 0.0, 0, 0)


def test_baseline_awaits_all_native_groups_before_next_admission(native_boundary, monkeypatch):
    args, state, calls = native_boundary
    metrics = benchmark.Metrics(workload(["long", "short", "short"]))
    source = finite_source(args, metrics)
    started = Counter()
    original_get = source.native.get_samples

    def get_samples(count):
        if source.native.sample_offset:
            assert all("completed_seconds" in metrics.groups[gid] for gid in (0, 1))
        return original_get(count)

    async def generate(args, sample, sampling):
        assert sampling == state.sampling_params
        if sample.group_index == 2:
            assert all("completed_seconds" in metrics.groups[gid] for gid in (0, 1))
        started[sample.index] += 1
        return completed(sample.group_index, sample.index)

    monkeypatch.setattr(native_rollout, "generate", generate)
    monkeypatch.setattr(source.native, "get_samples", get_samples)
    asyncio.run(benchmark.baseline(args, source, metrics, state))

    assert len(calls) == 3
    assert set(started.values()) == {1}
    report = metrics.report()
    assert report["conserved"]
    assert [batch["group_ids"] for batch in report["batches"]] == [[0, 1], [2]]
    assert report["response_tokens"] == 12
    assert all(batch["queue_before"] is batch["queue_after"] is None for batch in report["batches"])


def test_native_worker_delivers_short_first_but_waits_for_every_long_group_and_closes(native_boundary, monkeypatch):
    args, _, calls = native_boundary
    args.rollout_batch_size = 1
    metrics = benchmark.Metrics(workload(["long", "short", "short"]))
    source = finite_source(args, metrics)
    release = threading.Event()
    started = Counter()
    cleanup_threads = []
    native_loops = []
    original_loop = worker_module.AsyncRolloutWorker._loop

    async def observe_loop(self):
        native_loops.append(self)
        await original_loop(self)

    async def generate(args, sample, sampling):
        started[sample.index] += 1
        if sample.group_index == 0:
            while not release.is_set():
                await asyncio.sleep(0.001)
        return completed(sample.group_index, sample.index, versions=("fixture-version",))

    original_deliver = metrics.deliver

    def deliver(gids, *args):
        original_deliver(gids, *args)
        if len(metrics.batches) == 2:
            release.set()

    async def close_http():
        cleanup_threads.append(threading.current_thread().name)

    monkeypatch.setattr(worker_module.AsyncRolloutWorker, "_loop", observe_loop)
    monkeypatch.setattr(native_rollout, "generate", generate)
    monkeypatch.setattr(metrics, "deliver", deliver)
    try:
        benchmark.fully_async(args, source, metrics, close_http)
    finally:
        release.set()
        source.native.close()

    report = metrics.report()
    assert report["conserved"]
    assert [batch["group_ids"] for batch in report["batches"]] == [[1], [2], [0]]
    assert report["delivered_groups"] == len(calls) == 3
    assert len(started) == 6 and set(started.values()) == {1}
    assert len(native_loops) == 1
    assert not native_loops[0].worker_thread.is_alive()
    assert cleanup_threads == ["fully-async-rollout"]


def test_worker_failure_still_closes_its_consumer_and_http_client(native_boundary, monkeypatch):
    args, _, _ = native_boundary
    metrics = benchmark.Metrics(workload(["long"]))
    source = finite_source(args, metrics)
    cleanup = []

    async def generate(*args):
        raise RuntimeError("fixture generation failure")

    async def close_http():
        cleanup.append(True)

    monkeypatch.setattr(native_rollout, "generate", generate)
    with pytest.raises(RuntimeError, match="fixture generation failure"):
        benchmark.fully_async(args, source, metrics, close_http)
    worker = source.native.consumers["partial_benchmark"]
    assert not worker.worker_thread.is_alive()
    assert cleanup == [True]
    assert not metrics.report()["conserved"]


def test_local_configuration_preserves_native_hooks_but_owns_finite_endpoint_and_budget(tmp_path):
    native = tmp_path / "native.json"
    native.write_text(
        json.dumps(
            {
                "custom_generate_function_path": "actual.module.generate",
                "custom_rm_path": "actual.module.reward",
                "rollout_temperature": 0.7,
                "rollout_max_response_len": 9999,
                "rollout_shuffle": True,
            }
        )
    )
    options = benchmark.parse_args(
        [
            "--mode",
            "baseline",
            "--model",
            str(tmp_path),
            "--dataset",
            "mix.jsonl",
            "--output",
            "metrics.json",
            "--endpoint",
            "http://127.0.0.1:30000",
            "--native-args",
            str(native),
            "--max-new-tokens",
            "17",
        ]
    )
    args = benchmark.build_native_args(options)
    assert args.custom_generate_function_path == "actual.module.generate"
    assert args.custom_rm_path == "actual.module.reward"
    assert args.rollout_temperature == 0.7
    assert args.rollout_max_response_len == 17
    assert args.sglang_router_ip == "127.0.0.1" and args.sglang_router_port == 30000
    assert not args.rollout_shuffle and not args.partial_rollout and not args.use_distributed_post


def test_help_needs_no_runtime_and_never_contacts_an_endpoint():
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT), "--help"], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    assert "fully_async" in result.stdout
