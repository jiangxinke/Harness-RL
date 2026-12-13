"""Finite tool episodes exercise the real worker and publication barrier."""

import ast
import asyncio
import json
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from slime.rollout import fully_async_rollout as rollout
from slime.utils.local_metrics import measure_phase
from slime.utils.types import Sample

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


def manager(worker):
    tree = ast.parse((ROOT / "slime/slime/ray/rollout.py").read_text())
    definition = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RolloutManager")
    methods = [n for n in definition.body if isinstance(n, ast.FunctionDef) and n.name in {
        "pause_rollout_admission", "resume_rollout_admission",
    }]
    definition.bases, definition.decorator_list, definition.body = [], [], methods
    namespace = {"measure_phase": measure_phase}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[])), "barrier", "exec"), namespace)
    result = namespace["RolloutManager"]()
    result.rollout_id = 1
    result.data_source = SimpleNamespace(consumers={"fully_async": worker})
    return result


async def wait_event(event):
    assert await asyncio.to_thread(event.wait, 2), "finite worker progress timed out"


async def exercise_pool(module, monkeypatch, factor, observed):
    """Use native admission limits/collection; the model/tool boundary is synthetic."""
    if not observed:
        monkeypatch.delenv("SLIME_METRICS_JSONL", raising=False)
    args = SimpleNamespace(
        n_samples_per_prompt=1, fully_async_group_prefetch_factor=factor,
        rollout_batch_size=2, fully_async_max_ahead_groups=2, num_rollout=4,
    )
    monkeypatch.setattr(module, "GenerateState", lambda args: SimpleNamespace(sampling_params={}))
    entered = [threading.Event() for _ in range(8)]
    release = [threading.Event() for _ in range(8)]
    calls, versions, admission_order = Counter(), {}, []
    published = 0

    def get_samples(count):
        assert count == 1
        index = len(admission_order)
        if index == 8:
            return []
        admission_order.append(index)
        return [[Sample(index=index, group_index=index)]]

    async def generate(args, samples, **kwargs):
        index = samples[0].index
        calls[index] += 1  # One side-effecting tool execution per admitted episode.
        before = published
        entered[index].set()
        while not release[index].is_set():
            await asyncio.sleep(0.001)
        versions[index] = (before, published)
        samples[0].weight_versions = [str(before), str(published)]
        samples[0].status = Sample.Status.COMPLETED
        samples[0].reward = 1.0
        return samples

    monkeypatch.setattr(module, "generate_and_rm_group", generate)
    worker = module.AsyncRolloutWorker(args, SimpleNamespace(get_samples=get_samples), concurrency=2)
    worker.set_group_limit(module._group_limit(args, 0))
    worker.start()
    control = manager(worker)
    barrier = None
    delivered = []
    try:
        await wait_event(entered[1])
        if factor == 2:
            await wait_event(entered[3])
        else:
            assert not entered[2].is_set()
        current = asyncio.create_task(module._collect(args, 0, worker, None, None))
        release[0].set()  # A short episode cannot make the incomplete group batch whole.
        await asyncio.sleep(0.005)
        assert not current.done()
        release[1].set()
        delivered.extend(s[0].index for s in await asyncio.wait_for(current, 2))
        worker.set_group_limit(module._group_limit(args, 1))
        prefetch = asyncio.create_task(module._collect(args, 1, worker, None, None))
        await wait_event(entered[3])
        if factor == 2:
            await wait_event(entered[5])
        else:
            assert not entered[4].is_set()
        release[2].set()
        release[3].set()
        delivered.extend(s[0].index for s in await asyncio.wait_for(prefetch, 2))
        await wait_event(entered[5])
        barrier = asyncio.create_task(asyncio.to_thread(control.pause_rollout_admission))
        # Wait for the production pause acknowledgement while the long tools stay live.
        def acknowledged():
            with worker.condition:
                return worker.condition.wait_for(lambda: worker.admission_paused, timeout=2)
        assert await asyncio.to_thread(acknowledged)
        assert not barrier.done() and published == 0
        assert not entered[6].is_set()
        release[4].set()
        release[5].set()
        was_paused = await asyncio.wait_for(barrier, 2)
        assert worker.active == 0
        published = 1  # The real manager barrier returned before this publication.
        delivered.extend(group[0].index for _, group in worker.get_completed_groups())
        worker.set_group_limit(2)
        control.resume_rollout_admission(was_paused)
        await wait_event(entered[7])
        release[6].set()
        release[7].set()
        worker.pause(drain=True)
        delivered.extend(group[0].index for _, group in worker.get_completed_groups())
        assert sorted(delivered) == list(range(8)) and len(delivered) == len(set(delivered))
        assert calls == Counter({i: 1 for i in range(8)})
        assert versions == {i: (int(i >= 6), int(i >= 6)) for i in range(8)}
        return {"delivered": sorted(delivered), "calls": dict(calls), "versions": versions}
    finally:
        for event in release:
            event.set()
        if barrier is not None:
            await asyncio.wait_for(barrier, 2)
        worker.close()


@pytest.mark.parametrize("factor", [1, 2])
def test_long_short_cross_version_work_is_unchanged_by_observation(monkeypatch, tmp_path, factor):
    path = tmp_path / "metrics.jsonl"
    disabled = asyncio.run(exercise_pool(rollout, monkeypatch, factor, False))
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    enabled = asyncio.run(exercise_pool(rollout, monkeypatch, factor, True))
    assert disabled == enabled
    records = [json.loads(line)["metrics"] for line in path.read_text().splitlines()]
    snapshots = [m for m in records if "async_drain/boundary" in m]
    assert [m["async_drain/boundary"] for m in snapshots] == ["requested", "drained"]
    before, after = snapshots
    assert before["async_drain/active_groups"] == 2 and before["async_drain/ready_groups"] == 0
    assert before["async_drain/capacity_groups"] == 2 * factor
    assert before["async_drain/oldest_active_age_seconds"] >= 0
    assert after["async_drain/active_groups"] == 0 and after["async_drain/ready_groups"] == 2
    assert after["async_drain/oldest_active_age_seconds"] is None
    assert after["async_drain/admission_paused"] is True


def test_actual_cancel_is_failed_and_never_queued_or_replayed(monkeypatch, tmp_path):
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(tmp_path / "metrics.jsonl"))
    monkeypatch.setattr(rollout, "GenerateState", lambda args: SimpleNamespace(sampling_params={}))
    calls = []

    async def cancel(args, samples, **kwargs):
        calls.append(samples[0].index)
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    monkeypatch.setattr(rollout, "generate_and_rm_group", cancel)
    worker = rollout.AsyncRolloutWorker(
        SimpleNamespace(n_samples_per_prompt=1),
        SimpleNamespace(get_samples=lambda count: [[Sample(index=0)]]), concurrency=1,
    )
    worker.set_group_limit(1)
    worker.start()
    worker.worker_thread.join(2)
    assert not worker.worker_thread.is_alive()
    with pytest.raises(RuntimeError, match="cancelled"):
        manager(worker).pause_rollout_admission()
    assert calls == [0] and worker.queue_size() == 0 and worker._active_started == {}
    records = [json.loads(line)["metrics"] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [m["async_drain/boundary"] for m in records if "async_drain/boundary" in m] == ["requested", "failed"]
    worker.close()


def test_observation_write_failure_preserves_work_and_original_error(monkeypatch, tmp_path):
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(tmp_path))
    monkeypatch.setattr(rollout, "GenerateState", lambda args: SimpleNamespace(sampling_params={}))
    worker = rollout.AsyncRolloutWorker(SimpleNamespace(), None)
    marker = RuntimeError("tool failed")
    worker.error = marker
    with pytest.raises(RuntimeError) as caught:
        manager(worker).pause_rollout_admission()
    assert caught.value is marker and worker.paused is False


@pytest.mark.parametrize("factor", [1, 2])
def test_native_zero_ahead_keeps_driver_prefetch_without_extra_live_groups(monkeypatch, tmp_path, factor):
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(tmp_path / "metrics.jsonl"))
    monkeypatch.setattr(rollout, "GenerateState", lambda args: SimpleNamespace(sampling_params={}))
    args = SimpleNamespace(
        n_samples_per_prompt=1, fully_async_group_prefetch_factor=factor,
        rollout_batch_size=2, fully_async_max_ahead_groups=0, num_rollout=4,
    )
    admitted, calls = [], Counter()
    entered, finish = threading.Event(), threading.Event()
    policy = 0

    def get_samples(count):
        index = len(admitted)
        admitted.append(index)
        assert index < 8
        return [[Sample(index=index, group_index=index)]]

    async def generate(args, samples, **kwargs):
        index = samples[0].index
        calls[index] += 1
        before = policy
        if index in (2, 3):
            entered.set()
            while not finish.is_set():
                await asyncio.sleep(0.001)
        samples[0].weight_versions = [str(before), str(policy)]
        samples[0].status = Sample.Status.COMPLETED
        return samples

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    worker = rollout.AsyncRolloutWorker(args, SimpleNamespace(get_samples=get_samples), concurrency=2)
    worker.set_group_limit(rollout._group_limit(args, 0))
    worker.start()
    try:
        first = asyncio.run(asyncio.wait_for(rollout._collect(args, 0, worker, None, None), 2))
        worker.set_group_limit(rollout._group_limit(args, 1))
        # This is the driver's next batch, running while its current actor can train.
        assert entered.wait(2)
        finish.set()
        prefetched = asyncio.run(asyncio.wait_for(rollout._collect(args, 1, worker, None, None), 2))
        control = manager(worker)
        was_paused = control.pause_rollout_admission()
        assert admitted == list(range(4)) and worker.active == worker.queue_size() == 0
        policy = 1
        worker.set_group_limit(rollout._group_limit(args, 2))
        control.resume_rollout_admission(was_paused)
        later = asyncio.run(asyncio.wait_for(rollout._collect(args, 2, worker, None, None), 2))
        worker.set_group_limit(rollout._group_limit(args, 3))
        final = asyncio.run(asyncio.wait_for(rollout._collect(args, 3, worker, None, None), 2))
        worker.pause(drain=True)
        samples = [group[0] for group in first + prefetched + later + final]
        assert sorted(s.index for s in samples) == list(range(8))
        assert calls == Counter({i: 1 for i in range(8)})
        assert all(s.weight_versions == [str(int(s.index >= 4))] * 2 for s in samples)
    finally:
        finish.set()
        worker.close()
