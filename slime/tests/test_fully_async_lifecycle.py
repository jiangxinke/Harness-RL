import asyncio
import copy
import threading
from collections import Counter
from types import SimpleNamespace

import pytest

from slime.rollout import fully_async_rollout as rollout
from slime.rollout import sglang_rollout
from slime.rollout.data_source import RolloutDataSourceWithBuffer
from slime.utils.types import Sample

NUM_GPUS = 0


def group(index, status=Sample.Status.COMPLETED):
    return [Sample(index=index, group_index=index, response="done", reward=1.0, status=status)]


@pytest.fixture
def make_worker(monkeypatch):
    monkeypatch.setattr(rollout, "GenerateState", lambda args: SimpleNamespace(sampling_params={}))
    workers = []

    def make(source=None, concurrency=2, **kwargs):
        args = SimpleNamespace(**{"n_samples_per_prompt": 1, **kwargs})
        worker = rollout.AsyncRolloutWorker(args, source, concurrency=concurrency)
        worker.poll_interval = 0.001
        workers.append(worker)
        return worker

    yield make
    for worker in workers:
        worker.stop()


def source():
    result = object.__new__(RolloutDataSourceWithBuffer)
    result.args = SimpleNamespace(rollout_shuffle=False, n_samples_per_prompt=1)
    result.dataset = None
    result.consumers = {}
    result._restored_consumers = {}
    result.buffer = []
    result.buffer_filter = lambda args, rollout_id, buffer: buffer.pop(0)
    result.sample_offset = result.epoch_id = result.sample_group_index = result.sample_index = 0
    result.metadata = {}
    return result


def test_group_pool_matches_sample_slots_and_explicit_prefetch(make_worker):
    worker = make_worker(concurrency=12, n_samples_per_prompt=4, fully_async_group_prefetch_factor=2)
    assert worker.concurrency == 6


def test_source_owns_worker_and_restores_before_start(monkeypatch, make_worker):
    created = []

    class Consumer:
        def __init__(self, *args, **kwargs):
            self.restored = False
            created.append(self)

        def load_state_dict(self, state):
            assert state == {"sentinel": 17}
            self.restored = True

        def start(self):
            assert self.restored

    data = source()
    data._restored_consumers["fully_async"] = {"sentinel": 17}
    monkeypatch.setattr(rollout, "AsyncRolloutWorker", Consumer)
    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    args = SimpleNamespace(sglang_server_concurrency=2)

    first = rollout._get_global_worker(args, data)

    assert first is rollout._get_global_worker(args, data)
    assert created == [first]
    assert data.consumers["fully_async"] is first


def test_snapshot_drains_live_tools_and_restores_ids_without_replay(make_worker, monkeypatch):
    data = source()
    entered = threading.Event()
    release = threading.Event()
    side_effects = Counter()

    async def generate(args, samples, **kwargs):
        index = samples[0].index
        side_effects[index] += 1
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.001)
        samples[0].response = f"tool-result-{index}"
        samples[0].status = Sample.Status.COMPLETED
        samples[0].reward = 1.0
        return samples

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    worker = make_worker(data)
    data.register_consumer("fully_async", worker)
    worker.start()
    assert entered.wait(1)
    snapshots = []
    snapshot_errors = []

    def snapshot():
        try:
            snapshots.append(data.state_dict())
        except Exception as error:
            snapshot_errors.append(error)

    saver = threading.Thread(target=snapshot, daemon=True)
    saver.start()
    try:
        saver.join(0.02)
        assert saver.is_alive(), "snapshot must wait for the in-flight tool episode"
    finally:
        release.set()
        saver.join(2)
        worker.close()
    assert not saver.is_alive()
    assert not snapshot_errors
    saved = snapshots[0]
    ready = saved["consumers"]["fully_async"]["ready"]
    assert len(ready) == saved["sample_index"] == len(side_effects) == 2
    assert set(side_effects.values()) == {1}

    restored_data = source()
    restored_data.load_state_dict(saved)
    restored = make_worker(restored_data)
    restored_data.register_consumer("fully_async", restored)
    assert restored.get_completed_groups() == ready
    assert restored.next_group_id > max(item[0] for item in ready)
    assert restored_data.get_samples(1)[0][0].index == saved["sample_index"]
    assert side_effects == {0: 1, 1: 1}


def test_snapshot_requires_quiescence_and_preserves_already_paused(make_worker):
    worker = make_worker(source())
    with pytest.raises(RuntimeError, match="Pause"):
        worker.state_dict()
    assert worker.pause() is False
    assert worker.pause() is True
    saved = copy.deepcopy(worker.state_dict())
    assert saved["ready"] == []
    worker.resume()
    assert not worker.paused


def test_background_failure_surfaces_instead_of_waiting_forever(make_worker, monkeypatch):
    async def generate(*args, **kwargs):
        raise RuntimeError("tool infrastructure failed")

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    data = source()
    worker = make_worker(data)
    worker.start()
    worker.worker_thread.join(2)
    assert not worker.worker_thread.is_alive()
    with pytest.raises(RuntimeError, match="tool infrastructure failed"):
        worker.get_completed_groups()
    with pytest.raises(RuntimeError, match="tool infrastructure failed"):
        worker.pause()


@pytest.mark.parametrize("status", [Sample.Status.ABORTED, Sample.Status.PENDING])
def test_incomplete_nested_harness_is_not_rewarded_or_replayed(make_worker, status):
    retries = []
    worker = make_worker(SimpleNamespace(add_samples=retries.append))
    completed = SimpleNamespace(result=lambda: [group(0), group(1, status)])
    worker._make_done_cb(4)(completed)
    assert worker.queue_size() == 0
    assert retries == [], "unknown sandbox/tool state must never be replayed automatically"
    with pytest.raises(RuntimeError, match="resume"):
        worker.get_completed_groups()


def test_native_incomplete_prefix_retains_identity_and_metadata(make_worker):
    retries = []
    worker = make_worker(SimpleNamespace(add_samples=retries.append))
    partial = group(12, Sample.Status.ABORTED)
    partial[0].tokens = [1, 2, 3]
    partial[0].metadata = {"tool_result": "already done"}
    worker._make_done_cb(8)(SimpleNamespace(result=lambda: partial))
    assert retries == [[partial]]
    assert retries[0][0][0] is partial[0]
    assert worker.queue_size() == 0


def test_nested_complete_groups_sort_by_leaf_identity(make_worker, monkeypatch):
    worker = make_worker()
    worker.output_queue.put((1, [group(9)]))
    worker.output_queue.put((2, [group(2)]))
    monkeypatch.setattr(rollout, "_get_global_worker", lambda args, data: worker)
    args = SimpleNamespace(rollout_global_dataset=True, rollout_batch_size=2)
    result = asyncio.run(rollout._generate_rollout_async(args, 0, None))
    assert [item[0][0].index for item in result] == [2, 9]


@pytest.mark.parametrize("status", [Sample.Status.ABORTED, Sample.Status.PENDING])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("all_removed", [False, True])
def test_removed_groups_are_terminal_without_resumption_or_tool_replay(
    make_worker, monkeypatch, status, nested, all_removed
):
    samples = group(0) + group(1, status)
    for sample in samples if all_removed else samples[1:]:
        sample.remove_sample = True
        sample.status = status
    result = [[sample] for sample in samples] if nested else samples
    original = copy.deepcopy(result)

    def forbidden(*args, **kwargs):
        pytest.fail("terminal removed output must not reload a generator or replay tools")

    worker = make_worker(SimpleNamespace(add_samples=forbidden), custom_generate_function_path="closed.tool.session")
    monkeypatch.setattr(rollout, "load_function", forbidden)
    monkeypatch.setattr(sglang_rollout, "GenerateState", forbidden)
    monkeypatch.setattr(sglang_rollout, "load_function", forbidden)

    assert sglang_rollout._is_finished(result)
    worker._make_done_cb(4)(SimpleNamespace(result=lambda: result))
    assert worker.get_completed_groups() == [(4, result)]
    assert asyncio.run(sglang_rollout.generate_and_rm(SimpleNamespace(group_rm=False), result, {})) is result
    assert result == original


@pytest.mark.parametrize("status", [Sample.Status.ABORTED, Sample.Status.PENDING])
@pytest.mark.parametrize("nested", [False, True])
def test_infrastructure_metadata_alone_does_not_finish_partial_output(make_worker, monkeypatch, status, nested):
    partial = group(1, status)[0]
    partial.metadata = {"infrastructure_failure": {"retryable": True}}
    result = [[partial]] if nested else [partial]
    retries = []
    worker = make_worker(SimpleNamespace(add_samples=retries.append), custom_generate_function_path="unknown.session")
    monkeypatch.setattr(rollout, "load_function", lambda path: SimpleNamespace())

    assert not sglang_rollout._is_finished(result)
    worker._make_done_cb(4)(SimpleNamespace(result=lambda: result))
    assert retries == []
    with pytest.raises(RuntimeError, match="resume"):
        worker.get_completed_groups()


@pytest.mark.parametrize("status", [Sample.Status.ABORTED, Sample.Status.PENDING])
def test_only_unfinished_samples_need_explicit_flat_resumption_contract(make_worker, monkeypatch, status):
    terminal = group(0, Sample.Status.ABORTED)[0]
    terminal.remove_sample = True
    terminal.generate_function_path = "closed.tool.session"
    partial = group(1, status)[0]
    partial.generate_function_path = "retained.prefix"
    partial.tokens = [1, 2, 3]
    result = [terminal, partial]
    retries = []
    loaded = []

    def load(path):
        loaded.append(path)
        assert path == "retained.prefix"
        return SimpleNamespace(resume_mode="token_prefix")

    worker = make_worker(SimpleNamespace(add_samples=retries.append))
    monkeypatch.setattr(rollout, "load_function", load)
    worker._make_done_cb(4)(SimpleNamespace(result=lambda: result))

    assert worker.error is None
    assert worker.queue_size() == 0
    assert retries == [[result]]
    assert retries[0][0][0] is terminal and retries[0][0][1] is partial
    assert loaded == ["retained.prefix"]


def test_abort_retains_removed_terminal_with_safe_partial_without_replaying_tools(monkeypatch):
    terminal = group(0, Sample.Status.ABORTED)[0]
    terminal.remove_sample = True
    terminal.generate_function_path = "closed.tool.session"
    terminal.response = ""
    terminal.reward = 0.0
    terminal.loss_mask = [0]
    partial = group(1, Sample.Status.ABORTED)[0]
    partial.generate_function_path = "retained.prefix"
    partial.tokens = [1, 2, 3]
    result = [terminal, partial]
    terminal_before = copy.deepcopy(terminal)
    loaded = []

    async def closed_tools(*args, **kwargs):
        pytest.fail("abort drain must not replay a closed tool session")

    async def safe_prefix(*args, **kwargs):
        pytest.fail("abort drain retains the partial without running generation")

    safe_prefix.resume_mode = "token_prefix"

    def load(path):
        loaded.append(path)
        return {"closed.tool.session": closed_tools, "retained.prefix": safe_prefix}[path]

    state = SimpleNamespace(aborted=False, pendings=set(), cancellable_tasks=set(), active_server_generations=0)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "load_function", load)

    async def exercise():
        async def completed():
            return result

        state.pendings.add(asyncio.create_task(completed()))
        return await sglang_rollout.abort(SimpleNamespace(partial_rollout=True, custom_generate_function_path=None), 7)

    retained = asyncio.run(exercise())

    assert retained == [result]
    assert retained[0][0] is terminal and retained[0][1] is partial
    assert terminal == terminal_before
    assert partial.metadata["start_rollout_id"] == 7
    assert loaded == ["retained.prefix"]
    assert state.aborted and not state.pendings
