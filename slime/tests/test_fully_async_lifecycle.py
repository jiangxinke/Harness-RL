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


@pytest.mark.parametrize("ready", [0, 1, 4, 5])
def test_finite_run_uses_ready_groups_and_never_starts_surplus_tools(ready, monkeypatch, make_worker):
    data = source()
    data._restored_consumers["fully_async"] = {"ready": [(i, group(i)) for i in range(ready)]}
    data.sample_index = data.sample_group_index = ready
    args = SimpleNamespace(rollout_global_dataset=True, num_rollout=5, rollout_batch_size=2, sglang_server_concurrency=9)
    calls = []

    async def generate(args, samples, **kwargs):
        calls.append(samples[0].index)
        return group(samples[0].index)

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)

    async def collect():
        results = []
        for step in (3, 4):
            results.extend(await rollout._generate_rollout_async(args, step, data))
        return results

    try:
        results = asyncio.run(asyncio.wait_for(collect(), timeout=3))
        worker = data.consumers["fully_async"]
        worker.pause(drain=True)
        assert sorted(g[0].index for g in results) == list(range(4))
        assert sorted(calls) == list(range(ready, 4))
        assert worker.queue_size() == max(0, ready - 4)
        assert data.sample_index == max(4, ready)
        with pytest.raises(ValueError, match="horizon"):
            asyncio.run(rollout._generate_rollout_async(args, 5, data))
    finally:
        data.close()


def test_partial_continuation_stays_active_through_weight_drain(make_worker, monkeypatch):
    started, advance, resumed, finish = (threading.Event() for _ in range(4))
    data = source()
    worker = make_worker(data)
    worker.remaining_groups = 1
    versions = []
    policy = 0

    async def generate(args, samples, **kwargs):
        versions.append(policy)
        if len(versions) == 1:
            started.set()
            while not advance.is_set():
                await asyncio.sleep(0.001)
            samples[0].tokens = [1, 2, 3]
            samples[0].metadata = {"tool_result": "already done"}
            samples[0].status = Sample.Status.ABORTED
            return samples
        assert samples[0].index == 0 and samples[0].tokens == [1, 2, 3]
        assert samples[0].metadata == {"tool_result": "already done"}
        resumed.set()
        while not finish.is_set():
            await asyncio.sleep(0.001)
        return group(0)

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    worker.start()
    assert started.wait(2)

    def publish():
        nonlocal policy
        worker.pause()
        policy += 1

    publisher = threading.Thread(target=publish, daemon=True)
    publisher.start()
    try:
        with worker.condition:
            assert worker.condition.wait_for(lambda: worker.admission_paused, timeout=2)
        advance.set()
        assert resumed.wait(2)
        assert worker.remaining_groups == 1 and worker.active == 1
        assert policy == 0 and publisher.is_alive()
    finally:
        advance.set()
        finish.set()
        publisher.join(2)
    assert policy == 1 and versions == [0, 0]
    assert data.sample_index == 1 and not data.buffer
    assert worker.queue_size() == 1 and worker.remaining_groups == 0


@pytest.mark.parametrize("status", [Sample.Status.ABORTED, Sample.Status.PENDING])
def test_unchanged_prefix_does_not_spin_forever(make_worker, monkeypatch, status):
    worker = make_worker(source(), concurrency=1)
    calls = []

    async def generate(args, samples, **kwargs):
        calls.append(samples[0].index)
        return group(0, status)

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    worker.start()
    worker.worker_thread.join(2)
    with pytest.raises(RuntimeError, match="without token or sample progress"):
        worker.get_completed_groups()
    assert calls == [0] * 4 and not worker.data_buffer.buffer


@pytest.mark.parametrize("mixed", [False, True])
def test_failed_output_is_neither_ready_nor_replayed(make_worker, monkeypatch, mixed):
    calls = []

    async def generate(args, samples, **kwargs):
        calls.append(samples[0].index)
        return group(0, Sample.Status.FAILED) + (group(1, Sample.Status.PENDING) if mixed else [])

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    worker = make_worker(source(), concurrency=1)
    worker.start()
    worker.worker_thread.join(2)
    with pytest.raises(RuntimeError, match="unsupported sample status"):
        worker.get_completed_groups()
    assert calls == [0] and worker.queue_size() == 0 and not worker.data_buffer.buffer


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
def test_incomplete_nested_harness_is_not_rewarded_or_replayed(make_worker, monkeypatch, status):
    calls = []

    async def generate(args, samples, **kwargs):
        calls.append(1)
        return [group(0), group(1, status)]

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    worker = make_worker(source())
    with pytest.raises(RuntimeError, match="resume"):
        asyncio.run(worker._generate_group(group(0)))
    assert calls == [1] and not worker.data_buffer.buffer and not worker.queue_size()


def test_nested_complete_groups_sort_by_leaf_identity(make_worker, monkeypatch):
    worker = make_worker()
    worker.output_queue.put((1, [group(9)]))
    worker.output_queue.put((2, [group(2)]))
    monkeypatch.setattr(rollout, "_get_global_worker", lambda args, data, rollout_id: worker)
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
    args = SimpleNamespace(custom_generate_function_path="unknown.session")
    monkeypatch.setattr(sglang_rollout, "load_function", lambda path: SimpleNamespace())
    assert not sglang_rollout._is_finished(result)
    with pytest.raises(RuntimeError, match="resume"):
        sglang_rollout.validate_resumable_group(args, result)


@pytest.mark.parametrize("status", [Sample.Status.ABORTED, Sample.Status.PENDING])
def test_only_unfinished_samples_need_explicit_flat_resumption_contract(make_worker, monkeypatch, status):
    terminal = group(0, Sample.Status.ABORTED)[0]
    terminal.remove_sample = True
    terminal.generate_function_path = "closed.tool.session"
    partial = group(1, status)[0]
    partial.generate_function_path = "retained.prefix"
    partial.tokens = [1, 2, 3]
    result = [terminal, partial]
    loaded = []

    def load(path):
        loaded.append(path)
        assert path == "retained.prefix"
        return SimpleNamespace(resume_mode="token_prefix")

    monkeypatch.setattr(sglang_rollout, "load_function", load)
    assert sglang_rollout.validate_resumable_group(SimpleNamespace(), result) == [partial]
    assert result[0] is terminal and result[1] is partial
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


@pytest.mark.parametrize("ready", [0, 1, 3, 9])
@pytest.mark.parametrize("ahead", [0, 1, 3])
def test_demand_window_counts_ready_and_preserves_the_final_horizon(ready, ahead, make_worker, monkeypatch):
    data = source()
    data._restored_consumers["fully_async"] = {"ready": [(i, group(i)) for i in range(ready)]}
    data.sample_index = data.sample_group_index = ready
    args = SimpleNamespace(
        rollout_global_dataset=True, num_rollout=6, rollout_batch_size=2,
        sglang_server_concurrency=12, fully_async_max_ahead_groups=ahead,
    )
    calls = Counter()

    async def generate(args, samples, **kwargs):
        index = samples[0].index
        calls[index] += 1
        await asyncio.sleep(0)
        return group(index)

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)

    async def collect():
        result = []
        for step in range(2, 6):
            result.extend(await rollout._generate_rollout_async(args, step, data))
            worker = data.consumers["fully_async"]
            worker.pause()
            authorized = min(len(result) + ahead, 8)
            # A ready batch can reach the driver before optional prefetch starts.
            assert max(ready, len(result)) <= data.sample_index <= max(ready, authorized)
            assert worker.queue_size() == data.sample_index - len(result)
            worker.resume()
        assert sorted(g[0].index for g in result) == list(range(8))
        assert calls == Counter(range(ready, 8))

    try:
        asyncio.run(asyncio.wait_for(collect(), timeout=3))
    finally:
        data.close()


def test_explicit_prefetch_keeps_slow_tools_live_without_extra_admission(make_worker, monkeypatch):
    data = source()
    args = SimpleNamespace(
        rollout_global_dataset=True, rollout_batch_size=1,
        sglang_server_concurrency=8, fully_async_max_ahead_groups=1,
    )
    release = threading.Event()
    calls = Counter()

    async def generate(args, samples, **kwargs):
        index = samples[0].index
        calls[index] += 1
        if index == 0:
            while not release.is_set():
                await asyncio.sleep(0.001)
        return group(index)

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)

    async def collect():
        first = await rollout._generate_rollout_async(args, 0, data)
        assert first[0][0].index == 1
        assert data.sample_index == 2
        worker = data.consumers["fully_async"]
        worker.poll_interval = 10
        release.set()
        worker.pause()
        assert worker.queue_size() == 1 and data.sample_index == 2
        worker.resume()
        second = await rollout._generate_rollout_async(args, 1, data)
        assert second[0][0].index == 0
        worker.pause()
        # Pausing may precede admission of the optional third group.
        assert calls[0] == calls[1] == 1 and len(calls) <= 3

    try:
        asyncio.run(asyncio.wait_for(collect(), timeout=3))
    finally:
        release.set()
        data.close()


def test_immediate_repause_waits_for_admission_and_tool_completion(make_worker, monkeypatch):
    fetching, proceed, executing, finish = (threading.Event() for _ in range(4))

    def fetch(count):
        fetching.set()
        assert proceed.wait(3)
        return [group(0)]

    async def generate(args, samples, **kwargs):
        executing.set()
        while not finish.is_set():
            await asyncio.sleep(0.001)
        return samples

    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    worker = make_worker(SimpleNamespace(get_samples=fetch), concurrency=1)
    worker.poll_interval = 10
    worker.pause()
    worker.start()
    worker.resume()
    assert fetching.wait(2)
    paused = threading.Event()

    def pause_again():
        worker.pause()
        paused.set()

    saver = threading.Thread(target=pause_again, daemon=True)
    saver.start()
    try:
        assert not paused.wait(0.05)
        proceed.set()
        assert executing.wait(2)
        assert not paused.is_set()
    finally:
        proceed.set()
        finish.set()
        saver.join(2)
    assert paused.is_set() and worker.active == 0
    assert len(worker.state_dict()["ready"]) == 1


@pytest.mark.parametrize("ready", [0, 2, 5])
@pytest.mark.parametrize("ahead", [None, 0, 1])
def test_consumer_filters_refill_final_batch_once_and_count_restored_surplus(ready, ahead, make_worker, monkeypatch):
    data = source()
    data._restored_consumers["fully_async"] = {"ready": [(i, [group(i)]) for i in range(ready)]}
    data.sample_index = data.sample_group_index = ready
    args = SimpleNamespace(
        rollout_global_dataset=True, rollout_batch_size=2, num_rollout=3, sglang_server_concurrency=8,
        fully_async_max_ahead_groups=ahead, dynamic_sampling_filter_path="dynamic", rollout_sample_filter_path="mask",
    )
    consumer = threading.get_ident()
    tools, checked, batches = [], [], []

    async def generate(args, samples, **kwargs):
        tools.append(samples[0].index)
        return [group(samples[0].index)]

    def dynamic(args, samples):
        assert threading.get_ident() == consumer
        checked.append(samples[0][0].index)
        return samples[0][0].index != 0

    def mask(args, groups):
        assert threading.get_ident() == consumer
        batches.append([g[0][0].index for g in groups])
        groups[0][0][0].remove_sample = True

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    monkeypatch.setattr(rollout, "load_function", {"dynamic": dynamic, "mask": mask}.__getitem__)
    try:
        batch = asyncio.run(asyncio.wait_for(rollout._generate_rollout_async(args, 2, data), timeout=3))
        worker = data.consumers["fully_async"]
        worker.pause()
        assert batches == [[1, 2]] and batch[0][0][0].remove_sample
        assert checked == [0, 1, 2]
        assert tools == list(range(ready, 3))
        assert [gid for gid, _ in worker.get_completed_groups()] == list(range(3, ready))
    finally:
        data.close()


def test_filtered_batch_preserves_prefetch_and_fallback_uses_bounded_ready_surplus(make_worker, monkeypatch):
    from slime.rollout.filter_hub.base_types import DynamicFilterOutput

    data = source()
    data._restored_consumers["fully_async"] = {"ready": [(i, group(i)) for i in range(3)]}
    data.sample_index = data.sample_group_index = 3
    args = SimpleNamespace(
        rollout_global_dataset=True, rollout_batch_size=2, num_rollout=2, sglang_server_concurrency=8,
        fully_async_max_ahead_groups=1, dynamic_sampling_filter_path="optional",
    )
    tools, checked = [], []

    def optional(args, samples):
        checked.append(samples[0].index)
        return DynamicFilterOutput(keep=False, keep_when_insufficient=True)

    async def generate(args, samples, **kwargs):
        tools.append(samples[0].index)
        return group(samples[0].index)

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    monkeypatch.setattr(rollout, "load_function", {"optional": optional}.__getitem__)
    try:
        first = asyncio.run(asyncio.wait_for(rollout._generate_rollout_async(args, 0, data), timeout=3))
        worker = data.consumers["fully_async"]
        worker.wait_for_output(2)
        worker.pause()
        assert [g[0].index for g in first] == [1, 2]
        assert tools == [3] and worker.queue_size() == 1
        restored = source()
        restored.load_state_dict(data.state_dict())
        try:
            second = asyncio.run(asyncio.wait_for(rollout._generate_rollout_async(args, 1, restored), timeout=3))
            assert [g[0].index for g in second] == [3, 4]
            assert tools == [3, 4] and checked == list(range(5))
        finally:
            restored.close()
    finally:
        data.close()


@pytest.mark.parametrize("path", ["dynamic_sampling_filter_path", "rollout_sample_filter_path"])
def test_consumer_filter_error_is_terminal_without_tool_replay(path, make_worker, monkeypatch):
    data = source()
    args = SimpleNamespace(rollout_global_dataset=True, rollout_batch_size=1, num_rollout=2, sglang_server_concurrency=2)
    setattr(args, path, "broken")
    calls = []
    active, release, finished = (threading.Event() for _ in range(3))

    def broken(args, samples):
        raise ValueError("broken filter")

    async def generate(args, samples, **kwargs):
        index = samples[0].index
        calls.append(index)
        if index == 0:
            while not active.is_set():
                await asyncio.sleep(0.001)
        else:
            active.set()
            while not release.is_set():
                await asyncio.sleep(0.001)
            finished.set()
        return group(index)

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    monkeypatch.setattr(rollout, "load_function", {"broken": broken}.__getitem__)
    try:
        for _ in range(2):
            with pytest.raises(ValueError, match="broken filter"):
                asyncio.run(asyncio.wait_for(rollout._generate_rollout_async(args, 0, data), timeout=3))
        assert calls == [0, 1]
    finally:
        release.set()
        data.close()
    assert finished.is_set()


def test_source_processing_is_rejected_before_starting_worker():
    data = source()
    args = SimpleNamespace(rollout_global_dataset=True, rollout_all_samples_process_path="unsafe")
    with pytest.raises(ValueError, match="rollout-all-samples-process-path"):
        asyncio.run(rollout._generate_rollout_async(args, 0, data))
    assert not data.consumers and data.sample_index == 0


def test_eval_and_prefetched_training_share_one_generation_semaphore(monkeypatch):
    from contextlib import nullcontext

    data = source()
    args = SimpleNamespace(
        rollout_global_dataset=True, rollout_batch_size=2, num_rollout=1, sglang_server_concurrency=1,
        fully_async_group_prefetch_factor=2, custom_generate_function_path=None, partial_rollout=False, group_rm=False,
    )
    state = SimpleNamespace(sampling_params={}, aborted=False, semaphore=asyncio.Semaphore(1), dp_rank_context=nullcontext)
    visits = []

    async def generate(args, sample, params):
        visits.append((sample.index, asyncio.get_running_loop()))
        await asyncio.sleep(0)  # Force a second request to wait, binding the semaphore to this loop.
        assert state.active_server_generations == 1
        return group(sample.index)[0]

    monkeypatch.setattr(rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(sglang_rollout, "generate", generate)

    async def exercise():
        await asyncio.gather(*(
            sglang_rollout.generate_and_rm(args, Sample(index=i), {}, evaluation=True) for i in (-1, -2)
        ))
        return await rollout._generate_rollout_async(args, 0, data)

    try:
        result = rollout.run(asyncio.wait_for(exercise(), timeout=3))
        assert [samples[0].index for samples in result] == [0, 1]
        assert sorted(index for index, _ in visits) == [-2, -1, 0, 1]
        assert len({loop for _, loop in visits}) == 1
        assert not state.semaphore.locked()
    finally:
        data.close()


def test_active_worker_and_eval_can_share_a_slot_while_pausing(monkeypatch):
    data = source()
    args = SimpleNamespace(num_rollout=1, rollout_batch_size=1, sglang_server_concurrency=1)
    entered, release = threading.Event(), threading.Event()
    state = SimpleNamespace(sampling_params={}, semaphore=asyncio.Semaphore(1))

    async def generate(args, samples, **kwargs):
        async with state.semaphore:
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.001)
        return group(0)

    monkeypatch.setattr(rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    worker = rollout._get_global_worker(args, data)

    async def exercise():
        # Synchronous waits on the generation loop must fail before touching admission.
        for wait in (worker.pause, worker.close):
            with pytest.raises(RuntimeError, match="asyncio.to_thread"):
                wait()
        assert worker.running and not worker.paused
        evaluation = asyncio.create_task(state.semaphore.acquire())
        drain = asyncio.create_task(asyncio.to_thread(worker.pause))
        while not worker.admission_paused:
            await asyncio.sleep(0.001)
        assert not drain.done() and not evaluation.done()
        release.set()
        assert await drain is False and await evaluation
        state.semaphore.release()
        assert worker.active == 0 and worker.queue_size() == 1
        await asyncio.to_thread(worker.close)

    timer = threading.Timer(3, release.set)
    try:
        assert entered.wait(2)
        timer.start()
        rollout.run(asyncio.wait_for(exercise(), timeout=2))
    finally:
        timer.cancel()
        release.set()
        data.close()


def test_failed_group_drains_live_sibling_once_on_shared_loop(make_worker, monkeypatch):
    data = source()
    args = SimpleNamespace(rollout_global_dataset=True, num_rollout=1, rollout_batch_size=2, sglang_server_concurrency=2)
    release, finished = threading.Event(), threading.Event()
    visits = Counter()

    async def generate(args, samples, **kwargs):
        index = samples[0].index
        visits[index] += 1
        if index:
            raise RuntimeError("group failed")
        while not release.is_set():
            await asyncio.sleep(0.001)
        finished.set()
        return group(index)

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    try:
        with pytest.raises(RuntimeError, match="group failed"):
            rollout.run(asyncio.wait_for(rollout._generate_rollout_async(args, 0, data), timeout=2))
        assert not finished.is_set()
    finally:
        release.set()
        data.close()
    assert finished.is_set() and visits == {0: 1, 1: 1}


def test_collect_does_not_compete_with_tools_for_the_last_executor_thread(make_worker, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    data = source()
    args = SimpleNamespace(rollout_global_dataset=True, num_rollout=1, rollout_batch_size=1, sglang_server_concurrency=1)
    submitted = []

    def tool():
        return group(0)

    async def generate(*args, **kwargs):
        return await asyncio.to_thread(tool)

    async def single_slot(fn, *args):
        submitted.append(fn)
        return await asyncio.get_running_loop().run_in_executor(pool, fn, *args)

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)
    monkeypatch.setattr(asyncio, "to_thread", single_slot)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            groups = rollout.run(asyncio.wait_for(rollout._generate_rollout_async(args, 0, data), timeout=3))
            assert groups[0][0].index == 0 and submitted == [tool]
        finally:
            data.close()


def test_cancelled_collection_unsubscribes_and_drains_live_tools_once(make_worker, monkeypatch):
    data = source()
    args = SimpleNamespace(rollout_global_dataset=True, num_rollout=2, rollout_batch_size=1, sglang_server_concurrency=1)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    async def generate(args, samples, **kwargs):
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.001)
        finished.set()
        return group(samples[0].index)

    monkeypatch.setattr(rollout, "get_rollout_num_engines", lambda args: 1)
    monkeypatch.setattr(rollout, "generate_and_rm_group", generate)

    async def exercise():
        collection = asyncio.create_task(rollout._generate_rollout_async(args, 0, data))
        while not entered.is_set():
            await asyncio.sleep(0.001)
        worker = data.consumers["fully_async"]
        collection.cancel()
        with pytest.raises(asyncio.CancelledError):
            await collection
        assert not worker.running and not worker._output_waiters
        with pytest.raises(RuntimeError, match="collection was cancelled"):
            await rollout._generate_rollout_async(args, 0, data)

    try:
        rollout.run(asyncio.wait_for(exercise(), timeout=3))
    finally:
        release.set()
        data.close()
    assert finished.is_set() and data.sample_index == 1


def test_concurrent_first_requests_get_one_generation_loop(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from slime.utils import async_utils

    entered, release = threading.Event(), threading.Event()

    def create():
        entered.set()
        assert release.wait(2)
        return object()

    monkeypatch.setattr(async_utils, "async_loop", None)
    monkeypatch.setattr(async_utils, "AsyncLoopThread", create)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(async_utils.get_async_loop)
        assert entered.wait(2)
        second = pool.submit(async_utils.get_async_loop)
        release.set()
        assert first.result(timeout=2) is second.result(timeout=2)
