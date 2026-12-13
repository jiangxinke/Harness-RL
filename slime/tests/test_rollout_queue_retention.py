import asyncio
import threading
from collections import Counter, deque
from types import SimpleNamespace

import pytest

from slime.rollout import fully_async_rollout as fully_async
from slime.rollout import sft_rollout, sglang_rollout
from slime.utils.eval_config import EvalDatasetConfig
from slime.utils.types import Sample

NUM_GPUS = 0


def make_group(index):
    return [Sample(index=index, group_index=index, response="done", reward=1.0, status=Sample.Status.COMPLETED)]


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(fully_async, "GenerateState", lambda args: SimpleNamespace(sampling_params={}))
    instance = fully_async.AsyncRolloutWorker(SimpleNamespace(), SimpleNamespace(), concurrency=3)
    instance.poll_interval = 0.001
    yield instance
    instance.stop()


def test_fully_async_retains_surplus_groups_across_batches(worker, monkeypatch):
    for index in range(5):
        worker.output_queue.put((index, make_group(index)))
    monkeypatch.setattr(fully_async, "_get_global_worker", lambda args, source, rollout_id: worker)
    args = SimpleNamespace(rollout_global_dataset=True, rollout_batch_size=2)

    first = asyncio.run(fully_async._generate_rollout_async(args, 0, None))

    assert [group[0].index for group in first] == [0, 1]
    assert worker.queue_size() == 3
    second = asyncio.run(fully_async._generate_rollout_async(args, 1, None))
    assert [group[0].index for group in second] == [2, 3]
    assert worker.get_completed_groups() == [(4, make_group(4))]


@pytest.mark.parametrize("limit,expected", [(0, []), (1, [0]), (3, [0, 1, 2]), (None, [0, 1, 2])])
def test_completed_group_limit_preserves_fifo(worker, limit, expected):
    for index in range(3):
        worker.output_queue.put((index, make_group(index)))

    groups = worker.get_completed_groups(limit=limit)

    assert [group_id for group_id, group in groups] == expected
    assert worker.queue_size() == 3 - len(expected)


def test_callback_never_blocks_event_loop_on_completed_backlog(worker):
    for index in range(1000):
        worker.output_queue.put((index, make_group(index)))
    completed = SimpleNamespace(result=lambda: make_group(1000))
    callback_thread = threading.Thread(target=worker._make_done_cb(1000), args=(completed,), daemon=True)
    callback_thread.start()
    callback_thread.join(timeout=0.5)
    blocked = callback_thread.is_alive()
    if blocked:
        worker.output_queue.get_nowait()
        callback_thread.join(timeout=1)

    assert not blocked, "publishing a completed group blocks the generation event loop"
    assert worker.queue_size() == 1001


def test_worker_applies_backpressure_before_consuming_more_prompts(worker, monkeypatch):
    consumed = []
    original_sleep = asyncio.sleep

    def get_samples(count):
        consumed.append(len(consumed))
        return [make_group(consumed[-1])]

    async def generate(args, group, **kwargs):
        await original_sleep(0)
        return group

    async def fast_sleep(seconds):
        await original_sleep(min(seconds, 0.001))

    monkeypatch.setattr(fully_async, "generate_and_rm_group", generate)
    monkeypatch.setattr(fully_async.asyncio, "sleep", fast_sleep)
    worker.data_buffer = SimpleNamespace(get_samples=get_samples)

    async def exercise():
        loop_task = asyncio.create_task(worker._loop())
        try:
            await original_sleep(0.05)
        finally:
            worker.close()
            await asyncio.wait_for(loop_task, timeout=1)

    asyncio.run(exercise())

    assert worker.queue_size() == worker.concurrency
    assert len(consumed) == worker.concurrency


def test_ready_groups_do_not_restart_or_wait_for_long_tail(worker, monkeypatch):
    pending = deque(make_group(index) for index in range(3))
    calls = Counter()
    release_long_tail = asyncio.Event()
    worker.data_buffer = SimpleNamespace(get_samples=lambda count: [pending.popleft()] if pending else [])
    monkeypatch.setattr(fully_async, "_get_global_worker", lambda args, source, rollout_id: worker)

    async def generate(args, group, **kwargs):
        index = group[0].index
        calls[index] += 1
        if index == 0:
            await release_long_tail.wait()
        return group

    monkeypatch.setattr(fully_async, "generate_and_rm_group", generate)
    args = SimpleNamespace(rollout_global_dataset=True, rollout_batch_size=1)

    async def exercise():
        loop_task = asyncio.create_task(worker._loop())
        try:
            first = await asyncio.wait_for(fully_async._generate_rollout_async(args, 0, None), timeout=1)
            assert first[0][0].index in (1, 2)
            assert not release_long_tail.is_set()
            release_long_tail.set()
            rest = []
            for rollout_id in (1, 2):
                rest.extend(
                    await asyncio.wait_for(fully_async._generate_rollout_async(args, rollout_id, None), timeout=1)
                )
            return first + rest
        finally:
            release_long_tail.set()
            worker.close()
            await asyncio.wait_for(loop_task, timeout=1)

    result = asyncio.run(exercise())

    assert sorted(group[0].index for group in result) == [0, 1, 2]
    assert calls == {0: 1, 1: 1, 2: 1}


@pytest.mark.parametrize("with_hook", [False, True])
def test_standard_rollout_returns_all_surplus_ready_groups(monkeypatch, caplog, with_hook):
    caplog.set_level("INFO", logger=sglang_rollout.__name__)
    groups = [make_group(index) for index in range(3)]
    for (sample,) in groups:
        sample.prompt = sample.response = sample.label = "example-content"
        sample.reward = {"example-content": 1}
    seen = []
    hooks = {
        "filter": lambda args, group: group[0].index != 1,
        "collect": lambda args, groups, source: seen.extend(groups),
    }
    monkeypatch.setattr(sglang_rollout, "load_function", hooks.__getitem__)
    state = SimpleNamespace(remaining_batch_size=0, pendings=set(), sampling_params={})

    def submit(samples):
        async def completed(group):
            return group

        for group in samples:
            state.pendings.add(asyncio.create_task(completed(group)))
        state.remaining_batch_size += len(samples)

    async def abort(args, rollout_id):
        assert not state.pendings
        return []

    state.submit_generate_tasks = submit
    state.reset = lambda: None
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "abort", abort)
    args = SimpleNamespace(
        rollout_global_dataset=True,
        dynamic_sampling_filter_path="filter" if with_hook else None,
        rollout_batch_size=1,
        n_samples_per_prompt=1,
        over_sampling_batch_size=3,
        rollout_sample_filter_path=None,
        rollout_all_samples_process_path="collect" if with_hook else None,
    )

    output, retained = asyncio.run(sglang_rollout.generate_rollout_async(args, 0, lambda count: groups))

    assert len(output.samples) == 1
    assert sorted(group[0].index for group in output.samples + retained) == ([0, 2] if with_hook else [0, 1, 2])
    assert seen == (groups if with_hook else [])
    assert "example-content" not in caplog.text
    assert f"groups selected=1 retained={len(retained)}" in caplog.text


@pytest.fixture
def eval_case(monkeypatch):
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: SimpleNamespace(concurrency=2))
    args = SimpleNamespace(
        group_rm=False,
        multimodal_keys=None,
        apply_chat_template=False,
        apply_chat_template_kwargs=None,
        hf_checkpoint="fixture",
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        eval_reward_key="example-content",
        reward_key=None,
    )

    def add_dataset(name):
        config = EvalDatasetConfig(name=name, path="fixture", n_samples_per_eval_prompt=2)
        key = config.cache_key + ("fixture", False, None, None)
        dataset = SimpleNamespace(samples=[Sample(prompt="example-content", label=name) for _ in range(12)])
        monkeypatch.setitem(sglang_rollout.EVAL_PROMPT_DATASET, key, dataset)
        return config

    args.eval_datasets = [add_dataset("eval"), add_dataset("other")]
    return args


def test_eval_bounds_pending_work_and_preserves_seeds_and_order(monkeypatch, caplog, eval_case):
    caplog.set_level("INFO", logger=sglang_rollout.__name__)
    args = eval_case
    args.sglang_enable_deterministic_inference = True
    args.rollout_seed = 13
    active = peak = 0

    async def generate(args, sample, sampling_params, evaluation):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        assert evaluation and sampling_params["sampling_seed"] == 13 + sample.index % 2
        if sample.index % 2 == 0:
            await asyncio.sleep(0)
        active -= 1
        sample.reward = {"example-content": sample.index}
        sample.response = "example-content"
        return [sample]

    monkeypatch.setattr(sglang_rollout, "generate_and_rm", generate)
    result = asyncio.run(sglang_rollout.eval_rollout_single_dataset(args, 7, args.eval_datasets[0]))
    assert 1 < peak <= 4
    assert result["eval"]["rewards"] == list(range(24))
    assert "Evaluation 7 collected 24 samples" in caplog.text
    assert "example-content" not in caplog.text


def test_eval_failure_drains_workers_across_datasets(monkeypatch, eval_case):
    live = set()
    started = asyncio.Event()

    async def generate(args, sample, sampling_params, evaluation):
        if sample.label == "eval" and sample.index == 0:
            await started.wait()
            raise RuntimeError("failed hook")
        key = (sample.label, sample.index)
        live.add(key)
        if sample.label == "other":
            started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            live.remove(key)

    async def exercise():
        with pytest.raises(RuntimeError, match="failed hook"):
            await asyncio.wait_for(sglang_rollout.eval_rollout(eval_case, 0), 2)
        assert started.is_set() and not live

    monkeypatch.setattr(sglang_rollout, "generate_and_rm", generate)
    asyncio.run(exercise())


@pytest.mark.parametrize("mask, expected", [([0, 0], []), ([0, 1], [1])])
def test_sft_keeps_only_response_mask_and_does_not_log_prompts(monkeypatch, caplog, mask, expected):
    caplog.set_level("INFO", logger=sft_rollout.__name__)
    sample = Sample(prompt="example-content")
    generator = sft_rollout.MultiTurnLossMaskGenerator(None, tokenizer_type="fixture")
    monkeypatch.setattr(generator, "get_loss_mask", lambda messages, tools: ([1, 2], mask))
    monkeypatch.setattr(sft_rollout, "TOKENIZER", object())
    monkeypatch.setattr(sft_rollout, "PROCESSOR", object())
    monkeypatch.setattr(sft_rollout, "MASK_GENERATOR", generator)
    args = SimpleNamespace(rollout_global_dataset=True, rollout_batch_size=1)
    source = SimpleNamespace(get_samples=lambda size: [[sample]])
    sft_rollout.generate_rollout(args, 0, source)
    assert sample.loss_mask == expected
    assert sample.response_length == len(expected)
    assert "example-content" not in caplog.text
