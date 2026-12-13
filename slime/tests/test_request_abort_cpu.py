import asyncio
import copy
import json
from collections import Counter
from contextlib import nullcontext
from types import MethodType, SimpleNamespace

import httpx
import pytest

from slime.rollout import rm_hub
from slime.rollout import sglang_rollout as rollout
from slime.rollout import sglang_streaming_rollout as streaming
from slime.rollout.data_source import RolloutDataSourceWithBuffer
from slime.utils.types import Sample

NUM_GPUS = 0


@pytest.fixture
def context(monkeypatch):
    args = SimpleNamespace(
        partial_rollout=True,
        mask_offpolicy_in_partial_rollout=True,
        custom_generate_function_path=None,
        group_rm=False,
        rollout_sample_hook_path=None,
        sglang_enable_deterministic_inference=False,
        sglang_speculative_algorithm=False,
        sglang_router_ip="fake",
        sglang_router_port=8000,
        ci_test=False,
        use_rollout_routing_replay=False,
    )
    state = SimpleNamespace(
        aborted=False,
        cancellable_tasks=set(),
        active_server_generations=0,
        pendings=set(),
        semaphore=asyncio.Semaphore(8),
        dp_rank_context=lambda: nullcontext(None),
        tokenizer=SimpleNamespace(encode=lambda *a, **k: [1, 2]),
        processor=None,
    )
    state.args = args
    state.sampling_params = {"max_new_tokens": 5}
    state.reset = MethodType(rollout.GenerateState.reset, state)
    state.submit_generate_tasks = MethodType(rollout.GenerateState.submit_generate_tasks, state)
    state.reset()
    functions = {}
    rewards = []
    server_aborts = []
    monkeypatch.setattr(rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(streaming, "GenerateState", lambda args: state)
    monkeypatch.setattr(rollout, "load_function", functions.__getitem__)

    async def reward(args, sample):
        rewards.append(sample)
        return 1.0

    async def batch_reward(args, samples):
        rewards.extend(samples)
        return [1.0] * len(samples)

    async def get(url):
        assert url == "http://fake:8000/workers"
        server_aborts.append("workers")
        return {"workers": [{"url": "http://worker"}]}

    async def abort_servers(urls):
        server_aborts.append(urls)

    monkeypatch.setattr(rollout, "async_rm", reward)
    monkeypatch.setattr(rollout, "batched_async_rm", batch_reward)
    monkeypatch.setattr(rollout, "get", get)
    monkeypatch.setattr(rollout, "abort_servers_until_idle", abort_servers)
    return args, state, functions, rewards, server_aborts


def append(args, sample, token=11, finish="stop"):
    sample.append_response_tokens(
        args,
        tokens=[token],
        log_probs=[-0.1],
        text=str(token),
        meta_info={"finish_reason": {"type": finish}} if finish else {},
    )
    return sample


@pytest.mark.parametrize("group_rm", [False, True])
@pytest.mark.parametrize("delta", [-1, 0, 1, None])
def test_segmented_reward_alignment(context, monkeypatch, group_rm, delta):
    args, _, functions, _, _ = context
    args.group_rm = group_rm
    leaves = [Sample(index=i, status=Sample.Status.COMPLETED) for i in range(3)]
    leaves[0].reward = 9.0

    async def generate(args, sample, sampling_params):
        return leaves

    async def score(args, samples):
        assert samples == (leaves if group_rm else leaves[1:])
        if delta is None:
            return [0.0] * (len(samples) - 1) + [None]
        return range(1, len(samples) + 1 + delta)

    functions["segments"] = generate
    monkeypatch.setattr(rollout, "batched_async_rm", score)
    group = [Sample(generate_function_path="segments")]
    result = rollout.generate_and_rm_group(args, group, {})
    if delta != 0:
        with pytest.raises(ValueError, match="rewards, received|Missing reward"):
            asyncio.run(result)
        assert [s.reward for s in leaves] == [9.0, None, None]
    else:
        assert asyncio.run(result) == [leaves]
        assert [s.reward for s in leaves] == ([9.0, 2, 3] if group_rm else [9.0, 1, 2])


def test_scored_segments_skip_empty_reward_call(context, monkeypatch):
    args, _, functions, _, _ = context
    leaves = [Sample(status=Sample.Status.COMPLETED, reward=0.0)]

    async def generate(args, sample, sampling_params):
        return leaves

    functions["segments"] = generate
    monkeypatch.setattr(rollout, "batched_async_rm", lambda *_: pytest.fail("unexpected reward call"))
    sample = Sample(generate_function_path="segments")
    assert asyncio.run(rollout.generate_and_rm(args, sample, {})) == leaves
    assert asyncio.run(rm_hub.batched_async_rm(SimpleNamespace(custom_rm_path="unused"), [])) == []


def test_reward_failure_drains_siblings_before_returning(monkeypatch):
    started, closed = asyncio.Event(), asyncio.Event()

    async def score(args, sample):
        if sample.index == 0:
            await started.wait()
            raise ValueError("scoring failed")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            closed.set()

    monkeypatch.setattr(rm_hub, "async_rm", score)

    async def exercise():
        samples = [Sample(index=i) for i in range(2)]
        with pytest.raises(ValueError, match="scoring failed"):
            await asyncio.wait_for(rm_hub.batched_async_rm(SimpleNamespace(custom_rm_path=None), samples), 2)
        assert closed.is_set()

    asyncio.run(exercise())


def test_group_failure_drains_other_generators_before_returning(context):
    args, state, functions, rewards, server_aborts = context
    started, closed = asyncio.Event(), asyncio.Event()

    async def generate(args, sample, sampling_params):
        if sample.index == 0:
            await started.wait()
            raise ValueError("malformed continuation")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            closed.set()

    generate.abort_mode = "request"
    functions["request"] = generate
    group = [Sample(index=i, generate_function_path="request") for i in range(2)]

    async def exercise():
        with pytest.raises(ValueError, match="malformed continuation"):
            await asyncio.wait_for(rollout.generate_and_rm_group(args, group, {}), 2)
        assert closed.is_set()
        assert not state.cancellable_tasks and not rewards and not server_aborts

    asyncio.run(exercise())


@pytest.mark.parametrize("mixed", [False, True])
def test_abort_cancels_requests_and_uses_server_abort_only_when_active(context, monkeypatch, mixed):
    args, state, functions, rewards, server_aborts = context
    request_started = asyncio.Event()
    server_started = asyncio.Event()
    server_release = asyncio.Event()
    request_closed = []

    async def request_generate(args, sample, sampling_params):
        append(args, sample, finish=None)
        request_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            request_closed.append(True)

    request_generate.abort_mode = "request"
    request_generate.resume_mode = "token_prefix"
    functions["request"] = request_generate

    async def server_generate(args, sample, sampling_params):
        server_started.set()
        await server_release.wait()
        return append(args, sample, token=12, finish="abort")

    server_generate.resume_mode = "token_prefix"
    monkeypatch.setattr(rollout, "generate", server_generate)

    async def abort_servers(urls):
        server_aborts.append(urls)
        server_release.set()

    monkeypatch.setattr(rollout, "abort_servers_until_idle", abort_servers)
    request = Sample(prompt="request", generate_function_path="request")
    server = Sample(prompt="server")

    async def exercise():
        group = [request, server] if mixed else [request]
        task = asyncio.create_task(rollout.generate_and_rm_group(args, group, {"max_new_tokens": 5}))
        state.pendings.add(task)
        await asyncio.wait_for(request_started.wait(), 2)
        if mixed:
            await asyncio.wait_for(server_started.wait(), 2)
        buffered = await asyncio.wait_for(rollout.abort(args, 7), 2)
        assert buffered == [group]
        assert request.metadata["start_rollout_id"] == 7
        return await task

    result = asyncio.run(exercise())
    assert result[0] is request
    assert request.status == Sample.Status.ABORTED
    assert request.tokens == [11]
    assert request_closed == [True]
    assert server_aborts == (["workers", ["http://worker"]] if mixed else [])
    assert state.cancellable_tasks == set()
    assert state.active_server_generations == 0
    assert not rewards


@pytest.mark.parametrize("during_abort", [False, True])
def test_parent_cancellation_is_never_converted_into_deliberate_abort(context, during_abort):
    args, state, functions, rewards, server_aborts = context
    started = asyncio.Event()

    async def generate(args, sample, sampling_params):
        started.set()
        await asyncio.Event().wait()

    generate.abort_mode = "request"
    functions["request"] = generate

    async def exercise():
        task = asyncio.create_task(
            rollout.generate_and_rm(args, Sample(generate_function_path="request"), {"max_new_tokens": 2})
        )
        await asyncio.wait_for(started.wait(), 2)
        task.cancel("parent shutdown")
        if during_abort:
            await rollout.abort(args, 0)
        with pytest.raises(asyncio.CancelledError, match="parent shutdown"):
            await task

    asyncio.run(exercise())
    assert not state.cancellable_tasks
    assert not rewards
    assert not server_aborts


def test_parent_cancellation_racing_after_abort_still_propagates(context):
    args, state, functions, rewards, server_aborts = context
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()

    async def generate(args, sample, sampling_params):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()

    generate.abort_mode = "request"
    functions["request"] = generate

    async def exercise():
        task = asyncio.create_task(rollout.generate_and_rm(args, Sample(generate_function_path="request"), {}))
        await asyncio.wait_for(started.wait(), 2)
        abort_task = asyncio.create_task(rollout.abort(args, 0))
        try:
            await asyncio.wait_for(cleaning.wait(), 2)
            task.cancel("parent shutdown")
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError, match="parent shutdown"):
            await task
        await asyncio.wait_for(abort_task, 2)

    asyncio.run(exercise())
    assert not state.cancellable_tasks
    assert not rewards


def test_completed_request_is_unregistered_before_reward_and_survives_abort(context):
    args, state, functions, rewards, server_aborts = context
    rewarding = asyncio.Event()
    release = asyncio.Event()

    async def generate(args, sample, sampling_params):
        return append(args, sample)

    generate.abort_mode = "request"
    functions["request"] = generate

    async def exercise():
        async def reward(args, sample):
            assert not state.cancellable_tasks
            rewarding.set()
            await release.wait()
            return 3.0

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(rollout, "async_rm", reward)
            sample = Sample(generate_function_path="request")
            task = asyncio.create_task(rollout.generate_and_rm(args, sample, {}))
            await asyncio.wait_for(rewarding.wait(), 2)
            await rollout.abort(args, 0)
            release.set()
            return await task

    result = asyncio.run(exercise())
    assert result.status == Sample.Status.COMPLETED
    assert result.reward == 3.0
    assert not server_aborts


@pytest.mark.parametrize("request_mode", [False, True])
def test_generation_failure_releases_abort_tracking(context, monkeypatch, request_mode):
    args, state, functions, rewards, server_aborts = context

    async def generate(args, sample, sampling_params):
        if request_mode:
            assert asyncio.current_task() in state.cancellable_tasks
        else:
            assert state.active_server_generations == 1
        raise RuntimeError("failed generation")

    if request_mode:
        generate.abort_mode = "request"
    functions["custom"] = generate
    args.custom_generate_function_path = "custom"
    with pytest.raises(RuntimeError, match="failed generation"):
        asyncio.run(rollout.generate_and_rm(args, Sample(), {}))
    assert not state.cancellable_tasks
    assert state.active_server_generations == 0
    assert not rewards


@pytest.mark.parametrize("request_mode", [False, True])
def test_cancellation_capability_never_authorizes_tool_replay(context, request_mode):
    args, state, functions, rewards, server_aborts = context
    tools = []

    async def tools_generate(args, sample, sampling_params):
        tools.append("side effect")
        sample.status = Sample.Status.ABORTED
        return sample

    if request_mode:
        tools_generate.abort_mode = "request"
    functions["tools"] = tools_generate
    sample = Sample(generate_function_path="tools")
    assert asyncio.run(rollout.generate_and_rm(args, sample, {})) is sample
    assert not rollout.supports_sample_resumption(tools_generate)
    with pytest.raises(RuntimeError, match="resume_mode"):
        asyncio.run(rollout.generate_and_rm(args, sample, {}))
    assert tools == ["side effect"]
    assert not rewards


@pytest.mark.parametrize("fresh_result", [False, True])
def test_pending_result_cannot_implicitly_restart_tools(context, fresh_result):
    args, state, functions, rewards, server_aborts = context
    tools = []

    async def generate(args, sample, sampling_params):
        tools.append("once")
        return Sample() if fresh_result else sample

    functions["tools"] = generate
    args.custom_generate_function_path = "tools"
    result = asyncio.run(rollout.generate_and_rm(args, Sample(), {}))
    restored = Sample.from_dict(result.to_dict())
    with pytest.raises(RuntimeError, match="resume_mode"):
        asyncio.run(rollout.generate_and_rm(args, restored, {}))
    assert tools == ["once"]
    assert not rewards


@pytest.mark.parametrize("retained", [False, True])
def test_continuous_retry_masks_only_tokens_present_on_admission(context, monkeypatch, retained):
    from slime.rollout import fully_async_rollout as continuous

    args, state, functions, rewards, _ = context
    monkeypatch.setattr(continuous, "GenerateState", lambda args: state)
    tools = []
    original_args = args

    async def generate(args, sample, sampling_params):
        assert args is original_args and args.mask_offpolicy_in_partial_rollout
        if not sample.metadata.get("tool_done"):
            tools.append("once")
            sample.metadata["tool_done"] = True
            append(args, sample, token=11, finish=None)
            sample.append_response_tokens(args, tokens=[12], trainable=False)
            sample.status = Sample.Status.ABORTED
            return sample
        return append(args, sample, token=13)

    generate.resume_mode = "turn_boundary"
    functions["tools"] = generate
    sample = Sample(generate_function_path="tools")
    if retained:
        append(args, sample, token=10, finish="abort")
    worker = continuous.AsyncRolloutWorker(args, SimpleNamespace(), concurrency=1)
    [result] = asyncio.run(worker._generate_group([sample]))
    assert result.loss_mask == ([0] if retained else []) + [1, 0, 1]
    assert tools == ["once"] and rewards == [result]
    assert args.mask_offpolicy_in_partial_rollout is True


def test_explicit_resumption_continues_tool_episode_without_replay(context):
    args, state, functions, rewards, server_aborts = context
    tools = []

    async def generate(args, sample, sampling_params):
        if not sample.metadata.get("tool_done"):
            tools.append("once")
            sample.metadata["tool_done"] = True
            return append(args, sample, finish="abort")
        return append(args, sample, token=12)

    generate.resume_mode = "turn_boundary"
    functions["tools"] = generate
    sample = Sample(generate_function_path="tools")
    asyncio.run(rollout.generate_and_rm(args, sample, {}))
    assert rollout.supports_sample_resumption(generate)
    result = asyncio.run(rollout.generate_and_rm(args, sample, {}))
    assert result.tokens == [11, 12]
    assert result.loss_mask == [0, 1]
    assert result.reward == 1.0
    assert tools == ["once"]
    assert rewards == [result]


@pytest.mark.parametrize("status", [Sample.Status.COMPLETED, Sample.Status.TRUNCATED])
def test_terminal_siblings_are_returned_without_mutation(context, status):
    args, state, functions, rewards, server_aborts = context
    sample = Sample(response="done", response_length=2, loss_mask=[1, 0], reward=2.0, status=status)
    before = copy.deepcopy(sample)
    assert asyncio.run(rollout.generate_and_rm(args, sample, {})) is sample
    assert sample == before
    assert not rewards


@pytest.mark.parametrize("status", [Sample.Status.PENDING, Sample.Status.ABORTED])
@pytest.mark.parametrize("layout", ["single", "flat", "nested", "group"])
def test_unfinished_leaves_never_reach_final_reward(context, status, layout):
    args, state, functions, rewards, server_aborts = context
    unfinished = Sample(status=status)
    done = Sample(response="done", reward=2.0, status=Sample.Status.COMPLETED)

    async def generate(args, sample, sampling_params):
        if layout == "single":
            return unfinished
        if layout == "nested":
            return [[done], [unfinished]]
        return [done, unfinished]

    functions["custom"] = generate
    args.custom_generate_function_path = "custom"
    if layout == "group":
        args.group_rm = True
        result = asyncio.run(rollout.generate_and_rm_group(args, [Sample()], {}))
        assert result == [[done, unfinished]]
    else:
        asyncio.run(rollout.generate_and_rm(args, Sample(), {}))
    assert not rewards
    assert unfinished.reward is None
    assert done.reward == 2.0


def test_segmented_outputs_are_never_passed_back_to_a_tool_generator(context):
    args, state, functions, rewards, server_aborts = context
    calls = []

    async def tools(args, sample, sampling_params):
        calls.append(True)

    functions["tools"] = tools
    args.custom_generate_function_path = "tools"
    segments = [Sample(status=Sample.Status.COMPLETED), Sample(status=Sample.Status.ABORTED)]
    with pytest.raises(RuntimeError, match="[Ss]egment"):
        asyncio.run(rollout.generate_and_rm(args, segments, {}))
    assert not calls
    assert not rewards


def test_abort_retains_completed_partial_and_zero_token_groups(context):
    args, state, functions, rewards, server_aborts = context
    partial = Sample(response="prefix", response_length=1, status=Sample.Status.ABORTED)
    completed = Sample(response="done", reward=1.0, status=Sample.Status.COMPLETED)
    empty = Sample(index=3, group_index=2, prompt="unobserved prompt", status=Sample.Status.ABORTED)
    mixed = [completed, partial]
    groups = [mixed, [completed], [empty]]
    before_empty = copy.deepcopy(empty)

    async def exercise():
        for group in groups:
            state.pendings.add(asyncio.create_task(asyncio.sleep(0, result=group)))
        return await rollout.abort(args, 9)

    result = asyncio.run(exercise())
    assert len(result) == len(groups)
    assert {id(group) for group in result} == {id(group) for group in groups}
    assert empty == before_empty
    assert partial.metadata["start_rollout_id"] == 9
    assert not server_aborts


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("response_length", [0, 1])
def test_abort_cannot_buffer_an_implicit_tool_restart(context, nested, response_length):
    args, state, functions, rewards, server_aborts = context

    async def tools(args, sample, sampling_params):
        raise AssertionError("must not replay tools")

    tools.abort_mode = "request"
    functions["tools"] = tools
    partial = Sample(
        response="prefix" if response_length else "",
        response_length=response_length,
        status=Sample.Status.ABORTED,
        generate_function_path="tools",
    )

    async def exercise():
        group = [[partial]] if nested else [partial]
        state.pendings.add(asyncio.create_task(asyncio.sleep(0, result=group)))
        with pytest.raises(RuntimeError, match="[Ss]egment|resume_mode"):
            await rollout.abort(args, 0)

    asyncio.run(exercise())
    assert not rewards
    assert not server_aborts


@pytest.mark.parametrize("failure", ["source", "generation", "filter"])
def test_failed_rollout_drains_other_groups_and_allows_the_next_batch(context, failure):
    args, state, functions, rewards, server_aborts = context
    args.rollout_global_dataset = True
    args.rollout_batch_size = args.n_samples_per_prompt = 1
    args.over_sampling_batch_size = 2
    args.dynamic_sampling_filter_path = "filter"
    args.rollout_sample_filter_path = args.rollout_all_samples_process_path = None
    args.custom_generate_function_path = "generate"
    started, closed = asyncio.Event(), asyncio.Event()

    async def generate(args, sample, sampling_params):
        if sample.index == 1:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                closed.set()
        if sample.index == 0:
            await started.wait()
            if failure == "generation":
                raise RuntimeError("generation failed")
        return append(args, sample)

    def filter_group(args, group):
        if failure == "filter" and group[0].index == 0:
            raise RuntimeError("filter failed")
        return True

    generate.abort_mode = "request"
    functions.update(generate=generate, filter=filter_group)
    first_batch = [] if failure == "source" else [[Sample(index=0)], [Sample(index=1)]]
    batches = iter([first_batch, [[Sample(index=2)]]])

    async def exercise():
        with pytest.raises(RuntimeError, match=failure):
            await asyncio.wait_for(rollout.generate_rollout_async(args, 0, lambda count: next(batches)), 2)
        if failure != "source":
            assert closed.is_set()
        assert not state.pendings and not state.cancellable_tasks and not state.aborted
        assert state.remaining_batch_size == 0
        output, retained = await rollout.generate_rollout_async(args, 1, lambda count: next(batches))
        assert output.samples[0][0].index == 2 and not retained
        assert not server_aborts

    asyncio.run(exercise())


@pytest.mark.parametrize("partial_rollout", [False, True])
@pytest.mark.parametrize("group_rm", [False, True])
def test_completed_surplus_during_abort_reaches_existing_source_without_repeated_rewards(
    context, monkeypatch, partial_rollout, group_rm
):
    args, state, functions, rewards, server_aborts = context
    args.partial_rollout = partial_rollout
    args.group_rm = group_rm
    args.rollout_global_dataset = True
    args.prompt_data = None
    args.buffer_filter_path = None
    args.rollout_shuffle = False
    args.n_samples_per_prompt = 2
    args.rollout_batch_size = 1
    args.over_sampling_batch_size = 3
    args.dynamic_sampling_filter_path = None
    args.rollout_sample_filter_path = None
    args.rollout_all_samples_process_path = None
    args.custom_generate_function_path = "complete"
    source = RolloutDataSourceWithBuffer(args)
    generated = Counter()
    scored = Counter()
    reward_release = asyncio.Event()
    finished_during_abort = []
    original_abort = rollout.abort

    async def generate(args, sample, sampling_params):
        generated[sample.index] += 1
        return append(args, sample, token=sample.index + 10, finish="stop" if sample.index % 2 else "length")

    async def reward(args, sample):
        scored[sample.index] += 1
        if sample.group_index > 0:
            await reward_release.wait()
            finished_during_abort.append(state.aborted)
        return float(sample.index)

    async def batch_reward(args, samples):
        return await asyncio.gather(*(reward(args, sample) for sample in samples))

    async def abort(args, rollout_id):
        assert state.pendings
        assert all(task.done() is False for task in state.pendings)
        assert scored == Counter(range(6))
        reward_release.set()
        return await original_abort(args, rollout_id)

    functions["complete"] = generate
    monkeypatch.setattr(rollout, "async_rm", reward)
    monkeypatch.setattr(rollout, "batched_async_rm", batch_reward)
    monkeypatch.setattr(rollout, "abort", abort)
    monkeypatch.setattr(rollout, "run", asyncio.run)

    first = rollout.generate_rollout(args, 0, source)

    assert [[sample.index for sample in group] for group in first.samples] == [[0, 1]]
    assert source.get_buffer_length() == 2
    assert {sample.index for group in source.buffer for sample in group} == {2, 3, 4, 5}
    assert finished_during_abort == [True] * 4
    before = {
        sample.index: copy.deepcopy({key: value for key, value in sample.to_dict().items() if key != "trace"})
        for group in source.buffer
        for sample in group
    }
    source_ids = {sample.index: id(sample) for group in source.buffer for sample in group}

    async def exercise_buffer():
        result = []
        for group in source.get_samples(2):
            result.extend(await rollout.generate_and_rm_group(args, group, {"max_new_tokens": 5}))
        return result

    reused = asyncio.run(exercise_buffer())
    assert {sample.index for sample in reused} == {2, 3, 4, 5}
    for sample in reused:
        assert id(sample) == source_ids[sample.index]
        assert {key: value for key, value in sample.to_dict().items() if key != "trace"} == before[sample.index]
    assert sorted(
        [sample.index for group in first.samples for sample in group] + [sample.index for sample in reused]
    ) == list(range(6))
    assert generated == scored == Counter(range(6))
    assert source.sample_index == 6
    assert not server_aborts


@pytest.mark.parametrize("partial_rollout", [False, True])
@pytest.mark.parametrize("segmented", [False, True])
def test_abort_retains_finished_custom_groups_without_a_resume_contract(context, partial_rollout, segmented):
    args, state, functions, rewards, server_aborts = context
    args.partial_rollout = partial_rollout
    leaves = [
        Sample(index=1, reward=1.0, status=Sample.Status.COMPLETED, generate_function_path="closed_tools"),
        Sample(index=2, reward=2.0, status=Sample.Status.TRUNCATED, generate_function_path="closed_tools"),
    ]
    group = [[sample] for sample in leaves] if segmented else leaves
    snapshots = [copy.deepcopy(sample.to_dict()) for sample in leaves]

    async def exercise():
        state.pendings.add(asyncio.create_task(asyncio.sleep(0, result=group)))
        return await rollout.abort(args, 0)

    retained = asyncio.run(exercise())
    assert len(retained) == 1
    assert retained[0] is group
    assert [sample.to_dict() for sample in leaves] == snapshots
    assert not rewards
    assert not server_aborts


@pytest.mark.parametrize("custom_path", [None, "token_prefix"])
def test_zero_token_aborted_group_reuses_prompt_ids_and_scores_once(context, custom_path):
    args, state, functions, rewards, server_aborts = context
    args.rollout_global_dataset = True
    args.prompt_data = None
    args.buffer_filter_path = None
    args.rollout_shuffle = False
    args.n_samples_per_prompt = 1
    source = RolloutDataSourceWithBuffer(args)
    group = source.get_samples(1)[0]
    sample = group[0]
    sample.prompt = "keep this prompt"
    sample.tokens = [1, 2]
    sample.status = Sample.Status.ABORTED
    sample.generate_function_path = custom_path
    calls = []

    async def generate(args, sample, sampling_params):
        calls.append((sample.index, sample.group_index, sample.prompt, list(sample.tokens)))
        return append(args, sample)

    generate.resume_mode = "token_prefix"
    functions["token_prefix"] = generate
    args.custom_generate_function_path = custom_path
    original = copy.deepcopy(sample.to_dict())

    async def exercise():
        state.pendings.add(asyncio.create_task(asyncio.sleep(0, result=group)))
        retained = await rollout.abort(args, 0)
        assert retained == [group]
        assert retained[0] is group
        assert retained[0][0].to_dict() == original
        source.add_samples(retained)
        state.reset()
        reused = source.get_samples(1)[0]
        if custom_path is None:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(rollout, "generate", generate)
                return await rollout.generate_and_rm_group(args, reused, {"max_new_tokens": 5})
        return await rollout.generate_and_rm_group(args, reused, {"max_new_tokens": 5})

    assert asyncio.run(exercise())[0] is sample
    assert calls == [(0, 0, "keep this prompt", [1, 2])]
    assert rewards == [sample]
    assert sample.status == Sample.Status.COMPLETED
    assert source.sample_index == 1
    assert source.get_buffer_length() == 0
    assert not server_aborts


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("blocked", ["before_group", "semaphore", "completed_sibling"])
def test_queued_tools_keep_first_dispatch_and_completed_siblings_across_abort(context, partial, blocked):
    args, state, functions, rewards, server_aborts = context
    args.partial_rollout = partial
    args.custom_generate_function_path = "tools"
    args.rollout_global_dataset = True
    args.prompt_data = args.buffer_filter_path = None
    args.rollout_shuffle = False
    args.n_samples_per_prompt = 2 if blocked == "completed_sibling" else 1
    source = RolloutDataSourceWithBuffer(args)
    group = source.get_samples(1)[0]
    calls = []

    async def tools(args, sample, sampling_params):
        calls.append(sample.index)
        return [append(args, sample)]

    functions["tools"] = tools  # No resume contract: invoking twice would replay effects.

    async def exercise():
        if blocked == "completed_sibling":
            group[0] = await rollout.generate_and_rm(args, group[0], {})
        state.semaphore = asyncio.Semaphore(0)
        state.submit_generate_tasks([group])
        if blocked != "before_group":
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert group[-1].session_id is not None
        asyncio.get_running_loop().call_soon(state.semaphore.release)
        retained = await rollout.abort(args, 1)
        assert len(retained) == 1 and retained[0][-1] is group[-1]
        assert group[-1].status == Sample.Status.PENDING
        assert not getattr(group[-1], "_generation_started", False)
        assert calls == ([0] if blocked == "completed_sibling" else [])
        source.add_samples(retained)
        state.reset()
        restored = RolloutDataSourceWithBuffer(args)
        restored.load_state_dict(source.state_dict())
        result = await rollout.generate_and_rm_group(args, restored.get_samples(1)[0], {})
        assert restored.get_buffer_length() == 0
        assert restored.sample_index == len(group)
        assert [s.index for s in rollout.iter_samples(result)] == list(range(len(group)))

    asyncio.run(exercise())
    assert calls == [s.index for s in rewards] == list(range(len(group)))
    assert not server_aborts


@pytest.mark.parametrize("partial", [False, True])
def test_queued_sibling_never_authorizes_restarting_started_zero_token_tool(context, partial):
    args, state, functions, rewards, server_aborts = context
    args.partial_rollout = partial
    args.custom_generate_function_path = "tools"
    state.semaphore = asyncio.Semaphore(1)
    started = asyncio.Event()
    calls = []

    async def tools(args, sample, sampling_params):
        calls.append(sample.index)
        started.set()
        await asyncio.Event().wait()

    tools.abort_mode = "request"
    functions["tools"] = tools

    async def exercise():
        group = [Sample(index=0), Sample(index=1)]
        state.submit_generate_tasks([group])
        await asyncio.wait_for(started.wait(), 2)
        if partial:
            with pytest.raises(RuntimeError, match="resume_mode"):
                await rollout.abort(args, 1)
        else:
            assert await rollout.abort(args, 1) == []
        assert group[0].status == Sample.Status.ABORTED and group[0].response_length == 0
        assert group[1].status == Sample.Status.PENDING

    asyncio.run(exercise())
    assert calls == [0] and not rewards and not server_aborts


def test_partial_drain_keeps_completed_segments_and_unstarted_sibling(context):
    args, state, functions, rewards, server_aborts = context
    calls = []
    started = asyncio.Event()

    async def tools(args, sample, sampling_params):
        calls.append(sample.index)
        started.set()
        if sample.index == 0:
            while not state.aborted:
                await asyncio.sleep(0)
        return [Sample(index=sample.index, response="done", reward=1.0, status=Sample.Status.COMPLETED)]

    tools.abort_mode = "drain"
    functions["tools"] = tools
    args.custom_generate_function_path = "tools"

    async def exercise():
        state.semaphore = asyncio.Semaphore(1)
        state.submit_generate_tasks([[Sample(index=0), Sample(index=1)]])
        await started.wait()
        [group] = await asyncio.wait_for(rollout.abort(args, 9), 2)
        assert calls == [0] and group[1].status == Sample.Status.PENDING
        state.reset()
        result = await rollout.generate_and_rm_group(args, group, {})
        assert [branch[0].index for branch in result] == [0, 1]

    asyncio.run(exercise())
    assert calls == [0, 1]
    assert not server_aborts and not rewards


def test_waiting_generation_is_aborted_without_starting_or_replaying_tools(context):
    args, state, functions, rewards, server_aborts = context
    calls = []

    async def tools(args, sample, sampling_params):
        calls.append(True)

    tools.abort_mode = "request"
    functions["tools"] = tools

    async def exercise():
        state.semaphore = asyncio.Semaphore(0)
        sample = Sample(generate_function_path="tools")
        task = asyncio.create_task(rollout.generate_and_rm(args, sample, {}))
        await asyncio.sleep(0)
        await rollout.abort(args, 0)
        state.semaphore.release()
        return await task

    assert asyncio.run(exercise()).status == Sample.Status.ABORTED
    assert not calls
    assert not rewards
    assert not state.cancellable_tasks
    assert state.active_server_generations == 0


@pytest.mark.parametrize(
    "mode,expected", [("token_prefix", True), ("turn_boundary", True), ("restart", False), (True, False)]
)
def test_resumption_requires_an_explicit_supported_mode(mode, expected):
    async def generate(args, sample, sampling_params):
        pass

    generate.resume_mode = mode
    assert rollout.supports_sample_resumption(generate) is expected


def test_group_reward_handles_finished_segments_and_preserves_known_rewards(context):
    args, state, functions, rewards, server_aborts = context
    args.group_rm = True
    args.custom_generate_function_path = "segments"
    done = Sample(response="done", reward=7.0, status=Sample.Status.COMPLETED)
    fresh = Sample(response="fresh", status=Sample.Status.COMPLETED)

    async def generate(args, sample, sampling_params):
        return [done, fresh]

    functions["segments"] = generate
    assert asyncio.run(rollout.generate_and_rm_group(args, [Sample()], {})) == [[done, fresh]]
    assert rewards == [done, fresh]
    assert done.reward == 7.0
    assert fresh.reward == 1.0


def test_request_abort_awaits_worker_cleanup_scoped_to_original_rid(context):
    args, state, functions, rewards, server_aborts = context
    started = asyncio.Event()
    messages = []
    alive = {"rid-one", "unrelated-rid"}

    def handle(request):
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": [{"url": "http://worker-one"}, {"url": "http://worker-two"}]})
        assert request.url.path == "/abort_request"
        payload = json.loads(request.content)
        assert payload == {"rid": "rid-one"}
        messages.append((request.url.host, payload))
        alive.discard(payload["rid"])
        return httpx.Response(200, json={})

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:

            async def generate(args, sample, sampling_params):
                append(args, sample, finish=None)
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    workers = (await client.get("http://fake/workers")).json()["workers"]
                    await asyncio.gather(
                        *(client.post(worker["url"] + "/abort_request", json={"rid": "rid-one"}) for worker in workers)
                    )

            generate.abort_mode = "request"
            generate.resume_mode = "turn_boundary"
            functions["request"] = generate
            sample = Sample(generate_function_path="request")
            task = asyncio.create_task(rollout.generate_and_rm_group(args, [sample], {}))
            state.pendings.add(task)
            await asyncio.wait_for(started.wait(), 2)
            return await asyncio.wait_for(rollout.abort(args, 0), 2)

    assert asyncio.run(exercise())[0][0].status == Sample.Status.ABORTED
    assert sorted(host for host, payload in messages) == ["worker-one", "worker-two"]
    assert alive == {"unrelated-rid"}
    assert not server_aborts
    assert not rewards


@pytest.mark.parametrize("incremental", [False, True])
def test_streaming_dispatch_resumes_full_prefix_and_deducts_budget_once(context, monkeypatch, incremental):
    args, state, functions, rewards, server_aborts = context
    args.sglang_incremental_streaming_output = incremental
    functions["streaming"] = streaming.generate_streaming
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        pairs = [[-0.12, 12, None]]
        data = {
            "text": "b",
            "meta_info": {
                "output_token_logprobs": pairs,
                "output_token_logprobs_length": 1,
                "finish_reason": {"type": "stop"},
            },
        }
        return httpx.Response(200, content=("data: " + json.dumps(data) + "\n\n").encode())

    sample = Sample(
        prompt="hi",
        tokens=[1, 2, 11],
        response="a",
        response_length=1,
        rollout_log_probs=[-0.11],
        status=Sample.Status.ABORTED,
        generate_function_path="streaming",
    )
    params = {"max_new_tokens": 3}

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            monkeypatch.setattr(streaming.http_utils, "_http_client", client)
            return await rollout.generate_and_rm(args, sample, params)

    assert rollout.supports_sample_resumption(streaming.generate_streaming)
    result = asyncio.run(exercise())
    assert requests[0]["input_ids"] == [1, 2, 11]
    assert requests[0]["sampling_params"]["max_new_tokens"] == 2
    assert params == {"max_new_tokens": 3}
    assert result.tokens == [1, 2, 11, 12]
    assert result.loss_mask == [0, 1]
    assert result.reward == 1.0
    assert not state.cancellable_tasks
    assert not server_aborts


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("resumable,chunk", [(False, 2), (True, 2), (False, 3)])
def test_standard_refill_does_not_start_unrecoverable_surplus(context, monkeypatch, partial, resumable, chunk):
    args, state, functions, rewards, server_aborts = context
    args.partial_rollout = partial
    args.rollout_global_dataset = True
    args.rollout_batch_size = args.n_samples_per_prompt = 2
    args.over_sampling_batch_size = chunk
    args.rollout_sample_filter_path = args.rollout_all_samples_process_path = None
    args.dynamic_sampling_filter_path = "reject_first"
    args.custom_generate_function_path = "tools"
    requests, tool_calls = [], []
    interrupted = asyncio.Event()

    def source(count):
        start = sum(requests)
        requests.append(count)
        return [
            [Sample(group_index=g, index=2 * g + i) for i in range(2)]
            for g in range(start, start + count)
        ]

    async def abort_servers(urls):
        server_aborts.append(urls)
        interrupted.set()

    async def tools(args, sample, sampling_params):
        tool_calls.append(sample.index)
        if resumable:
            return append(args, sample)
        if sample.group_index == 3:
            await interrupted.wait()
            return [append(args, sample, finish="abort")]
        return [append(args, sample)]

    if resumable:
        tools.resume_mode = "token_prefix"
    functions["tools"] = tools
    functions["reject_first"] = lambda args, group: next(rollout.iter_samples(group)).group_index != 0
    monkeypatch.setattr(rollout, "abort_servers_until_idle", abort_servers)

    async def exercise():
        return await asyncio.wait_for(rollout.generate_rollout_async(args, 0, source), 2)

    output, retained = asyncio.run(exercise())
    expected = [3] if chunk == 3 else ([2, 2] if resumable else [2, 1])
    assert requests == expected
    assert not server_aborts and not state.pendings
    assert sorted(tool_calls) == list(range(2 * sum(expected)))
    assert sorted(sample.index for sample in rewards) == sorted(tool_calls)
    assert len(output.samples) == 2
    assert len(retained) == sum(expected) - 3
    groups = [list(rollout.iter_samples(group)) for group in output.samples + retained]
    assert sorted([s.index for s in group] for group in groups) == [[2 * g, 2 * g + 1] for g in range(1, sum(expected))]


def test_mixed_drain_does_not_abort_the_shared_server(context):
    args, state, functions, _, server_aborts = context
    active = set()
    ready = asyncio.Event()

    async def generate(args, sample, params):
        active.add(sample.index)
        if len(active) == 2:
            ready.set()
        while not state.aborted:
            await asyncio.sleep(0)
        return append(args, sample)

    async def tools(*args):
        return await generate(*args)

    tools.abort_mode = "drain"
    functions.update(tools=tools, simple=generate)

    async def exercise():
        state.submit_generate_tasks([[Sample(index=i, generate_function_path=path)]
                                     for i, path in enumerate(("tools", "simple"))])
        await asyncio.wait_for(ready.wait(), 2)
        retained = await asyncio.wait_for(rollout.abort(args, 1), 2)
        assert sorted(group[0].index for group in retained) == [0, 1]
        assert not server_aborts and not state.active_drains

    asyncio.run(exercise())
