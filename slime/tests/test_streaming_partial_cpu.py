import asyncio
import base64
import copy
import json
import struct
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pytest

from slime.rollout import sglang_rollout
from slime.rollout import sglang_streaming_rollout as streaming
from slime.utils.types import Sample

NUM_GPUS = 0


def chunk(tokens, length, text, finish=None, **meta):
    return {
        "text": text,
        "meta_info": {
            "output_token_logprobs": [[-token / 100, token, None] for token in tokens],
            "output_token_logprobs_length": length,
            "finish_reason": {"type": finish} if finish else None,
            **meta,
        },
    }


def frame(value):
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()


def encoded(values):
    return base64.b64encode(struct.pack(f"<{len(values)}i", *values)).decode()


class WireStream(httpx.AsyncByteStream):
    def __init__(self, events, pause=None, tail=()):
        self.events = events
        self.pause = pause
        self.tail = tail
        self.closed = False
        self.observed = asyncio.Event()

    async def __aiter__(self):
        for event in self.events:
            raw = event if isinstance(event, bytes) else frame(event)
            for start in range(0, len(raw), 7):
                yield raw[start : start + 7]
        self.observed.set()
        if self.pause:
            await self.pause.wait()
        for event in self.tail:
            if isinstance(event, Exception):
                raise event
            yield frame(event)
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed = True


@pytest.fixture
def setup_stream(monkeypatch):
    args = SimpleNamespace(
        ci_test=False,
        sglang_router_ip="fake",
        sglang_router_port=8000,
        use_rollout_routing_replay=False,
        sglang_incremental_streaming_output=False,
        sglang_speculative_algorithm=False,
        num_layers=1,
        moe_router_topk=1,
        partial_rollout=True,
        mask_offpolicy_in_partial_rollout=True,
        custom_generate_function_path="streaming",
        group_rm=False,
        rollout_sample_hook_path=None,
    )
    state = SimpleNamespace(
        tokenizer=SimpleNamespace(
            encode=lambda *a, **k: [1, 2],
            decode=lambda ids, **k: "".join(f"<{token}>" for token in ids),
        ),
        processor=None,
        aborted=False,
        cancellable_tasks=set(),
        active_server_generations=0,
        semaphore=asyncio.Semaphore(8),
        dp_rank_context=lambda: nullcontext(None),
    )
    requests = []
    monkeypatch.setattr(streaming, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "load_function", lambda path: streaming.generate_streaming)

    def install(*streams):
        pending = iter(streams)

        def handle(request):
            requests.append(json.loads(request.content))
            assert request.url.path == "/generate"
            return httpx.Response(200, stream=next(pending), headers={"content-type": "text/event-stream"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        monkeypatch.setattr(streaming.http_utils, "_http_client", client)
        return client

    return args, state, requests, install


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("interval", [1, 20, 64])
@pytest.mark.parametrize("top_p", ["per_chunk", "terminal"])
def test_wire_modes_and_terminal_metadata(setup_stream, incremental, interval, top_p):
    args, state, requests, install = setup_stream
    args.sglang_incremental_streaming_output = incremental
    tokens = list(range(11, 76))
    events = []
    for start in range(0, len(tokens), interval):
        end = min(start + interval, len(tokens))
        current = tokens[start:end] if incremental else tokens[:end]
        meta = {}
        if top_p == "per_chunk":
            meta = {
                "top_p_token_ids": [token + 100 for token in current],
                "top_p_token_offsets": list(range(len(current) + 1)),
            }
        events.append(chunk(current, end, "".join(f"λ{token}" for token in current), weight_version="v1", **meta))
    terminal_tokens = [] if incremental else tokens
    events.append(
        chunk(
            terminal_tokens,
            len(tokens),
            "" if incremental else "".join(f"λ{token}" for token in tokens),
            "length",
            top_p_token_ids=encoded([token + 100 for token in tokens]),
            top_p_token_offsets=encoded(list(range(len(tokens) + 1))),
            routed_experts=encoded(list(range(len(tokens) + 1))),
            weight_version="v1",
        )
    )
    wire = WireStream(events)

    async def exercise():
        async with install(wire):
            return await streaming.generate_streaming(args, Sample(prompt="hi"), {"max_new_tokens": 65})

    result = asyncio.run(exercise())
    assert result.status == Sample.Status.TRUNCATED
    assert result.tokens == [1, 2, *tokens]
    assert result.rollout_log_probs == [-token / 100 for token in tokens]
    assert result.response == "".join(f"λ{token}" for token in tokens)
    assert result.response_length == 65
    assert result.loss_mask == [1] * 65
    assert result.rollout_top_p_token_ids.tolist() == [token + 100 for token in tokens]
    assert result.rollout_top_p_token_offsets.tolist() == list(range(66))
    assert result.rollout_routed_experts.shape == (66, 1, 1)
    assert result.weight_versions == ["v1"]
    assert wire.closed


@pytest.mark.parametrize("incremental", [False, True])
def test_cancel_resume_keeps_prefix_metadata_and_budget(setup_stream, incremental):
    args, state, requests, install = setup_stream
    args.sglang_incremental_streaming_output = incremental
    first = WireStream([chunk([11], 1, "λ", weight_version="old")], pause=asyncio.Event())
    second = WireStream(
        [
            chunk([12], 1, "β", weight_version="new"),
            chunk(
                [13] if incremental else [12, 13],
                2,
                "!" if incremental else "β!",
                "stop",
                top_p_token_ids=[112, 113],
                top_p_token_offsets=[0, 1, 2],
                weight_version="new",
            ),
        ]
    )
    sample = Sample(
        prompt="hi",
        tokens=[1, 2, 10],
        response="a",
        response_length=1,
        rollout_log_probs=[-0.1],
        loss_mask=[1],
        rollout_top_p_token_ids=[110],
        rollout_top_p_token_offsets=[0, 1],
        weight_versions=["base"],
        status=Sample.Status.ABORTED,
    )
    params = {"max_new_tokens": 5}

    async def exercise():
        async with install(first, second):
            task = asyncio.create_task(streaming.generate_streaming(args, sample, params))
            await asyncio.wait_for(first.observed.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert sample.status == Sample.Status.ABORTED
            assert sample.tokens == [1, 2, 10, 11]
            assert sample.response == "aλ"
            assert sample.weight_versions == ["base", "old"]
            assert sample.rollout_top_p_token_offsets.tolist() == [0, 1, 1]
            return await sglang_rollout.generate_and_rm(args, sample, params)

    async def reward(args, sample):
        assert sample.status == Sample.Status.COMPLETED
        return 2.0

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sglang_rollout, "async_rm", reward)
        result = asyncio.run(exercise())
    assert result.tokens == [1, 2, 10, 11, 12, 13]
    assert result.response == "aλβ!"
    assert result.rollout_log_probs == [-0.1, -0.11, -0.12, -0.13]
    assert result.loss_mask == [0, 0, 1, 1]
    assert result.rollout_top_p_token_ids.tolist() == [110, 112, 113]
    assert result.rollout_top_p_token_offsets.tolist() == [0, 1, 1, 2, 3]
    assert result.weight_versions == ["base", "old", "new"]
    assert result.reward == 2.0
    assert [request["sampling_params"]["max_new_tokens"] for request in requests] == [4, 3]
    assert requests[1]["input_ids"] == [1, 2, 10, 11]
    assert params == {"max_new_tokens": 5}
    assert first.closed and second.closed


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize(
    "failure",
    ["eof", "bad_json", "length", "missing_length", "mode", "prefix", "logprob", "finish", "top_p", "text", "ids"],
)
def test_bad_stream_retains_last_valid_prefix_without_reward(setup_stream, monkeypatch, incremental, failure):
    args, state, requests, install = setup_stream
    args.sglang_incremental_streaming_output = incremental
    first = chunk([11], 1, "λ", weight_version="v1")
    bad = chunk([12] if incremental else [11, 12], 2, "β" if incremental else "λβ", "stop")
    if failure == "bad_json":
        bad = b"data: broken\n\n"
    elif failure == "length":
        bad["meta_info"]["output_token_logprobs_length"] = 3
    elif failure == "missing_length":
        del bad["meta_info"]["output_token_logprobs_length"]
    elif failure == "mode":
        bad = chunk([11, 12] if incremental else [12], 2, "λβ", "stop")
    elif failure == "prefix":
        if incremental:
            bad["meta_info"]["weight_version"] = "different"
        else:
            bad["meta_info"]["output_token_logprobs"][0][1] = 99
    elif failure == "logprob":
        if incremental:
            bad["meta_info"]["output_token_logprobs"][0][0] = None
        else:
            bad["meta_info"]["output_token_logprobs"][0][0] = -99
    elif failure == "finish":
        bad["meta_info"]["finish_reason"] = {"type": "unknown"}
    elif failure == "top_p":
        bad["meta_info"].update(top_p_token_ids=[5], top_p_token_offsets=[0, 2, 1])
    elif failure == "text":
        bad["text"] = 42 if incremental else "changed prefix"
    elif failure == "ids":
        bad["output_ids"] = [99]
    wire = WireStream([first] if failure == "eof" else [first, bad])
    sample = Sample(prompt="hi")
    rewards = []

    async def reward(args, sample):
        rewards.append(sample)
        return 1.0

    monkeypatch.setattr(sglang_rollout, "async_rm", reward)

    async def exercise():
        async with install(wire):
            with pytest.raises((ValueError, RuntimeError)):
                await sglang_rollout.generate_and_rm(args, sample, {"max_new_tokens": 3})

    asyncio.run(exercise())
    assert not rewards
    assert sample.status == Sample.Status.ABORTED
    assert sample.tokens == [1, 2, 11]
    assert sample.response == "λ"
    assert sample.rollout_log_probs == [-0.11]
    assert sample.loss_mask == [1]
    assert sample.weight_versions == ["v1"]
    assert wire.closed


@pytest.mark.parametrize("incremental", [False, True])
def test_multiline_sse_null_text_and_empty_terminal(setup_stream, incremental):
    args, state, requests, install = setup_stream
    args.sglang_incremental_streaming_output = incremental
    event = chunk([11], 1, None)
    raw = json.dumps(event).replace(', "meta_info"', ',\ndata: "meta_info"')
    wire = WireStream(
        [
            b": keepalive\r\nevent: message\r\nid: 1\r\ndata: " + raw.encode() + b"\n\n",
            chunk([] if incremental else [11], 1, None, "stop"),
        ]
    )

    async def exercise():
        async with install(wire):
            return await streaming.generate_streaming(args, Sample(prompt="hi"), {"max_new_tokens": 2})

    result = asyncio.run(exercise())
    assert result.response == "<11>"
    assert result.tokens == [1, 2, 11]
    assert result.status == Sample.Status.COMPLETED


def test_cancel_one_request_leaves_other_request_running(setup_stream):
    args, state, requests, install = setup_stream
    release = asyncio.Event()
    first = WireStream([chunk([11], 1, "a")], pause=asyncio.Event())
    second = WireStream([chunk([12], 1, "b")], pause=release, tail=[chunk([12, 13], 2, "bc", "stop")])
    canceled = Sample(prompt="one")
    sibling = Sample(prompt="two")

    async def exercise():
        async with install(first, second):
            task = asyncio.create_task(streaming.generate_streaming(args, canceled, {"max_new_tokens": 2}))
            await asyncio.wait_for(first.observed.wait(), 2)
            other = asyncio.create_task(streaming.generate_streaming(args, sibling, {"max_new_tokens": 2}))
            await asyncio.wait_for(second.observed.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not other.done()
            assert not second.closed
            release.set()
            return await asyncio.wait_for(other, 2)

    assert asyncio.run(exercise()) is sibling
    assert canceled.status == Sample.Status.ABORTED
    assert canceled.response == "a"
    assert sibling.status == Sample.Status.COMPLETED
    assert sibling.response == "bc"
    assert len(requests) == 2
    assert first.closed and second.closed


@pytest.mark.parametrize("incremental", [False, True])
def test_plain_events_append_deltas_and_keep_last_valid_prefix(setup_stream, monkeypatch, incremental):
    args, _, _, install = setup_stream
    args.sglang_incremental_streaming_output = incremental
    previous = Sample(
        prompt="hi", tokens=[1, 2, 10], response="a", response_length=1, rollout_log_probs=[-0.1],
        loss_mask=[0], weight_versions=["base"], status=Sample.Status.ABORTED,
    )
    sizes = []
    append = Sample.append_response_tokens

    def record(self, *args, **kwargs):
        sizes.append(len(kwargs["tokens"]))
        return append(self, *args, **kwargs)

    monkeypatch.setattr(Sample, "append_response_tokens", record)
    events = []
    for i in range(1, 9):
        tokens = [10 + i] if incremental else list(range(11, 11 + i))
        events.append(chunk(tokens, i, "x" * len(tokens), weight_version="new" if i > 1 else None))
    wire = WireStream(events, tail=[httpx.ReadError("disconnected")])

    async def exercise():
        async with install(wire):
            with pytest.raises(httpx.ReadError):
                await streaming.generate_streaming(args, previous, {"max_new_tokens": 12})

    asyncio.run(exercise())
    assert sizes == [1] * len(events)
    assert previous.tokens == [1, 2, *range(10, 19)]
    assert previous.loss_mask == [0] + [1] * 8
    assert previous.response == "a" + "x" * 8
    assert previous.weight_versions == ["base", "new"]
    assert previous.rollout_log_probs == [-i / 100 for i in range(10, 19)]
    assert previous.status == Sample.Status.ABORTED


def test_state_abort_keeps_observed_prefix(setup_stream):
    args, state, requests, install = setup_stream
    state.aborted = True
    wire = WireStream([chunk([11], 1, "a")])

    async def exercise():
        async with install(wire):
            return await streaming.generate_streaming(args, Sample(prompt="hi"), {"max_new_tokens": 2})

    result = asyncio.run(exercise())
    assert result.status == Sample.Status.ABORTED
    assert result.tokens == [1, 2, 11]
    assert result.response == "a"


def test_zero_budget_and_completed_sibling_are_unchanged(setup_stream):
    args, state, requests, install = setup_stream
    completed = Sample(prompt="hi", response="done", reward=1.0, status=Sample.Status.COMPLETED)
    before = copy.deepcopy(completed)
    assert asyncio.run(sglang_rollout.generate_and_rm(args, completed, {"max_new_tokens": 3})) == before
    partial = Sample(
        tokens=[1, 2, 11], response="a", response_length=1, rollout_log_probs=[-0.11], status=Sample.Status.ABORTED
    )
    assert (
        asyncio.run(streaming.generate_streaming(args, partial, {"max_new_tokens": 1})).status
        == Sample.Status.TRUNCATED
    )
    assert not requests


@pytest.mark.parametrize("use_stream", [False, True])
def test_image_abort_cannot_silently_drop_generated_prefix(setup_stream, monkeypatch, use_stream):
    args, state, requests, install = setup_stream
    if not use_stream:
        args.custom_generate_function_path = None
    monkeypatch.setattr(sglang_rollout, "encode_image_for_rollout_engine", lambda image: "encoded")
    aborted = chunk([11], 1, "partial", "abort")

    async def post(url, payload, **kwargs):
        requests.append(payload)
        return aborted

    monkeypatch.setattr(sglang_rollout, "post", post)
    sample = Sample(prompt="<image> question", multimodal_inputs={"images": ["fixture"]})
    params = {"max_new_tokens": 3}

    async def exercise():
        async with install(WireStream([aborted])):
            await sglang_rollout.generate_and_rm(args, sample, params)
            assert sample.status == Sample.Status.ABORTED
            before = copy.deepcopy(sample)
            with pytest.raises(RuntimeError, match="multimodal token-prefix"):
                await sglang_rollout.generate_and_rm(args, sample, params)
            assert sample == before
            generate = streaming.generate_streaming if use_stream else sglang_rollout.generate
            exhausted = await generate(args, sample, {"max_new_tokens": 1})
            assert exhausted.status == Sample.Status.TRUNCATED

    asyncio.run(exercise())
    assert len(requests) == 1
    assert requests[0]["text"] == sample.prompt
    assert requests[0]["image_data"] == ["encoded"]
    assert sample.tokens == [1, 2, 11]
    assert sample.loss_mask == [1]
    assert params == {"max_new_tokens": 3}


@pytest.mark.parametrize("generate", [sglang_rollout.generate, streaming.generate_streaming])
def test_invalid_prefix_is_rejected_before_request(setup_stream, generate):
    args, state, requests, install = setup_stream
    sample = Sample(prompt="question", response="partial", response_length=1, status=Sample.Status.ABORTED)
    with pytest.raises(ValueError, match="retained response token IDs"):
        asyncio.run(generate(args, sample, {"max_new_tokens": 2}))
    with pytest.raises(ValueError, match="max_new_tokens"):
        asyncio.run(generate(args, sample, {"max_new_tokens": 0}))
    assert not requests


def test_generator_declares_upstream_request_abort_contract():
    assert streaming.generate_streaming.abort_mode == "request"


@pytest.mark.parametrize("incremental", [False, True])
def test_resume_without_prior_top_p_metadata(setup_stream, incremental):
    args, state, requests, install = setup_stream
    args.sglang_incremental_streaming_output = incremental
    wire = WireStream([chunk([12], 1, "b", "stop", top_p_token_ids=[112], top_p_token_offsets=[0, 1])])
    sample = Sample(
        tokens=[1, 2, 11], response="a", response_length=1, rollout_log_probs=[-0.11], status=Sample.Status.ABORTED
    )

    async def exercise():
        async with install(wire):
            return await streaming.generate_streaming(args, sample, {"max_new_tokens": 2})

    result = asyncio.run(exercise())
    assert result.response == "ab"
    assert result.rollout_top_p_token_ids.tolist() == [112]
    assert result.rollout_top_p_token_offsets.tolist() == [0, 0, 1]


def test_transport_error_preserves_prefix(setup_stream):
    args, state, requests, install = setup_stream
    wire = WireStream([chunk([11], 1, "a")], tail=[httpx.ReadError("disconnected")])
    sample = Sample(prompt="hi")

    async def exercise():
        async with install(wire):
            with pytest.raises(httpx.ReadError, match="disconnected"):
                await streaming.generate_streaming(args, sample, {"max_new_tokens": 2})

    asyncio.run(exercise())
    assert sample.status == Sample.Status.ABORTED
    assert sample.response == "a"
    assert sample.tokens == [1, 2, 11]
    assert wire.closed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
