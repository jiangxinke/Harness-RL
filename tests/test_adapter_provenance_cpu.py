from __future__ import annotations

import asyncio
import copy
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from slime.agent.adapters import common
from slime.agent.adapters.openai import OpenAIAdapter
from slime.agent.trajectory import TrajectoryManager, TurnRecord
from slime.utils.types import Sample


_ABSENT = object()
_USER = {"role": "user", "content": "question"}


def _response(ids, version=_ABSENT, finish="stop"):
    meta = {
        "output_token_logprobs": [[-0.1 * (i + 1), token] for i, token in enumerate(ids)],
        "finish_reason": {"type": finish},
    }
    if version is not _ABSENT:
        meta["weight_version"] = version
    return {"meta_info": meta}


class _Tokenizer:
    def __init__(self, prompts):
        self.prompts = iter(prompts)

    def apply_chat_template(self, messages, **kwargs):
        return list(next(self.prompts))

    def decode(self, ids, **kwargs):
        return "answer " + " ".join(map(str, ids))


@asynccontextmanager
async def _adapter(prompts, responses, *, annotator=None, signal_terminal_sessions=False):
    requests = []
    turns = []
    queue = iter(responses)

    async def generate(request):
        payload = await request.json()
        requests.append(payload)
        response = next(queue)
        response = await response(payload) if callable(response) else copy.deepcopy(response)
        response["meta_info"].setdefault("id", payload["rid"])
        return web.json_response(response)

    app = web.Application()
    app.router.add_post("/generate", generate)
    async with TestServer(app) as upstream:
        adapter = OpenAIAdapter(
            tokenizer=_Tokenizer(prompts),
            sglang_url=str(upstream.make_url("")),
            turn_annotator=annotator,
            signal_terminal_sessions=signal_terminal_sessions,
            debug_callback=lambda *args: turns.append(args[-1]),
        )
        adapter.open_session("sid")
        async with TestClient(TestServer(adapter.app)) as client:
            yield adapter, client, requests, turns


async def _post(client, messages, *, status=200):
    response = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sid"},
        json={"messages": messages, "max_tokens": 16},
    )
    assert response.status == status, await response.text()
    if status == 200:
        return (await response.json())["choices"][0]["message"]
    return None


async def _finish(adapter):
    return await adapter.finish_session(
        "sid",
        base_sample=Sample(index=4, prompt="question", weight_versions=["unrelated-base-version"]),
        reward=1.0,
        extra_metadata={"model_version": "/checkpoint/not-a-served-version"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["write_headers", "write_eof", None])
async def test_response_flush_precedes_trajectory_recording(monkeypatch, stream, failure):
    generate = AsyncMock(return_value=TurnRecord([10], [20], "stop", [-0.1]))
    monkeypatch.setattr(common, "call_sglang_generate", generate)
    adapter = OpenAIAdapter(tokenizer=_Tokenizer([[10]]), sglang_url="http://unused.invalid")
    adapter.open_session("sid")
    writer = Mock(write_headers=AsyncMock(), write=AsyncMock(), write_eof=AsyncMock(), length=None)
    if failure:
        getattr(writer, failure).side_effect = ConnectionResetError("disconnected")

    def request():
        body = json.dumps({"messages": [_USER], "stream": stream}).encode()
        return make_mocked_request(
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sid", "Content-Type": "application/json"},
            payload=Mock(readany=AsyncMock(side_effect=[body, b""])),
            writer=writer,
        )

    response = await adapter._run_turn(request())
    if failure:
        assert response.status == 499
        assert not adapter.manager.has_session("sid")
        assert (await adapter._run_turn(request())).status == 503
        with pytest.raises(RuntimeError, match="interrupted"):
            await _finish(adapter)
    else:
        assert response.status == 200
        writer.write_headers.assert_awaited_once()
        writer.write_eof.assert_awaited_once()
        [sample] = await _finish(adapter)
        assert sample.rollout_log_probs == [-0.1]
    generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_native_calls_keep_zero_repeated_versions_and_annotations():
    def annotate(**kwargs):
        return {"capability_labels": ["answer"] * len(kwargs["output_ids"])}

    responses = [_response([20, 21], 0), _response([30], 0), _response([40, 41], "9", "length")]
    prompts = [[10], [10, 20, 21, 90], [10, 20, 21, 90, 30, 91]]
    async with _adapter(prompts, responses, annotator=annotate) as (adapter, client, requests, turns):
        messages = [_USER]
        for i in range(3):
            reply = await _post(client, messages)
            messages = [*messages, reply, {"role": "user", "content": f"next {i}"}]
        [sample] = await _finish(adapter)
        rids = [request["rid"] for request in requests]
        assert len(set(rids)) == 3
        assert [turn.weight_versions for turn in turns] == [[0], [0], ["9"]]
        assert sample.weight_versions == [0, 0, "9"]
        assert sample.loss_mask == [1, 1, 0, 1, 0, 1, 1]
        assert sample.rollout_log_probs == [-0.1, -0.2, 0.0, -0.1, 0.0, -0.1, -0.2]
        assert sample.train_metadata == {
            "generation_call_id": [rids[0], rids[0], None, rids[1], None, rids[2], rids[2]],
            "weight_version": [0, 0, None, 0, None, "9", "9"],
            "generation_finish_reason": ["stop", "stop", None, "stop", None, "length", "length"],
            "capability_labels": ["answer", "answer", None, "answer", None, "answer", "answer"],
        }
        assert sample.status is Sample.Status.TRUNCATED
        assert sample.reward == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [_ABSENT, None])
async def test_missing_native_version_never_inherits_checkpoint_or_base_version(version):
    async with _adapter([[10]], [_response([20], version)]) as (adapter, client, requests, turns):
        await _post(client, [_USER])
        [sample] = await _finish(adapter)
        assert turns[0].weight_versions == []
        assert sample.weight_versions == []
        assert sample.train_metadata["weight_version"] == [None]
        assert sample.train_metadata["generation_call_id"] == [requests[0]["rid"]]


@pytest.mark.asyncio
async def test_mixed_known_and_unknown_calls_keep_exact_version_intervals():
    async with _adapter([[10], [10, 20, 90]], [_response([20], 0), _response([30])]) as ctx:
        adapter, client, requests, _ = ctx
        reply = await _post(client, [_USER])
        await _post(client, [_USER, reply, {"role": "user", "content": "next"}])
        [sample] = await _finish(adapter)
        assert sample.weight_versions == [0]
        assert sample.train_metadata["weight_version"] == [0, None, None]
        assert sample.train_metadata["generation_call_id"] == [requests[0]["rid"], None, requests[1]["rid"]]
        assert sample.loss_mask == [1, 0, 1]


@pytest.mark.asyncio
async def test_realign_clears_old_call_evidence_with_masked_tokens():
    async with _adapter([[10], [10, 20, 99]], [_response([20, 21], 0), _response([30], "1")]) as ctx:
        adapter, client, requests, _ = ctx
        reply = await _post(client, [_USER])
        await _post(client, [_USER, reply])
        [sample] = await _finish(adapter)
        assert sample.tokens == [10, 20, 99, 30]
        assert sample.loss_mask == [0, 0, 1]
        assert sample.weight_versions == ["1"]
        assert sample.train_metadata["generation_call_id"] == [None, None, requests[1]["rid"]]
        assert sample.train_metadata["weight_version"] == [None, None, "1"]
        assert sample.train_metadata["generation_finish_reason"] == [None, None, "stop"]


@pytest.mark.asyncio
async def test_fork_keeps_only_each_samples_own_generation_evidence():
    async with _adapter([[10], [11, 20, 90]], [_response([20], 0), _response([30], "1")]) as ctx:
        adapter, client, requests, _ = ctx
        reply = await _post(client, [_USER])
        await _post(client, [_USER, reply, {"role": "user", "content": "next"}])
        samples = await _finish(adapter)
        assert [sample.weight_versions for sample in samples] == [[0], ["1"]]
        assert [sample.train_metadata["generation_call_id"] for sample in samples] == [
            [requests[0]["rid"]],
            [requests[1]["rid"]],
        ]


@pytest.mark.asyncio
async def test_shared_branch_masks_previously_trained_call_provenance():
    prompts = [[10], [10, 20, 90], [10, 20, 91]]
    async with _adapter(prompts, [_response([20], 0), _response([30], "1"), _response([40], "2")]) as ctx:
        adapter, client, requests, _ = ctx
        reply = await _post(client, [_USER])
        for branch in ("a", "b"):
            await _post(client, [_USER, reply, {"role": "user", "content": branch}])
        first, second = await _finish(adapter)
        assert first.weight_versions == [0, "1"]
        assert second.loss_mask == [0, 0, 1]
        assert second.weight_versions == ["2"]
        assert second.train_metadata["generation_call_id"] == [None, None, requests[2]["rid"]]


@pytest.mark.asyncio
async def test_clipping_omits_versions_without_retained_training_tokens():
    async with _adapter([[10], [10, 20, 90]], [_response([20], 0), _response([30], "1")]) as ctx:
        adapter, client, requests, _ = ctx
        reply = await _post(client, [_USER])
        await _post(client, [_USER, reply, {"role": "user", "content": "next"}])
        adapter.store["sid"].max_context_tokens = 3
        [sample] = await _finish(adapter)
        assert sample.tokens == [10, 20, 90]
        assert sample.loss_mask == [1, 0]
        assert sample.weight_versions == [0]
        assert sample.train_metadata["generation_call_id"] == [requests[0]["rid"], None]


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [_ABSENT, None, {}, {"type": None}, {"type": "abort"}, {"type": "other"}, "stop"])
@pytest.mark.parametrize("signal,first,late", [(False, 500, 503), (True, 410, 410)])
async def test_incomplete_native_turn_closes_whole_episode_without_replay(finish, signal, first, late):
    incomplete = _response([30], "1")
    if finish is _ABSENT:
        incomplete["meta_info"].pop("finish_reason")
    else:
        incomplete["meta_info"]["finish_reason"] = finish
    async with _adapter([[10], [10, 20, 90]], [_response([20], 0), incomplete], signal_terminal_sessions=signal) as ctx:
        adapter, client, requests, _ = ctx
        reply = await _post(client, [_USER])
        messages = [_USER, reply, {"role": "tool", "tool_call_id": "done", "content": "side effect done"}]
        await _post(client, messages, status=first)
        with pytest.raises(RuntimeError, match="interrupted"):
            await _finish(adapter)
        assert not adapter.manager.has_session("sid")
        await _post(client, messages, status=late)
        assert len(requests) == 2


@pytest.mark.asyncio
async def test_terminal_signal_preserves_http_validation_and_turn_cap():
    async with _adapter([[10]], [_response([20])], signal_terminal_sessions=True) as ctx:
        adapter, client, requests, _ = ctx
        adapter.max_turns_per_sid = 0
        await _post(client, [_USER], status=429)
        assert "sid" not in adapter.closed
        adapter.max_turns_per_sid = None
        await _post(client, [_USER])
        assert len(requests) == 1
        await _post(client, "invalid", status=400)
        await _post(client, [_USER], status=410)
        assert len(requests) == 1
        with pytest.raises(RuntimeError, match="interrupted"):
            await _finish(adapter)


@pytest.mark.asyncio
async def test_cancelled_native_call_cannot_export_prior_successful_prefix():
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocked(payload):
        started.set()
        await release.wait()
        return _response([30], "1")

    async with _adapter([[10], [10, 20, 90]], [_response([20], 0), blocked]) as ctx:
        adapter, client, requests, _ = ctx
        reply = await _post(client, [_USER])
        pending = asyncio.create_task(
            client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sid"},
                json={"messages": [_USER, reply, {"role": "user", "content": "next"}]},
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            await adapter.shutdown_session("sid", wait_timeout=0.01)
            with pytest.raises(RuntimeError, match="interrupted"):
                await _finish(adapter)
            assert not adapter.manager.has_session("sid")
            await _post(client, [_USER], status=503)
            assert len(requests) == 2
        finally:
            release.set()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_local_context_exhaustion_does_not_invent_a_served_call_or_version():
    async with _adapter([[10], [10, 20]], [_response([20], 0)]) as (adapter, client, requests, turns):
        reply = await _post(client, [_USER])
        adapter.store["sid"].max_context_tokens = 2
        await _post(client, [_USER, reply])
        [sample] = await _finish(adapter)
        assert len(requests) == 1
        assert [turn.weight_versions for turn in turns] == [[0], []]
        assert sample.weight_versions == [0]
        assert sample.train_metadata["generation_finish_reason"] == ["stop"]
        assert sample.status is Sample.Status.TRUNCATED


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["generation_call_id", "weight_version", "generation_finish_reason"])
async def test_annotator_cannot_overwrite_native_provenance(key):
    async with _adapter([[10]], [_response([20], 0)], annotator=lambda **kwargs: {key: ["fabricated"]}) as ctx:
        adapter, client, _, _ = ctx
        await _post(client, [_USER], status=500)
        with pytest.raises(RuntimeError, match="interrupted"):
            await _finish(adapter)


def test_response_id_must_match_the_actual_request():
    response = _response([20], 0)
    response["meta_info"]["id"] = "different-call"
    with pytest.raises(RuntimeError, match="id"):
        common._turn_from_sglang_response([10], response, rid="actual-call")


@pytest.mark.parametrize("logprob", [True, None, "0", float("inf"), float("nan")])
def test_adapter_rejects_invalid_rollout_probabilities(logprob):
    response = _response([20], 0)
    response["meta_info"]["output_token_logprobs"][0][0] = logprob
    with pytest.raises(RuntimeError, match="invalid log probability"):
        common._turn_from_sglang_response([10], response)


@pytest.mark.parametrize("ids", [[21], [20, 21], [True]])
def test_adapter_checks_independent_token_ids(ids):
    with pytest.raises(RuntimeError):
        common._turn_from_sglang_response([10], _response([20], 0) | {"output_ids": ids})


def test_adapter_never_exports_an_aborted_turn():
    with pytest.raises(RuntimeError, match="finish_reason"):
        common._turn_from_sglang_response([10], _response([20], 0, finish="abort"))


@pytest.mark.parametrize("version", [True, [], {}, "", 1.5])
def test_native_version_must_be_an_explicit_scalar_identifier(version):
    with pytest.raises(RuntimeError, match="weight_version"):
        common._turn_from_sglang_response([10], _response([20], version), rid="actual-call")


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["stop", "tool_calls", "abort", "unrecognized", ""])
async def test_legacy_turn_double_requires_explicit_known_finish_without_fabricated_versions(monkeypatch, finish):
    async def generate(prompt_ids, session, body, **kwargs):
        return TurnRecord(prompt_ids, [20], finish, [-0.1])

    monkeypatch.setattr(common, "call_sglang_generate", generate)
    async with _adapter([[10]], []) as (adapter, client, requests, _):
        if finish in ("stop", "tool_calls"):
            await _post(client, [_USER])
            [sample] = await _finish(adapter)
            assert sample.status is Sample.Status.COMPLETED
            assert sample.weight_versions == []
            assert sample.train_metadata is None
        else:
            await _post(client, [_USER], status=500)
            with pytest.raises(RuntimeError, match="interrupted"):
                await _finish(adapter)
        assert requests == []


@pytest.mark.parametrize("finish", ["abort", "other", "", None])
def test_manager_rejects_nonterminal_records_and_drops_prior_prefix(finish):
    manager = TrajectoryManager()
    manager.record_turn("sid", turn=TurnRecord([10], [20], "stop"), prompt_messages=[_USER], response_message=None)
    with pytest.raises(ValueError, match="finish_reason"):
        manager.record_turn(
            "sid", turn=TurnRecord([10, 20], [30], finish), prompt_messages=[_USER], response_message=None
        )
    assert manager.get_trajectory("sid", base_sample=Sample(index=4)) == []


@pytest.mark.asyncio
async def test_cancelled_finish_keeps_the_upstream_abort_owned_until_drop(monkeypatch):
    started, aborting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    events = []

    async def generate(*args, **kwargs):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            events.append("abort")
            aborting.set()
            await release.wait()
            events.append("released")
            raise

    monkeypatch.setattr(common, "call_sglang_generate", generate)
    adapter = OpenAIAdapter(tokenizer=_Tokenizer([[10]]), sglang_url="http://unused.invalid",
                            signal_terminal_sessions=True)
    adapter.open_session("sid")
    request = Mock(headers={"Authorization": "Bearer sid"}, json=AsyncMock(return_value={"messages": [_USER]}))
    turn = asyncio.create_task(adapter._run_turn(request))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        finish = asyncio.create_task(_finish(adapter))
        await asyncio.sleep(0)
        assert "sid" in adapter.closed
        finish.cancel("episode cancelled")
        with pytest.raises(asyncio.CancelledError, match="episode cancelled"):
            await finish
        await asyncio.wait_for(aborting.wait(), timeout=2)
        drop = asyncio.create_task(adapter.drop_session("sid", wait_timeout=0))
        await asyncio.sleep(0)
        assert not drop.done() and "sid" in adapter.store
        assert (await adapter._run_turn(request)).status == 410
        release.set()
        await asyncio.wait_for(drop, timeout=2)
        assert events == ["abort", "released"]
        assert turn.cancelled() and "sid" not in adapter.inflight and "sid" not in adapter.store
        assert not adapter.manager.has_session("sid")
    finally:
        release.set()
        if not turn.done():
            turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
