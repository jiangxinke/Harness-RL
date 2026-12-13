"""Unit tests for the agent HTTP adapters (Anthropic + OpenAI) and parsing.

Every test drives a REAL adapter over a real aiohttp loopback
(``TestServer``/``TestClient``) and a real ``/generate`` upstream
(:class:`tests.test_agent._fakes.FakeSGLangServer`) -- so the whole
translate -> sglang -> parse -> record_turn -> finish_session path runs
unmocked; only the model server and tokenizer are faked. Covers both wire
protocols plus the standalone parsing helpers in ``slime.agent.parsing``.

Replaces the pre-refactor ``tests/test_agent_adapters.py`` (which imported now-
removed symbols and a dropped ``/v1/responses`` endpoint).
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slime.agent.adapters import anthropic, openai  # noqa: E402
from slime.agent.adapters.common import (  # noqa: E402
    Session,
    _sampling_params,
    _turn_from_sglang_response,
    call_sglang_generate,
)
from slime.agent.parsing import parse_model_output, parse_xml_tool_uses  # noqa: E402
from slime.utils.types import Sample  # noqa: E402
from tests.test_agent._fakes import FakeSGLangServer, FakeTokenizer  # noqa: E402

NUM_GPUS = 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class _Headers:
    def __init__(self, headers: dict[str, str]) -> None:
        self.headers = headers


def _parse_sse(raw: str) -> list[tuple[str, object]]:
    """Parse an SSE byte-stream body into ``(event_name, payload)`` pairs;
    ``payload`` is the decoded JSON, or the literal ``"[DONE]"``."""
    events: list[tuple[str, object]] = []
    event_name = "message"
    data_lines: list[str] = []

    def flush() -> None:
        nonlocal event_name, data_lines
        if data_lines:
            data = "\n".join(data_lines)
            events.append((event_name, data if data == "[DONE]" else json.loads(data)))
        event_name = "message"
        data_lines = []

    for line in raw.splitlines():
        if not line:
            flush()
        elif line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").strip())
    flush()
    return events


async def _drain(adapter, sid) -> list[Sample]:
    return await adapter.finish_session(sid, base_sample=Sample(index=0, prompt=""), reward=1.0)


# ===========================================================================
# §1 session-id resolution
# ===========================================================================


def test_anthropic_session_id_prefers_bearer_then_api_key():
    assert anthropic._request_session_id(_Headers({"X-Api-Key": "key"})) == "key"
    assert anthropic._request_session_id(_Headers({"Authorization": "Bearer bsid", "X-Api-Key": "key"})) == "bsid"
    assert anthropic._request_session_id(_Headers({})) == "default"


def test_openai_session_id_prefers_bearer_then_body():
    req = _Headers({})
    assert openai._request_session_id(req, {"metadata": {"session_id": "meta"}, "user": "u"}) == "meta"
    assert openai._request_session_id(req, {"user": "u"}) == "u"
    assert openai._request_session_id(_Headers({"Authorization": "Bearer bsid"}), {"user": "u"}) == "bsid"
    assert openai._request_session_id(req, {}) == "default"


@pytest.mark.parametrize("defaults", [{"seed": 42}, {"sampling_seed": 42}, {"seed": 42, "sampling_seed": 42}])
@pytest.mark.parametrize("body", [{}, {"seed": 17}])
def test_sampling_defaults_normalize_seed_without_mutation_and_body_takes_priority(defaults, body):
    original_defaults, original_body = dict(defaults), dict(body)
    session = Session(sampling_defaults=defaults)
    params = _sampling_params(session, body, max_token_keys=(), stop_keys=())
    assert params["sampling_seed"] == body.get("seed", 42)
    assert "seed" not in params
    assert session.sampling_defaults == original_defaults
    assert defaults == original_defaults and body == original_body


def test_sampling_defaults_reject_conflicting_seed_spellings_locally():
    defaults = {"seed": 42, "sampling_seed": 43}
    with pytest.raises(ValueError, match="seed and sampling_seed conflict"):
        _sampling_params(Session(sampling_defaults=defaults), {}, max_token_keys=(), stop_keys=())
    assert defaults == {"seed": 42, "sampling_seed": 43}


@pytest.mark.parametrize("defaults,body,expected", [
    ({"seed": None}, {}, None),
    ({"sampling_seed": None}, {}, None),
    ({"seed": None, "sampling_seed": None}, {"seed": None}, None),
    ({"seed": None, "sampling_seed": 42}, {"seed": None}, 42),
    ({"seed": 42, "sampling_seed": None}, {"seed": None}, 42),
    ({"seed": 42, "sampling_seed": 42}, {"seed": None}, 42),
    ({}, {"seed": None}, None),
    ({"seed": None, "sampling_seed": None}, {"seed": 17}, 17),
])
def test_null_seeds_are_unspecified_without_mutating_defaults_or_body(defaults, body, expected):
    original_defaults, original_body = dict(defaults), dict(body)
    params = _sampling_params(Session(sampling_defaults=defaults), body, max_token_keys=(), stop_keys=())
    assert "seed" not in params
    if expected is None:
        assert "sampling_seed" not in params
    else:
        assert params["sampling_seed"] == expected
    assert defaults == original_defaults and body == original_body


# ===========================================================================
# §2 translation (wire -> chat-template messages)
# ===========================================================================


def test_anthropic_translation_keeps_tool_results_thinking_and_tools():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan"},
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "name": "lookup", "input": {"q": "slime"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "result"}]},
    ]
    translated = anthropic._translate_messages(messages, system="sys")
    assert translated == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "ok",
            "reasoning_content": "plan",
            "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": {"q": "slime"}}}],
        },
        {"role": "tool", "content": "result"},
    ]
    tools = anthropic._tools_to_chat_tools([{"name": "lookup", "description": "search", "input_schema": {"type": "object"}}])
    assert tools == [{"type": "function", "function": {"name": "lookup", "description": "search", "parameters": {"type": "object"}}}]


def test_openai_translation_developer_to_system_and_tool_calls_to_dict():
    translated = openai._translate_messages(
        [
            {"role": "developer", "content": "rules"},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "slime"}'}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "found"},
        ]
    )
    assert translated == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "hello"},
        # wire-only id dropped; arguments coerced JSON-string -> dict.
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": {"q": "slime"}}}],
        },
        # tool_call_id dropped.
        {"role": "tool", "content": "found"},
    ]


def test_openai_reply_preserves_all_parallel_tool_calls_for_wire_and_replay():
    parsed = parse_model_output(
        ("<tool_call><function=lookup><parameter=q>slime</parameter></function></tool_call><tool_call><function=fetch><parameter=url>docs</parameter></function></tool_call>"),
        tools_schema=[
            {"function": {"name": "lookup"}},
            {"function": {"name": "fetch"}},
        ],
        tool_parser_name=None,
        reasoning_parser_name=None,
    )

    wire, manager, finish = openai._build_reply_parts(parsed, "stop")

    assert finish == "tool_calls"
    assert [call["function"]["name"] for call in wire["tool_calls"]] == ["lookup", "fetch"]
    assert [call["function"]["name"] for call in manager["tool_calls"]] == ["lookup", "fetch"]
    assert all(call["id"].startswith("call_") for call in wire["tool_calls"])
    assert all(isinstance(call["function"]["arguments"], str) for call in wire["tool_calls"])
    assert [call["function"]["arguments"] for call in manager["tool_calls"]] == [
        {"q": "slime"},
        {"url": "docs"},
    ]

    # What an OpenAI client sends back on the next turn normalizes to exactly
    # the manager history node, including both calls (wire ids are irrelevant).
    assert openai._translate_messages([wire]) == [manager]


def test_sglang_response_requires_exact_token_logprob_payload():
    with pytest.raises(RuntimeError, match="missing output_token_logprobs"):
        _turn_from_sglang_response([1, 2], {"meta_info": {"finish_reason": {"type": "stop"}}})

    with pytest.raises(RuntimeError, match="must contain logprob and token id"):
        _turn_from_sglang_response([1, 2], {"meta_info": {"output_token_logprobs": [[-0.2]]}})

    with pytest.raises(RuntimeError, match="invalid token id"):
        _turn_from_sglang_response([1, 2], {"meta_info": {"output_token_logprobs": [[-0.2, "3"]]}})


def test_sglang_response_preserves_exact_tokens_logprobs_and_finish_reason():
    turn = _turn_from_sglang_response(
        [1, 2],
        {
            "meta_info": {
                "output_token_logprobs": [[-0.2, 101], [-0.3, 102, "optional text"]],
                "finish_reason": {"type": "length"},
            }
        },
    )

    assert turn.prompt_ids == [1, 2]
    assert turn.output_ids == [101, 102]
    assert turn.output_log_probs == [-0.2, -0.3]
    assert turn.finish_reason == "length"


@pytest.mark.parametrize("reference_ids", [[101, 102, 103], [102]])
def test_sglang_response_rejects_missing_or_extra_logprob_tokens(reference_ids):
    with pytest.raises(RuntimeError, match="output token/logprob count mismatch"):
        _turn_from_sglang_response(
            [1, 2],
            {
                "output_ids": reference_ids,
                "meta_info": {"output_token_logprobs": [[-0.1, 102], [-0.2, 103]]},
            },
        )


def test_sglang_response_rejects_same_length_token_stream_substitution():
    with pytest.raises(RuntimeError, match="id mismatch at output position 1"):
        _turn_from_sglang_response(
            [1, 2],
            {
                "output_ids": [101, 102],
                "meta_info": {"output_token_logprobs": [[-0.1, 101], [-0.2, 999]]},
            },
        )


@pytest.mark.parametrize("reference_ids", [None, "101", [True], [101.0]])
def test_sglang_response_rejects_malformed_independent_token_ids(reference_ids):
    with pytest.raises(RuntimeError, match="output_ids"):
        _turn_from_sglang_response(
            [1, 2],
            {"output_ids": reference_ids, "meta_info": {"output_token_logprobs": [[-0.1, 101]]}},
        )


@pytest.mark.parametrize("completion_tokens", [None, True, -1, 1.0, "1", 0, 2])
def test_sglang_response_rejects_invalid_or_inconsistent_completion_count(completion_tokens):
    with pytest.raises(RuntimeError, match="completion.token"):
        _turn_from_sglang_response(
            [1, 2],
            {"meta_info": {"completion_tokens": completion_tokens, "output_token_logprobs": [[-0.1, 101]]}},
        )


@pytest.mark.parametrize("include_ids,include_count", [(False, False), (False, True), (True, False), (True, True)])
def test_sglang_response_keeps_legacy_optional_field_compatibility(include_ids, include_count):
    # Independent IDs/counts remain optional; a completed native request must
    # still report its terminal state before its tokens can train the actor.
    data = {"meta_info": {"output_token_logprobs": [[-0.1, 101], [-0.2, 102]], "finish_reason": {"type": "stop"}}}
    if include_ids:
        data["output_ids"] = [101, 102]
    if include_count:
        data["meta_info"]["completion_tokens"] = 2
    turn = _turn_from_sglang_response([1, 2], data)
    assert turn.output_ids == [101, 102]
    assert turn.output_log_probs == [-0.1, -0.2]


@pytest.mark.parametrize("finish", [{"type": "stop", "matched": 202}, {"type": "stop", "matched": "<STOP>"}, {"type": "length"}])
def test_sglang_response_preserves_eos_and_stop_ids_without_retokenizing_text(finish):
    turn = _turn_from_sglang_response(
        [1, 2],
        {
            "text": "visible answer without the terminal marker",
            "output_ids": [201, 202],
            "meta_info": {
                "completion_tokens": 2,
                "output_token_logprobs": [[-0.3, 201], [-0.2, 202]],
                "finish_reason": finish,
            },
        },
    )
    assert turn.output_ids == [201, 202]
    assert turn.output_log_probs == [-0.3, -0.2]
    assert turn.finish_reason == finish["type"]


def test_sglang_response_accepts_consistent_empty_output():
    turn = _turn_from_sglang_response(
        [1, 2],
        {"output_ids": [], "meta_info": {"completion_tokens": 0, "output_token_logprobs": [], "finish_reason": {"type": "stop"}}},
    )
    assert turn.output_ids == [] and turn.output_log_probs == []


# ===========================================================================
# §3 non-stream JSON + token capture (real HTTP, real /generate)
# ===========================================================================


def test_openai_rejects_inconsistent_upstream_ids_before_recording_a_trajectory():
    class MissingPrefixServer(FakeSGLangServer):
        async def _handle(self, request):
            response = await super()._handle(request)
            data = json.loads(response.body)
            data["meta_info"]["output_token_logprobs"] = data["meta_info"]["output_token_logprobs"][1:]
            return web.json_response(data)

    async def run_case():
        async with MissingPrefixServer([[(-0.1, 101), (-0.2, 102)]]) as sglang:
            adapter = openai.OpenAIAdapter(tokenizer=FakeTokenizer(), sglang_url=sglang.url)
            adapter.open_session("sid-corrupt")
            async with TestClient(TestServer(adapter.app)) as client:
                response = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sid-corrupt"},
                    json={"model": "m", "messages": [{"role": "user", "content": "public synthetic input"}]},
                )
                assert response.status == 500
            with pytest.raises(RuntimeError, match="interrupted"):
                await _drain(adapter, "sid-corrupt")

    asyncio.run(run_case())


def test_anthropic_messages_nonstream_records_token_segments():
    async def run_case():
        async with FakeSGLangServer([[(-0.1, 101), (-0.2, 102)]]) as sglang:
            tok = FakeTokenizer(outputs={(101, 102): "done now"})
            adapter = anthropic.AnthropicAdapter(tokenizer=tok, sglang_url=sglang.url)
            adapter.open_session("sid-a")
            client = TestClient(TestServer(adapter.app))
            await client.start_server()
            try:
                resp = await client.post(
                    "/v1/messages",
                    headers={"Authorization": "Bearer sid-a"},
                    json={"model": "m", "max_tokens": 7, "messages": [{"role": "user", "content": "hi"}]},
                )
                data = await resp.json()
            finally:
                await client.close()
            samples = await _drain(adapter, "sid-a")

        assert resp.status == 200
        assert data["type"] == "message" and data["stop_reason"] == "end_turn"
        assert data["content"] == [{"type": "text", "text": "done now"}]
        # adapter posted the rendered prompt ids and capped max_new_tokens at max_tokens.
        assert sglang.requests[0]["sampling_params"]["max_new_tokens"] == 7
        assert sglang.routing_keys == ["sid-a"]
        # one trained turn: the two response ids carry loss=1 + real logprobs.
        assert len(samples) == 1
        s = samples[0]
        assert s.tokens[-2:] == [101, 102]
        assert s.loss_mask[-2:] == [1, 1]
        assert s.rollout_log_probs[-2:] == [-0.1, -0.2]
        assert s.response == "done now"

    asyncio.run(run_case())


def test_openai_chat_completions_nonstream_records_token_segments():
    async def run_case():
        async with FakeSGLangServer([[(-0.3, 201)]]) as sglang:
            tok = FakeTokenizer(outputs={(201,): "hello"})
            adapter = openai.OpenAIAdapter(tokenizer=tok, sglang_url=sglang.url)
            adapter.open_session("sid-o")
            client = TestClient(TestServer(adapter.app))
            await client.start_server()
            try:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sid-o"},
                    json={"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "hi?"}]},
                )
                data = await resp.json()
            finally:
                await client.close()
            samples = await _drain(adapter, "sid-o")

        assert resp.status == 200
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"] == {"role": "assistant", "content": "hello"}
        assert data["choices"][0]["finish_reason"] == "stop"
        assert sglang.requests[0]["sampling_params"]["max_new_tokens"] == 4
        assert len(samples) == 1 and samples[0].tokens[-1] == 201 and samples[0].loss_mask[-1] == 1

    asyncio.run(run_case())


def test_openai_lora_thinking_and_sampling_overrides_reach_generation():
    class Tokenizer(FakeTokenizer):
        def apply_chat_template(self, *args, enable_thinking=True, **kwargs):
            assert enable_thinking is False
            return super().apply_chat_template(*args, **kwargs)

    async def run_case():
        async with FakeSGLangServer([[(-0.3, 201)]]) as sglang:
            adapter = openai.OpenAIAdapter(
                tokenizer=Tokenizer(outputs={(201,): "hello"}),
                sglang_url=sglang.url,
                generation_kwargs={"lora_path": "central-adapter"},
            )
            adapter.open_session("sid-lora")
            async with TestClient(TestServer(adapter.app)) as client:
                response = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sid-lora"},
                    json={"model": "m", "max_tokens": 4, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 17,
                          "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert response.status == 200
            samples = await _drain(adapter, "sid-lora")
            assert sglang.requests[0]["lora_path"] == "central-adapter"
            params = sglang.requests[0]["sampling_params"]
            assert {key: params[key] for key in ("temperature", "top_p", "top_k", "min_p", "sampling_seed")} == {
                "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "sampling_seed": 17}
            assert samples[0].tokens[-1] == 201

    asyncio.run(run_case())


def test_r3_collects_routes_for_the_exact_prompt_and_generated_tokens():
    class ExpertServer(FakeSGLangServer):
        async def _handle(self, request):
            payload = await request.json()
            assert payload["return_routed_experts"] is True
            routes = [[0, 1]] * len(payload["input_ids"]) + [[1, 0]]
            return web.json_response({"meta_info": {
                "output_token_logprobs": [[-0.1, 201], [-0.2, 202]],
                "finish_reason": {"type": "stop"},
                "routed_experts": routes,
            }})

    async def run_case():
        async with ExpertServer([]) as server:
            adapter = openai.OpenAIAdapter(
                tokenizer=FakeTokenizer(outputs={(201, 202): "hello"}),
                sglang_url=server.url,
                rollout_args=SimpleNamespace(use_rollout_routing_replay=True, num_layers=1, moe_router_topk=2),
            )
            adapter.open_session("r3")
            async with TestClient(TestServer(adapter.app)) as client:
                response = await client.post(
                    "/v1/chat/completions", headers={"Authorization": "Bearer r3"},
                    json={"model": "m", "messages": [{"role": "user", "content": "hi?"}]},
                )
                assert response.status == 200
                await response.read()
            [sample] = await _drain(adapter, "r3")
            assert sample.rollout_routed_experts.shape == (len(sample.tokens) - 1, 1, 2)
            assert sample.rollout_routed_experts[-1].tolist() == [[1, 0]]
            assert sample.loss_mask == [1, 1]

    asyncio.run(run_case())


@pytest.mark.parametrize("adapter_class,path", [(openai.OpenAIAdapter, "/v1/chat/completions"), (anthropic.AnthropicAdapter, "/v1/messages")])
@pytest.mark.parametrize("conflicting", [False, True])
def test_seed_defaults_never_post_the_invalid_seed_key_to_sglang(adapter_class, path, conflicting):
    async def run_case():
        defaults = {"seed": 42, "sampling_seed": 43 if conflicting else 42}
        async with FakeSGLangServer([[(-0.3, 201)]]) as sglang:
            adapter = adapter_class(tokenizer=FakeTokenizer(outputs={(201,): "hello"}), sglang_url=sglang.url)
            adapter.open_session("sid-seed-defaults", sampling_defaults=defaults)
            async with TestClient(TestServer(adapter.app)) as client:
                response = await client.post(
                    path,
                    headers={"Authorization": "Bearer sid-seed-defaults"},
                    json={"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert response.status == (500 if conflicting else 200)
            if conflicting:
                assert sglang.requests == []
                with pytest.raises(RuntimeError, match="interrupted"):
                    await _drain(adapter, "sid-seed-defaults")
            else:
                samples = await _drain(adapter, "sid-seed-defaults")
                assert len(sglang.requests) == 1
                params = sglang.requests[0]["sampling_params"]
                assert "seed" not in params and params["sampling_seed"] == 42
                assert len(samples) == 1
        assert defaults == {"seed": 42, "sampling_seed": 43 if conflicting else 42}

    asyncio.run(run_case())


@pytest.mark.parametrize("default_seed", [None, 42])
def test_openai_null_seed_reaches_sglang_without_null_or_invalid_seed_keys(default_seed):
    async def run_case():
        async with FakeSGLangServer([[(-0.3, 201)]]) as sglang:
            adapter = openai.OpenAIAdapter(tokenizer=FakeTokenizer(outputs={(201,): "hello"}), sglang_url=sglang.url)
            adapter.open_session("sid-null-seed", sampling_defaults={"seed": default_seed, "sampling_seed": None})
            async with TestClient(TestServer(adapter.app)) as client:
                response = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sid-null-seed"},
                    json={"model": "m", "seed": None, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert response.status == 200
            assert len(sglang.requests) == 1
            params = sglang.requests[0]["sampling_params"]
            assert "seed" not in params
            assert params.get("sampling_seed") == default_seed
            if default_seed is None:
                assert "sampling_seed" not in params
            assert len(await _drain(adapter, "sid-null-seed")) == 1

    asyncio.run(run_case())


def test_generation_override_cannot_replace_tokens_or_sampling():
    with pytest.raises(ValueError, match="only lora_path"):
        openai.OpenAIAdapter(tokenizer=FakeTokenizer(), sglang_url="http://unused", generation_kwargs={"input_ids": [1]})


def test_terminal_eos_is_hidden_on_wire_and_preserved_in_trajectory():
    async def run_case():
        async with FakeSGLangServer([[(-0.3, 201), (-0.2, 202)]]) as sglang:
            tok = FakeTokenizer(outputs={(201,): "hello", (201, 202): "hello<|im_end|>"})
            tok.eos_token_id = 202
            adapter = openai.OpenAIAdapter(tokenizer=tok, sglang_url=sglang.url)
            adapter.open_session("sid-eos")
            async with TestClient(TestServer(adapter.app)) as client:
                response = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sid-eos"},
                    json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                )
                result = await response.json()
            samples = await _drain(adapter, "sid-eos")
            assert result["choices"][0]["message"]["content"] == "hello"
            assert samples[0].tokens[-2:] == [201, 202]
            assert samples[0].rollout_log_probs[-2:] == [-0.3, -0.2]

    asyncio.run(run_case())


@pytest.mark.parametrize("reported", ["7", "6", None])
def test_rollout_uses_committed_adapter_and_checks_version(tmp_path, reported):
    directory = tmp_path / "rollout_adapters"
    directory.mkdir()
    (directory / "active.json").write_text(json.dumps({"name": "actor-7-test", "version": 7}))

    async def run():
        async def reply(request):
            payload = await request.json()
            assert payload["lora_path"] == "actor-7-test"
            return web.json_response({"output_ids": [101], "meta_info": {
                "weight_version": reported, "finish_reason": {"type": "stop"},
                "output_token_logprobs": [[-0.2, 101]], "completion_tokens": 1,
            }})

        app = web.Application()
        app.router.add_post("/generate", reply)
        async with TestServer(app) as server:
            adapter = openai.OpenAIAdapter(
                tokenizer=FakeTokenizer(), sglang_url=str(server.make_url("")),
                rollout_args=SimpleNamespace(actor_lora_sync="adapter", save=str(tmp_path)),
            )
            return await call_sglang_generate(
                [51, 52], Session(sampling_defaults={"max_new_tokens": 2}), {}, adapter=adapter, session_id="lora"
            )

    if reported == "7":
        assert asyncio.run(run()).output_ids == [101]
    else:
        with pytest.raises(RuntimeError, match="adapter version"):
            asyncio.run(run())


def _r3_capture(*, partial=True, budget=3, bad_chunk=None, override=None, encoded=False):
    """R3 cases from THUDM/slime tests/test_agent/test_sampler_replay.py (#2474)."""
    async def run():
        requests = []

        async def reply(request):
            payload = await request.json()
            index = len(requests)
            requests.append(payload)
            assert request.headers["X-SMG-Routing-Key"] == "kept-sandbox"
            assert payload["return_routed_experts"]
            assert payload["input_ids"] == [51, 52, 53] + [101] * (index == 2)
            assert payload["sampling_params"]["max_new_tokens"] == budget - (index == 2)
            assert payload.get("routed_experts_start_len", 0) == (3 if index == 2 else 0)
            tokens = [] if index == 0 and partial else [100 + index]
            meta = {
                "finish_reason": {"type": "stop" if index == 2 else "abort"},
                "completion_tokens": len(tokens),
                "output_token_logprobs": [[-0.2, t] for t in tokens],
                "weight_version": str(index),
            }
            if tokens:
                routes = np.full(4 if index == 2 else 12, index, dtype="<i4")
                meta["routed_experts"] = base64.b64encode(routes.tobytes()).decode() if encoded else routes.tolist()
            if index == bad_chunk:
                del meta["routed_experts"]
                meta.update(override)
            return web.json_response({"output_ids": tokens, "meta_info": meta})

        app = web.Application()
        app.router.add_post("/generate", reply)
        async with TestServer(app) as server:
            adapter = openai.OpenAIAdapter(
                tokenizer=FakeTokenizer(), sglang_url=str(server.make_url("")),
                rollout_args=SimpleNamespace(
                    use_rollout_routing_replay=True, num_layers=2, moe_router_topk=2, partial_rollout=partial,
                ),
            )
            turn = await asyncio.wait_for(call_sglang_generate(
                [51, 52, 53], Session(sampling_defaults={"max_new_tokens": budget}), {},
                adapter=adapter, session_id="kept-sandbox",
            ), 5)
            return turn, requests, adapter.manager
    return asyncio.run(run())


@pytest.mark.parametrize("encoded", [False, True])
def test_r3_continues_same_generation_with_exact_routes_and_policy_versions(encoded):
    if encoded:
        pytest.importorskip("pybase64")
    turn, requests, manager = _r3_capture(encoded=encoded)
    assert len(requests) == len({r["rid"] for r in requests}) == 3
    assert turn.output_ids == [101, 102] and turn.finish_reason == "stop"
    assert turn.output_log_probs == [-0.2, -0.2]
    assert turn.weight_versions == ["1", "2"]
    manager.record_turn("s", turn=turn, prompt_messages=[{"role": "user", "content": "fix"}],
                        response_message={"role": "assistant", "content": "fixed"})
    [sample] = manager.get_trajectory("s", base_sample=Sample(index=4, group_index=2), reward=1)
    assert sample.rollout_routed_experts.tolist() == [[[1, 1], [1, 1]]] * 3 + [[[2, 2], [2, 2]]]
    assert sample.train_metadata["generation_call_id"] == [r["rid"] for r in requests[1:]]
    assert sample.train_metadata["generation_finish_reason"] == ["abort", "stop"]
    assert sample.weight_versions == ["1", "2"]
    assert sample.loss_mask == [1, 1] and sample.rollout_id == 4 and sample.reward == 1


@pytest.mark.parametrize("chunk,metadata", [
    (1, {}), (1, {"routed_experts": [0]}), (1, {"routed_experts_start_len": 1, "routed_experts": [0] * 8}),
    (2, {}), (2, {"routed_experts": None}), (2, {"routed_experts_start_len": 0, "routed_experts": [0] * 16}),
])
def test_r3_rejects_incomplete_routes(chunk, metadata):
    with pytest.raises(ValueError, match="routed_experts"):
        _r3_capture(bad_chunk=chunk, override=metadata)


def test_r3_continuation_respects_opt_in_and_remaining_budget():
    with pytest.raises(RuntimeError, match="finish_reason"):
        _r3_capture(partial=False)
    turn, requests, _ = _r3_capture(budget=1)
    assert len(requests) == 2 and turn.finish_reason == "length" and turn.output_ids == [101]


def test_openai_length_finish_exports_truncated_sample_status():
    async def run_case():
        async with FakeSGLangServer([[(-0.3, 202)]], finish_reason="length") as sglang:
            tok = FakeTokenizer(outputs={(202,): "partial"})
            adapter = openai.OpenAIAdapter(tokenizer=tok, sglang_url=sglang.url)
            adapter.open_session("sid-length")
            client = TestClient(TestServer(adapter.app))
            await client.start_server()
            try:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sid-length"},
                    json={"model": "m", "messages": [{"role": "user", "content": "hi?"}]},
                )
                data = await resp.json()
            finally:
                await client.close()
            samples = await _drain(adapter, "sid-length")

        assert resp.status == 200
        assert data["choices"][0]["finish_reason"] == "length"
        assert len(samples) == 1
        assert samples[0].status == Sample.Status.TRUNCATED
        assert samples[0].metadata["truncated"] is True

    asyncio.run(run_case())


# ===========================================================================
# §4 streaming SSE
# ===========================================================================


def test_anthropic_messages_streams_blocks():
    async def run_case():
        async with FakeSGLangServer([[(-0.1, 301)]]) as sglang:
            tok = FakeTokenizer(outputs={(301,): "streamed"})
            adapter = anthropic.AnthropicAdapter(tokenizer=tok, sglang_url=sglang.url)
            adapter.open_session("sid-as")
            client = TestClient(TestServer(adapter.app))
            await client.start_server()
            try:
                resp = await client.post(
                    "/v1/messages",
                    headers={"Authorization": "Bearer sid-as", "Accept": "text/event-stream"},
                    json={
                        "model": "m",
                        "stream": True,
                        "max_tokens": 8,
                        "messages": [{"role": "user", "content": "x"}],
                    },
                )
                raw = await resp.text()
            finally:
                await client.close()
            await _drain(adapter, "sid-as")

        names = [name for name, _ in _parse_sse(raw)]
        assert names[0] == "message_start"
        assert "content_block_delta" in names
        assert names[-1] == "message_stop"
        deltas = [p for n, p in _parse_sse(raw) if n == "content_block_delta"]
        assert any(d["delta"].get("text") == "streamed" for d in deltas)

    asyncio.run(run_case())


def test_openai_chat_completions_streams_chunks_until_done():
    async def run_case():
        async with FakeSGLangServer([[(-0.1, 401)]]) as sglang:
            tok = FakeTokenizer(outputs={(401,): "streamed text"})
            adapter = openai.OpenAIAdapter(tokenizer=tok, sglang_url=sglang.url)
            adapter.open_session("sid-os")
            client = TestClient(TestServer(adapter.app))
            await client.start_server()
            try:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sid-os"},
                    json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]},
                )
                raw = await resp.text()
            finally:
                await client.close()
            await _drain(adapter, "sid-os")

        events = _parse_sse(raw)
        chunks = [p for _, p in events if isinstance(p, dict)]
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert events[-1] == ("message", "[DONE]")

    asyncio.run(run_case())


# ===========================================================================
# §5 multi-turn token alignment (tool call -> tool result -> answer)
# ===========================================================================


def test_anthropic_multiturn_wire_roundtrip_and_token_capture():
    """Two-turn round-trip: a tool-call turn, then a tool-result + answer turn.

    Asserts the adapter-level behaviour the branching test can't see: the wire
    tool_use block round-trips, both turns route to the same sid, and
    finish_session yields aligned training samples. (The fine-grained
    clean/drift linearization is owned by test_trajectory_manager_branching.)"""

    async def run_case():
        r1 = "<tool_call><function=lookup><parameter=query>slime</parameter></function></tool_call>"
        async with FakeSGLangServer([[(-0.5, 700), (-0.5, 701)], [(-0.4, 800)]]) as sglang:
            tok = FakeTokenizer(outputs={(700, 701): r1, (800,): "the answer"})
            adapter = anthropic.AnthropicAdapter(tokenizer=tok, sglang_url=sglang.url)
            adapter.open_session("sid-mt")
            client = TestClient(TestServer(adapter.app))
            await client.start_server()
            tools = [{"name": "lookup", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}}]
            try:
                first = await client.post(
                    "/v1/messages",
                    headers={"Authorization": "Bearer sid-mt"},
                    json={
                        "model": "m",
                        "max_tokens": 5,
                        "tools": tools,
                        "messages": [{"role": "user", "content": [{"type": "text", "text": "find slime"}]}],
                    },
                )
                fdata = await first.json()
                tool_use = next(b for b in fdata["content"] if b["type"] == "tool_use")
                second = await client.post(
                    "/v1/messages",
                    headers={"Authorization": "Bearer sid-mt"},
                    json={
                        "model": "m",
                        "max_tokens": 7,
                        "tools": tools,
                        "messages": [
                            {"role": "user", "content": [{"type": "text", "text": "find slime"}]},
                            {"role": "assistant", "content": fdata["content"]},
                            {
                                "role": "user",
                                "content": [{"type": "tool_result", "tool_use_id": tool_use["id"], "content": "found"}],
                            },
                        ],
                    },
                )
                await second.json()
            finally:
                await client.close()
            samples = await _drain(adapter, "sid-mt")

        assert first.status == 200 and second.status == 200
        assert fdata["stop_reason"] == "tool_use"
        assert tool_use["name"] == "lookup" and tool_use["input"] == {"query": "slime"}
        # both turns routed to the same sid; the adapter posted the growing prompt.
        assert sglang.routing_keys == ["sid-mt", "sid-mt"]
        assert sglang.requests[1]["input_ids"][: len(sglang.requests[0]["input_ids"])] == sglang.requests[0]["input_ids"]
        # finish_session produces at least one aligned, partly-trained sample.
        assert samples
        for s in samples:
            assert len(s.loss_mask) == len(s.rollout_log_probs) == s.response_length
            assert sum(s.loss_mask) > 0

    asyncio.run(run_case())


# ===========================================================================
# §6 adapter behaviour: turn cap, mid-list system fold
# ===========================================================================


def test_max_turns_per_sid_returns_429():
    async def run_case():
        async with FakeSGLangServer([[(-0.1, 501)], [(-0.1, 502)]]) as sglang:
            tok = FakeTokenizer()
            adapter = anthropic.AnthropicAdapter(tokenizer=tok, sglang_url=sglang.url, max_turns_per_sid=1)
            adapter.open_session("sid-cap")
            client = TestClient(TestServer(adapter.app))
            await client.start_server()
            try:
                body = {"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "x"}]}
                h = {"Authorization": "Bearer sid-cap"}
                first = await client.post("/v1/messages", headers=h, json=body)
                second = await client.post("/v1/messages", headers=h, json=body)
            finally:
                await client.close()
            await _drain(adapter, "sid-cap")
        assert first.status == 200
        assert second.status == 429

    asyncio.run(run_case())


def test_session_drain_cleans_mutable_state_and_rejects_sid_reuse():
    async def run_case():
        async with FakeSGLangServer([[(-0.1, 503)]]) as sglang:
            adapter = openai.OpenAIAdapter(
                tokenizer=FakeTokenizer(outputs={(503,): "done"}),
                sglang_url=sglang.url,
                max_turns_per_sid=2,
            )
            sid = "sid-cleanup"
            adapter.open_session(sid)
            client = TestClient(TestServer(adapter.app))
            await client.start_server()
            try:
                response = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {sid}"},
                    json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
                )
                assert response.status == 200
            finally:
                await client.close()

            samples = await _drain(adapter, sid)
            assert samples
            assert sid not in adapter.store
            assert sid not in adapter.inflight
            assert sid not in adapter._sid_turn_count
            assert not adapter.manager.has_session(sid)
            # The closed tombstone intentionally remains so a late request
            # cannot recreate a default Session under a drained trajectory.
            assert sid in adapter.closed
            with pytest.raises(ValueError, match="already exists"):
                adapter.open_session(sid)

    asyncio.run(run_case())


def test_mid_list_system_folds_into_user():
    body = {
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "system", "content": "skills list"},
            {"role": "user", "content": "next"},
        ]
    }
    changed = anthropic._fold_mid_list_system_into_user(body)
    assert changed
    # the mid-list system message is gone; its text is wrapped into the prior user.
    assert [m["role"] for m in body["messages"]] == ["user", "user"]
    folded = body["messages"][0]["content"]
    assert any(b.get("text", "").startswith("<system-reminder>") for b in folded)


# ===========================================================================
# §7 parsing helpers (slime.agent.parsing)
# ===========================================================================


def test_parse_model_output_plain_text_no_parsers():
    parsed = parse_model_output("just text", tools_schema=None, tool_parser_name=None, reasoning_parser_name=None)
    assert parsed.text == "just text"
    assert parsed.tool_uses == []
    assert parsed.reasoning == ""


def test_parse_model_output_think_split_fallback():
    # The qwen3 reasoning parser lives in sglang (lazy import); skip where the
    # lean CPU CI env has no sglang installed.
    pytest.importorskip("sglang")
    parsed = parse_model_output(
        "<think>reason here</think>visible",
        tools_schema=None,
        tool_parser_name=None,
        reasoning_parser_name="qwen3",
    )
    # the qwen3 reasoning parser (or the </think> fallback) splits reasoning out.
    assert "visible" in parsed.text
    assert "reason here" in parsed.reasoning


def test_parse_xml_tool_uses_fallback():
    raw = "lead <tool_call><function=lookup><parameter=q>slime</parameter></function></tool_call> tail"
    schema = [{"function": {"name": "lookup"}}]
    cleaned, uses = parse_xml_tool_uses(raw, schema)
    assert uses == [{"name": "lookup", "input": {"q": "slime"}}]
    assert "<tool_call>" not in cleaned
    assert "lead" in cleaned and "tail" in cleaned


def test_parse_xml_tool_uses_ignores_unknown_tool():
    raw = "<tool_call><function=unknown><parameter=q>x</parameter></function></tool_call>"
    cleaned, uses = parse_xml_tool_uses(raw, [{"function": {"name": "lookup"}}])
    assert uses == []
    assert "<tool_call>" in cleaned  # left untouched


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
