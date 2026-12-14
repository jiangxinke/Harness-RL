"""CPU contracts for returned provider metadata; no provider/model requests."""

from __future__ import annotations

import concurrent.futures
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from slime_plugins.stackplanner.config import TrainingConfig
from slime_plugins.stackplanner.model_factory import (
    EpisodeModelFactory,
    _provider_callback,
)


def factory(**kwargs):
    return EpisodeModelFactory(
        config=TrainingConfig(),
        episode_id="episode-fixture",
        policy_roles={"researcher"},
        adapter=SimpleNamespace(),
        actor_model_builder=lambda **_: None,
        frozen_model_builder=lambda **_: None,
        **kwargs,
    )


def response(*, aggregate=True, finish="length"):
    return LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="synthetic sensitive response",
                        response_metadata={"finish_reason": finish},
                        usage_metadata={
                            "input_tokens": 9,
                            "output_tokens": 4,
                            "total_tokens": 13,
                        },
                    ),
                    generation_info={"finish_reason": finish},
                )
            ]
        ],
        llm_output={
            "token_usage": {"prompt_tokens": 17, "completion_tokens": 6},
            "ignored": "synthetic sensitive output",
        }
        if aggregate
        else None,
    )


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("aggregate,expected", [(True, (17, 6)), (False, (9, 4))])
def test_native_callback_persists_returned_usage_and_finish_without_content(
    tmp_path, monkeypatch, aggregate, expected
):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    f = factory()
    callback = _provider_callback(f, f.router.route("central"))
    run_id = uuid4()
    parent = uuid4()
    answer = response(aggregate=aggregate)
    before = answer.model_dump()
    callback.on_chat_model_start(
        {"name": "synthetic sensitive model"},
        [["synthetic sensitive prompt"]],
        run_id=run_id,
        parent_run_id=parent,
    )
    callback.on_llm_end(answer, run_id=run_id)
    assert path.exists(), "native callback dropped successful provider metadata"
    [record] = rows(path)
    m = record["metrics"]
    assert (
        m["provider_call/input_tokens"],
        m["provider_call/output_tokens"],
    ) == expected
    assert (
        m["provider_call/finish_reason"] == "length"
        and m["provider_call/state"] == "completed"
    )
    assert (
        m["provider_call/sample_index"] is None
        and m["provider_call/group_index"] is None
    )
    assert (
        m["provider_call/call_ordinal"] == 0 and m["provider_call/backend"] == "actor"
    )
    assert record["step_key"] == "provider_call/sample_index" and record["pid"] > 0
    assert m["provider_call/call_hash"] != m["provider_call/parent_call_hash"]
    assert "synthetic sensitive" not in path.read_text()
    assert str(run_id) not in path.read_text() and str(parent) not in path.read_text()
    assert answer.model_dump() == before
    [typed] = f.provider_calls()
    assert (
        typed.input_tokens == expected[0]
        and typed.output_tokens == expected[1]
        and typed.finish_reason == "length"
    )


def test_native_error_terminal_dedup_and_numeric_lineage(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    f = factory(sample_index=23, group_index=5)
    callback = _provider_callback(f, f.router.route("researcher"))
    run_id = uuid4()
    callback.on_chat_model_start({}, [], run_id=run_id)
    request = httpx.Request("POST", "https://provider.invalid/synthetic-sensitive-url")
    error = openai.BadRequestError(
        "synthetic sensitive exception",
        response=httpx.Response(400, request=request),
        body={
            "error": {
                "code": "context_length_exceeded",
                "message": "synthetic sensitive body",
            }
        },
    )
    callback.on_llm_error(error, run_id=run_id)
    callback.on_llm_end(response(), run_id=run_id)
    [record] = rows(path)
    m = record["metrics"]
    assert (
        m["provider_call/state"] == "context_overflow"
        and m["provider_call/status_code"] == 400
    )
    assert (
        m["provider_call/error_type"] == "BadRequestError"
        and m["provider_call/backend"] == "frozen"
    )
    assert (m["provider_call/sample_index"], m["provider_call/group_index"]) == (23, 5)
    assert (
        m["provider_call/input_tokens"]
        is m["provider_call/output_tokens"]
        is m["provider_call/finish_reason"]
        is None
    )
    assert (
        "synthetic sensitive" not in path.read_text()
        and "provider.invalid" not in path.read_text()
    )


def test_no_sink_or_failed_sink_cannot_change_callback_outcome(tmp_path, monkeypatch):
    monkeypatch.delenv("SLIME_METRICS_JSONL", raising=False)
    f = factory()
    callback = _provider_callback(f, f.router.route("central"))
    first = uuid4()
    callback.on_chat_model_start({}, [], run_id=first)
    callback.on_llm_end(response(), run_id=first)
    assert f.provider_calls()[0].state == "completed"
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(tmp_path))
    second = uuid4()
    callback.on_chat_model_start({}, [], run_id=second)
    callback.on_llm_end(response(), run_id=second)
    assert [r.state for r in f.provider_calls()] == ["completed", "completed"]


def test_native_threaded_callback_once_and_sealed_late_events(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    f = factory()
    callback = _provider_callback(f, f.router.route("central"))

    def complete(_):
        run_id = uuid4()
        callback.on_chat_model_start({}, [], run_id=run_id)
        callback.on_llm_end(response(), run_id=run_id)
        callback.on_llm_end(response(), run_id=run_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(complete, range(12)))
    saved = rows(path)
    assert (
        len(saved) == 12
        and len({r["metrics"]["provider_call/call_hash"] for r in saved}) == 12
    )
    assert sorted(r["metrics"]["provider_call/call_ordinal"] for r in saved) == list(
        range(12)
    )
    late = uuid4()
    callback.on_chat_model_start({}, [], run_id=late)
    f.provider_calls(seal=True)
    callback.on_llm_end(response(), run_id=late)
    assert rows(path) == saved and f.provider_calls()[-1].state == "pending"


def test_missing_or_untrusted_numeric_metadata_stays_unknown(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    f = factory(sample_index=True, group_index=-1)
    callback = _provider_callback(f, f.router.route("central"))
    run_id = uuid4()
    callback.on_chat_model_start({}, [], run_id=run_id)
    untyped = SimpleNamespace(
        generations=[
            [
                SimpleNamespace(
                    generation_info={"finish_reason": ["synthetic sensitive reason"]},
                    message=SimpleNamespace(
                        response_metadata={},
                        usage_metadata={"input_tokens": True, "output_tokens": 2.5},
                    ),
                )
            ]
        ],
        llm_output={"token_usage": {"prompt_tokens": -3, "completion_tokens": False}},
    )
    callback.on_llm_end(untyped, run_id=run_id)
    m = rows(path)[0]["metrics"]
    assert m["provider_call/input_tokens"] is m["provider_call/output_tokens"] is None
    assert m["provider_call/sample_index"] is m["provider_call/group_index"] is None
    assert m["provider_call/finish_reason"] == "other"
    assert "synthetic sensitive" not in path.read_text()


def test_multi_generation_without_aggregate_usage_is_not_summed(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(path))
    f = factory()
    callback = _provider_callback(f, f.router.route("central"))
    run_id = uuid4()
    first = response(aggregate=False, finish="stop")
    second = response(aggregate=False, finish="length")
    combined = LLMResult(generations=[first.generations[0] + second.generations[0]])
    callback.on_chat_model_start({}, [], run_id=run_id)
    callback.on_llm_end(combined, run_id=run_id)
    m = rows(path)[0]["metrics"]
    assert m["provider_call/finish_reason"] == "mixed"
    assert m["provider_call/input_tokens"] is m["provider_call/output_tokens"] is None
