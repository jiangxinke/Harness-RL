"""Small real LangChain callback boundary contracts; no model/provider requests."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.callbacks.manager import ahandle_event, handle_event
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from slime_plugins.stackplanner import model_factory as module
from slime_plugins.stackplanner.config import TrainingConfig


def start():
    factory = module.EpisodeModelFactory(
        config=TrainingConfig(), episode_id="episode-fixture", policy_roles={"researcher"},
        adapter=SimpleNamespace(), actor_model_builder=lambda **_: None,
        frozen_model_builder=lambda **_: None,
    )
    callback = module._provider_callback(factory, factory.router.route("central"))
    run_id = uuid4()
    callback.on_chat_model_start({}, [], run_id=run_id)
    return factory, callback, run_id


def returned():
    return LLMResult(generations=[[ChatGeneration(
        message=AIMessage(content="", response_metadata={"finish_reason": "length"}),
        generation_info={"finish_reason": "length"},
    )]])


def dispatch(callback, response, run_id, asynchronous):
    if asynchronous:
        asyncio.run(ahandle_event([callback], "on_llm_end", None, response, run_id=run_id))
    else:
        handle_event([callback], "on_llm_end", None, response, run_id=run_id)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_parse_failure_keeps_success_terminal_and_no_exception_text(monkeypatch, caplog, asynchronous):
    factory, callback, run_id = start()
    def fail(_):
        raise ValueError("synthetic-private-exception")
    monkeypatch.setattr(module, "_provider_completion", fail)
    dispatch(callback, returned(), run_id, asynchronous)
    [record] = factory.provider_calls()
    assert record.state == "completed", "Observer parse failure must not retain pending state"
    assert record.input_tokens is record.output_tokens is record.finish_reason is None
    assert "synthetic-private-exception" not in caplog.text


@pytest.mark.parametrize("asynchronous", [False, True])
def test_non_os_sink_failure_is_contained_without_exception_text(monkeypatch, caplog, tmp_path, asynchronous):
    import slime.utils.local_metrics as metrics
    monkeypatch.setenv("SLIME_METRICS_JSONL", str(tmp_path / "metrics.jsonl"))
    def fail(*_, **__):
        raise ValueError("synthetic-private-exception")
    monkeypatch.setattr(metrics, "append_local_metrics", fail)
    factory, callback, run_id = start()
    dispatch(callback, returned(), run_id, asynchronous)
    [record] = factory.provider_calls()
    assert record.state == "completed" and record.finish_reason == "length"
    assert "synthetic-private-exception" not in caplog.text
    assert not list(tmp_path.iterdir())


def test_null_generation_reason_falls_back_to_returned_message_metadata(monkeypatch):
    monkeypatch.delenv("SLIME_METRICS_JSONL", raising=False)
    factory, callback, run_id = start()
    result = LLMResult(generations=[[ChatGeneration(
        message=AIMessage(content="", response_metadata={"finish_reason": "length"}),
        generation_info={"finish_reason": None},
    )]])
    before = result.model_dump()
    callback.on_llm_end(result, run_id=run_id)
    [record] = factory.provider_calls()
    assert record.state == "completed" and record.finish_reason == "length"
    assert result.model_dump() == before
