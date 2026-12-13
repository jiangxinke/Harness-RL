"""Provider diagnostics are typed without inspecting prompts or changing requests."""

import asyncio

import httpx
import openai
import pytest

from slime_plugins.stackplanner.config import TrainingConfig
from slime_plugins.stackplanner.model_factory import EpisodeModelFactory, _provider_error, make_openai_model_builder


_CONTEXT_MESSAGES = [
    "The input (1200 tokens) is longer than the model's context length (1024 tokens).",
    "Requested token count exceeds the model's maximum context length of 1024 tokens. "
    "You requested a total of 1100 tokens: 900 tokens from the input messages and 200 tokens for the completion. "
    "Please reduce the number of tokens in the input messages or the completion to fit within the limit.",
]


@pytest.mark.parametrize("message", _CONTEXT_MESSAGES)
@pytest.mark.parametrize("nested", [False, True])
def test_openai_context_diagnostic_body_is_classified(message, nested):
    body = {"object": "error", "message": message, "type": "BadRequestError", "param": None, "code": 400}
    if nested:
        body = {"error": body}
    response = httpx.Response(400, request=httpx.Request("POST", "http://unused.invalid/v1/chat/completions"))
    error = openai.BadRequestError(f"Error code: 400 - {body}", response=response, body=body)
    assert _provider_error(error) == ("context_overflow", "BadRequestError", 400)


@pytest.mark.parametrize("nested", [False, True])
def test_openai_explicit_context_code_is_classified(nested):
    body = {"message": "request rejected", "code": "context_length_exceeded"}
    if nested:
        body = {"error": body}
    response = httpx.Response(400, request=httpx.Request("POST", "http://unused.invalid/v1/chat/completions"))
    error = openai.BadRequestError(f"Error code: 400 - {body}", response=response, body=body)
    assert _provider_error(error) == ("context_overflow", "BadRequestError", 400)


@pytest.mark.parametrize("message", [
    "invalid request",
    "Model response contains the input (1200 tokens) is longer than the model context 1024",
    "Prompt quoted: Requested token count exceeds the model's maximum context length",
    "The input file is longer than the model's context examples",
    "Requested token count is invalid",
    *_CONTEXT_MESSAGES,
])
@pytest.mark.parametrize("status", [400, 429, 503])
def test_unrelated_or_service_errors_keep_their_classification(message, status):
    response = httpx.Response(status, request=httpx.Request("POST", "http://unused.invalid/v1/chat/completions"))
    error = openai.APIStatusError(message, response=response, body={"message": message})
    expected = "service_error" if status != 400 else "context_overflow" if message in _CONTEXT_MESSAGES else "unknown"
    assert _provider_error(error) == (expected, "APIStatusError", status)


@pytest.mark.parametrize("message", _CONTEXT_MESSAGES)
@pytest.mark.parametrize("asynchronous", [False, True])
def test_actual_sdk_callback_records_context_without_provider_text(monkeypatch, message, asynchronous):
    requests = []

    def endpoint(request):
        requests.append(request)
        return httpx.Response(400, json={"error": {
            "object": "error", "message": message, "type": "BadRequestError", "param": None, "code": 400,
        }})

    async def run():
        with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
            async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as async_client:
                monkeypatch.setattr("slime_plugins.stackplanner.model_factory._loop_local_async_client", lambda **_: async_client)
                builder = make_openai_model_builder(
                    base_url="http://unused.invalid/v1", model="fixture",
                    model_kwargs={"http_client": client, "max_retries": 0},
                )
                factory = EpisodeModelFactory(
                    config=TrainingConfig(), episode_id="fixture", policy_roles={"researcher"},
                    adapter=object(), actor_model_builder=builder, frozen_model_builder=builder,
                )
                model = factory(
                    role="researcher", model_name="fixture", episode_id="fixture", thread_id=None,
                    run_id=None, action_id=None, task_id=None, continuation_attempt=0, app_config=None,
                )
                with pytest.raises(openai.BadRequestError) as caught:
                    if asynchronous:
                        await model.ainvoke("synthetic prompt")
                    else:
                        model.invoke("synthetic prompt")
                [record] = factory.provider_calls()
                assert record.state == "context_overflow" and record.status_code == 400
                assert record.error_type == type(caught.value).__name__
                assert record.route.backend.value == "frozen" and not record.route.trainable
                assert message not in repr(record) and "synthetic prompt" not in repr(record)
                assert not factory.sessions.open_sessions()

    asyncio.run(run())
    assert len(requests) == 1
