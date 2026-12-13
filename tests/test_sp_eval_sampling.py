"""Evaluation sampling reaches both native model routes and the raw sampler."""

import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import HumanMessage
from slime.agent.adapters.common import _sampling_params
from slime_plugins.stackplanner.config import TrainingConfig
from slime_plugins.stackplanner.generate import _model_kwargs
from slime_plugins.stackplanner.model_factory import make_openai_model_builder


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("eval_temperature", value)
        for value in (-1, float("nan"), float("inf"), True, "0.6", None)
    ]
    + [("eval_top_p", value) for value in (0, 1.1, float("nan"), True, "0.95", None)]
    + [("eval_top_k", value) for value in (0, -2, 1.5, True, "20")]
    + [("eval_min_p", value) for value in (-0.1, 1.1, float("nan"), True, "0")],
)
def test_evaluation_sampling_rejects_invalid_values(key, value):
    with pytest.raises(ValueError, match=key):
        TrainingConfig.from_mapping({"run_id": "sampling", key: value})


def test_eval_top_p_does_not_relax_training_replay_requirements():
    with pytest.raises(ValueError, match="requires top_p=1.0"):
        TrainingConfig.from_mapping({"run_id": "sampling", "top_p": 0.8, "eval_top_p": 0.95})


def test_legacy_eval_defaults_and_training_sampling_remain_separate():
    config = TrainingConfig.from_mapping(
        {"run_id": "sampling", "temperature": 0.7, "top_p": 1.0}
    )
    legacy = _model_kwargs(config, evaluation=True)
    assert legacy["temperature"] == 0.0 and legacy["top_p"] == 1.0
    assert "top_k" not in legacy["extra_body"] and "min_p" not in legacy["extra_body"]
    config.eval_temperature, config.eval_top_p = 0.6, 0.95
    config.eval_top_k, config.eval_min_p = 20, 0.0
    trained = _model_kwargs(config)
    assert trained["temperature"] == 0.7 and trained["top_p"] == 1.0
    assert "seed" not in trained
    assert trained["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert (
        TrainingConfig.from_mapping({"run_id": "disabled", "eval_top_k": -1}).eval_top_k
        == -1
    )


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("evaluation", [False, True])
@pytest.mark.parametrize("frozen_use_eval_sampling", [False, True])
def test_role_sampling_reaches_actual_openai_request_and_actor_sampler(
    frozen, evaluation, frozen_use_eval_sampling
):
    config = TrainingConfig.from_mapping(
        {
            "run_id": "sampling",
            "temperature": 0.7,
            "top_p": 1.0,
            "frozen_use_eval_sampling": frozen_use_eval_sampling,
            "eval_temperature": 0.6,
            "eval_top_p": 0.95,
            "eval_top_k": 20,
            "eval_min_p": 0.0,
            "seed": 17,
            "enable_thinking": True,
            "frozen_enable_thinking": False,
            "frozen_repetition_penalty": 1.05,
        }
    )
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "response",
                "object": "chat.completion",
                "created": 0,
                "model": "public-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "[]"},
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        builder = make_openai_model_builder(
            base_url="http://sampler.invalid/v1",
            model="public-model",
            recover_qwen_tool_calls=frozen,
            model_kwargs={
                **_model_kwargs(config, evaluation=evaluation, frozen=frozen),
                "http_client": client,
            },
        )
        model = builder(
            requested_model="public-model",
            role="reporter" if frozen else "central",
            session_id=None,
        )
        model.invoke([HumanMessage(content="A public formatting task")])
    body = requests[0]
    uses_eval = evaluation or (frozen and frozen_use_eval_sampling)
    expected = (
        {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 17}
        if uses_eval else {"temperature": 0.7, "top_p": 1.0}
    )
    sampling_keys = ("temperature", "top_p", "top_k", "min_p", "seed")
    assert {key: body[key] for key in sampling_keys if key in body} == expected
    assert body["chat_template_kwargs"]["enable_thinking"] is (not frozen)
    assert body.get("repetition_penalty") == (1.05 if frozen else None)
    if not frozen:
        params = _sampling_params(
            SimpleNamespace(sampling_defaults={"temperature": 0.8, "top_p": 0.75}),
            body,
            max_token_keys=("max_tokens", "max_completion_tokens"),
            stop_keys=("stop",),
        )
        assert params["temperature"] == expected["temperature"]
        assert params["top_p"] == expected["top_p"]
        if uses_eval:
            assert {key: params[key] for key in ("top_k", "min_p", "sampling_seed")} == {
                "top_k": 20, "min_p": 0.0, "sampling_seed": 17,
            }
        else:
            assert "sampling_seed" not in params


@pytest.mark.parametrize("value", [None, "false", 0, 1])
def test_frozen_sampling_opt_in_requires_boolean(value):
    with pytest.raises(ValueError, match="frozen_use_eval_sampling"):
        TrainingConfig.from_mapping({"run_id": "sampling", "frozen_use_eval_sampling": value})


@pytest.mark.parametrize("value", [0, -1, True, "1.05", float("nan"), float("inf")])
def test_frozen_repetition_control_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="frozen_repetition_penalty"):
        TrainingConfig.from_mapping({"run_id": "sampling", "frozen_repetition_penalty": value})


def test_frozen_repetition_control_is_absent_by_default():
    config = TrainingConfig.from_mapping({"run_id": "sampling"})
    for evaluation in (False, True):
        for frozen in (False, True):
            assert "repetition_penalty" not in _model_kwargs(
                config, evaluation=evaluation, frozen=frozen
            )["extra_body"]
