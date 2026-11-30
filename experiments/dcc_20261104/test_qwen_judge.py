"""Judge token limits must match its explicitly recorded reasoning mode."""

from types import SimpleNamespace

import pytest

from slime_plugins.stackplanner.benchmark_data import make_qwen_judge


def test_qwen_judge_preserves_legacy_budget_and_applies_explicit_reasoning_budget(monkeypatch):
    import openai

    calls = []

    class Client:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def create(self, **payload):
            calls.append(payload)
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="E"))])

    monkeypatch.setattr(openai, "OpenAI", Client)
    request = {"api": "chat", "payload": {"max_tokens": 4, "messages": [{"role": "user", "content": "synthetic check"}]}}
    base = {"api_key_env": "", "base_url": "http://localhost/v1"}
    assert make_qwen_judge(base)(request) == "E"
    assert calls[-1]["max_tokens"] == 4
    assert calls[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert make_qwen_judge({**base, "thinking": "enabled", "max_tokens": 2048})(request) == "E"
    assert calls[-1]["max_tokens"] == 2048
    assert calls[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert request["payload"]["max_tokens"] == 4


def test_reasoning_judge_requires_an_explicit_budget():
    with pytest.raises(ValueError, match="explicit max_tokens"):
        make_qwen_judge({"thinking": "enabled"})
