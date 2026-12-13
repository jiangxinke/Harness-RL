"""Training config isolation without launching a provider or requiring the native stack."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("injection", [True, False])
def test_training_disables_user_history_per_episode(monkeypatch, enabled, injection):
    app_type = pytest.importorskip("deerflow.config.app_config").AppConfig
    middleware = pytest.importorskip("deerflow.agents.middlewares.memory_middleware")
    from slime_plugins.stackplanner.config import TrainingConfig
    from slime_plugins.stackplanner.generate import _app_config

    app = app_type.model_validate({
        "models": [{"name": "test", "use": "langchain_openai:ChatOpenAI", "model": "test"}],
        "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
        "memory": {"enabled": enabled, "injection_enabled": injection},
    })
    before = app.model_dump()
    monkeypatch.setenv("DEER_FLOW_CONFIG_PATH", "unused.yaml")
    monkeypatch.setattr(app_type, "from_file", classmethod(lambda cls, _: app))
    derived = _app_config(TrainingConfig())
    assert not derived.memory.enabled and not derived.memory.injection_enabled
    assert derived.memory is not app.memory and app.model_dump() == before

    # Even a previously enabled process-wide default must not schedule updates.
    monkeypatch.setattr(middleware, "get_memory_config", lambda: SimpleNamespace(enabled=True))
    monkeypatch.setattr(middleware, "get_memory_queue", lambda: pytest.fail("queued user history"))
    hook = middleware.MemoryMiddleware(memory_config=derived.memory)
    assert hook.after_agent({}, None) is None
