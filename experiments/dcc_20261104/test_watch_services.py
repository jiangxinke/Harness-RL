"""An accepting HTTP frontend must not hide a stopped generation engine."""

from pathlib import Path

from experiments.dcc_20261104 import watch_services


def test_health_checks_the_engine_and_ignores_external_proxy_configuration(monkeypatch):
    class Session:
        trust_env = True

        def get(self, url, timeout):
            assert self.trust_env is False
            assert timeout == 20
            # A frontend health route can be up while real engine work fails.
            return type("Response", (), {"ok": url.endswith("/health"), "status_code": 503})()

        def close(self):
            self.closed = True

    session = Session()
    monkeypatch.setattr(watch_services.requests, "Session", lambda: session)
    assert watch_services.check({"server": "engine.invalid:1"}) == {"healthy": False, "http_status": 503}
    assert session.closed


def test_failed_engine_request_is_reported_without_leaking_provider_text(monkeypatch):
    class Session:
        def get(self, *args, **kwargs):
            raise watch_services.requests.Timeout("private provider response")

        def close(self):
            pass

    monkeypatch.setattr(watch_services.requests, "Session", Session)
    assert watch_services.check({"server": "engine.invalid:1"}) == {"healthy": False, "error": "Timeout"}


def test_missing_local_completion_never_probes_slow_shared_storage(tmp_path, monkeypatch):
    local, persistent = tmp_path / "local-done", tmp_path / "shared-done"
    original = Path.exists
    def exists(path):
        if path == persistent:
            raise OSError("shared storage temporarily unavailable")
        return original(path)
    monkeypatch.setattr(Path, "exists", exists)
    assert not watch_services.experiment_complete({"completion_marker": str(local), "persistent_completion_marker": str(persistent)})


def test_services_remain_owned_until_result_is_durable(tmp_path):
    local, persistent = tmp_path / "local-done", tmp_path / "shared-done"
    local.touch()
    cfg = {"completion_marker": str(local), "persistent_completion_marker": str(persistent)}
    assert not watch_services.experiment_complete(cfg)
    persistent.touch()
    assert watch_services.experiment_complete(cfg)
