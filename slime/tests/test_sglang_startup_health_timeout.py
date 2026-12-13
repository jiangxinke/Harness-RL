"""CPU contracts for bounded startup health requests and native retry order."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

NUM_GPUS = 0


@pytest.fixture
def health_case():
    source = Path(__file__).resolve().parents[1] / "slime/backends/sglang_utils/sglang_engine.py"
    functions = [
        node for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_wait_server_healthy"
    ]
    assert len(functions) == 1

    def make(responses, process_states):
        responses, process_states = iter(responses), iter(process_states)
        events, calls, exits = [], [], []

        class Session:
            def __enter__(self):
                events.append("enter")
                return self

            def __exit__(self, exception_type, exception, traceback):
                events.append("close")
                exits.append(exception_type)

            def get(self, url, **kwargs):
                events.append("get")
                calls.append((url, kwargs))
                response = next(responses)
                if isinstance(response, requests.RequestException):
                    raise response
                return SimpleNamespace(status_code=response)

        def alive():
            events.append("alive")
            return next(process_states)

        namespace = {
            "requests": SimpleNamespace(Session=Session, RequestException=requests.RequestException),
            "time": SimpleNamespace(sleep=lambda delay: events.append(("sleep", delay))),
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
        return SimpleNamespace(wait=namespace["_wait_server_healthy"], alive=alive, events=events, calls=calls, exits=exits)

    return make


def assert_bounded_requests(calls):
    assert calls
    for url, kwargs in calls:
        assert url == "http://engine.invalid/health_generate"
        assert kwargs == {
            "headers": {
                "Content-Type": "application/json; charset=utf-8",
                "Authorization": "Bearer fixture",
            },
            "timeout": 5,
        }


@pytest.mark.parametrize("statuses", [(200,), (500, 200)])
def test_health_success_retains_retry_and_process_check_order(health_case, statuses):
    case = health_case(statuses, [True] * (len(statuses) - 1))
    assert case.wait("http://engine.invalid", "fixture", case.alive) is None
    assert_bounded_requests(case.calls)
    expected = ["enter", "get"]
    if len(statuses) == 2:
        expected += ["alive", ("sleep", 2), "get"]
    assert case.events == [*expected, "close"]
    assert case.exits == [None]


@pytest.mark.parametrize("timeout_type", [requests.ConnectTimeout, requests.ReadTimeout])
def test_repeated_health_timeouts_notice_owned_process_exit(health_case, timeout_type):
    case = health_case([timeout_type("synthetic"), timeout_type("synthetic")], [True, False])
    with pytest.raises(Exception, match=r"^Server process terminated unexpectedly\.$"):
        case.wait("http://engine.invalid", "fixture", case.alive)
    assert_bounded_requests(case.calls)
    assert case.events == ["enter", "get", "alive", ("sleep", 2), "get", "alive", "close"]
    assert case.exits == [Exception]
