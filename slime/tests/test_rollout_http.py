"""Exercise actual httpx requests without a router or cluster."""
import asyncio
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from slime.utils import http_utils as http


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422, 425])
def test_terminal_errors_fail_immediately_and_do_not_log_inputs(monkeypatch, caplog, status):
    caplog.set_level(logging.INFO)
    pause = AsyncMock()
    monkeypatch.setattr(http.asyncio, "sleep", pause)
    calls = []

    async def respond(request):
        calls.append(request)
        return httpx.Response(status, text="sensitive-response")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with pytest.raises(httpx.HTTPStatusError) as exc:
                await http._post(client, "http://unused.invalid/generate", {"prompt": "sensitive-prompt"})
            assert exc.value.response.is_closed

    asyncio.run(run())
    assert len(calls) == 1 and "sensitive-" not in caplog.text
    pause.assert_not_awaited()


@pytest.mark.parametrize("failure", [429, 503, httpx.ConnectTimeout, httpx.ConnectError, httpx.ReadTimeout, httpx.ReadError])
def test_retry_transient_rejection_but_never_repeat_an_ambiguous_read(monkeypatch, caplog, failure):
    caplog.set_level(logging.INFO)
    pause = AsyncMock()
    monkeypatch.setattr(http.asyncio, "sleep", pause)
    requests = []

    async def respond(request):
        requests.append(request)
        if len(requests) == 1:
            if isinstance(failure, int):
                return httpx.Response(failure, text="sensitive-response")
            raise failure("sensitive-error", request=request)
        return httpx.Response(200, json={"generated": True})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            if failure in (httpx.ReadTimeout, httpx.ReadError):
                with pytest.raises(failure):
                    await http._post(client, "http://unused.invalid/generate", {})
                assert len(requests) == 1
                pause.assert_not_awaited()
            else:
                value = await http._post(client, "http://unused.invalid/generate", {}, max_retries=2)
                assert value == {"generated": True} and len(requests) == 2
                pause.assert_awaited_once()

    asyncio.run(run())
    assert "sensitive-" not in caplog.text


@pytest.mark.parametrize("cancel", [False, True])
def test_dispatched_post_is_never_replayed_locally(monkeypatch, cancel):
    local = AsyncMock()
    cancel_remote = Mock()
    monkeypatch.setattr(http, "_post", local)
    monkeypatch.setattr(http, "_distributed_post_enabled", True)
    monkeypatch.setattr(http, "_post_actor_idx", 0)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(cancel=cancel_remote))

    async def run():
        ref = asyncio.get_running_loop().create_future()
        submit = Mock(return_value=ref)
        monkeypatch.setattr(http, "_post_actors", [SimpleNamespace(do_post=SimpleNamespace(remote=submit))])
        task = asyncio.create_task(http.post("http://unused.invalid/generate", {}))
        await asyncio.sleep(0)
        submit.assert_called_once()
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            cancel_remote.assert_called_once_with(ref)
        else:
            ref.set_exception(RuntimeError("actor failed"))
            with pytest.raises(RuntimeError, match="actor failed"):
                await task
            cancel_remote.assert_not_called()
        local.assert_not_awaited()

    asyncio.run(run())


def test_client_inherits_router_timeout_and_disposes_idempotently(monkeypatch):
    args = SimpleNamespace(rollout_num_engines=2, sglang_server_concurrency=3, use_distributed_post=False,
                           sglang_router_request_timeout_secs=720)
    for name, value in dict(_http_client=None, _post_actors=[], _distributed_post_enabled=False,
                            _post_actor_idx=0, _client_concurrency=0).items():
        monkeypatch.setattr(http, name, value)

    async def run():
        http.init_http_client(args)
        client = http._http_client
        assert client.timeout.read == 720 and client.timeout.connect < 720
        assert http._client_concurrency == 6
        http._post_actors.append(object())
        await http.close_http_client()
        await http.close_http_client()
        assert client.is_closed and http._http_client is None and not http._post_actors

    asyncio.run(run())
