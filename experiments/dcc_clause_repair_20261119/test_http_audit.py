import asyncio
import json

import httpx
import pytest

from experiments.dcc_clause_repair_20261119.http_audit import observe_http
from slime_plugins.stackplanner import model_factory


def test_wire_observer_keeps_payload_and_sdk_response_and_removes_hooks(tmp_path, monkeypatch):
    async def run():
        sent = []
        body = {"model": "fixture", "messages": [{"role": "user", "content": "Original source."}],
                "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "array"}}},
                "repetition_penalty": 1.05, "api_key": "root-secret"}
        response_body = {"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": "[]", "reasoning_content": "private-reasoning"}}]}

        def transport(request):
            sent.append(request.content)
            assert request.headers["authorization"] == "Bearer header-secret"
            return httpx.Response(200, json=response_body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            def original(**kwargs):
                return client
            monkeypatch.setattr(model_factory, "_loop_local_async_client", original)
            with observe_http(tmp_path / "wire") as state:
                actual = model_factory._loop_local_async_client(timeout=None)
                response = await actual.post("http://fixture.invalid/v1/chat/completions", json=body,
                                             headers={"Authorization": "Bearer header-secret"})
                assert response.json() == response_body
            assert sent == [json.dumps(body, separators=(",", ":")).encode()]
            assert model_factory._loop_local_async_client is original
            assert client.event_hooks == {"request": [], "response": []}
            assert state == {"request_events": 1, "response_events": 1, "recording_errors": []}
            files = list((tmp_path / "wire").glob("*.json"))
            assert len(files) == 2
            text = "".join(p.read_text() for p in files)
            assert "root-secret" not in text and "header-secret" not in text and "private-reasoning" not in text
            saved = json.loads(next((tmp_path / "wire").glob("*-request.json")).read_text())
            assert saved["messages"] == body["messages"]
            assert saved["response_format"] == body["response_format"]
            assert saved["repetition_penalty"] == 1.05
            assert all(p.stat().st_mode & 0o077 == 0 for p in files)
            await client.post("http://fixture.invalid/v1/chat/completions", json=body,
                              headers={"Authorization": "Bearer header-secret"})
            assert len(list((tmp_path / "wire").glob("*.json"))) == 2

    asyncio.run(run())


def test_existing_directory_cannot_mix_observations_and_releases_owner(tmp_path):
    with pytest.raises(FileExistsError):
        with observe_http(tmp_path):
            pass
    with observe_http(tmp_path / "fresh") as state:
        assert state["request_events"] == 0


def test_streaming_response_is_not_consumed_by_observer(tmp_path, monkeypatch):
    async def run():
        chunks = []

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                chunks.append(True)
                yield b"data: original\n\n"

        transport = httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=Stream()))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(model_factory, "_loop_local_async_client", lambda **kw: client)
            with observe_http(tmp_path / "wire"):
                actual = model_factory._loop_local_async_client(timeout=None)
                async with actual.stream("POST", "http://fixture.invalid/v1/chat/completions", json={"stream": True}) as response:
                    assert chunks == []
                    assert await response.aread() == b"data: original\n\n"
            saved = json.loads(next((tmp_path / "wire").glob("*-response.json")).read_text())
            assert saved == {"status_code": 200, "body_recorded": False}

    asyncio.run(run())
