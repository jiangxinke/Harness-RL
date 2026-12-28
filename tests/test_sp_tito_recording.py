"""Opt-in black-box recording for models created outside the native factory."""

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from slime_plugins.stackplanner.model_factory import (
    close_current_loop_client,
    make_openai_model_builder,
)


@pytest.mark.parametrize("enabled", [False, True])
def test_injected_actor_and_frozen_interface_records(monkeypatch, tmp_path, enabled):
    monkeypatch.setenv("SP_INTERFACE_CALLS_DIR", str(tmp_path))
    monkeypatch.setenv("SP_RECORD_INTERFACE_CALLS", str(int(enabled)))
    monkeypatch.delenv("CLASP_RECORD_INTERFACE_CALLS", raising=False)

    async def reply(request):
        return web.json_response(
            {
                "id": "reply",
                "object": "chat.completion",
                "model": "local",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "answer"},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    async def run():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", reply)
        async with TestServer(app) as server:
            try:
                for role, frozen in [("central", False), ("sp-researcher", True)]:
                    builder = make_openai_model_builder(
                        base_url=str(server.make_url("/v1")),
                        recover_qwen_tool_calls=frozen,
                        model_kwargs={"max_retries": 0, "streaming": False},
                    )
                    model = builder(
                        role=role,
                        session_id=None if frozen else "synthetic-routing-id",
                        requested_model="local",
                        run_id="run",
                        thread_id="thread",
                    )
                    for _ in range(2):
                        assert (await model.ainvoke("question")).content == "answer"
            finally:
                await close_current_loop_client()

    asyncio.run(run())
    files = list(tmp_path.rglob("interface_calls.jsonl"))
    if not enabled:
        assert not files
        return
    assert len(files) == 1
    text = files[0].read_text()
    assert "synthetic-routing-id" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert [r["role"] for r in rows] == [
        "central",
        "central",
        "sp-researcher",
        "sp-researcher",
    ]
    assert [r["session_call_index"] for r in rows] == [0, 1, 0, 1]
    assert [r["call_index"] for r in rows] == list(range(4))
    assert all(
        r["response"]["content"] == "answer" and r["finish_reason"] == "stop"
        for r in rows
    )
