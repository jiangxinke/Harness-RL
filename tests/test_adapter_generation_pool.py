"""The adapter limits in-flight generations, independent of tool waits."""

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from slime.agent.adapters.common import Session, call_sglang_generate
from slime.agent.adapters.openai import OpenAIAdapter


@pytest.mark.asyncio
async def test_adapter_reuses_one_slot_across_episodes_and_aborts_only_sent_requests():
    calls, aborted = [], []
    busy, release, tool, resume = (asyncio.Event() for _ in range(4))

    async def generate(request):
        sid = request.headers["X-SMG-Routing-Key"]
        rid = (await request.json())["rid"]
        calls.append((sid, rid, request.transport))
        if sid in ("first", "cancel"):
            busy.set()
            await release.wait()
        return web.json_response({"meta_info": {
            "id": rid, "output_token_logprobs": [[-0.1, 12]], "finish_reason": {"type": "stop"},
        }})

    async def abort(request):
        aborted.append((await request.json())["rid"])
        return web.json_response({})

    app = web.Application()
    app.router.add_post("/generate", generate)
    app.router.add_post("/abort_request", abort)
    async with TestServer(app) as server:
        adapter = OpenAIAdapter(tokenizer=None, sglang_url=str(server.make_url("")), max_concurrent_generations=1)

        async def turn(sid):
            return await call_sglang_generate([11], Session(), {}, adapter=adapter, session_id=sid)

        async def episode():
            await turn("first")
            tool.set()
            await resume.wait()
            await turn("first-again")

        runner = web.AppRunner(adapter.app)
        await runner.setup()
        client = adapter._generation_client
        try:
            first = asyncio.create_task(episode())
            await asyncio.wait_for(busy.wait(), 2)
            queued = asyncio.create_task(turn("queued"))
            await asyncio.sleep(0)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            assert not aborted

            second = asyncio.create_task(turn("second"))
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(tool.wait(), 2)
            await asyncio.wait_for(second, 2)
            assert not first.done() and calls[0][2] is calls[1][2]
            resume.set()
            await asyncio.wait_for(first, 2)

            busy.clear()
            release.clear()
            active = asyncio.create_task(turn("cancel"))
            await asyncio.wait_for(busy.wait(), 2)
            stale = asyncio.create_task(turn("stale"))
            await asyncio.sleep(0)
            await adapter.shutdown_session("stale")
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(active, 2)
            with pytest.raises(RuntimeError, match="session closed"):
                await asyncio.wait_for(stale, 2)
            assert aborted == [calls[-1][1]]
            assert [sid for sid, _, _ in calls] == ["first", "second", "first-again", "cancel"]
        finally:
            release.set()
            resume.set()
            await runner.cleanup()
        assert client.closed and adapter._generation_client is None
        # A utility caller with no running adapter still owns its own session.
        assert (await turn("direct")).output_ids == [12]
