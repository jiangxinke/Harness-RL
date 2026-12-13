"""Native benchmark retrieval lifecycle, without network access."""

import asyncio
import json
import weakref
from types import SimpleNamespace

import pytest
from dcc_harness import search_r1, tools
from dcc_harness.evaluation import benchmark_tools
from slime_plugins.stackplanner.benchmark_data import training_bundle_scope


def _episode(bundle):
    task = SimpleNamespace(benchmark="widesearch")
    return training_bundle_scope(task, {"dcc_bundle": {"path": str(bundle)}}, {"bundle": str(bundle)})


def test_web_failures_and_pages_are_episode_local(tmp_path, monkeypatch):
    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path))
    clients = []

    class Provider:
        def __init__(self):
            clients.append(weakref.ref(self))

        async def web_search(self, query):
            if query == "down":
                raise tools.InfrastructureError("provider unavailable")
            return {"results": []}

    monkeypatch.setattr(benchmark_tools, "WebTools", Provider)

    async def run(user, query):
        runtime = SimpleNamespace(context={"thread_id": "shared", "user_id": user}, config={})
        with _episode(tmp_path):
            await asyncio.sleep(0)
            for _ in range(2):
                result = json.loads(await benchmark_tools._invoke("web_search", runtime, {"query": query}))
                assert result["retryable"] is (query == "down")
            if query == "down":
                raise TimeoutError("later policy deadline")
            runtime.context["user_id"] = "other"
            await benchmark_tools._invoke("web_search", runtime, {"query": query})
            # Malformed policy offsets stay ordinary tool errors.
            invalid = await benchmark_tools._invoke("web_fetch", runtime, {"url": "invalid#sp-read-start=x"})
            assert "error" in json.loads(invalid)

    async def check():
        outer = search_r1.SEARCH_R1_FAILURES.get()
        results = await asyncio.gather(run("same", "down"), run("same", "empty"), return_exceptions=True)
        assert isinstance(results[0], benchmark_tools.SearchUnavailable)
        assert results[1] is None and len(clients) == 3
        assert search_r1.SEARCH_R1_FAILURES.get() is outer
        await run("same", "empty")
        assert len(clients) == 5 and all(ref() is None for ref in clients)
        with pytest.raises(asyncio.CancelledError), _episode(tmp_path):
            raise asyncio.CancelledError

    asyncio.run(check())


def test_parallel_page_readers_keep_distinct_windows(monkeypatch):
    url = "https://example.org/data"
    downloads = []

    def download(source):
        downloads.append(source)
        return b"aaaabbbbcccc", "text/plain", "utf-8"

    monkeypatch.setattr(tools, "_download_public", download)

    async def read():
        client = tools.WebTools(max_text_window_chars=4)
        results = await asyncio.gather(*(client.fetch_url(url, start=start) for start in (0, 4, 8)))
        assert [item["text"] for item in results] == ["aaaa", "bbbb", "cccc"]
        assert downloads == [url] and not client._loading

    asyncio.run(read())


def test_cancelling_one_reader_does_not_cancel_another(monkeypatch):
    url = "https://example.org/data"

    async def read():
        client = tools.WebTools()
        started, ready = asyncio.Event(), asyncio.Event()

        async def load(source):
            started.set()
            await ready.wait()
            client.pages[source] = "complete"

        monkeypatch.setattr(client, "_load_page", load)
        first = asyncio.create_task(client.fetch_url(url))
        await started.wait()
        second = asyncio.create_task(client.fetch_url(url))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        ready.set()
        assert (await second)["text"] == "complete"
        assert not client._loading

    asyncio.run(read())
