"""Loop owner cleanup with native HTTPX/TCP stream objects over local socketpairs."""
from __future__ import annotations

import ast
import asyncio
import gc
from pathlib import Path
import socket
import threading
import weakref

import httpx
import pytest
from anyio._backends._asyncio import SocketStream, StreamProtocol
from httpcore._backends.anyio import AnyIOBackend, AnyIOStream

from slime_plugins.stackplanner import model_factory as module


@pytest.fixture
def local_http(monkeypatch):
    # Native TCP uses these exact stream/protocol classes. Only the dial is
    # replaced by AF_UNIX socketpair; no DNS, external network or model server.
    stopped = threading.Event()
    sockets, threads = [], []

    def serve(sock):
        sock.settimeout(0.1)
        data = b""
        try:
            while not stopped.is_set():
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    return
                data += chunk
                while b"\r\n\r\n" in data:
                    _, data = data.split(b"\r\n\r\n", 1)
                    sock.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        except OSError:
            pass
        finally:
            sock.close()

    async def connect(self, *args, **kwargs):
        client, server = socket.socketpair()
        sockets.extend((client, server))
        thread = threading.Thread(target=serve, args=(server,))
        threads.append(thread)
        thread.start()
        transport, protocol = await asyncio.get_running_loop().create_connection(StreamProtocol, sock=client)
        transport.pause_reading()
        return AnyIOStream(SocketStream(transport, protocol))

    real_client = httpx.AsyncClient
    monkeypatch.setattr(AnyIOBackend, "connect_tcp", connect)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(trust_env=False, **kwargs))
    assert not module._LOOP_ASYNC_CLIENTS
    try:
        yield
    finally:
        cache_empty = not module._LOOP_ASYNC_CLIENTS
        module._LOOP_ASYNC_CLIENTS.clear()
        stopped.set()
        for sock in sockets:
            sock.close()
        for thread in threads:
            thread.join(timeout=2)
        assert not any(thread.is_alive() for thread in threads)
        assert cache_empty


async def request():
    client = module._loop_local_async_client(timeout=2)
    response = await client.get("http://fixture.invalid/probe")
    assert response.status_code == 200 and response.text == "ok"
    return client


def test_empty_owner_cleanup_is_idempotent():
    async def owner():
        await module.close_current_loop_client()
        await module.close_current_loop_client()
    asyncio.run(owner())


def test_shared_loop_reuses_client_until_explicit_owner_cleanup(local_http):
    async def owner():
        loop = weakref.ref(asyncio.get_running_loop())
        first, second = await asyncio.gather(request(), request())
        assert first is second and not first.is_closed
        assert len(module._LOOP_ASYNC_CLIENTS) == 1
        await module.close_current_loop_client()
        assert first.is_closed and not module._LOOP_ASYNC_CLIENTS
        await module.close_current_loop_client()
        return loop
    loop = asyncio.run(owner())
    gc.collect()
    assert loop() is None


def test_cleanup_does_not_close_another_loop_client(local_http):
    first, second = asyncio.new_event_loop(), asyncio.new_event_loop()
    try:
        one = first.run_until_complete(request())
        two = second.run_until_complete(request())
        second.run_until_complete(module.close_current_loop_client())
        assert two.is_closed and not one.is_closed
        assert list(module._LOOP_ASYNC_CLIENTS) == [first]
        first.run_until_complete(module.close_current_loop_client())
        assert one.is_closed and not module._LOOP_ASYNC_CLIENTS
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("outcome", ["returned", "failed", "cancelled"])
def test_benchmark_temporary_loop_owner_closes_on_every_exit(local_http, outcome):
    path = Path(module.__file__).with_name("benchmark_training.py")
    if not path.exists():
        pytest.skip("This branch has no DCC benchmark owner")
    tree = ast.parse(path.read_text())
    assert any(isinstance(node, ast.ImportFrom) and node.module == "model_factory"
               and any(name.name == "close_current_loop_client" for name in node.names) for node in tree.body)
    # Execute the unchanged actual owner function body without importing the
    # optional training/runtime modules needed by the complete benchmark file.
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_run_isolated")
    clients = []
    async def run_local(*args):
        clients.append(await request())
        if outcome == "failed":
            raise ValueError("synthetic episode failure")
        if outcome == "cancelled":
            raise asyncio.CancelledError()
        return "unchanged result"
    namespace = {"asyncio": asyncio, "_run_local": run_local, "_load_training_config": object,
                 "close_current_loop_client": module.close_current_loop_client}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    if outcome == "returned":
        assert namespace["_run_isolated"](None, None, False) == "unchanged result"
    else:
        with pytest.raises(ValueError if outcome == "failed" else asyncio.CancelledError):
            namespace["_run_isolated"](None, None, False)
    assert len(clients) == 1 and clients[0].is_closed
    assert not module._LOOP_ASYNC_CLIENTS
