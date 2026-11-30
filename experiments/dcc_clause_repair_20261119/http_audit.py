"""Opt-in wire observations for one isolated CLAUSE diagnostic process.

Enter before inference and leave after native children drain. Runtime files
contain public model messages and belong in private experiment storage, not Git.
No requests are sent here. Headers, credentials and reasoning fields are omitted.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
from uuid import uuid4

_OWNER = threading.Lock()
_MESSAGE_KEYS = ("role", "content", "name", "tool_call_id", "tool_calls", "refusal")
_REQUEST_KEYS = (
    "model", "tools", "tool_choice", "response_format", "temperature", "top_p",
    "top_k", "min_p", "repetition_penalty", "max_tokens", "max_completion_tokens", "stream", "seed",
    "chat_template_kwargs", "parallel_tool_calls",
)


def _message(value):
    result = {k: value[k] for k in _MESSAGE_KEYS if k in value}
    if isinstance(result.get("content"), list):
        result["content"] = [
            {k: part[k] for k in ("type", "text") if k in part}
            for part in result["content"] if part.get("type") in {"text", "input_text", "output_text"}
        ]
    if isinstance(result.get("tool_calls"), list):
        result["tool_calls"] = [
            {**{k: call[k] for k in ("id", "type") if k in call},
             "function": {k: call["function"][k] for k in ("name", "arguments") if k in call.get("function", {})}}
            for call in result["tool_calls"]
        ]
    return result


@contextmanager
def observe_http(directory):
    """Temporarily attach passive HTTP hooks to the existing loop-local clients.

    Use only in an explicitly isolated CLAUSE process: this temporarily wraps
    its model-client builder. Non-JSON/streaming responses remain unconsumed.
    Ordinary JSON response bytes are cached by httpx for the unchanged SDK read.
    """
    from slime_plugins.stackplanner import model_factory

    if not _OWNER.acquire(blocking=False):
        raise RuntimeError("HTTP observation already owns this diagnostic process")
    clients, lock = set(), threading.Lock()
    original = model_factory._loop_local_async_client
    state = {"request_events": 0, "response_events": 0, "recording_errors": []}

    def save(name, value):
        with open(Path(directory) / name, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as f:
            json.dump(value, f, ensure_ascii=False)

    def error(exc):
        with lock:
            state["recording_errors"].append(type(exc).__name__)

    async def request_hook(request):
        if not request.url.path.endswith("/chat/completions"):
            return
        try:
            identity = uuid4().hex
            request.extensions["dcc_clause_wire_identity"] = identity
            body = json.loads(request.content)
            data = {k: body[k] for k in _REQUEST_KEYS if k in body}
            data["messages"] = [_message(m) for m in body.get("messages", [])]
            save(identity + "-request.json", data)
            with lock:
                state["request_events"] += 1
        except Exception as exc:
            error(exc)

    async def response_hook(response):
        identity = response.request.extensions.get("dcc_clause_wire_identity")
        if identity is None:
            return
        try:
            data = {"status_code": response.status_code}
            if response.headers.get("content-type", "").split(";", 1)[0].strip() == "application/json":
                await response.aread()
                body = response.json()
                data.update({k: body[k] for k in ("id", "model", "usage") if k in body})
                data["choices"] = [
                    {"finish_reason": c.get("finish_reason"), "message": _message(c.get("message") or {})}
                    for c in body.get("choices", [])
                ]
            else:
                data["body_recorded"] = False
            save(identity + "-response.json", data)
            with lock:
                state["response_events"] += 1
        except Exception as exc:
            error(exc)

    def builder(**kwargs):
        client = original(**kwargs)
        with lock:
            if client not in clients:
                client.event_hooks["request"].append(request_hook)
                client.event_hooks["response"].append(response_hook)
                clients.add(client)
        return client

    try:
        Path(directory).mkdir(parents=True, mode=0o700, exist_ok=False)
        model_factory._loop_local_async_client = builder
        yield state
    finally:
        if model_factory._loop_local_async_client is builder:
            model_factory._loop_local_async_client = original
        for client in clients:
            client.event_hooks["request"].remove(request_hook)
            client.event_hooks["response"].remove(response_hook)
        _OWNER.release()
