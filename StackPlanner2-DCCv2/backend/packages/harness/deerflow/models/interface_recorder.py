"""Zero-intrusion black-box LLM interface call recorder for StackPlanner 2.0.

When ``SP_RECORD_INTERFACE_CALLS=1`` (or legacy ``CLASP_RECORD_INTERFACE_CALLS=1``)
is set in the environment, every model created via :func:`create_chat_model`
transparently records the exact wire-level ``(messages, tools, tool_choice,
response_format)`` request payload and assistant response (content, tool_calls,
finish_reason) across sync, async, and streaming invocations, tagged by role and
delegated ``action_id`` so downstream Harness-SFT prefix-tree builders can
reconstruct token-exact training trajectories without coupling to internal
middlewares.

When the environment variable is unset, ``create_chat_model`` returns the
original model class untouched with zero runtime overhead.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import re
import threading
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from deerflow.config.runtime_paths import runtime_home

logger = logging.getLogger(__name__)

_SAFE_BUCKET_RE = re.compile(r"[^A-Za-z0-9_.\-]+")

_ACTIVE_ROLLOUT_CTX: ContextVar[dict[str, Any] | None] = ContextVar("sp_active_rollout_ctx", default=None)
_IN_RECORDED_CALL: ContextVar[bool] = ContextVar("sp_in_recorded_call", default=False)
_LAST_WIRE_REQ: ContextVar[dict[str, Any] | None] = ContextVar("sp_last_wire_req", default=None)

_CLASS_CACHE_LOCK = threading.Lock()
_RECORDED_CLASS_CACHE: dict[type, type] = {}

_SEQ_LOCK = threading.Lock()
_LOG_CALL_SEQ: dict[str, int] = {}
_LOG_SESSION_SEQ: dict[tuple[str, str], int] = {}


def interface_recording_enabled() -> bool:
    """Return True when online gateway interface recording is enabled."""
    return os.environ.get("SP_RECORD_INTERFACE_CALLS") == "1" or os.environ.get("CLASP_RECORD_INTERFACE_CALLS") == "1"


def role_trace_recording_enabled() -> bool:
    """Return True when subagent state-level role trace recording is enabled."""
    return os.environ.get("SP_RECORD_ROLE_TRACES") == "1" or os.environ.get("CLASP_RECORD_ROLE_TRACES") == "1"


def _safe_bucket(raw: str | None) -> str:
    cleaned = _SAFE_BUCKET_RE.sub("_", str(raw or "").strip()).strip("._")
    return cleaned or "default-rollout"


@contextmanager
def sp_record_rollout(
    *,
    task_id: str | None = None,
    benchmark: str | None = None,
    thread_id: str | None = None,
    run_id: str | None = None,
    log_path: str | Path | None = None,
):
    """Optional context manager to scope recorded calls to a specific task/file.

    Concurrent coroutines or worker threads each inherit their own ``ContextVar``
    snapshot (including child subagent loops via ``copy_context()``), preventing
    cross-task log collisions. Calling this helper is optional: when omitted,
    the recorder automatically scopes files by LangGraph ``thread_id`` / ``run_id``.
    """
    current = dict(_ACTIVE_ROLLOUT_CTX.get() or {})
    if task_id is not None:
        current["task_id"] = str(task_id)
    if benchmark is not None:
        current["benchmark"] = str(benchmark)
    if thread_id is not None:
        current["thread_id"] = str(thread_id)
    if run_id is not None:
        current["run_id"] = str(run_id)
    if log_path is not None:
        current["log_path"] = Path(log_path)
    token = _ACTIVE_ROLLOUT_CTX.set(current)
    try:
        yield current
    finally:
        _ACTIVE_ROLLOUT_CTX.reset(token)


def _active_langgraph_config() -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    try:
        from langgraph.config import get_config

        cfg = get_config()
    except Exception:
        cfg = None
    if not isinstance(cfg, Mapping):
        return {}, {}
    configurable = cfg.get("configurable")
    metadata = cfg.get("metadata")
    return (
        configurable if isinstance(configurable, Mapping) else {},
        metadata if isinstance(metadata, Mapping) else {},
    )


def _resolve_default_base_dir() -> Path:
    explicit_dir = os.environ.get("SP_INTERFACE_CALLS_DIR")
    if explicit_dir:
        return Path(explicit_dir)
    return runtime_home() / "interface_calls"


def _resolve_rollout_target(model_self: Any) -> dict[str, Any]:
    ctx = _ACTIVE_ROLLOUT_CTX.get() or {}
    configurable, metadata = _active_langgraph_config()
    meta = getattr(model_self, "_sp_session_meta", None) or getattr(model_self, "_clasp_session_meta", None)
    meta_map = meta if isinstance(meta, Mapping) else {}

    thread_id = str(ctx.get("thread_id") or meta_map.get("thread_id") or configurable.get("thread_id") or metadata.get("thread_id") or "default-thread")
    run_id = str(ctx.get("run_id") or meta_map.get("run_id") or configurable.get("run_id") or metadata.get("run_id") or thread_id)
    task_id = str(ctx.get("task_id") or configurable.get("task_id") or configurable.get("sp_task_id") or metadata.get("task_id") or thread_id)
    benchmark = str(ctx.get("benchmark") or configurable.get("benchmark") or metadata.get("benchmark") or os.environ.get("SP_RECORD_BENCHMARK") or "sp_main")
    raw_log_path = ctx.get("log_path") or configurable.get("sp_interface_calls_path")
    if raw_log_path:
        log_path = Path(raw_log_path)
    else:
        bucket = _safe_bucket(task_id if task_id != "default-thread" else run_id)
        log_path = _resolve_default_base_dir() / bucket / "interface_calls.jsonl"
    return {
        "task_id": task_id,
        "benchmark": benchmark,
        "thread_id": thread_id,
        "run_id": run_id,
        "log_path": log_path,
    }


def parse_subagent_task_tag(text: str | None) -> tuple[str | None, str | None]:
    """Extract ``(action_id, normalized_subagent_role)`` from ``<sp-subagent-task>``."""
    tag = "<sp-subagent-task>"
    if not isinstance(text, str) or tag not in text:
        return None, None
    rest = text.split(tag, 1)[1].lstrip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(rest)
    except (ValueError, TypeError):
        return None, None
    if not isinstance(obj, Mapping):
        return None, None
    action_id = str(obj.get("action_id") or "") or None
    sub_type = str(obj.get("subagent_type") or "")
    role = (sub_type if sub_type.startswith("sp-") else f"sp-{sub_type}") if sub_type else None
    return action_id, role


def _resolve_session_and_role(model_self: Any, wire_req: Mapping[str, Any], run_id: str) -> tuple[str, str, str | None]:
    msgs = wire_req.get("messages") or []
    tools = wire_req.get("tools") or []
    sys_texts = [str(m.get("content") or "") for m in msgs if isinstance(m, Mapping) and m.get("role") == "system"]
    joined_sys = "\n".join(sys_texts)
    if not tools and ("Summarize" in joined_sys or "summary of the conversation" in joined_sys.lower()):
        return f"{run_id}::helper::summarizer", "helper_summarizer", None

    action_id: str | None = None
    parsed_sub_role: str | None = None
    for m in reversed(msgs):
        if not isinstance(m, Mapping) or m.get("role") != "user":
            continue
        body = m.get("content")
        if isinstance(body, list):
            body = "\n".join(str(p.get("text", "")) for p in body if isinstance(p, Mapping) and p.get("type") == "text")
        aid, srole = parse_subagent_task_tag(body if isinstance(body, str) else None)
        if aid or srole:
            action_id, parsed_sub_role = aid, srole
            break

    meta = getattr(model_self, "_sp_session_meta", None) or getattr(model_self, "_clasp_session_meta", None)
    if isinstance(meta, Mapping) and meta.get("role"):
        role = str(meta["role"])
        sid = f"{run_id}::sub::{action_id}" if action_id else str(meta.get("session_id") or f"{run_id}::sub::unknown")
        return sid, role, action_id
    if parsed_sub_role:
        sid = f"{run_id}::sub::{action_id or 'unknown'}"
        return sid, parsed_sub_role, action_id

    tool_names = [str((t.get("function") or {}).get("name") or "") for t in tools if isinstance(t, Mapping)]
    if any(n.startswith("sp_") for n in tool_names) or "StackPlanner" in joined_sys or "<sp-task-context>" in joined_sys or any("<sp-text-delivery-protocol>" in str(m.get("content") or "") for m in msgs if isinstance(m, Mapping)):
        return f"{run_id}::central", "central", None
    return f"{run_id}::helper::other", "helper_other", None


def _lc_message_to_wire(msg: Any) -> dict[str, Any]:
    if isinstance(msg, Mapping):
        return dict(msg)
    raw_content = getattr(msg, "content", "")
    if isinstance(raw_content, list):
        parts = [p if isinstance(p, str) else str(p.get("text", "")) for p in raw_content if isinstance(p, str) or (isinstance(p, Mapping) and p.get("type") == "text")]
        content = "\n".join(parts)
    else:
        content = "" if raw_content is None else str(raw_content)

    if isinstance(msg, SystemMessage):
        role = "system"
    elif isinstance(msg, HumanMessage):
        role = "user"
    elif isinstance(msg, AIMessage):
        role = "assistant"
    elif isinstance(msg, ToolMessage):
        role = "tool"
    else:
        msg_type = str(getattr(msg, "type", "user"))
        role = {"human": "user", "ai": "assistant"}.get(msg_type, msg_type)

    out: dict[str, Any] = {"role": role, "content": content}
    if getattr(msg, "name", None):
        out["name"] = str(msg.name)
    if role == "tool" and getattr(msg, "tool_call_id", None):
        out["tool_call_id"] = str(msg.tool_call_id)
    if role == "assistant":
        tcalls = []
        for idx, tc in enumerate(getattr(msg, "tool_calls", None) or []):
            if not isinstance(tc, Mapping):
                continue
            tcalls.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(tc.get("name") or ""),
                        "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                    },
                }
            )
        if tcalls:
            out["tool_calls"] = tcalls
    return out


def _fallback_wire_request(model_self: Any, messages: list[BaseMessage], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    wire_tools = []
    for tool in kwargs.get("tools") or []:
        if isinstance(tool, Mapping) and "function" in tool:
            wire_tools.append(dict(tool))
        else:
            try:
                wire_tools.append(convert_to_openai_tool(tool))
            except Exception:
                continue
    model_name = str(getattr(model_self, "model_name", None) or getattr(model_self, "model", None) or "")
    return {
        "model": model_name,
        "messages": [_lc_message_to_wire(m) for m in messages],
        "tools": wire_tools,
        "tool_choice": kwargs.get("tool_choice"),
        "response_format": kwargs.get("response_format"),
    }


def _prepare_call_record_line(
    model_self: Any,
    wire_req: dict[str, Any] | None,
    message: Any,
    finish_reason: str | None = None,
) -> tuple[Path, str] | None:
    if not interface_recording_enabled() or not isinstance(wire_req, dict) or message is None:
        return None
    if getattr(message, "invalid_tool_calls", None):
        return None
    add_kw = getattr(message, "additional_kwargs", None) or {}
    if isinstance(add_kw, Mapping) and (add_kw.get("error_type") or add_kw.get("refusal")):
        return None

    raw_content = getattr(message, "content", "")
    if isinstance(raw_content, list):
        parts = [p if isinstance(p, str) else str(p.get("text", "")) for p in raw_content if isinstance(p, str) or (isinstance(p, Mapping) and p.get("type") == "text")]
        content = "\n".join(parts)
    else:
        content = str(raw_content or "")

    tcalls_out = []
    for idx, tc in enumerate(getattr(message, "tool_calls", None) or []):
        if not isinstance(tc, Mapping):
            continue
        tcalls_out.append(
            {
                "id": str(tc.get("id") or f"call_{idx}"),
                "type": "function",
                "function": {
                    "name": str(tc.get("name") or ""),
                    "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                },
            }
        )
    if not content.strip() and not tcalls_out:
        return None

    resp_msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tcalls_out:
        resp_msg["tool_calls"] = tcalls_out

    target = _resolve_rollout_target(model_self)
    run_id = target["run_id"]
    log_path: Path = target["log_path"]
    log_key = str(log_path)
    session_id, role, action_id = _resolve_session_and_role(model_self, wire_req, run_id)
    req_clean = {
        "messages": wire_req.get("messages") or [],
        "tools": wire_req.get("tools") or [],
        "tool_choice": wire_req.get("tool_choice"),
        "response_format": wire_req.get("response_format"),
    }
    model_label = str(wire_req.get("model") or getattr(model_self, "model_name", None) or getattr(model_self, "model", None) or "")
    with _SEQ_LOCK:
        call_idx = _LOG_CALL_SEQ.get(log_key, 0)
        _LOG_CALL_SEQ[log_key] = call_idx + 1
        s_key = (log_key, session_id)
        s_idx = _LOG_SESSION_SEQ.get(s_key, 0)
        _LOG_SESSION_SEQ[s_key] = s_idx + 1

    rec = {
        "task_id": target["task_id"],
        "benchmark": target["benchmark"],
        "thread_id": target["thread_id"],
        "run_id": run_id,
        "session_id": session_id,
        "action_id": action_id,
        "role": role,
        "call_index": call_idx,
        "session_call_index": s_idx,
        "model": model_label,
        "finish_reason": finish_reason,
        "request": req_clean,
        "response": resp_msg,
    }
    return log_path, json.dumps(rec, ensure_ascii=False) + "\n"


def _append_line_sync(path: Path, line: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _SEQ_LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
    except Exception:
        logger.debug("Interface call record write failed", exc_info=True)


class _BaseInterfaceRecordingMixin:
    """LangChain BaseChatModel mixin capturing sync/async/streaming calls."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not interface_recording_enabled() or _IN_RECORDED_CALL.get():
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)  # type: ignore[misc]
        tok = _IN_RECORDED_CALL.set(True)
        _LAST_WIRE_REQ.set(None)
        try:
            res = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)  # type: ignore[misc]
            if res.generations:
                gen = res.generations[0]
                fin = (gen.generation_info or {}).get("finish_reason") or getattr(gen.message, "response_metadata", {}).get("finish_reason")
                wire_req = _LAST_WIRE_REQ.get() or _fallback_wire_request(self, messages, kwargs)
                prepared = _prepare_call_record_line(self, wire_req, gen.message, fin)
                if prepared is not None:
                    _append_line_sync(*prepared)
            return res
        finally:
            _IN_RECORDED_CALL.reset(tok)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if not interface_recording_enabled() or _IN_RECORDED_CALL.get():
            return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)  # type: ignore[misc]
        tok = _IN_RECORDED_CALL.set(True)
        _LAST_WIRE_REQ.set(None)
        try:
            res = await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)  # type: ignore[misc]
            if res.generations:
                gen = res.generations[0]
                fin = (gen.generation_info or {}).get("finish_reason") or getattr(gen.message, "response_metadata", {}).get("finish_reason")
                wire_req = _LAST_WIRE_REQ.get() or _fallback_wire_request(self, messages, kwargs)
                prepared = _prepare_call_record_line(self, wire_req, gen.message, fin)
                if prepared is not None:
                    await asyncio.to_thread(_append_line_sync, *prepared)
            return res
        finally:
            _IN_RECORDED_CALL.reset(tok)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[Any]:
        if not interface_recording_enabled() or _IN_RECORDED_CALL.get():
            yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)  # type: ignore[misc]
            return
        tok = _IN_RECORDED_CALL.set(True)
        _LAST_WIRE_REQ.set(None)
        acc = None
        completed_clean = False
        try:
            for chunk in super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs):  # type: ignore[misc]
                acc = chunk if acc is None else acc + chunk
                yield chunk
            completed_clean = True
        finally:
            if completed_clean and acc is not None:
                fin = (acc.generation_info or {}).get("finish_reason") or getattr(acc.message, "response_metadata", {}).get("finish_reason")
                wire_req = _LAST_WIRE_REQ.get() or _fallback_wire_request(self, messages, kwargs)
                prepared = _prepare_call_record_line(self, wire_req, acc.message, fin)
                if prepared is not None:
                    _append_line_sync(*prepared)
            _IN_RECORDED_CALL.reset(tok)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs) -> AsyncIterator[Any]:
        if not interface_recording_enabled() or _IN_RECORDED_CALL.get():
            async for chunk in super()._astream(messages, stop=stop, run_manager=run_manager, **kwargs):  # type: ignore[misc]
                yield chunk
            return
        tok = _IN_RECORDED_CALL.set(True)
        _LAST_WIRE_REQ.set(None)
        acc = None
        completed_clean = False
        try:
            async for chunk in super()._astream(messages, stop=stop, run_manager=run_manager, **kwargs):  # type: ignore[misc]
                acc = chunk if acc is None else acc + chunk
                yield chunk
            completed_clean = True
        finally:
            if completed_clean and acc is not None:
                fin = (acc.generation_info or {}).get("finish_reason") or getattr(acc.message, "response_metadata", {}).get("finish_reason")
                wire_req = _LAST_WIRE_REQ.get() or _fallback_wire_request(self, messages, kwargs)
                prepared = _prepare_call_record_line(self, wire_req, acc.message, fin)
                if prepared is not None:
                    await asyncio.to_thread(_append_line_sync, *prepared)
            _IN_RECORDED_CALL.reset(tok)


class _OpenAIInterfaceRecordingMixin(_BaseInterfaceRecordingMixin):
    """Captures exact wire JSON payloads on OpenAI-compatible providers."""

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)  # type: ignore[misc]
        if interface_recording_enabled() and isinstance(payload, dict):
            _LAST_WIRE_REQ.set(copy.deepcopy(payload))
        return payload


def wrap_recorded_model_class(model_class: type) -> type:
    """Return a cached recording subclass of ``model_class``."""
    if issubclass(model_class, _BaseInterfaceRecordingMixin):
        return model_class
    with _CLASS_CACHE_LOCK:
        cached = _RECORDED_CLASS_CACHE.get(model_class)
        if cached is not None:
            return cached
        mixin = _OpenAIInterfaceRecordingMixin if hasattr(model_class, "_get_request_payload") else _BaseInterfaceRecordingMixin
        wrapped = type(
            f"Recorded{model_class.__name__}",
            (mixin, model_class),
            {"__module__": model_class.__module__},
        )
        _RECORDED_CLASS_CACHE[model_class] = wrapped
        return wrapped


async def record_subagent_completion_async(
    *,
    executor: Any,
    task_prompt: str,
    final_state: Any,
    final_tools: list[Any] | None,
    result: Any,
) -> None:
    """Record subagent stop_reason metadata and optional full role traces asynchronously."""
    rec_interface = interface_recording_enabled()
    rec_roles = role_trace_recording_enabled()
    if not rec_interface and not rec_roles:
        return

    if rec_interface:
        action_id, _ = parse_subagent_task_tag(task_prompt)
        proxy = type("_MetaCarrier", (), {"_sp_session_meta": {"thread_id": executor.thread_id, "run_id": executor.run_id}})()
        target = _resolve_rollout_target(proxy)
        outcome_path = target["log_path"].parent / "subagent_outcomes.jsonl"
        status_val = getattr(getattr(result, "status", None), "value", None) or str(getattr(result, "status", ""))
        outcome_line = (
            json.dumps(
                {
                    "task_id": target["task_id"],
                    "benchmark": target["benchmark"],
                    "thread_id": executor.thread_id or target["thread_id"],
                    "run_id": executor.run_id or target["run_id"],
                    "trace_id": executor.trace_id,
                    "action_id": action_id,
                    "role": executor.config.name,
                    "status": status_val,
                    "stop_reason": getattr(result, "stop_reason", None),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        await asyncio.to_thread(_append_line_sync, outcome_path, outcome_line)

    if rec_roles:
        rt_dir = runtime_home() / "role_traces"
        msgs_dump = [m.model_dump(mode="json") if hasattr(m, "model_dump") else str(m) for m in (final_state.get("messages") or [])] if isinstance(final_state, Mapping) else []
        tools_dump = []
        for tool in final_tools or []:
            try:
                tools_dump.append(convert_to_openai_tool(tool))
            except Exception:
                continue
        role_line = (
            json.dumps(
                {
                    "thread_id": executor.thread_id,
                    "run_id": executor.run_id,
                    "trace_id": executor.trace_id,
                    "role": executor.config.name,
                    "stop_reason": getattr(result, "stop_reason", None),
                    "final_result": getattr(result, "result", None),
                    "tools": tools_dump,
                    "messages": msgs_dump,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        role_path = rt_dir / f"{_safe_bucket(executor.thread_id or executor.trace_id)}.jsonl"
        await asyncio.to_thread(_append_line_sync, role_path, role_line)
