"""Episode-local observation of model calls and tool receipts for replay."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from copy import deepcopy
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage, convert_to_openai_messages
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.config import get_config
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from deerflow.agents.middlewares.read_before_write_middleware import READ_MARK_KEY
from deerflow.agents.middlewares.tool_result_meta import TOOL_META_KEY
from deerflow.agents.middlewares.web_search_budget_middleware import web_search_limits

current_decision = ContextVar("sp_trace_decision", default=None)

DECISION_HEADER = "X-StackPlanner-Decision-Id"
TraceObserver = Callable[[dict[str, Any]], None]


def _message(message: BaseMessage) -> dict[str, Any]:
    record = {"type": message.type, "id": message.id, "name": message.name, "content": deepcopy(message.content)}
    info = message.additional_kwargs
    if info.get("hide_from_ui"):
        record["framework_message"] = True
    control = info.get("stackplanner")
    if isinstance(control, Mapping) and control.get("action_id"):
        record["action_id"] = control["action_id"]
    if isinstance(message, AIMessage):
        record.update(
            tool_calls=deepcopy(message.tool_calls),
            invalid_tool_calls=deepcopy(message.invalid_tool_calls),
            finish_reason=message.response_metadata.get("finish_reason"),
        )
        if info.get("stackplanner_generated"):
            record["framework_message"] = True
    elif isinstance(message, ToolMessage):
        tool_meta = info.get(TOOL_META_KEY)
        status = tool_meta.get("status") if isinstance(tool_meta, Mapping) else None
        status = status or message.status
        record.update(tool_call_id=message.tool_call_id, status=status)
        body = message.content
        if isinstance(body, str) and any(marker in body for marker in (
            "...<truncated>", "[truncated: showing first ", "chars omitted from this preview.",
            "output. Persistent storage unavailable.", "Results truncated. Narrow the path",
        )):
            record["truncated"] = True
        mark = info.get(READ_MARK_KEY)
        if isinstance(mark, Mapping):
            record.update(source=mark.get("path"), version=mark.get("hash"))
        if info.get("source_tool_call_id"):
            record["source_tool_call_id"] = info["source_tool_call_id"]
    return record


def _state_messages(state: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [_message(message) for message in (state or {}).get("messages", []) if isinstance(message, BaseMessage)]


def memory_origins(state):
    stack = state.get("sp_task_memory")
    entries = stack.get("entries", ()) if isinstance(stack, Mapping) else ()
    return {row["id"]: row["metadata"]["action_id"] for row in entries
            if isinstance(row, Mapping) and row.get("id") and isinstance(row.get("metadata"), Mapping)
            and row["metadata"].get("action_id") and row.get("action") == "observe"}


def record_central_scope_end(observer: TraceObserver, state: Mapping[str, Any]) -> None:
    # SP terminal controls can jump directly to END without an after_agent hook.
    result = state.get("sp_last_handler_result")
    next_step = result.get("next_step") if isinstance(result, Mapping) else None
    status = {"error_fatal": "failed", "interrupt": "interrupted"}.get(next_step, "completed")
    observer({"kind": "scope_end", "scope": "central", "role": "central", "status": status, "messages": _state_messages(state)})


def _step_budget() -> int | None:
    config = get_config()
    step = config.get("metadata", {}).get("langgraph_step")
    limit = config.get("recursion_limit")
    return max(0, limit - step + 1) if isinstance(step, int) and isinstance(limit, int) else None


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _bounded_receipts(request, tools):
    """Budget the effective model view, including tool schemas and the next reply."""
    window = (request.model.metadata or {}).get("sp_context_window")
    profile_window = (getattr(request.model, "profile", None) or {}).get("max_input_tokens")
    if window and isinstance(profile_window, int) and profile_window > 0:
        window = min(window, profile_window)
    if not window:
        return request, {}
    reserve = (request.model_settings.get("max_completion_tokens") or request.model_settings.get("max_tokens")
               or getattr(request.model, "max_tokens", None) or 1)
    messages = list(request.messages)
    indexes = [i for i, msg in enumerate(messages) if isinstance(msg, ToolMessage)]
    if not indexes:
        return request, {"window": window, "response_reserve": reserve, "truncated_calls": []}
    # Count the serialized tool envelopes, call arguments, and schemas too.
    # Use a conservative byte bound for endpoints without a token counter.
    def tokens(text):
        try:
            return request.model.get_num_tokens(text)
        except (ImportError, KeyError, NotImplementedError, ValueError, OSError):
            return len(text.encode("utf-8"))

    base = [msg.model_copy(update={"content": ""}) if isinstance(msg, ToolMessage) else msg for msg in messages]
    if request.system_message:
        base.insert(0, request.system_message)
    wire = {"messages": convert_to_openai_messages(base), "tools": tools, "tool_choice": request.tool_choice}
    overhead = tokens(json.dumps(wire, ensure_ascii=False)) + 8 * len(base) + 32
    remaining = max(0, window - reserve - overhead)
    diagnostics = {"window": window, "response_reserve": reserve, "base_tokens": overhead,
                   "receipt_tokens_available": remaining, "overflow": overhead + reserve > window,
                   "truncated_calls": []}
    def cost(value):
        return tokens(json.dumps(value, ensure_ascii=False)) if value else 0

    for index in reversed(indexes):
        msg = messages[index]
        body = msg.content

        if cost(body) > remaining:
            diagnostics["truncated_calls"].append(msg.tool_call_id)
            # Preserve complete references inside the JSON delegate envelope.
            # Cutting arbitrary bytes inside it would hide every surviving quote.
            replacement = ""
            if msg.name == "sp_delegate" and isinstance(body, str):
                try:
                    payload = json.loads(body)
                except (ValueError, RecursionError):
                    payload = None
                if isinstance(payload, dict):
                    minimal = {k: payload[k] for k in ("action_type", "completion_status", "stop_reason") if k in payload}
                    result = str(payload.get("result") or "")
                    lo, hi = 0, len(result)
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        compact = json.dumps({**minimal, "result": result[:mid] + "...<truncated>"}, ensure_ascii=False)
                        if cost(compact) <= remaining:
                            replacement = compact
                            lo = mid + 1
                        else:
                            hi = mid - 1
            elif isinstance(body, str):
                lo, hi = 0, len(body)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if cost(body[:mid] + "\n...<truncated>") <= remaining:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo:
                    replacement = body[:lo] + "\n...<truncated>"
            body = replacement
            messages[index] = msg.model_copy(update={"content": body})
        remaining -= cost(body)
    return request.override(messages=messages), diagnostics


class SPTrainingTraceScope:
    """Coordinates the model and tool middleware for one real agent invocation."""

    def __init__(
        self,
        *,
        observer: TraceObserver,
        scope: str,
        role: str,
        parent_action_id: str | None = None,
        task_id: str | None = None,
        assignment: tuple[str, str] | None = None,
        max_parallel_delegates: int | None = None,
        passive: bool = False,
    ) -> None:
        self.passive = passive
        self.observer = observer
        self.scope = scope
        self.role = role
        self.parent_action_id = parent_action_id
        self.task_id = task_id
        # Preserve the delegated objective and acceptance criteria while
        # allowing inconsequential whitespace changes across episodes.
        self.assignment = _digest(tuple(" ".join(part.split()) for part in assignment)) if assignment is not None else None
        self.max_parallel_delegates = max_parallel_delegates
        self._lock = threading.Lock()
        self._owners: dict[str, str | None] = {}
        self._pending: set[str] = set()
        self._undelivered: set[str] = set()
        self._visible: set[tuple] = set()

    def emit(self, kind: str, **event: Any) -> None:
        self.observer(
            {
                "kind": kind,
                "scope": self.scope,
                "role": self.role,
                "parent_action_id": self.parent_action_id,
                "task_id": self.task_id,
                **event,
            }
        )

    def finish(self, state: Mapping[str, Any] | None, *, status: str, stop_reason: str | None) -> None:
        self.emit("scope_end", messages=_state_messages(state), status=status, stop_reason=stop_reason)

    def begin_model(self, request: ModelRequest) -> tuple[str, ModelRequest]:
        decision_id = uuid.uuid4().hex
        model_metadata = request.model.metadata or {}
        actor = model_metadata.get("stackplanner_actor") is True
        if actor and not self.passive:
            settings = dict(request.model_settings)
            settings["extra_headers"] = {**(settings.get("extra_headers") or {}), DECISION_HEADER: decision_id}
            request = request.override(model_settings=settings)

        tools = [convert_to_openai_tool(tool) for tool in request.tools]
        receipt_budget = {}
        if not self.passive:
            request, receipt_budget = _bounded_receipts(request, tools)
        names = [tool.get("function", {}).get("name") or tool.get("name") or tool.get("type") for tool in tools]
        state = request.state
        conditions = {
            "role": self.role,
            "model": getattr(request.model, "model_name", None),
            "backend": "actor" if actor else "frozen",
            "tool_permissions": _digest(tools),
            "tool_choice": deepcopy(request.tool_choice) if request.tool_choice is not None else ("auto" if tools else "none"),
            "remaining_graph_steps": _step_budget(),
        }
        if self.role == "central":
            central_limit = state.get("sp_max_loop_iterations")
            central_attempts = state.get("sp_decision_attempts") or 0
            conditions["remaining_model_calls"] = max(0, central_limit - central_attempts) if isinstance(central_limit, int) else None
            conditions["parallel_delegation_limit"] = self.max_parallel_delegates
        if self.assignment is not None:
            conditions["delegated_assignment"] = self.assignment
        if "web_search" in names:
            conditions["web_search"] = web_search_limits(list(state.get("messages", [])))
        first_visible = []
        with self._lock:
            for message in request.messages:
                if isinstance(message, ToolMessage):
                    receipt = message.tool_call_id, _digest(message.content)
                    if receipt not in self._visible:
                        first_visible.append({"tool_call_id": message.tool_call_id, "content_digest": receipt[1],
                                              "origin_decision_id": self._owners.get(message.additional_kwargs.get("source_tool_call_id") or message.tool_call_id)})
                        self._visible.add(receipt)
                    self._undelivered.discard(message.tool_call_id)
                    self._undelivered.discard(message.additional_kwargs.get("source_tool_call_id"))
            pending = sorted(self._pending | self._undelivered)
        self.emit(
            "model_request",
            decision_id=decision_id,
            effective_history=True,
            memory_origins=memory_origins(request.state),
            first_visible_receipts=first_visible,
            messages=[_message(message) for message in request.messages],
            system=_message(request.system_message) if request.system_message is not None else None,
            tools=names,
            conditions=conditions,
            pending_calls=pending,
            receipt_budget=receipt_budget,
        )
        return decision_id, request

    def model_error(self, decision_id, error):
        message = str(error).lower()
        overflow = any(marker in message for marker in ("maximum context length", "context_length_exceeded", "context window", "prompt is too long", "max_context_tokens"))
        self.emit("model_error", decision_id=decision_id, error_type=type(error).__name__, context_overflow=overflow)

    def record_model(self, decision_id: str, response: ModelResponse) -> None:
        messages = [_message(message) for message in response.result if isinstance(message, AIMessage)]
        with self._lock:
            for message in messages:
                for call in message["tool_calls"]:
                    if call.get("id"):
                        prior = self._owners.get(call["id"], decision_id)
                        self._owners[call["id"]] = None if self.passive and prior != decision_id else decision_id
                        self._undelivered.add(call["id"])
        self.emit("model_response", decision_id=decision_id, messages=messages)

    def begin_tool(self, request: ToolCallRequest) -> tuple[str | None, dict[str, Any]]:
        call = deepcopy(dict(request.tool_call))
        call_id = call.get("id")
        with self._lock:
            decision_id = self._owners.get(call_id)
            if call_id:
                self._pending.add(call_id)
        self.emit("tool_start", decision_id=decision_id, call=call)
        return decision_id, call

    def finish_tool(self, decision_id: str | None, call: dict[str, Any], result: ToolMessage | Command | None) -> None:
        call_id = call.get("id")
        with self._lock:
            self._pending.discard(call_id)
        if isinstance(result, ToolMessage):
            messages = [_message(result)]
        elif isinstance(result, Command) and isinstance(result.update, Mapping):
            messages = _state_messages(result.update)
        else:
            messages = []
        self.emit(
            "tool_result",
            decision_id=decision_id,
            call=call,
            receipts=[message for message in messages if message.get("tool_call_id") == call_id and call_id],
            execution_messages=messages,
        )


class SPTrainingModelTrace(AgentMiddleware):
    """Innermost model wrapper observes the effective request and sampled reply."""

    def __init__(self, trace: SPTrainingTraceScope) -> None:
        super().__init__()
        self.trace = trace

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        decision_id, request = self.trace.begin_model(request)
        token = current_decision.set(decision_id)
        try:
            response = handler(request)
        except Exception as exc:
            self.trace.model_error(decision_id, exc)
            raise
        finally:
            current_decision.reset(token)
        self.trace.record_model(decision_id, response)
        return response

    async def awrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
        decision_id, request = self.trace.begin_model(request)
        token = current_decision.set(decision_id)
        try:
            response = await handler(request)
        except Exception as exc:
            self.trace.model_error(decision_id, exc)
            raise
        finally:
            current_decision.reset(token)
        self.trace.record_model(decision_id, response)
        return response


class SPTrainingToolTrace(AgentMiddleware):
    """Outermost tool wrapper includes guard responses and native SP commands."""

    def __init__(self, trace: SPTrainingTraceScope) -> None:
        super().__init__()
        self.trace = trace

    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]) -> ToolMessage | Command:
        decision_id, call = self.trace.begin_tool(request)
        result = None
        try:
            result = handler(request)
            return result
        finally:
            self.trace.finish_tool(decision_id, call, result)

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]
    ) -> ToolMessage | Command:
        decision_id, call = self.trace.begin_tool(request)
        result = None
        try:
            result = await handler(request)
            return result
        finally:
            self.trace.finish_tool(decision_id, call, result)
