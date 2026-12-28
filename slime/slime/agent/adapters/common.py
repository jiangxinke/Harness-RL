"""Shared adapter primitives for token-capturing agent rollouts.

A protocol adapter (Anthropic / OpenAI) subclasses BaseAdapter and fills in the
wire-specific hooks (_register_routes, _session_id, _translate, _build_reply,
_respond, and optionally _preprocess_body) plus a few class attributes (logger,
log_prefix, max_token_keys, stop_keys). The session lifecycle, per-sid turn cap,
inflight-task bookkeeping and the one-turn _run_turn pipeline are inherited.

flatten_content, tool_call_dict and manager_finish_reason cover the parts both
protocols handle identically.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import aiohttp
from aiohttp import web

from slime.agent.parsing import parse_model_output
from slime.agent.trajectory import ExactTrajectoryManager, TrajectoryManager, TurnRecord
from slime.backends.sglang_utils.response import parse_generate_response
from slime.utils.types import Sample


__all__ = ["TurnRecord"]


@dataclasses.dataclass
class Session:
    """Per-sid adapter state: sampling defaults and context budget.

    Trajectory state lives in the shared TrajectoryManager (BaseAdapter.manager),
    not here.
    """

    sampling_defaults: dict = dataclasses.field(default_factory=dict)
    max_context_tokens: int = 0
    # Explicit runtime context owned by the caller that opened the session.
    # Structured annotators must never infer policy role from an opaque sid.
    annotation_context: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Reply:
    """Output of an adapter's _build_reply, consumed by _run_turn.

    manager_message and finish_reason feed record_turn and the debug callback;
    wire is opaque to the pipeline and only the adapter's own _respond reads it.
    """

    manager_message: dict
    finish_reason: str
    wire: Any


def _render_token_ids(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None,
    add_generation_prompt: bool = True,
    template_kwargs: dict | None = None,
) -> list[int]:
    """Render a chat-message list to token ids with the served chat template."""
    enc = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        **(template_kwargs or {}),
    )
    ids = enc["input_ids"] if hasattr(enc, "__getitem__") and "input_ids" in enc else enc
    return list(ids)


def flatten_content(c: Any) -> str:
    """Flatten a wire content value into a chat-template string.

    Handles both Anthropic and OpenAI block shapes. A non-list value (str /
    dict / other) is returned via str() unchanged.
    """
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        return str(c)
    parts: list[str] = []
    for b in c:
        if isinstance(b, str):
            parts.append(b)
            continue
        if not isinstance(b, dict):
            parts.append(str(b))
            continue
        t = b.get("type")
        if t in {"text", "input_text", "output_text"}:
            parts.append(b.get("text", ""))
        elif t == "tool_result":
            parts.append(flatten_content(b.get("content")))
        elif t in {"image", "image_url", "input_image"}:
            parts.append("[image omitted]")
        elif "content" in b:
            parts.append(flatten_content(b.get("content")))
        elif "text" in b:
            parts.append(str(b.get("text") or ""))
    return "\n".join(p for p in parts if p)


def tool_call_dict(name: str, arguments: dict | None) -> dict:
    """Canonical OpenAI-shape tool call stored on manager_message.

    arguments stays a dict (not a JSON string): the chat template needs a
    mapping, and the trajectory manager matches history by dict equality, so a
    sampled leaf and its replayed echo compare equal regardless of key order.
    The wire-only tool-call id is dropped for the same reason.
    """
    return {"type": "function", "function": {"name": name, "arguments": arguments or {}}}


def manager_finish_reason(tool_uses: list[dict], raw_finish: str) -> str:
    """Finish reason stored on the manager turn: tool_calls if the turn called a
    tool, else the raw sglang finish."""
    return "tool_calls" if tool_uses else (raw_finish or "stop")


class BaseAdapter:
    """Base HTTP adapter: session lifecycle plus the shared one-turn pipeline.

    See the module docstring for the class attributes and hooks a subclass must
    supply; everything else is inherited.
    """

    logger: logging.Logger = logging.getLogger(__name__)
    log_prefix: str = "adapter"
    # body keys that cap max_new_tokens and carry stop sequences, in priority order
    max_token_keys: tuple[str, ...] = ()
    stop_keys: tuple[str, ...] = ()
    manager: Any

    def __init__(
        self,
        *,
        tokenizer,
        sglang_url,
        rollout_args: Any = None,
        tool_parser=None,
        reasoning_parser=None,
        signal_terminal_sessions: bool = False,
        max_turns_per_sid: int | None = None,
        max_concurrent_generations: int = 0,
        fork_threshold_tokens: int | None = None,
        stackplanner_tito: bool = False,
        enable_thinking: bool = False,
        interface_callback: Callable[[dict], None] | None = None,
        debug_callback: Callable[..., None] | None = None,
        turn_annotator: Callable[..., dict[str, list[Any]]] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.rollout_args = rollout_args
        if getattr(rollout_args, "use_rollout_routing_replay", False):
            for name in ("num_layers", "moe_router_topk"):
                value = getattr(rollout_args, name, None)
                if type(value) is not int or value <= 0:
                    raise ValueError(f"R3 requires positive {name}")
        self.sglang_url = sglang_url.rstrip("/") if isinstance(sglang_url, str) else sglang_url
        self.tool_parser = tool_parser
        self.reasoning_parser = reasoning_parser
        self.store: dict[str, Any] = {}
        self.inflight: dict[str, set[asyncio.Task]] = {}
        self._session_lock = threading.Lock()
        self._drains = {}
        self.signal_terminal_sessions = signal_terminal_sessions
        self.closed: set[str] = set()
        self._failed_sessions: set[str] = set()
        if type(max_concurrent_generations) is not int or max_concurrent_generations < 0:
            raise ValueError("max_concurrent_generations must be a nonnegative integer")
        self.max_concurrent_generations = max_concurrent_generations
        self._generation_client = None
        self.app = web.Application(client_max_size=64 * 1024 * 1024)
        self.app.cleanup_ctx.append(self._generation_pool)

        # one manager shared across all sids; per-sid trees live inside it.
        # fork_threshold_tokens left None means the manager uses its own default.
        mgr_kwargs: dict[str, int] = {}
        if fork_threshold_tokens is not None:
            mgr_kwargs["fork_threshold_tokens"] = fork_threshold_tokens
        self.stackplanner_tito = stackplanner_tito
        self.enable_thinking = enable_thinking
        self.interface_callback = interface_callback
        self.manager = ExactTrajectoryManager() if stackplanner_tito else TrajectoryManager(**mgr_kwargs)

        self.debug_callback: Callable[..., None] | None = debug_callback
        self.turn_annotator = turn_annotator
        self.generation_kwargs = dict(generation_kwargs or {})
        if set(self.generation_kwargs) - {"lora_path"}:
            raise ValueError("unsupported generation override; only lora_path is allowed")
        # per-sid turn cap: return 429 to kill the run once exceeded
        self.max_turns_per_sid: int | None = max_turns_per_sid
        self._sid_turn_count: dict[str, int] = {}

        self.app.router.add_get("/healthz", _health)
        self.app.router.add_get("/v1/models", _health)
        self._register_routes(self.app)

    async def _generation_pool(self, _app):
        """One router client per serving loop. No cookies cross sessions."""
        async def before_send(_client, ctx, _params):
            dispatch = ctx.trace_request_ctx
            if dispatch["sid"] in self.closed:
                raise RuntimeError("session closed while waiting for generation")
            dispatch["sent"] = True

        trace = aiohttp.TraceConfig()
        trace.on_request_headers_sent.append(before_send)
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=self.max_concurrent_generations),
            cookie_jar=aiohttp.DummyCookieJar(),
            trace_configs=[trace],
        ) as client:
            self._generation_client = client
            try:
                yield
            finally:
                self._generation_client = None

    # -- wire hooks (subclass overrides) -------------------------------------

    def _register_routes(self, app: web.Application) -> None:
        """Register the protocol's POST route(s) and bind self._run_turn."""
        raise NotImplementedError

    def _session_id(self, request: web.Request, body: dict) -> str:
        raise NotImplementedError

    def _preprocess_body(self, body: dict) -> None:
        """Mutate the parsed body in place before sid resolution (default no-op)."""

    def _translate(self, body: dict) -> tuple[list[dict], list[dict] | None]:
        """Return (chat_messages, tools_schema) from the wire body."""
        raise NotImplementedError

    def _build_reply(self, parsed, raw_finish: str, translated: list[dict], tools_schema: list[dict] | None) -> Reply:
        """Pack parsed model output into a Reply."""
        raise NotImplementedError

    async def _respond(
        self,
        request: web.Request,
        body: dict,
        reply: Reply,
        in_tok: int,
        out_tok: int,
        stream: bool,
    ) -> web.StreamResponse:
        raise NotImplementedError

    # -- session lifecycle ---------------------------------------------------

    def open_session(
        self,
        sid: str,
        *,
        sampling_defaults: dict | None = None,
        max_context_tokens: int = 0,
        annotation_context: dict[str, Any] | None = None,
    ) -> None:
        """Register a fresh per-sid Session; sids must be unique."""
        if sid in self.store or sid in self.closed:
            raise ValueError(f"session_id {sid!r} already exists; sids must be unique per agent run")
        self.store[sid] = Session(
            sampling_defaults=dict(sampling_defaults or {}),
            max_context_tokens=int(max_context_tokens or 0),
            annotation_context=dict(annotation_context or {}),
        )

    def _start_drain(self, sid, tasks, wait_timeout):
        loop = tasks[0].get_loop()
        if not loop.is_running():
            raise RuntimeError("Cannot drain a session on a stopped adapter loop")
        remaining = set(tasks)

        def cancel_once():
            # Both the timeout and a cancelled waiter can request an abort.
            # Never cancel a second time while the handler is releasing its upstream request.
            while remaining:
                task = remaining.pop()
                if not task.done() and not getattr(task, "cancelling", lambda: 0)():
                    task.cancel()

        async def drain():
            try:
                _, pending = await asyncio.wait(tasks, timeout=wait_timeout)
                if pending:
                    cancel_once()
                    await asyncio.gather(*pending, return_exceptions=True)
            finally:
                with self._session_lock:
                    self._drains.pop(sid, None)

        return asyncio.run_coroutine_threadsafe(drain(), loop), loop, cancel_once

    async def shutdown_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        """Seal admission and join the same drain even if a previous caller was cancelled."""
        with self._session_lock:
            self.closed.add(sid)
            self._sid_turn_count.pop(sid, None)
            if sid not in self._drains:
                tasks = tuple(self.inflight.get(sid, ()))
                if not tasks:
                    return
                self._drains[sid] = self._start_drain(sid, tasks, wait_timeout)
            future, loop, cancel_once = self._drains[sid]

        try:
            await asyncio.shield(asyncio.wrap_future(future))
        except asyncio.CancelledError:
            self._failed_sessions.add(sid)
            try:
                loop.call_soon_threadsafe(cancel_once)
            except RuntimeError:
                self.logger.warning("Adapter loop stopped during session cancellation")
            raise

    async def finish_session(
        self,
        sid: str,
        *,
        base_sample,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        wait_timeout: float = 5.0,
    ) -> list:
        """Drain a session's trajectory into fully-formed Sample objects.

        Waits out in-flight requests for the sid, linearises the per-sid tree,
        then decodes each sample's trained tail into .response (the manager is
        tokenizer-free, so the adapter that owns the tokenizer fills this in).
        Idempotent: a second call for an already-popped sid returns [].
        """
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        session = self.store.pop(sid, None)
        if sid in self._failed_sessions:
            self.manager.drop_session(sid)
            raise RuntimeError(f"session {sid!r} was interrupted; refusing to export a completed trajectory")
        max_sample_tokens = int(getattr(session, "max_context_tokens", 0) or 0) if session is not None else 0
        samples = self.manager.get_trajectory(
            sid,
            base_sample=base_sample,
            reward=reward,
            extra_metadata=extra_metadata,
            max_sample_tokens=max_sample_tokens,
        )
        for s in samples:
            rlen = int(s.response_length or 0)
            s.response = self.tokenizer.decode(s.tokens[-rlen:], skip_special_tokens=False) if rlen and s.tokens else ""
        return samples

    async def drop_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        self.store.pop(sid, None)
        self.manager.drop_session(sid)

    # -- shared request pipeline ---------------------------------------------

    def _check_turn_cap(self, sid: str) -> web.Response | None:
        """Enforce max_turns_per_sid, returning a 429 response once exceeded.

        Increments the per-sid counter as a side effect when under the cap.
        """
        cap = self.max_turns_per_sid
        if cap is None:
            return None
        prior = self._sid_turn_count.get(sid, 0)
        if prior >= cap:
            self.logger.warning("[%s] sid=%s exceeded max_turns_per_sid=%d; killing run", self.log_prefix, sid, cap)
            return web.json_response(
                {
                    "error": {
                        "type": "rate_limit_error",
                        "message": (f"adapter: sid {sid!r} exceeded max_turns_per_sid={cap}; killing run"),
                    }
                },
                status=429,
            )
        self._sid_turn_count[sid] = prior + 1
        return None

    def _run_debug_callback(self, sid, translated, tools_schema, manager_message, turn) -> None:
        """Run the optional debug-only data dump callback; unset in production."""
        callback = self.debug_callback
        if callback is None:
            return
        try:
            callback(sid, translated, tools_schema, manager_message, turn)
        except Exception:
            self.logger.exception("debug_callback failed (sid=%s)", sid)

    def _prompt_ids(self, body, translated, tools_schema):
        if not self.stackplanner_tito:
            options = body.get("chat_template_kwargs") or {}
            if not isinstance(options, dict) or set(options) - {"enable_thinking"}:
                raise web.HTTPBadRequest(text="unsupported chat template override")
            return _render_token_ids(translated, self.tokenizer, tools=tools_schema, template_kwargs=options)
        from slime.agent.sp_tito import merge_leading_system_messages, render_prompt

        options = body.get("chat_template_kwargs", {})
        if not isinstance(options, dict) or set(options) - {"enable_thinking"}:
            raise web.HTTPBadRequest(text="unsupported chat template override")
        thinking = options.get("enable_thinking", self.enable_thinking)
        if type(thinking) is not bool:
            raise web.HTTPBadRequest(text="enable_thinking must be boolean")
        if thinking:
            # Reasoning histories are outside the non-thinking SFT contract.
            encoded = self.tokenizer.apply_chat_template(
                merge_leading_system_messages(translated), tools=tools_schema,
                tokenize=True, add_generation_prompt=True, enable_thinking=True,
            )
            return list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
        return render_prompt(self.tokenizer, body.get("messages", []), body.get("tools"))

    async def _run_turn(self, request: web.Request) -> web.StreamResponse:
        """Translate, generate and flush a reply before recording its training turn.

        The wire-specific steps are delegated to the subclass hooks; the rest
        (sid resolution, closed/cap guards, inflight tracking, record_turn) is
        shared across protocols.
        """
        body = await request.json()
        self._preprocess_body(body)
        sid = self._session_id(request, body)
        task = asyncio.current_task()
        # The episode owner may close a session from another thread.
        with self._session_lock:
            if sid in self.closed:
                self.logger.debug("[%s] sid=%s request after session closed", self.log_prefix, sid)
                return web.Response(status=410 if self.signal_terminal_sessions else 503, text="session closed")
            capped = self._check_turn_cap(sid)
            if capped is not None:
                return capped
            s = self.store.setdefault(sid, Session())
            self.inflight.setdefault(sid, set()).add(task)
        tok = self.tokenizer
        response_started = False
        t0 = time.monotonic()
        try:
            translated, tools_schema = self._translate(body)
            prompt_ids = self._prompt_ids(body, translated, tools_schema)

            turn = await call_sglang_generate(prompt_ids, s, body, adapter=self, session_id=sid)
            turn.validate_finish()

            # Preserve every sampled ID/logprob in the trajectory, while
            # hiding terminal EOS framing from the client-facing message.
            # Tool delimiters inside the body must remain available to parsers.
            visible_ids = list(turn.output_ids)
            eos = getattr(tok, "eos_token_id", None)
            eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
            while visible_ids and visible_ids[-1] in eos_ids:
                visible_ids.pop()
            raw_output = tok.decode(visible_ids, skip_special_tokens=False) if visible_ids else ""
            parsed = parse_model_output(
                raw_output,
                tools_schema=tools_schema,
                tool_parser_name=self.tool_parser,
                reasoning_parser_name=self.reasoning_parser,
            )
            if self.turn_annotator is not None:
                annotations = self.turn_annotator(
                    tokenizer=tok,
                    output_ids=list(turn.output_ids),
                    raw_output=raw_output,
                    parsed=parsed,
                    tools_schema=tools_schema,
                    annotation_context=dict(s.annotation_context),
                )
                if not isinstance(annotations, dict):
                    raise TypeError("turn annotator must return a dict of per-token lists")
                for key, values in annotations.items():
                    if not isinstance(values, list) or len(values) != len(turn.output_ids):
                        raise ValueError(f"turn annotation {key!r} must contain exactly {len(turn.output_ids)} values")
                    if key in ("generation_call_id", "weight_version", "generation_finish_reason") and (
                        values != turn.output_token_metadata.get(key)
                    ):
                        raise ValueError(f"turn annotation {key!r} would overwrite captured generation provenance")
                turn = dataclasses.replace(turn, output_token_metadata={**turn.output_token_metadata, **annotations})
            reply = self._build_reply(parsed, turn.finish_reason, translated, tools_schema)
            turn = dataclasses.replace(turn, ill_formed=parsed.ill_formed)

            in_tok, out_tok = len(prompt_ids), len(turn.output_ids)
            stream = body.get("stream") is True or "text/event-stream" in request.headers.get("Accept", "")

            # aiohttp normally sends buffered JSON after the handler returns.
            # Finish both JSON and SSE writes while the session is still tracked
            # so a failed write cannot leave a trainable turn for a later retry.
            response_started = True
            try:
                response = await self._respond(request, body, reply, in_tok, out_tok, stream)
                await response.prepare(request)
                await response.write_eof()
            except (ConnectionResetError, asyncio.CancelledError) as e:
                self.logger.warning(
                    "[%s] sid=%s client disconnected before response flush: %s after %.1fs",
                    self.log_prefix,
                    sid,
                    type(e).__name__,
                    time.monotonic() - t0,
                )
                if isinstance(e, asyncio.CancelledError):
                    raise
                self._failed_sessions.add(sid)
                self.closed.add(sid)
                return web.Response(status=499, text="client disconnected")

            self._run_debug_callback(
                sid,
                translated,
                tools_schema,
                reply.manager_message,
                turn,
            )

            if self.interface_callback is not None and self.stackplanner_tito:
                message, wire_finish = reply.wire
                self.interface_callback({
                    **s.annotation_context,
                    "session_id": sid,
                    "session_call_index": self.manager.turn_count(sid),
                    "model": body.get("model"),
                    "request": {key: body.get(key) for key in ("messages", "tools", "tool_choice", "response_format")},
                    "response": message,
                    "finish_reason": wire_finish,
                })
            self.manager.record_turn(
                sid,
                turn=turn,
                prompt_messages=translated,
                response_message=reply.manager_message,
                metadata={"sid": sid},
            )
            return response
        except (Exception, asyncio.CancelledError) as exc:
            self._failed_sessions.add(sid)
            self.closed.add(sid)
            # A closed session can never serve another turn. Report that on
            # the first failure for clients that retry transient HTTP errors.
            if (
                self.signal_terminal_sessions
                and not response_started
                and not isinstance(exc, (asyncio.CancelledError, web.HTTPException))
            ):
                self.logger.warning("[%s] session interrupted (%s)", self.log_prefix, type(exc).__name__)
                return web.Response(status=410, text="session interrupted")
            raise
        finally:
            with self._session_lock:
                self.inflight[sid].discard(task)
                if not self.inflight[sid]:
                    self.inflight.pop(sid)


def sid_from_bearer(request: web.Request) -> str | None:
    """sid from the Authorization: Bearer <sid> header, or None if absent."""
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


def sid_from_body(body: dict | None) -> str | None:
    """sid from the OpenAI-shape body (metadata.session_id / user), or None."""
    if not body:
        return None
    metadata = body.get("metadata")
    if isinstance(metadata, dict) and metadata.get("session_id"):
        return str(metadata["session_id"])
    if body.get("user"):
        return str(body["user"])
    return None


def _sampling_params(session: Any, body: dict, *, max_token_keys: tuple[str, ...], stop_keys: tuple[str, ...]) -> dict:
    sp: dict[str, Any] = {
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "no_stop_trim": True,
        "max_new_tokens": 4096,
        **(session.sampling_defaults or {}),
    }
    # Session defaults may use the wire-protocol spelling too. Normalize before
    # posting: SGLang accepts sampling_seed, and rejects seed after LoRA acquire.
    # OpenAI permits null seeds; SGLang rejects them, so null means unspecified.
    seed = sp.pop("seed", None)
    if sp.get("sampling_seed") is None:
        sp.pop("sampling_seed", None)
    if seed is not None:
        if "sampling_seed" in sp and sp["sampling_seed"] != seed:
            raise ValueError("sampling defaults seed and sampling_seed conflict")
        sp.setdefault("sampling_seed", seed)

    for key in max_token_keys:
        if body.get(key) is not None:
            sp["max_new_tokens"] = min(int(sp.get("max_new_tokens", body[key])), int(body[key]))
            break

    for src_k, dst_k in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("min_p", "min_p"), ("seed", "sampling_seed")):
        if src_k in body and (src_k != "seed" or body[src_k] is not None):
            sp[dst_k] = body[src_k]

    for key in stop_keys:
        if body.get(key):
            sp["stop"] = body[key]
            break

    return sp


async def call_sglang_generate(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: BaseAdapter,
    session_id: str | None = None,
) -> TurnRecord:
    """Generate one turn, continuing interrupted R3 requests only with partial rollout.

    Module-level (not a method) so tests can monkeypatch it.
    """
    logger = adapter.logger
    sp = _sampling_params(session, body, max_token_keys=adapter.max_token_keys, stop_keys=adapter.stop_keys)

    if session.max_context_tokens > 0:
        remaining_context = session.max_context_tokens - len(prompt_ids)
        if remaining_context <= 0:
            logger.warning(
                "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
                adapter.log_prefix,
                session_id,
                len(prompt_ids),
                session.max_context_tokens,
            )
            return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length")
        sp["max_new_tokens"] = min(int(sp.get("max_new_tokens", remaining_context)), remaining_context)

    sglang_url = adapter.sglang_url
    rid = None
    headers = {"X-SMG-Routing-Key": session_id} if session_id and session_id != "default" else None
    client = getattr(adapter, "_generation_client", None)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
    # R3 subset of THUDM/slime 2f4280e3. A continuation is part of this
    # invocation, never a replay of the agent graph or its tool calls.
    rollout_args = getattr(adapter, "rollout_args", None)
    r3 = getattr(rollout_args, "use_rollout_routing_replay", False)
    partial_rollout = r3 and getattr(rollout_args, "partial_rollout", False)
    publication = None
    if getattr(rollout_args, "actor_lora_sync", None) == "adapter":
        from slime_plugins.peft.sync import active_adapter

        publication = active_adapter(rollout_args)
    # Keep the selected policy stable for every chunk of the same turn.
    generation_kwargs = dict(getattr(adapter, "generation_kwargs", {}))
    if publication and generation_kwargs.get("lora_path", publication["name"]) != publication["name"]:
        raise ValueError("lora_path conflicts with the committed actor adapter")
    captured = Sample(tokens=list(prompt_ids))
    max_new_tokens = int(sp["max_new_tokens"])
    metadata = {}
    finish = "length"
    dispatch = None
    # Direct utility calls can run without the adapter application.
    context = nullcontext(client) if client is not None else aiohttp.ClientSession()
    try:
        async with context as sess:
            while captured.response_length < max_new_tokens:
                rid = uuid.uuid4().hex
                remaining = max_new_tokens - captured.response_length
                payload = {
                    **generation_kwargs,
                    "rid": rid,
                    "input_ids": captured.tokens,
                    "sampling_params": {**sp, "max_new_tokens": remaining},
                    "return_logprob": True,
                }
                if publication:
                    payload["lora_path"] = publication["name"]
                if r3:
                    payload["return_routed_experts"] = True
                    if captured.response_length:
                        start = len(captured.rollout_routed_experts)
                        if start != len(captured.tokens) - 1:
                            raise ValueError("R3 continuation must preserve every historical routing row")
                        payload["routed_experts_start_len"] = start
                # A continuation has a new rid. Cancellation in the pool queue or
                # between chunks must never abort a completed or unsent request.
                dispatch = {"sid": session_id, "sent": client is None}
                async with sess.post(
                    f"{sglang_url}/generate",
                    json=payload,
                    headers=headers,
                    timeout=timeout,
                    trace_request_ctx=dispatch,
                ) as r:
                    if r.status >= 400:
                        text = await r.text()
                        logger.warning(
                            "[%s] sid=%s rid=%s sglang upstream %d: %.200s",
                            adapter.log_prefix, session_id, rid, r.status, text,
                        )
                        raise RuntimeError(f"sglang upstream {r.status}: {text[:400]}")
                    data = await r.json(content_type=None)
                dispatch = None
                turn = _turn_from_sglang_response(captured.tokens, data, rid=rid, allow_abort=partial_rollout)
                if publication and str(data["meta_info"].get("weight_version")) != str(publication["version"]):
                    raise RuntimeError("Rollout adapter version differs from the committed actor")
                if not r3:
                    return turn
                if len(turn.output_ids) > remaining:
                    raise ValueError("SGLang output exceeds the remaining turn budget")
                meta = data["meta_info"]
                start = payload.get("routed_experts_start_len", 0)
                if meta.setdefault("routed_experts_start_len", start) != start:
                    raise ValueError("SGLang routed_experts_start_len differs from the request")
                finish = turn.finish_reason
                if turn.output_ids:
                    if meta.get("routed_experts") is None:
                        raise ValueError("SGLang must return routed_experts for R3")
                    captured.append_response_tokens(
                        rollout_args, tokens=turn.output_ids, log_probs=turn.output_log_probs, meta_info=meta
                    )
                    for key, values in turn.output_token_metadata.items():
                        metadata.setdefault(key, []).extend(values)
                if finish != "abort":
                    break
                if captured.response_length >= max_new_tokens:
                    finish = "length"
                    break
                if not turn.output_ids:
                    await asyncio.sleep(0.1)
    except (asyncio.CancelledError, aiohttp.ClientError, asyncio.TimeoutError) as e:
        if dispatch is None or not dispatch["sent"]:
            # Cancellation or connection failure before dispatch has no upstream rid.
            raise
        # Abort on a separate client even when all generation slots are busy.
        # free the sglang slot eagerly on client cancel/timeout, else the
        # orphaned generation keeps occupying KV until its own length cap
        logger.debug("[%s] sid=%s rid=%s turn aborted: %s", adapter.log_prefix, session_id, rid, type(e).__name__)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as s2:
                await s2.post(f"{sglang_url}/abort_request", json={"rid": rid})
        except Exception:
            pass
        raise

    routes = captured.rollout_routed_experts
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=captured.tokens[len(prompt_ids) :],
        finish_reason=finish,
        output_log_probs=captured.rollout_log_probs or [],
        output_token_metadata=metadata,
        replay={"rollout_routed_experts": routes} if routes is not None else None,
        weight_versions=captured.weight_versions,
    )


def _turn_from_sglang_response(
    prompt_ids: list[int], data: Any, *, rid: str | None = None, allow_abort: bool = False
) -> TurnRecord:
    """Validate one ``/generate`` response before it enters a trajectory.

    The adapter requests exact rollout log probabilities.  Treat a missing or
    malformed token/logprob payload as an infrastructure failure instead of
    silently exporting an empty or misaligned training target. Cross-check
    independent output ids/counts when supplied; older LP-only responses remain
    supported. Text is not re-tokenized: EOS and matched stop text may be hidden
    by the upstream detokenizer while their sampled ids must stay trainable.
    """
    output_ids, output_log_probs, finish = parse_generate_response(data, allow_abort=allow_abort)
    meta = data["meta_info"]
    response_rid = meta.get("id")
    if response_rid is not None:
        if not isinstance(response_rid, str) or not response_rid:
            raise RuntimeError("sglang response id must be a nonempty string")
        if rid is not None and response_rid != rid:
            raise RuntimeError("sglang response id differs from the requested rid")
    call_id = rid if rid is not None else response_rid
    version = meta.get("weight_version")
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=output_ids,
        finish_reason=finish,
        output_log_probs=output_log_probs,
        output_token_metadata={
            "generation_call_id": [call_id] * len(output_ids),
            "weight_version": [version] * len(output_ids),
            "generation_finish_reason": [finish] * len(output_ids),
        },
        weight_versions=[version] if version is not None else [],
    )


async def _health(request: web.Request) -> web.Response:
    """Handler for /healthz and /v1/models readiness probes."""
    return web.json_response({"ok": True})
