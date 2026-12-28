"""Episode-local model routing and slime adapter session lifecycle.

The StackPlanner runtime calls :class:`EpisodeModelFactory` through its optional
``sp_training_model_factory`` dependency-injection seam.  Actor-backed roles are
registered with slime before a LangChain model can issue a request; frozen roles
never enter the adapter trajectory store.  At the episode boundary, every actor
session is drained into token-correct slime samples with common rollout lineage.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import re
import threading
import weakref
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from .config import TrainingConfig
from .routing import Backend, RoleRoute, RoleRouter
from .sessions import SessionKey, SessionManager
from .trajectory import annotate_episode_samples


class SlimeAdapter(Protocol):
    """Subset of slime's adapter API required by one StackPlanner episode."""

    def open_session(
        self,
        sid: str,
        *,
        sampling_defaults: dict | None = None,
        max_context_tokens: int = 0,
        annotation_context: dict | None = None,
    ) -> None: ...

    async def finish_session(
        self,
        sid: str,
        *,
        base_sample: Any,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        wait_timeout: float = 5.0,
    ) -> list[Any]: ...

    async def drop_session(self, sid: str, *, wait_timeout: float = 5.0) -> None: ...


ModelBuilder = Callable[..., Any]


_LOOP_ASYNC_CLIENTS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_LOOP_ASYNC_CLIENTS_LOCK = threading.Lock()


def _loop_local_async_client(*, timeout: Any) -> Any:
    """Return one explicit httpx client per running event loop."""

    import httpx

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # Builders are normally invoked from an active rollout/subagent loop.
        # Keep direct synchronous callers isolated rather than entering the
        # process-global LangChain cache.
        return httpx.AsyncClient(timeout=timeout)
    with _LOOP_ASYNC_CLIENTS_LOCK:
        client = _LOOP_ASYNC_CLIENTS.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=timeout)
            _LOOP_ASYNC_CLIENTS[loop] = client
        return client


async def close_current_loop_client() -> None:
    """Close this loop's pool after its owner has finished all model requests.

    Shared episode loops must keep the pool until their own shutdown boundary.
    Remove the entry under the lock, then perform asynchronous IO outside it.
    """

    loop = asyncio.get_running_loop()
    with _LOOP_ASYNC_CLIENTS_LOCK:
        client = _LOOP_ASYNC_CLIENTS.pop(loop, None)
    if client is not None:
        await client.aclose()


@dataclasses.dataclass(frozen=True, slots=True)
class ActorSession:
    session_id: str
    key: SessionKey
    route: RoleRoute
    requested_model: str
    thread_id: str | None
    run_id: str | None
    parent_action_id: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ProviderCall:
    route: RoleRoute
    run_id: str
    parent_run_id: str | None
    state: str = "pending"
    error_type: str | None = None
    status_code: int | None = None
    call_ordinal: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None


def _provider_completion(response: Any) -> dict[str, Any]:
    """Read only returned usage and termination metadata, never model content."""

    def count(value):
        return value if type(value) is int and value >= 0 else None

    groups = getattr(response, "generations", None)
    generations = [item for group in groups if isinstance(group, (list, tuple)) for item in group] if isinstance(groups, (list, tuple)) else []
    reasons = []
    for generation in generations:
        info = getattr(generation, "generation_info", None) or {}
        metadata = getattr(getattr(generation, "message", None), "response_metadata", None) or {}
        info = info if isinstance(info, Mapping) else {}
        metadata = metadata if isinstance(metadata, Mapping) else {}
        reason = info.get("finish_reason")
        if reason is None:
            reason = metadata.get("finish_reason")
        if reason is None:
            reasons.append(None)
        else:
            reasons.append(reason if isinstance(reason, str) and reason in {"stop", "length", "tool_calls", "function_call", "content_filter", "error", "cancelled", "abort"} else "other")
    output = getattr(response, "llm_output", None) or {}
    output = output if isinstance(output, Mapping) else {}
    usage = output.get("token_usage") or {}
    usage = usage if isinstance(usage, Mapping) else {}
    input_tokens, output_tokens = count(usage.get("prompt_tokens")), count(usage.get("completion_tokens"))
    if len(generations) == 1:
        message = getattr(generations[0], "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        usage = usage if isinstance(usage, Mapping) else {}
        if input_tokens is None:
            input_tokens = count(usage.get("input_tokens"))
        if output_tokens is None:
            output_tokens = count(usage.get("output_tokens"))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "finish_reason": reasons[0] if reasons and len(set(reasons)) == 1 else "mixed" if reasons and None not in reasons else None,
    }


def _record_provider_call(factory: EpisodeModelFactory, record: ProviderCall) -> None:
    if not os.environ.get("SLIME_METRICS_JSONL"):
        return
    from slime.utils.local_metrics import append_local_metrics

    def identity(kind, value):
        if value is None:
            return None
        raw = json.dumps((kind, value), ensure_ascii=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()

    values = {
        "episode_hash": identity("episode", factory.episode_id),
        "sample_index": factory.sample_index,
        "group_index": factory.group_index,
        "call_hash": identity("provider-call", record.run_id),
        "parent_call_hash": identity("provider-call", record.parent_run_id),
        "call_ordinal": record.call_ordinal,
        "role": record.route.role if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", record.route.role) else "other",
        "backend": record.route.backend.value,
        "state": record.state,
        "error_type": record.error_type,
        "status_code": record.status_code,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "finish_reason": record.finish_reason,
    }
    try:
        append_local_metrics({f"provider_call/{key}": value for key, value in values.items()}, "provider_call/sample_index")
    except OSError:
        logging.getLogger(__name__).warning("Could not append local provider outcome metrics")


def _provider_error(error: BaseException) -> tuple[str, str, int | None]:
    import concurrent.futures

    import httpx
    import openai

    if isinstance(error, (asyncio.CancelledError, concurrent.futures.CancelledError)):
        return "cancelled", type(error).__name__, None
    if isinstance(error, (openai.APIConnectionError, httpx.NetworkError, httpx.TimeoutException)):
        return "service_error", type(error).__name__, None
    if isinstance(error, (openai.APIStatusError, httpx.HTTPStatusError)):
        status = error.status_code if isinstance(error, openai.APIStatusError) else error.response.status_code
        if status == 400 and isinstance(error, openai.APIStatusError):
            # Compatible servers often omit the OpenAI code. Match their
            # diagnostic, never a prompt fragment or a generic bad request.
            body = error.body if isinstance(error.body, dict) else {}
            if not body.get("message") and isinstance(body.get("error"), dict):
                body = body["error"]
            message = body.get("message") or str(error)
            if getattr(error, "code", None) == "context_length_exceeded" or body.get("code") == "context_length_exceeded" or re.match(
                r"(?:the input\s*\(?\d+\)?\s+tokens?\)? is longer than (?:the )?model(?:'s)? context\b"
                r"|requested token count exceeds (?:the )?model(?:'s)? maximum context length\b)",
                str(message).strip(), re.I,
            ):
                return "context_overflow", type(error).__name__, status
        state = "service_error" if status in {408, 429} or 500 <= status < 600 else "unknown"
        return state, type(error).__name__, status
    return "unknown", type(error).__name__, None


def _provider_callback(factory: EpisodeModelFactory, route: RoleRoute) -> Any:
    from langchain_core.callbacks import BaseCallbackHandler

    class ProviderCallback(BaseCallbackHandler):
        run_inline = True

        def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
            record = ProviderCall(route, str(run_id), str(parent_run_id) if parent_run_id is not None else None)
            with factory._lock:
                if not factory._sealed:
                    factory._provider_calls.setdefault(record.run_id, dataclasses.replace(record, call_ordinal=len(factory._provider_calls)))

        def _complete(self, run_id, state, error_type=None, status_code=None, **completion):
            completed = None
            with factory._lock:
                record = factory._provider_calls.get(str(run_id))
                if not factory._sealed and record is not None and record.route == route and record.state == "pending":
                    completed = factory._provider_calls[record.run_id] = dataclasses.replace(
                        record, state=state, error_type=error_type, status_code=status_code, **completion,
                    )
            if completed is not None:
                try:
                    _record_provider_call(factory, completed)
                except Exception:
                    logging.getLogger(__name__).warning("Could not record local provider outcome metadata")

        def on_llm_end(self, response, *, run_id, **kwargs):
            completion = {}
            try:
                completion = _provider_completion(response)
            except Exception:
                logging.getLogger(__name__).warning("Could not parse provider outcome metadata")
            self._complete(run_id, "completed", **completion)

        def on_llm_error(self, error, *, run_id, **kwargs):
            self._complete(run_id, *_provider_error(error))

    return ProviderCallback()


def make_openai_model_builder(
    *,
    base_url: str,
    model: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    recover_qwen_tool_calls: bool = False,
    syntax_grammar_backend: str | None = None,
) -> ModelBuilder:
    """Create a lazy LangChain OpenAI-compatible model builder.

    For actor routes, ``EpisodeModelFactory`` passes the collision-free slime
    session id as ``session_id``; it becomes the bearer token understood by the
    slime OpenAI adapter.  Frozen endpoints use ``api_key`` or ``api_key_env``
    and never receive an actor session id. Frozen Qwen/vLLM endpoints can opt
    into DeerFlow's textual tool-call recovery; actor routes keep the slime
    adapter's native OpenAI contract. Importing LangChain stays lazy so
    contract-only tooling can import the plugin without StackPlanner's
    optional runtime dependencies installed.

    ``syntax_grammar_backend="sglang"`` declares a supported frozen provider
    capability. It does not enable decoding constraints: native CLAUSE scope,
    the separate opt-in flag and final request/source guards still apply.
    """

    if api_key is not None and api_key_env is not None:
        raise ValueError("provide api_key or api_key_env, not both")
    if syntax_grammar_backend not in {None, "sglang"}:
        raise ValueError("syntax_grammar_backend must be None or sglang")

    def build(
        *,
        requested_model: str,
        session_id: str | None,
        role: str,
        _provider_observer: Any = None,
        **context: Any,
    ) -> Any:
        # Shared-all-agents runs never call the frozen fallback. Keep endpoint
        # validation at route use rather than eagerly rejecting an otherwise
        # valid actor-only episode. Central-only preflight still requires a
        # configured frozen endpoint, and an unexpected frozen route fails here.
        if not base_url:
            raise ValueError("base_url must not be empty")
        if recover_qwen_tool_calls:
            from deerflow.models.vllm_provider import VllmChatModel as ModelClass
        else:
            from langchain_openai import ChatOpenAI as ModelClass

        resolved_key = session_id or api_key
        if resolved_key is None and api_key_env:
            resolved_key = os.environ.get(api_key_env)
            if not resolved_key:
                raise RuntimeError(f"required frozen endpoint credential {api_key_env} is not set")
        # Local OpenAI-compatible endpoints generally require a non-empty SDK
        # key even when they do not authenticate.  It is never logged as policy
        # metadata and actor routes always replace it with their auditable sid.
        resolved_key = resolved_key or "EMPTY"
        kwargs = dict(model_kwargs or {})
        if recover_qwen_tool_calls:
            kwargs["syntax_grammar_backend"] = syntax_grammar_backend
        if _provider_observer is not None:
            from langchain_core.callbacks import BaseCallbackManager

            callbacks = kwargs.get("callbacks")
            if isinstance(callbacks, BaseCallbackManager):
                callbacks = callbacks.copy()
                callbacks.add_handler(_provider_observer)
            else:
                callbacks = [*(callbacks or []), _provider_observer]
            kwargs["callbacks"] = callbacks
        # LangChain caches its default async httpx client by endpoint/timeout.
        # Central and delegated models intentionally execute on different
        # event loops during StackPlanner training, so that process-global
        # cache can hand a specialist a pool first used by Central. Give every
        # event loop its own explicit client; construction stays lazy and each
        # long-lived rollout/subagent loop reuses only its own pool.
        kwargs["http_async_client"] = _loop_local_async_client(timeout=kwargs.get("timeout"))
        recording = os.environ.get("SP_RECORD_INTERFACE_CALLS") == "1" or os.environ.get("CLASP_RECORD_INTERFACE_CALLS") == "1"
        if recording:
            from deerflow.models.interface_recorder import wrap_recorded_model_class

            ModelClass = wrap_recorded_model_class(ModelClass)
        instance = ModelClass(
            model=model or requested_model,
            base_url=base_url,
            api_key=resolved_key,
            default_headers=dict(default_headers or {}),
            metadata={"stackplanner_role": role},
            **kwargs,
        )
        if recording:
            run = context.get("run_id") or context.get("episode_id")
            wire_role = role
            if role == "summarizer":
                wire_role = "helper_summarizer"
            elif role != "central" and not role.startswith(("sp-", "helper_")):
                wire_role = f"sp-{role}"
            object.__setattr__(instance, "_sp_session_meta", {
                "run_id": run, "thread_id": context.get("thread_id"), "role": wire_role,
                "session_id": f"{run}::{role}",
            })
        return instance

    build._stackplanner_provider_callbacks = True
    return build


class EpisodeModelFactory:
    """Route one StackPlanner episode and own all of its actor sessions."""

    def __init__(
        self,
        *,
        config: TrainingConfig,
        episode_id: str,
        policy_roles: list[str] | tuple[str, ...] | set[str],
        adapter: SlimeAdapter,
        actor_model_builder: ModelBuilder,
        frozen_model_builder: ModelBuilder,
        model_version: str | None = None,
        checkpoint_identity: str | None = None,
        sample_index: int | None = None,
        group_index: int | None = None,
    ) -> None:
        self.config = config
        self.episode_id = episode_id
        self.sample_index = sample_index if type(sample_index) is int and sample_index >= 0 else None
        self.group_index = group_index if type(group_index) is int and group_index >= 0 else None
        self.adapter = adapter
        self.actor_model_builder = actor_model_builder
        self.frozen_model_builder = frozen_model_builder
        self.model_version = model_version
        self.checkpoint_identity = checkpoint_identity
        self.router = RoleRouter(config.mode, policy_roles, config.role_overrides)
        self.sessions = SessionManager(episode_id)
        self._actor_sessions: dict[str, ActorSession] = {}
        self._attempts: dict[tuple[str, str, str, int], int] = {}
        self._provider_calls: dict[str, ProviderCall] = {}
        self._lock = threading.Lock()
        self._sealed = False

    def __call__(
        self,
        *,
        role: str,
        model_name: str,
        episode_id: str | None,
        thread_id: str | None,
        run_id: str | None,
        action_id: str | None,
        task_id: str | None,
        continuation_attempt: int,
        app_config: Any,
        parent_action_id: str | None = None,
    ) -> Any:
        del app_config  # Explicitly accepted as part of StackPlanner's seam.
        if self._sealed:
            raise RuntimeError("episode model factory is already sealed")
        if episode_id is not None and episode_id != self.episode_id:
            raise ValueError(f"factory episode {self.episode_id!r} cannot serve {episode_id!r}")

        route = self.router.route(role)
        metadata = {
            "role": role,
            "route": route,
            "episode_id": self.episode_id,
            "thread_id": thread_id,
            "run_id": run_id,
            "action_id": action_id,
            "task_id": task_id,
            "parent_action_id": parent_action_id,
            "continuation_attempt": int(continuation_attempt or 0),
            "requested_model": model_name,
        }
        builder = self.frozen_model_builder if route.backend is Backend.FROZEN else self.actor_model_builder
        if getattr(builder, "_stackplanner_provider_callbacks", False) is True:
            metadata["_provider_observer"] = _provider_callback(self, route)
        if route.backend is Backend.FROZEN:
            if route.trainable:
                raise ValueError(f"role {role!r} cannot be trainable through a frozen backend")
            return self.frozen_model_builder(session_id=None, **metadata)

        sid = self._open_actor_session(
            route=route,
            requested_model=model_name,
            thread_id=thread_id,
            run_id=run_id,
            parent_action_id=parent_action_id,
            action_id=action_id,
            task_id=task_id,
            continuation=int(continuation_attempt or 0),
        )
        # Builders may invoke third-party code. Leave the registered session
        # available to abort() if construction fails.
        return self.actor_model_builder(session_id=sid, **metadata)

    def _open_actor_session(
        self,
        *,
        route: RoleRoute,
        requested_model: str,
        thread_id: str | None,
        run_id: str | None,
        parent_action_id: str | None,
        action_id: str | None,
        task_id: str | None,
        continuation: int,
    ) -> str:
        role = route.role
        counter_key = (
            role,
            action_id or "root",
            task_id or "root",
            continuation,
        )
        with self._lock:
            if self._sealed:
                raise RuntimeError("episode model factory is already sealed")
            attempt = self._attempts.get(counter_key, 0)
            self._attempts[counter_key] = attempt + 1
            sid, key = self.sessions.allocate(
                role=role,
                action_id=action_id,
                task_id=task_id,
                attempt=attempt,
                continuation=continuation,
            )
            try:
                self.adapter.open_session(
                    sid,
                    sampling_defaults={
                        "temperature": self.config.temperature,
                        "top_p": self.config.top_p,
                        "max_new_tokens": self.config.max_response_tokens,
                    },
                    max_context_tokens=self.config.max_context_tokens,
                    annotation_context={
                        "role": role,
                        "episode_id": self.episode_id,
                        "action_id": action_id,
                        "task_id": task_id,
                        "continuation_attempt": continuation,
                        "attempt": attempt,
                        "run_id": run_id,
                        "thread_id": thread_id,
                        "parent_action_id": parent_action_id,
                    },
                )
            except BaseException:
                self.sessions.close(sid)
                raise
            # A specialist can open a session on a different thread. Publish
            # it before finish() or abort() can seal and snapshot the episode.
            self._actor_sessions[sid] = ActorSession(
                session_id=sid,
                key=key,
                route=route,
                requested_model=requested_model,
                thread_id=thread_id,
                run_id=run_id,
                parent_action_id=parent_action_id,
            )
        return sid

    def routing_table(self) -> list[dict[str, object]]:
        return self.router.table()

    def provider_calls(self, *, seal: bool = False) -> tuple[ProviderCall, ...]:
        """Snapshot typed provider outcomes without retaining request or error payloads."""

        with self._lock:
            if seal:
                self._sealed = True
            return tuple(self._provider_calls.values())

    async def finish(
        self,
        *,
        base_sample: Any,
        rollout_id: int,
        group_index: int | None,
        reward: float,
        reward_components: dict[str, float] | None = None,
        termination: str = "completed",
        wait_timeout: float = 5.0,
    ) -> list[Any]:
        """Drain all actor sessions and return one episode-owned sample fan-out."""

        with self._lock:
            self._sealed = True
            pending = list(self._actor_sessions.values())

        async def drain(session: ActorSession) -> list[Any]:
            metadata = {
                "episode_id": self.episode_id,
                "role": session.key.role,
                "session_id": session.session_id,
                "action_id": None if session.key.action_id == "root" else session.key.action_id,
                "task_id": None if session.key.task_id == "root" else session.key.task_id,
                "continuation_attempt": session.key.continuation,
                "attempt": session.key.attempt,
            }
            if self.checkpoint_identity is not None:
                metadata["checkpoint_identity"] = self.checkpoint_identity
            samples = await self.adapter.finish_session(
                session.session_id,
                base_sample=base_sample,
                reward=reward,
                extra_metadata=metadata,
                wait_timeout=wait_timeout,
            )
            return annotate_episode_samples(
                samples,
                rollout_id=rollout_id,
                group_index=group_index,
                episode_id=self.episode_id,
                role=session.key.role,
                session_id=session.session_id,
                mode=self.config.mode.value,
                model_version=self.model_version,
                checkpoint_identity=self.checkpoint_identity,
                trainable=session.route.trainable,
                reward=reward,
                reward_components=reward_components,
                action_id=metadata["action_id"],
                task_id=metadata["task_id"],
                parent_action_id=session.parent_action_id,
                termination=termination,
            )

        results = await asyncio.gather(
            *(drain(session) for session in pending),
            return_exceptions=True,
        )
        failed = [(session, result) for session, result in zip(pending, results, strict=True) if isinstance(result, BaseException)]
        if failed:
            await asyncio.gather(
                *(
                    self.adapter.drop_session(
                        session.session_id,
                        wait_timeout=wait_timeout,
                    )
                    for session, _ in failed
                ),
                return_exceptions=True,
            )
        with self._lock:
            for session in pending:
                self._actor_sessions.pop(session.session_id, None)
                self.sessions.close(session.session_id)
        if failed:
            raise failed[0][1]
        return [sample for session_samples in results for sample in session_samples]

    async def abort(self, *, wait_timeout: float = 5.0) -> None:
        """Drop only this episode's sessions, including partially served ones."""

        with self._lock:
            self._sealed = True
            pending = list(self._actor_sessions.values())
        await asyncio.gather(
            *(
                self.adapter.drop_session(
                    session.session_id,
                    wait_timeout=wait_timeout,
                )
                for session in pending
            ),
            return_exceptions=True,
        )
        with self._lock:
            for session in pending:
                self._actor_sessions.pop(session.session_id, None)
                self.sessions.close(session.session_id)
