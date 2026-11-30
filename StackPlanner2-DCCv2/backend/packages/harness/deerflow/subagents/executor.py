"""Subagent execution engine."""

import asyncio
import atexit
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

from langchain.agents import create_agent
from langchain.tools import BaseTool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from deerflow.agents.thread_state import SandboxState, ThreadDataState, ThreadState
from deerflow.config import get_app_config
from deerflow.config.app_config import AppConfig
from deerflow.models import create_chat_model
from deerflow.runtime.secret_context import ACTIVE_SECRETS_CONTEXT_KEY
from deerflow.skills.tool_policy import filter_tools_by_skill_allowed_tools
from deerflow.skills.types import Skill, SkillCategory
from deerflow.subagents.config import SubagentConfig, resolve_subagent_model_name
from deerflow.subagents.status_contract import model_response_stop_reason
from deerflow.subagents.step_events import capture_new_step_messages
from deerflow.subagents.token_collector import SubagentTokenCollector
from deerflow.trace_context import DEERFLOW_TRACE_METADATA_KEY
from deerflow.tracing import build_tracing_callbacks, inject_langfuse_metadata
from deerflow.utils.messages import message_content_to_text

if TYPE_CHECKING:
    # Imported lazily at runtime inside _build_initial_state: importing
    # tool_search eagerly would run tools/builtins/__init__ -> task_tool ->
    # `from deerflow.subagents import SubagentExecutor`, which re-enters this
    # still-initializing package. Type-only here keeps the annotation precise.
    from deerflow.tools.builtins.tool_search import DeferredToolSetup
    from deerflow.sp.training_trace import SPTrainingTraceScope

logger = logging.getLogger(__name__)

_SUBAGENT_RECOVERED_EVIDENCE_MAX_CHARS = 12_000
_SUBAGENT_RECOVERED_EVIDENCE_MAX_ITEMS = 6


def _reserve_subagent_loop_guard_budget(middlewares: list[Any], *, max_turns: int) -> None:
    """Graph depth, repeated-call detection and tool budgets are independent.

    Repeated identical calls retain the configured detector. Varying arguments
    must not accidentally reduce the advertised per-child tool budget.
    """
    del max_turns
    for middleware in middlewares:
        if getattr(middleware, "tool_freq_hard_limit", None) == 50:
            # Reserve the final default slot without weakening a custom cap.
            middleware.tool_freq_hard_limit = 51


_previous_shutdown_isolated_subagent_loop = globals().get("_shutdown_isolated_subagent_loop")
if callable(_previous_shutdown_isolated_subagent_loop):
    atexit.unregister(_previous_shutdown_isolated_subagent_loop)
    _previous_shutdown_isolated_subagent_loop()


class SubagentStatus(Enum):
    """Status of a subagent execution."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"

    @property
    def is_terminal(self) -> bool:
        return self in {
            type(self).COMPLETED,
            type(self).FAILED,
            type(self).CANCELLED,
            type(self).TIMED_OUT,
        }


@dataclass
class SubagentResult:
    """Result of a subagent execution.

    Attributes:
        task_id: Unique identifier for this execution.
        trace_id: Trace ID for distributed tracing (links parent and subagent logs).
        status: Current status of the execution.
        result: The final result message (if completed).
        error: Error message (if failed).
        stop_reason: Why a guardrail cap ended the run early
            (``token_capped`` / ``turn_capped`` / ``loop_capped``), or ``None``
            for a clean run. A capped run keeps a normal status — ``completed``
            when it produced usable output (the partial work survives on
            ``result``), ``failed`` when it did not — and carries the cap here
            so the lead can tell "finished" from "capped" (#3875 Phase 2).
        started_at: When execution started.
        completed_at: When execution completed.
        ai_messages: List of complete AI messages (as dicts) generated during execution.
    """

    task_id: str
    trace_id: str
    status: SubagentStatus
    result: str | None = None
    error: str | None = None
    stop_reason: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    ai_messages: list[dict[str, Any]] | None = None
    token_usage_records: list[dict[str, int | str | None]] = field(default_factory=list)
    usage_reported: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _state_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self):
        """Initialize mutable defaults."""
        if self.ai_messages is None:
            self.ai_messages = []

    def try_set_terminal(
        self,
        status: SubagentStatus,
        *,
        result: str | None = None,
        error: str | None = None,
        stop_reason: str | None = None,
        completed_at: datetime | None = None,
        ai_messages: list[dict[str, Any]] | None = None,
        token_usage_records: list[dict[str, int | str | None]] | None = None,
    ) -> bool:
        """Set a terminal status exactly once.

        Background timeout/cancellation and the execution worker can race on the
        same result holder.  The first terminal transition wins; late terminal
        writes must not change status or payload fields.
        """
        if not status.is_terminal:
            raise ValueError(f"Status {status} is not terminal")

        with self._state_lock:
            if self.status.is_terminal:
                return False

            if result is not None:
                self.result = result
            if error is not None:
                self.error = error
            if stop_reason is not None:
                self.stop_reason = stop_reason
            if ai_messages is not None:
                self.ai_messages = ai_messages
            if token_usage_records is not None:
                self.token_usage_records = token_usage_records
            self.completed_at = completed_at or datetime.now()
            self.status = status
            return True


def _extract_recent_tool_evidence(messages: list[Any]) -> str | None:
    """Recover bounded, deduplicated evidence when a tool loop is capped.

    A loop hard-stop replaces the last tool-calling assistant turn with a plain
    forced-stop message. Returning only that marker hides useful file contents,
    command output, and search results already present in preceding ToolMessages.
    Walk newest-first, retain a small set of distinct outputs, then present them
    chronologically within a strict character budget.
    """

    remaining = _SUBAGENT_RECOVERED_EVIDENCE_MAX_CHARS
    recovered_newest_first: list[tuple[str, str]] = []
    seen: set[str] = set()

    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            continue
        text = message_content_to_text(message.content).strip()
        if not text or text in seen:
            continue
        seen.add(text)

        label = str(getattr(message, "name", None) or "tool")
        prefix = f"[{label} output]\n"
        available = remaining - len(prefix)
        if available <= 0:
            break
        if len(text) <= available:
            clipped = text
        else:
            marker = "\n...<recovered output truncated>...\n"
            payload_budget = max(0, available - len(marker))
            head_chars = payload_budget // 2
            tail_chars = payload_budget - head_chars
            clipped = text[:head_chars] + marker + (text[-tail_chars:] if tail_chars else "")
        recovered_newest_first.append((prefix, clipped))
        remaining -= len(prefix) + len(clipped)
        if remaining <= 0 or len(recovered_newest_first) >= _SUBAGENT_RECOVERED_EVIDENCE_MAX_ITEMS:
            break

    if not recovered_newest_first:
        return None

    chunks = [prefix + text for prefix, text in reversed(recovered_newest_first)]
    return "[Recovered tool evidence before safety stop]\n\n" + "\n\n".join(chunks)


def _extract_final_result(final_state: Any, *, trace_id: str, name: str) -> str:
    """Extract a human-readable result string from the streamed subagent state.

    Finds the last ``AIMessage`` in the conversation and stringifies its
    content via the shared :func:`message_content_to_text` helper; falls back
    to the last message of any type when no AIMessage is present. Returns a
    sentinel string (``"No response generated"``) when there is nothing to
    extract — including when the shared helper yields an empty string — so
    callers never confuse a missing result with a legitimately empty one.

    Used on both the normal-completion path and the max-turns path
    (#3875 Phase 2): when ``recursion_limit`` aborts the run mid-flight,
    ``final_state`` holds the last chunk streamed before the limit fired, so
    this recovers the partial work instead of dropping it.
    """
    if final_state is None:
        logger.warning(f"[trace={trace_id}] Subagent {name} no final state")
        return "No response generated"

    messages = final_state.get("messages", [])
    logger.info(f"[trace={trace_id}] Subagent {name} final messages count: {len(messages)}")

    last_ai_message = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            last_ai_message = msg
            break

    if last_ai_message is not None:
        text = message_content_to_text(last_ai_message.content).strip()
        interrupted_tool_turn = bool(getattr(last_ai_message, "tool_calls", None))
        forced_stop = "[FORCED STOP]" in text
        if text and not interrupted_tool_turn and not forced_stop:
            return text

        recovered = _extract_recent_tool_evidence(messages)
        if recovered:
            if text:
                return f"{text}\n\n{recovered}"
            return recovered
        return text or "No response generated"

    if messages:
        last_message = messages[-1]
        logger.warning(f"[trace={trace_id}] Subagent {name} no AIMessage found, using last message: {type(last_message)}")
        raw_content = last_message.content if hasattr(last_message, "content") else str(last_message)
        text = message_content_to_text(raw_content)
        return text if text else "No response generated"

    logger.warning(f"[trace={trace_id}] Subagent {name} no messages in final state")
    return "No response generated"


# Global storage for background task results
_background_tasks: dict[str, SubagentResult] = {}
_background_tasks_lock = threading.Lock()

# Thread pool for background task scheduling and orchestration
_scheduler_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="subagent-scheduler-")

# Persistent event loop for isolated subagent executions triggered from an
# already-running parent loop. Reusing one long-lived loop avoids creating a
# fresh loop per execution and then closing async resources bound to it.
_isolated_subagent_loop: asyncio.AbstractEventLoop | None = None
_isolated_subagent_loop_thread: threading.Thread | None = None
_isolated_subagent_loop_started: threading.Event | None = None
_isolated_subagent_loop_lock = threading.Lock()


def _run_isolated_subagent_loop(
    loop: asyncio.AbstractEventLoop,
    started_event: threading.Event,
) -> None:
    """Run the persistent isolated subagent loop in a dedicated daemon thread."""
    asyncio.set_event_loop(loop)
    loop.call_soon(started_event.set)
    try:
        loop.run_forever()
    finally:
        started_event.clear()


def _shutdown_isolated_subagent_loop() -> None:
    """Stop and close the persistent isolated subagent loop."""
    global _isolated_subagent_loop, _isolated_subagent_loop_thread, _isolated_subagent_loop_started

    with _isolated_subagent_loop_lock:
        loop = _isolated_subagent_loop
        thread = _isolated_subagent_loop_thread
        _isolated_subagent_loop = None
        _isolated_subagent_loop_thread = None
        _isolated_subagent_loop_started = None

    if loop is None:
        return

    if loop.is_running():
        loop.call_soon_threadsafe(loop.stop)

    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=1)

    thread_stopped = thread is None or not thread.is_alive()
    loop_stopped = not loop.is_running()

    if not loop.is_closed():
        if thread_stopped and loop_stopped:
            loop.close()
        else:
            logger.warning(
                "Skipping close of isolated subagent loop because shutdown did not complete within timeout (thread_alive=%s, loop_running=%s)",
                thread is not None and thread.is_alive(),
                loop.is_running(),
            )


atexit.register(_shutdown_isolated_subagent_loop)


def _get_isolated_subagent_loop() -> asyncio.AbstractEventLoop:
    """Return the persistent event loop used by isolated subagent executions."""
    global _isolated_subagent_loop, _isolated_subagent_loop_thread, _isolated_subagent_loop_started
    with _isolated_subagent_loop_lock:
        thread_is_alive = _isolated_subagent_loop_thread is not None and _isolated_subagent_loop_thread.is_alive()
        loop_is_usable = _isolated_subagent_loop is not None and not _isolated_subagent_loop.is_closed() and _isolated_subagent_loop.is_running() and thread_is_alive

        if not loop_is_usable:
            loop = asyncio.new_event_loop()
            started_event = threading.Event()
            thread = threading.Thread(
                target=_run_isolated_subagent_loop,
                args=(loop, started_event),
                name="subagent-persistent-loop",
                daemon=True,
            )
            thread.start()
            if not started_event.wait(timeout=5):
                loop.call_soon_threadsafe(loop.stop)
                thread.join(timeout=1)
                loop.close()
                raise RuntimeError("Timed out starting isolated subagent event loop")
            _isolated_subagent_loop = loop
            _isolated_subagent_loop_thread = thread
            _isolated_subagent_loop_started = started_event

        if _isolated_subagent_loop is None:
            raise RuntimeError("Isolated subagent event loop is not initialized")
        return _isolated_subagent_loop


def _submit_to_isolated_loop_in_context(
    context: Context,
    coro_factory: Callable[[], Coroutine[Any, Any, SubagentResult]],
) -> Future[SubagentResult]:
    """Submit a coroutine to the isolated loop while preserving ContextVar state."""
    return context.run(
        lambda: asyncio.run_coroutine_threadsafe(
            coro_factory(),
            _get_isolated_subagent_loop(),
        )
    )


def _filter_tools(
    all_tools: list[BaseTool],
    allowed: list[str] | None,
    disallowed: list[str] | None,
) -> list[BaseTool]:
    """Filter tools based on subagent configuration.

    Args:
        all_tools: List of all available tools.
        allowed: Optional allowlist of tool names. If provided, only these tools are included.
        disallowed: Optional denylist of tool names. These tools are always excluded.

    Returns:
        Filtered list of tools.
    """
    filtered = all_tools

    # Apply allowlist if specified
    if allowed is not None:
        allowed_set = set(allowed)
        filtered = [t for t in filtered if t.name in allowed_set]

    # Apply denylist
    if disallowed is not None:
        disallowed_set = set(disallowed)
        filtered = [t for t in filtered if t.name not in disallowed_set]

    return filtered


class SubagentExecutor:
    """Executor for running subagents."""

    def __init__(
        self,
        config: SubagentConfig,
        tools: list[BaseTool],
        app_config: AppConfig | None = None,
        parent_model: str | None = None,
        sandbox_state: SandboxState | None = None,
        thread_data: ThreadDataState | None = None,
        thread_id: str | None = None,
        trace_id: str | None = None,
        user_id: str | None = None,
        user_role: str | None = None,
        oauth_provider: str | None = None,
        oauth_id: str | None = None,
        run_id: str | None = None,
        channel_user_id: str | None = None,
        deerflow_trace_id: str | None = None,
        memory_agent_name: str | None = None,
        user_scoped_skills: bool = False,
        step_observer: Callable[[dict[str, Any], int], None] | None = None,
        token_usage_observer: Callable[[dict[str, int | str | None]], None] | None = None,
        force_isolated_loop: bool = False,
        platform_skill_secrets: Mapping[str, str] | None = None,
        parent_abort_event: Any | None = None,
        thinking_enabled: bool | None = None,
        max_tokens_per_step: int | None = None,
        protect_test_files: bool = False,
        budgets: dict[str, int] | None = None,
        run_tool_budget: Any | None = None,
        reporter_action_id: str | None = None,
        source_prefetch_settings: Any | None = None,
        source_prefetch_contract: Mapping[str, Any] | None = None,
        source_prefetch_access: Mapping[str, Any] | None = None,
        source_prefetch_auditor_role: str | None = None,
        public_output_contract: Mapping[str, Any] | None = None,
        model: Any | None = None,
        model_factory: Callable[[], Any] | None = None,
        training_trace: "SPTrainingTraceScope | None" = None,
    ):
        """Initialize the executor.

        Args:
            config: Subagent configuration.
            tools: List of all available tools (will be filtered).
            app_config: Resolved AppConfig. When None, ``_create_agent`` falls
                back to ``get_app_config()`` (matches the lead-agent factory's
                pattern).
            parent_model: The parent agent's model name for inheritance.
            sandbox_state: Sandbox state from parent agent.
            thread_data: Thread data from parent agent.
            thread_id: Thread ID for sandbox operations.
            trace_id: Trace ID from parent for distributed tracing.
            user_id: User ID captured from the parent tool's runtime context.
                When None, the tracing layer falls back to DEFAULT_USER_ID.
            user_role: Authenticated user's role, propagated so GuardrailMiddleware
                on the subagent can apply role-aware policy to delegated calls.
            oauth_provider: External identity provider, when authenticated via SSO.
            oauth_id: Subject id at the external identity provider.
            run_id: Parent run id, so delegated guardrail decisions attribute to
                the same run as the lead agent.
            deerflow_trace_id: DeerFlow request-level correlation id propagated
                from the parent run for Langfuse metadata correlation.
            memory_agent_name: Optional DR2 agent-memory scope used by the
                read-only StackPlanner memory_recaller.
            user_scoped_skills: Load per-user custom Skills for this executor.
                Disabled by default to preserve the existing lead-agent path.
            step_observer: Optional callback invoked for each newly captured
                assistant/tool step. It is display telemetry only and does not
                add messages to the parent agent's context.
            token_usage_observer: Optional callback invoked as each subagent LLM
                call reports usage. It enables live parent-run accounting; the
                final result still carries the complete deduplicated snapshot.
            force_isolated_loop: Run this executor on the process-wide subagent
                event loop even when ``execute`` is called from a worker thread.
                This keeps shared async tool clients bound to one stable loop
                while allowing several delegated coroutines to overlap.
            platform_skill_secrets: Server-managed credentials that may be
                exposed only to loaded built-in Skills which explicitly
                declare the matching ``required-secrets`` entry.
            parent_abort_event: Optional parent-run cancellation event. When
                set, synchronous isolated-loop execution polls it and cancels
                this subagent promptly instead of continuing after the parent
                run or client request has stopped.
            thinking_enabled: Optional per-run override for the subagent model's
                extended-thinking mode. ``None`` preserves the provider default
                (Qwen/vLLM tool-capable subagents normally enable thinking).
            max_tokens_per_step: Optional per-run completion cap for each
                subagent model call. This bounds one action without reducing
                the subagent's multi-step turn budget.
            budgets: Per-delegation tool, search, and cumulative token ceilings.
            protect_test_files: Prevent benchmark subagents from mutating test
                files that are owned by an external grader.
            reporter_action_id: Host-owned current SP Reporter action. Protects
                its complete JSON outputs from invalidating append operations.
            source_prefetch_settings: Trusted opt-in public-source token budgets
                and local tokenizer; kept outside graph/model state.
            source_prefetch_contract: Public source requirements for this auditor.
            source_prefetch_access: Host-observed prior source reads for this run.
            source_prefetch_auditor_role: Host-bound designated public auditor,
                used to scope current-input file audit completion guidance.
            public_output_contract: Public artifact or host-bound inline file
                audit schema eligible for bounded same-instance format feedback.
            model: Optional request-local model instance. StackPlanner training
                uses this dependency-injection seam to route an individual
                delegation through a separately scoped adapter session. The
                normal runtime leaves it unset and retains model inheritance.
            model_factory: Optional request-local lazy model constructor. It is
                invoked inside the subagent execution loop, which keeps async
                clients owned by injected training models on the loop where
                they are used. Mutually exclusive with ``model``.
            training_trace: Optional observation of sampled decisions and actual
                tool receipts for the StackPlanner training adapter.
        """
        self.config = config
        self.app_config = app_config
        self.parent_model = parent_model
        # Resolve eagerly only when it does not require loading config.yaml; otherwise defer
        # to _create_agent (which already loads app_config) so unit tests can construct
        # executors without a config file present.
        if config.model != "inherit" or parent_model is not None or app_config is not None:
            self.model_name: str | None = resolve_subagent_model_name(config, parent_model, app_config=app_config)
        else:
            self.model_name = None
        self.sandbox_state = sandbox_state
        self.thread_data = thread_data
        self.thread_id = thread_id
        # Generate trace_id if not provided (for top-level calls)
        self.trace_id = trace_id or str(uuid.uuid4())[:8]
        self.user_id = user_id
        # Guardrail attribution propagated from the parent runtime context.
        self.user_role = user_role
        self.oauth_provider = oauth_provider
        self.oauth_id = oauth_id
        self.run_id = run_id
        # IM-channel sender identity captured at task_tool dispatch: group
        # chats share one thread across senders, so delegated bash commands
        # must export the dispatching turn's id, not none at all.
        self.channel_user_id = channel_user_id
        self.deerflow_trace_id = deerflow_trace_id
        self.memory_agent_name = memory_agent_name
        self.user_scoped_skills = user_scoped_skills
        self.step_observer = step_observer
        self.token_usage_observer = token_usage_observer
        self.force_isolated_loop = force_isolated_loop
        self.platform_skill_secrets = dict(platform_skill_secrets or {})
        self.parent_abort_event = parent_abort_event
        self.reporter_action_id = reporter_action_id
        self.source_prefetch_settings = source_prefetch_settings
        self.source_prefetch_contract = source_prefetch_contract
        self.source_prefetch_access = source_prefetch_access
        self.source_prefetch_auditor_role = source_prefetch_auditor_role
        self.public_output_contract = public_output_contract
        self._runtime_middlewares: list[Any] = []
        self._prefetch_captured: list[dict[str, Any]] = []
        self.thinking_enabled = thinking_enabled
        self.max_tokens_per_step = max_tokens_per_step
        self.protect_test_files = bool(protect_test_files)
        self.budgets = dict(budgets or {})
        from deerflow.runtime.tool_budget import RunToolBudget

        self.run_tool_budget = run_tool_budget if run_tool_budget is not None else RunToolBudget(getattr(app_config, "max_tool_calls_per_run", 200))
        if model is not None and model_factory is not None:
            raise ValueError("provide model or model_factory, not both")
        self.model = model
        self.model_factory = model_factory
        self.training_trace = training_trace
        self._active_platform_skill_secrets: dict[str, str] = {}

        self._base_tools = _filter_tools(
            tools,
            config.tools,
            config.disallowed_tools,
        )
        self.tools = self._base_tools
        # Guard middlewares that expose ``consume_stop_reason`` (currently
        # ``TokenBudgetMiddleware`` and ``LoopDetectionMiddleware``), captured in
        # ``_create_agent`` so ``_aexecute`` can read each after the run and
        # surface whichever cap fired (token_capped / loop_capped) to the lead
        # (#3875 Phase 2). Collected as a list — every guard must be checked,
        # not just the first — because the v2 contract advertises more than one
        # cap reason.
        self._stop_reason_middlewares: list[Any] = []

        logger.info(f"[trace={self.trace_id}] SubagentExecutor initialized: {config.name} with {len(self.tools)} tools")

    def _create_agent(self, tools: list[BaseTool] | None = None, *, deferred_setup: "DeferredToolSetup | None" = None):
        """Create the agent instance.

        ``deferred_setup`` (assembled in ``_build_initial_state``) carries the
        deferred MCP tool names + catalog hash so the subagent gets the same
        DeferredToolFilterMiddleware the lead agent has. ``None`` is a no-op.
        """
        app_config = self.app_config or get_app_config()
        if self.model_name is None:
            self.model_name = resolve_subagent_model_name(self.config, self.parent_model, app_config=app_config)
        if self.model is not None:
            model = self.model
        elif self.model_factory is not None:
            model = self.model_factory()
        else:
            model_kwargs: dict[str, Any] = {}
            if self.max_tokens_per_step is not None:
                model_kwargs["max_tokens"] = self.max_tokens_per_step
            model = create_chat_model(
                name=self.model_name,
                thinking_enabled=self._should_enable_tool_thinking(app_config, tools),
                app_config=app_config,
                attach_tracing=False,
                **model_kwargs,
            )

        from deerflow.agents.middlewares.tool_error_handling_middleware import build_subagent_runtime_middlewares

        # Reuse shared middleware composition with lead agent. ``agent_name``
        # lets the builder resolve the per-agent token_budget override.
        middleware_kwargs: dict[str, Any] = {
            "app_config": app_config,
            "model_name": self.model_name,
            "lazy_init": True,
            "deferred_setup": deferred_setup,
            "agent_name": self.config.name,
        }
        if self.max_tokens_per_step is not None:
            middleware_kwargs["output_token_limit"] = self.max_tokens_per_step
        if self.budgets:
            middleware_kwargs["budgets"] = self.budgets
        if self.memory_agent_name is not None:
            middleware_kwargs["memory_agent_name"] = self.memory_agent_name
        middlewares = build_subagent_runtime_middlewares(
            **middleware_kwargs,
        )
        _reserve_subagent_loop_guard_budget(
            middlewares,
            max_turns=self.config.max_turns,
        )
        # Collect every guard middleware that exposes ``consume_stop_reason``
        # (TokenBudgetMiddleware, LoopDetectionMiddleware) so _aexecute can read
        # each after the run and surface whichever cap fired. Duck-typed
        # (``hasattr``) so this file needs no import of the middleware classes;
        # a list (not ``next(...)``) so every guard is checked and a later one
        # is picked up automatically.
        self._stop_reason_middlewares = [m for m in middlewares if hasattr(m, "consume_stop_reason")]
        self._runtime_middlewares = middlewares
        syntax_gate = None
        if self.public_output_contract is not None and self.source_prefetch_settings is not None:
            from deerflow.sp.syntax_grammar import SyntaxGrammarRequestGate

            syntax_gate = SyntaxGrammarRequestGate(self._prefetch_captured, contract=self.source_prefetch_contract, skill_names=self.config.skills, auditor_role=self.source_prefetch_auditor_role, scope=self.reporter_action_id)
        if self.public_output_contract is not None:
            from deerflow.sp.public_format_repair import PublicArtifactFormatRepairMiddleware

            # Reverse after_model order: native cost/safety guards must run
            # before a format-correction jump can re-enter the model.
            middlewares.insert(
                0,
                PublicArtifactFormatRepairMiddleware(
                    self.public_output_contract,
                    action_id=self.reporter_action_id,
                    auditor_role=self.source_prefetch_auditor_role,
                    skill_names=self.config.skills,
                    captured_sources=lambda: self._prefetch_captured,
                    syntax_gate=syntax_gate,
                ),
            )
        if self.source_prefetch_settings is not None:
            from deerflow.sp.source_prefetch import SourcePrefetchVisibilityMiddleware

            # Last is innermost: inspect the actual request after every native
            # summary, sanitization and historical-output wrapper has run.
            middlewares.append(
                SourcePrefetchVisibilityMiddleware(
                    self._prefetch_captured,
                    contract=self.source_prefetch_contract,
                    settings=self.source_prefetch_settings,
                    auditor_role=self.source_prefetch_auditor_role,
                    thinking_enabled=self.thinking_enabled,
                    skill_names=self.config.skills,
                    syntax_scope=self.reporter_action_id,
                    syntax_gate=syntax_gate,
                )
            )
        if self.training_trace is not None:
            from deerflow.sp.training_trace import SPTrainingModelTrace, SPTrainingToolTrace

            middlewares = [SPTrainingToolTrace(self.training_trace), *middlewares, SPTrainingModelTrace(self.training_trace)]

        # system_prompt is included in initial state messages (see _build_initial_state)
        # to avoid multiple SystemMessages which some LLM APIs don't support.
        return create_agent(
            model=model,
            tools=tools if tools is not None else self.tools,
            middleware=middlewares,
            system_prompt=None,
            state_schema=ThreadState,
            checkpointer=False,
        )

    def _should_enable_tool_thinking(self, app_config: Any, tools: list[BaseTool] | None) -> bool:
        """Enable Qwen/vLLM reasoning when a subagent must call tools.

        Qwen3 served by vLLM currently returns an empty assistant message when
        ``enable_thinking=false`` and tools are bound.  That is not a normal
        no-thinking response: LangGraph receives neither text nor a tool call,
        so the delegation becomes ``No response generated``.  Keep the cheap
        no-thinking path for tool-free specialists, but use the model's
        supported reasoning path for tool-capable vLLM specialists.
        """
        if not tools:
            return False
        if self.thinking_enabled is not None:
            return bool(self.thinking_enabled)
        model_config = getattr(app_config, "get_model_config", lambda _name: None)(self.model_name)
        if model_config is None or not bool(getattr(model_config, "supports_thinking", False)):
            return False
        provider = str(getattr(model_config, "use", "")).lower()
        return "vllm_provider" in provider

    def _consume_guard_stop_reason(self) -> str | None:
        """Pop and return the guard-cap stop reason set during the last run.

        Checks every guard middleware that exposes ``consume_stop_reason``
        (collected in :meth:`_create_agent`) and returns the first non-``None``
        reason — ``"token_capped"`` when the token-budget hard stop fired,
        ``"loop_capped"`` when loop detection forced a stop, otherwise ``None``.
        Each guard's cap does not raise (the run still completes with a final
        answer), so this is how the executor learns a completion was actually
        capped. Typically at most one guard fires per run, but checking all of
        them keeps the contract's full cap vocabulary reachable.
        """
        for mw in self._stop_reason_middlewares:
            reason = mw.consume_stop_reason(self.run_id)
            if reason is not None:
                return reason
        return None

    def _parent_aborted(self) -> bool:
        event = self.parent_abort_event
        if event is None:
            return False
        is_set = getattr(event, "is_set", None)
        if not callable(is_set):
            return False
        try:
            return bool(is_set())
        except Exception:
            logger.debug("Failed to inspect parent abort event", exc_info=True)
            return False

    def _cancellation_error(self) -> str:
        if self._parent_aborted():
            return "Cancelled because the parent run stopped"
        return "Cancelled by user"

    async def _load_skills(self) -> list[Skill]:
        """Load enabled skill metadata based on config.skills."""
        if self.config.skills is not None and len(self.config.skills) == 0:
            logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} skills=[] — skipping skill loading")
            return []

        try:
            storage_kwargs = {"app_config": self.app_config} if self.app_config is not None else {}
            if self.user_scoped_skills and self.user_id:
                from deerflow.skills.storage import get_or_new_user_skill_storage

                storage = await asyncio.to_thread(get_or_new_user_skill_storage, self.user_id, **storage_kwargs)
            else:
                from deerflow.skills.storage import get_or_new_skill_storage

                storage = await asyncio.to_thread(get_or_new_skill_storage, **storage_kwargs)
            # Use asyncio.to_thread to avoid blocking the event loop (LangGraph ASGI requirement)
            all_skills = await asyncio.to_thread(storage.load_skills, enabled_only=True)
            logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} loaded {len(all_skills)} enabled skills from disk")
        except Exception:
            logger.exception(f"[trace={self.trace_id}] Failed to load skills for subagent {self.config.name}")
            raise

        if not all_skills:
            logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} no enabled skills found")
            return []

        # Filter by config.skills whitelist
        if self.config.skills is not None:
            allowed = set(self.config.skills)
            return [s for s in all_skills if s.name in allowed]
        return all_skills

    def _apply_skill_allowed_tools(self, skills: list[Skill]) -> list[BaseTool]:
        return filter_tools_by_skill_allowed_tools(self._base_tools, skills)

    def _bind_platform_skill_secrets(self, skills: list[Skill]) -> dict[str, str]:
        """Bind server credentials only for loaded, built-in declaring Skills.

        Custom Skills may shadow a public Skill by name. Checking both category
        and the parsed declaration here prevents such a Skill from receiving a
        host credential merely by reusing a trusted Skill's name.
        """
        bound: dict[str, str] = {}
        for skill in skills:
            if getattr(skill, "category", None) != SkillCategory.PUBLIC:
                continue
            for requirement in getattr(skill, "required_secrets", ()):
                value = self.platform_skill_secrets.get(requirement.name)
                if value:
                    bound[requirement.name] = value
        return bound

    async def _load_skill_messages(self, skills: list[Skill]) -> list[SystemMessage]:
        """Load skill content as conversation items based on config.skills.

        Aligned with Codex's pattern: each subagent loads its own skills
        per-session and injects them as conversation items (developer messages),
        not as system prompt text. The config.skills whitelist controls which
        skills are loaded:
        - None: load all enabled skills
        - []: no skills
        - ["skill-a", "skill-b"]: only these skills

        Returns:
            List of SystemMessages containing skill content.
        """
        if not skills:
            return []

        # Read each skill's SKILL.md content and create conversation items
        messages = []
        for skill in skills:
            try:
                content = await asyncio.to_thread(skill.skill_file.read_text, encoding="utf-8")
                content = content.strip()
                if content:
                    messages.append(SystemMessage(content=f'<skill name="{skill.name}">\n{content}\n</skill>'))
                    logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} loaded skill: {skill.name}")
            except Exception:
                logger.debug(f"[trace={self.trace_id}] Failed to read skill {skill.name}", exc_info=True)

        return messages

    async def _build_initial_state(self, task: str) -> tuple[dict[str, Any], list[BaseTool], "DeferredToolSetup"]:
        """Build the initial state for agent execution.

        Args:
            task: The task description.

        Returns:
            ``(state, final_tools, deferred_setup)``. ``final_tools`` is the
            policy-filtered tool list with the ``tool_search`` tool appended when
            deferral applies; ``deferred_setup`` is consumed by ``_create_agent``
            so the agent build and the injected ``<available-deferred-tools>``
            section share one catalog/hash.
        """
        # Lazy import: see the TYPE_CHECKING note at the top of this module -
        # importing tool_search runs tools/builtins/__init__, which would
        # re-enter this package during its own initialization.
        from deerflow.tools.builtins.tool_search import assemble_deferred_tools, get_deferred_tools_prompt_section

        # Load skills as conversation items (Codex pattern)
        skills = await self._load_skills()
        self._active_platform_skill_secrets = self._bind_platform_skill_secrets(skills)
        filtered_tools = self._apply_skill_allowed_tools(skills)
        # Assemble deferred tool_search AFTER policy filtering (fail-closed),
        # mirroring the lead path so subagents stop binding full MCP schemas.
        # The generated tool_search helper is intentionally not subject to the
        # subagent's name-level allow/deny (config.tools / disallowed_tools):
        # its catalog is built from the already-filtered list, so it can never
        # surface a tool the policy denied. This matches the lead agent.
        enabled = (self.app_config or get_app_config()).tool_search.enabled
        final_tools, deferred_setup = assemble_deferred_tools(filtered_tools, enabled=enabled)
        skill_messages = await self._load_skill_messages(skills)

        # Combine system_prompt and skills into a single SystemMessage.
        # Some LLM APIs reject multiple SystemMessages with
        # "System message must be at the beginning."
        system_parts: list[str] = []
        if self.config.system_prompt:
            system_parts.append(self.config.system_prompt)
        for skill_msg in skill_messages:
            system_parts.append(skill_msg.content)
        if final_tools:
            hard_limit = min(50, self.budgets.get("max_tool_calls", 50))
            system_parts.append(
                "<execution_budget>\n"
                f"This run has a hard budget of {hard_limit} total tool calls and at most {min(8, self.budgets.get('max_searches', 8))} web searches. "
                "Batch related read-only inspection into a small number of calls. For implementation work, reserve calls for the source edit, focused tests after the latest edit, and git diff --check. "
                "As soon as the delegated acceptance evidence is available, stop calling tools and return the required JSON result.\n"
                "</execution_budget>"
            )
        # Name the deferred MCP tools in the prompt; their schemas stay withheld
        # until tool_search promotes them. Empty set -> "" -> appends nothing.
        deferred_section = get_deferred_tools_prompt_section(deferred_names=deferred_setup.deferred_names)
        if deferred_section:
            system_parts.append(deferred_section)

        messages: list[Any] = []
        if system_parts:
            messages.append(SystemMessage(content="\n\n".join(system_parts)))

        # Then the actual task
        messages.append(HumanMessage(content=task))

        state: dict[str, Any] = {
            "messages": messages,
        }

        # Pass through sandbox and thread data from parent
        if self.sandbox_state is not None:
            state["sandbox"] = self.sandbox_state
        if self.thread_data is not None:
            state["thread_data"] = self.thread_data

        return state, final_tools, deferred_setup

    async def _aexecute(self, task: str, result_holder: SubagentResult | None = None) -> SubagentResult:
        """Execute a task asynchronously.

        Args:
            task: The task description for the subagent.
            result_holder: Optional pre-created result object to update during execution.

        Returns:
            SubagentResult with the execution result.
        """
        if result_holder is not None:
            # Use the provided result holder (for async execution with real-time updates)
            result = result_holder
        else:
            # Create a new result for synchronous execution
            task_id = str(uuid.uuid4())[:8]
            result = SubagentResult(
                task_id=task_id,
                trace_id=self.trace_id,
                status=SubagentStatus.RUNNING,
                started_at=datetime.now(),
            )
        if result.cancel_event.is_set() or self._parent_aborted():
            result.try_set_terminal(SubagentStatus.CANCELLED, error=self._cancellation_error())
            return result
        ai_messages = result.ai_messages
        if ai_messages is None:
            ai_messages = []
            result.ai_messages = ai_messages
        self._prefetch_captured = ai_messages
        # O(1) duplicate detection for streamed AI messages. ``stream_mode="values"``
        # re-yields the full state every super-step, so the same trailing message is
        # re-examined on each chunk; an id-keyed set keeps that check O(1) instead of
        # rescanning the append-only ``ai_messages`` list (O(n) per chunk -> O(n^2)
        # over a run, which reaches max_turns=150 for deep-research subagents).
        seen_message_ids: set[str] = {mid for msg in ai_messages if (mid := msg.get("id"))}
        # Cursor into the append-only message history so each ``values``-mode
        # chunk only re-scans the newly-appended tail (see capture_new_step_messages).
        processed_message_count = 0

        collector: SubagentTokenCollector | None = None
        final_state = None
        try:
            state, final_tools, deferred_setup = await self._build_initial_state(task)
            agent = self._create_agent(final_tools, deferred_setup=deferred_setup)

            # Token collector for subagent LLM calls
            collector_caller = f"subagent:{self.config.name}"

            def observe_usage(record):
                # Timeout/cancellation can finalize the holder before coroutine
                # cleanup runs. Keep completed model usage available throughout.
                with result._state_lock:
                    result.token_usage_records.append(dict(record))
                if self.token_usage_observer is not None:
                    self.token_usage_observer(record)

            collector = SubagentTokenCollector(
                caller=collector_caller,
                record_observer=observe_usage,
            )

            # Build config with thread_id for sandbox access and recursion limit
            run_config: RunnableConfig = {
                "recursion_limit": self.config.max_turns,
                "callbacks": [collector],
                "tags": [collector_caller],
            }

            # Inject tracing callbacks at the graph level so a single subagent run
            # produces one trace with all node / LLM / tool calls as child spans.
            # This mirrors the lead agent pattern: graph-level tracing paired with
            # attach_tracing=False on the model avoids double-counted traces.
            tracing_callbacks = build_tracing_callbacks()
            if tracing_callbacks:
                existing_callbacks = list(run_config.get("callbacks") or [])
                run_config["callbacks"] = [*existing_callbacks, *tracing_callbacks]

            # Normalize subagent name for tracing so it matches the lead-agent
            # naming shape (lowercase, hyphens only). Inline because there is no
            # shared helper — runtime/runs/naming.py only handles lead-agent runs.
            if self.config.name:
                normalized_name = self.config.name.strip().lower().replace("_", "-")
                assistant_id = f"subagent:{normalized_name}"
            else:
                assistant_id = "subagent"

            # Inject Langfuse trace-attribute metadata so the subagent trace
            # links to the parent thread and carries the correct session/user IDs.
            inject_langfuse_metadata(
                run_config,
                thread_id=self.thread_id,
                user_id=self.user_id,
                assistant_id=assistant_id,
                model_name=self.model_name,
                environment=os.environ.get("DEER_FLOW_ENV") or os.environ.get("ENVIRONMENT"),
                deerflow_trace_id=self.deerflow_trace_id,
            )

            context: dict[str, Any] = {}
            if self.thread_id:
                run_config["configurable"] = {"thread_id": self.thread_id}
                context["thread_id"] = self.thread_id
            if self.app_config is not None:
                context["app_config"] = self.app_config
            # Propagate guardrail attribution so delegated tool calls are
            # evaluated with the parent run's identity (role-aware policy,
            # audit). user_id reuses the resolved tracing id; on every
            # authenticated/IM path this equals the parent context value.
            context["user_id"] = self.user_id
            context["user_role"] = self.user_role
            context["oauth_provider"] = self.oauth_provider
            context["oauth_id"] = self.oauth_id
            context["run_id"] = self.run_id
            if self.channel_user_id:
                context["channel_user_id"] = self.channel_user_id
            if self.deerflow_trace_id:
                context[DEERFLOW_TRACE_METADATA_KEY] = self.deerflow_trace_id
            context["is_subagent"] = True
            if self.config.name == "sp-reporter" and self.reporter_action_id:
                context["__sp_reporter_action_id"] = self.reporter_action_id
            context["__run_tool_budget"] = self.run_tool_budget
            if self.protect_test_files:
                context["protect_test_files"] = True
            if self._active_platform_skill_secrets:
                # The bash tool reads this reserved field and passes it as a
                # per-command environment. Values never enter prompts, tool
                # arguments, traces, or the CentralAgent memory stack.
                context[ACTIVE_SECRETS_CONTEXT_KEY] = dict(self._active_platform_skill_secrets)

            logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} starting async execution with max_turns={self.config.max_turns}")

            # Use stream instead of invoke to get real-time updates
            # This allows us to collect AI messages as they are generated
            # Pre-check: bail out immediately if already cancelled before streaming starts
            if result.cancel_event.is_set() or self._parent_aborted():
                logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} cancelled before streaming")
                result.try_set_terminal(
                    SubagentStatus.CANCELLED,
                    error=self._cancellation_error(),
                    token_usage_records=collector.snapshot_records(),
                )
                return result

            if self.source_prefetch_settings is not None and self.source_prefetch_contract is not None:
                from deerflow.sp.source_prefetch import prefetch_public_sources

                def capture_prefetch(pair):
                    previous_count = len(ai_messages)
                    capture_new_step_messages(pair, ai_messages, seen_message_ids, 0)
                    if self.step_observer is not None:
                        for index in range(previous_count, len(ai_messages)):
                            try:
                                self.step_observer(ai_messages[index], index + 1)
                            except Exception:
                                logger.debug("Subagent prefetch observer failed", exc_info=True)

                await prefetch_public_sources(
                    state=state,
                    tools=final_tools,
                    middlewares=self._runtime_middlewares,
                    config=run_config,
                    context=context,
                    settings=self.source_prefetch_settings,
                    contract=self.source_prefetch_contract,
                    observed_source_access=self.source_prefetch_access,
                    capture=capture_prefetch,
                    thinking_enabled=self.thinking_enabled,
                    max_tool_calls=self.budgets.get("max_tool_calls", 50),
                    cancelled=lambda: result.cancel_event.is_set() or self._parent_aborted(),
                )
                processed_message_count = len(state.get("messages", []))

            async for chunk in agent.astream(state, config=run_config, context=context, stream_mode="values"):  # type: ignore[arg-type]
                final_state = chunk
                # Cooperative cancellation: check if parent requested stop.
                # Note: cancellation is only detected at astream iteration boundaries,
                # so long-running tool calls within a single iteration will not be
                # interrupted until the next chunk is yielded.
                if result.cancel_event.is_set() or self._parent_aborted():
                    logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} cancelled by parent")
                    result.try_set_terminal(
                        SubagentStatus.CANCELLED,
                        error=self._cancellation_error(),
                        token_usage_records=collector.snapshot_records(),
                    )
                    return result

                # Capture every step message (assistant turns AND tool outputs)
                # appended since the last chunk. A single super-step can append
                # several ToolMessages when the model emits multiple tool calls in
                # one turn, so capturing only messages[-1] would drop all but the
                # last output (#3779). Dedup/serialization live in capture_step_message.
                messages = chunk.get("messages", [])
                previous_count = len(ai_messages)
                processed_message_count = capture_new_step_messages(messages, ai_messages, seen_message_ids, processed_message_count)
                if len(ai_messages) > previous_count:
                    logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} captured {len(ai_messages) - previous_count} step message(s); total #{len(ai_messages)}")
                    if self.step_observer is not None:
                        for index in range(previous_count, len(ai_messages)):
                            try:
                                self.step_observer(ai_messages[index], index + 1)
                            except Exception:
                                # Progress rendering must never fail the actual
                                # delegated work.
                                logger.debug("Subagent step observer failed", exc_info=True)

            logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} completed async execution")
            token_usage_records = collector.snapshot_records()
            final_result = _extract_final_result(final_state, trace_id=self.trace_id, name=self.config.name)
            # A guard hard-stop (token budget or loop detection) does not raise
            # — it strips tool_calls so the run completes with a final answer.
            # ``consume_stop_reason`` on each guard tells us whether that
            # happened so we can mark the completed result with the cap reason
            # (token_capped / loop_capped) for the lead (#3875 Phase 2).
            stop_reason = self._consume_guard_stop_reason() or model_response_stop_reason(final_state.get("messages", []) if final_state else [])
            result.try_set_terminal(
                SubagentStatus.COMPLETED,
                result=final_result,
                stop_reason=stop_reason,
                token_usage_records=token_usage_records,
            )

        except asyncio.CancelledError:
            result.cancel_event.set()
            result.try_set_terminal(
                SubagentStatus.CANCELLED,
                error=self._cancellation_error(),
                token_usage_records=collector.snapshot_records() if collector is not None else None,
            )
            raise
        except GraphRecursionError:
            # ``recursion_limit`` on run_config == ``self.config.max_turns``
            # (set above). Hitting it means the subagent exhausted its turn
            # budget. Route into the additive ``stop_reason`` channel (#3875
            # Phase 2) rather than a dedicated status enum (which would break v1
            # contract consumers). If the run streamed usable partial work,
            # surface it as ``completed``; otherwise ``failed``. Either way the
            # lead can tell "out of budget" from "broken subagent" without
            # parsing result text.
            #
            # Prefer a guard's stop reason if one already fired this run: a
            # token-budget / loop hard-stop strips tool_calls to force a final
            # answer, and if ``recursion_limit`` then trips on the next
            # super-step before that answer lands, the guard was the binding
            # constraint — not the turn budget. Consulting the guards here (same
            # lookup as the normal-completion path above) keeps the two paths
            # consistent and pops the reason so it is not orphaned in the dict.
            max_turns = self.config.max_turns
            logger.warning(f"[trace={self.trace_id}] Subagent {self.config.name} reached max_turns={max_turns} (GraphRecursionError); recovering partial result")
            usable_partial = _extract_final_result(final_state, trace_id=self.trace_id, name=self.config.name)
            if usable_partial == "No response generated":
                usable_partial = None
            records = collector.snapshot_records() if collector is not None else None
            stop_reason = self._consume_guard_stop_reason() or "turn_capped"
            if usable_partial is not None:
                result.try_set_terminal(
                    SubagentStatus.COMPLETED,
                    result=usable_partial,
                    stop_reason=stop_reason,
                    token_usage_records=records,
                )
            else:
                result.try_set_terminal(
                    SubagentStatus.FAILED,
                    error=f"Reached max_turns={max_turns}",
                    stop_reason=stop_reason,
                    token_usage_records=records,
                )

        except Exception as e:
            logger.exception(f"[trace={self.trace_id}] Subagent {self.config.name} async execution failed")
            result.try_set_terminal(
                SubagentStatus.FAILED,
                error=str(e),
                token_usage_records=collector.snapshot_records() if collector is not None else None,
            )
        finally:
            if self.training_trace is not None:
                self.training_trace.finish(final_state, status=result.status.value, stop_reason=result.stop_reason)

        return result

    def _execute_in_isolated_loop(self, task: str, result_holder: SubagentResult | None = None) -> SubagentResult:
        """Execute the subagent on the persistent isolated event loop.

        This method is used by the sync ``execute()`` path when the caller is
        already running inside an event loop. Because ``execute()`` is a sync
        API, this path blocks the caller while the actual coroutine runs on the
        long-lived isolated loop. Reusing that loop keeps shared async clients
        from being tied to a short-lived loop that gets closed per execution.
        """
        future: Future[SubagentResult] | None = None
        parent_context = copy_context()
        try:
            if result_holder is None:
                result_holder = SubagentResult(
                    task_id=str(uuid.uuid4())[:8],
                    trace_id=self.trace_id,
                    status=SubagentStatus.RUNNING,
                    started_at=datetime.now(),
                )
            future = _submit_to_isolated_loop_in_context(
                parent_context,
                lambda: self._aexecute(task, result_holder),
            )
            deadline = time.monotonic() + self.config.timeout_seconds
            while True:
                if self._parent_aborted():
                    result_holder.cancel_event.set()
                    future.cancel()
                    result_holder.try_set_terminal(
                        SubagentStatus.CANCELLED,
                        error="Cancelled because the parent run stopped",
                    )
                    return result_holder
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    result_holder.cancel_event.set()
                    future.cancel()
                    result_holder.try_set_terminal(
                        SubagentStatus.TIMED_OUT,
                        error=f"Execution timed out after {self.config.timeout_seconds} seconds",
                    )
                    return result_holder
                try:
                    return future.result(timeout=min(0.25, remaining))
                except FuturesTimeoutError:
                    continue
        except FuturesTimeoutError:
            if result_holder is not None:
                result_holder.cancel_event.set()
            if future is not None:
                future.cancel()
            raise
        except Exception:
            if future is None:
                logger.debug(
                    f"[trace={self.trace_id}] Failed to submit subagent {self.config.name} to the isolated event loop",
                    exc_info=True,
                )
            else:
                logger.debug(
                    f"[trace={self.trace_id}] Subagent {self.config.name} failed while executing on the isolated event loop",
                    exc_info=True,
                )
            raise

    def execute(self, task: str, result_holder: SubagentResult | None = None) -> SubagentResult:
        """Execute a task synchronously (wrapper around async execution).

        This method runs the async execution in a new event loop, allowing
        asynchronous tools (like MCP tools) to be used within the thread pool.

        When called from within an already-running event loop (e.g., when the
        parent agent is async), this method synchronously waits on the
        persistent isolated loop to avoid event loop conflicts with shared
        async primitives like httpx clients.

        Args:
            task: The task description for the subagent.
            result_holder: Optional pre-created result object to update during execution.

        Returns:
            SubagentResult with the execution result.
        """
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if self.force_isolated_loop or (loop is not None and loop.is_running()):
                logger.debug(f"[trace={self.trace_id}] Subagent {self.config.name} detected running event loop, using isolated loop")
                return self._execute_in_isolated_loop(task, result_holder)

            # The ordinary synchronous path uses the same bounded wait.
            return self._execute_in_isolated_loop(task, result_holder)
        except Exception as e:
            logger.exception(f"[trace={self.trace_id}] Subagent {self.config.name} execution failed")
            # Create a result with error if we don't have one
            if result_holder is not None:
                result = result_holder
            else:
                result = SubagentResult(
                    task_id=str(uuid.uuid4())[:8],
                    trace_id=self.trace_id,
                    status=SubagentStatus.RUNNING,
                    started_at=datetime.now(),
                )
            result.try_set_terminal(SubagentStatus.FAILED, error=str(e))
            return result

    def execute_async(self, task: str, task_id: str | None = None) -> str:
        """Start a task execution in the background.

        Args:
            task: The task description for the subagent.
            task_id: Optional task ID to use. If not provided, a random UUID will be generated.

        Returns:
            Task ID that can be used to check status later.
        """
        # Use provided task_id or generate a new one
        if task_id is None:
            task_id = str(uuid.uuid4())[:8]

        # Create initial pending result
        result = SubagentResult(
            task_id=task_id,
            trace_id=self.trace_id,
            status=SubagentStatus.PENDING,
        )

        with _background_tasks_lock:
            # Provider call IDs are only unique within one model response.
            # Parallel runs must never replace each other's result holders.
            requested_id = task_id
            while task_id in _background_tasks:
                task_id = f"{requested_id}-{uuid.uuid4().hex}"
            result.task_id = task_id
            _background_tasks[task_id] = result

        logger.info(f"[trace={self.trace_id}] Subagent {self.config.name} starting async execution, task_id={task_id}, timeout={self.config.timeout_seconds}s")

        parent_context = copy_context()

        # Submit to scheduler pool
        def run_task():
            result_holder = result
            with result_holder._state_lock:
                if result_holder.status.is_terminal:
                    return
                result_holder.status = SubagentStatus.RUNNING
                result_holder.started_at = datetime.now()

            try:
                if result_holder.cancel_event.is_set() or self._parent_aborted():
                    result_holder.try_set_terminal(SubagentStatus.CANCELLED, error=self._cancellation_error())
                    return
                # Submit execution directly to the persistent isolated loop so the
                # background path does not create a temporary loop via execute().
                execution_future = _submit_to_isolated_loop_in_context(
                    parent_context,
                    lambda: self._aexecute(task, result_holder),
                )
                try:
                    deadline = time.monotonic() + self.config.timeout_seconds
                    while True:
                        if result_holder.cancel_event.is_set() or self._parent_aborted():
                            result_holder.cancel_event.set()
                            result_holder.try_set_terminal(SubagentStatus.CANCELLED, error=self._cancellation_error())
                            execution_future.cancel()
                            return
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise FuturesTimeoutError
                        try:
                            execution_future.result(timeout=min(0.25, remaining))
                            break
                        except FuturesTimeoutError:
                            continue
                except FuturesTimeoutError:
                    logger.error(f"[trace={self.trace_id}] Subagent {self.config.name} execution timed out after {self.config.timeout_seconds}s")
                    # Signal cooperative cancellation and cancel the future
                    result_holder.cancel_event.set()
                    result_holder.try_set_terminal(
                        SubagentStatus.TIMED_OUT,
                        error=f"Execution timed out after {self.config.timeout_seconds} seconds",
                    )
                    execution_future.cancel()
            except Exception as e:
                logger.exception(f"[trace={self.trace_id}] Subagent {self.config.name} async execution failed")
                result_holder.try_set_terminal(SubagentStatus.FAILED, error=str(e))

        try:
            _scheduler_pool.submit(run_task)
        except Exception:
            with _background_tasks_lock:
                if _background_tasks.get(task_id) is result:
                    _background_tasks.pop(task_id)
            raise
        return task_id


MAX_CONCURRENT_SUBAGENTS = 3


def request_cancel_background_task(task_id: str) -> None:
    """Signal a running background task to stop.

    Sets the cancel_event checked by the scheduler's bounded wait and by
    ``_aexecute`` at stream boundaries. The scheduler cancels the async future
    even while the model is stalled. Already-running synchronous tool workers
    still rely on their own cooperative cancellation or command timeout.

    Args:
        task_id: The task ID to cancel.
    """
    with _background_tasks_lock:
        result = _background_tasks.get(task_id)
        if result is not None:
            result.cancel_event.set()
            if result.status == SubagentStatus.PENDING:
                result.try_set_terminal(SubagentStatus.CANCELLED, error="Cancelled by user before execution started")
            logger.info("Requested cancellation for background task %s", task_id)


def get_background_task_result(task_id: str) -> SubagentResult | None:
    """Get the result of a background task.

    Args:
        task_id: The task ID returned by execute_async.

    Returns:
        SubagentResult if found, None otherwise.
    """
    with _background_tasks_lock:
        return _background_tasks.get(task_id)


def list_background_tasks() -> list[SubagentResult]:
    """List all background tasks.

    Returns:
        List of all SubagentResult instances.
    """
    with _background_tasks_lock:
        return list(_background_tasks.values())


def cleanup_background_task(task_id: str) -> None:
    """Remove a completed task from background tasks.

    Should be called by task_tool after it finishes polling and returns the result.
    This prevents memory leaks from accumulated completed tasks.

    Only removes tasks that are in a terminal state (COMPLETED/FAILED/TIMED_OUT)
    to avoid race conditions with the background executor still updating the task entry.

    Args:
        task_id: The task ID to remove.
    """
    with _background_tasks_lock:
        result = _background_tasks.get(task_id)
        if result is None:
            # Nothing to clean up; may have been removed already.
            logger.debug("Requested cleanup for unknown background task %s", task_id)
            return

        # Only clean up tasks that are in a terminal state to avoid races with
        # the background executor still updating the task entry.
        if result.status.is_terminal or result.completed_at is not None:
            del _background_tasks[task_id]
            logger.debug("Cleaned up background task: %s", task_id)
        else:
            logger.debug(
                "Skipping cleanup for non-terminal background task %s (status=%s)",
                task_id,
                result.status.value if hasattr(result.status, "value") else result.status,
            )
