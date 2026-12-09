"""Run one benchmark task through the unmodified native StackPlanner graph."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import math
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

from deerflow.models.vllm_provider import VllmChatModel
from langchain_openai import ChatOpenAI

from dcc_harness.datasets.benchmark_plugins import (
    build_inputs,
    configure_dataset_app,
    resolve_dataset_plugin,
)
from dcc_harness.datasets.benchmarks import Task
from dcc_harness.model_transport import _loop_local_async_client

from .benchmarks import (
    PROTOCOL,
    DeliveryError,
    extract_delivery,
    native_model_error_status,
)


_episode_traces = WeakValueDictionary()


class _LoopLocalTransport:
    """Keep native model behavior while isolating its asynchronous pool."""

    def __init__(self, **kwargs):
        from deerflow.models.factory import _apply_stream_chunk_timeout_default

        _apply_stream_chunk_timeout_default("langchain_openai:ChatOpenAI", kwargs)
        kwargs["http_async_client"] = _loop_local_async_client(
            timeout=kwargs.get("timeout")
        )
        # Keep the default sync client proxy-aware too: LangChain's socket
        # transport otherwise shadows environment proxies beside our async client.
        kwargs.setdefault("http_socket_options", ())
        trace = _episode_traces.get(kwargs.pop("benchmark_trace_id", None))
        if trace is not None:
            kwargs["callbacks"] = [*(kwargs.get("callbacks") or []), trace]
        super().__init__(**kwargs)
        object.__setattr__(self, "_reference_trace", trace)

    def _get_request_payload(self, *args, **kwargs):
        payload = super()._get_request_payload(*args, **kwargs)
        if self._reference_trace is not None:
            self._reference_trace.payload(payload)
        return payload


class BenchmarkChatOpenAI(_LoopLocalTransport, ChatOpenAI):
    """OpenAI-compatible evaluation transport for native Central and helpers."""


class BenchmarkVllmChatModel(_LoopLocalTransport, VllmChatModel):
    """The same loop isolation with native Qwen/vLLM tool-call recovery."""


@dataclasses.dataclass(frozen=True)
class Settings:
    config: str
    base_url: str
    model: str
    api_key_env: str = "DCC_MODEL_API_KEY"
    max_iterations: int = 20
    max_tokens: int = 4096
    timeout: float = 900.0
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    thinking: str | None = None
    recover_qwen_tool_calls: bool = False
    dataset_plugins: tuple[str, ...] = ()
    non_interactive: bool = True
    trace_model_calls: bool = False
    rollout_index: int | None = None

    def __post_init__(self) -> None:
        from deerflow.sp.agent_tools import DEFAULT_SP_ACTION_LIMIT

        if not 2 <= self.max_iterations <= DEFAULT_SP_ACTION_LIMIT:
            raise ValueError(
                f"max_actions must be in [2, {DEFAULT_SP_ACTION_LIMIT}], the native SP action range"
            )
        if (
            self.max_iterations < 1
            or self.max_tokens < 1
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("execution budgets must be positive and finite")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be in [0, 2]")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def json_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return json_value(value.model_dump(mode="json"))
    if dataclasses.is_dataclass(value):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return type(value).__name__


def effective_app(settings: Settings, benchmark: str | None = None, *, trace_id=None):
    """Resolve the same endpoint for native helpers that bypass role injection.

    In particular native context compaction constructs its own model from
    AppConfig. Credentials stay in this in-memory object, never the manifest.
    """
    from deerflow.config.app_config import AppConfig

    app = AppConfig.from_file(settings.config)
    if len(app.models) != 1:
        raise ValueError("benchmark config must select exactly one recorded model")
    values = {
        "model": settings.model,
        "base_url": settings.base_url,
        "api_key": os.environ.get(settings.api_key_env) or "EMPTY",
        "use": f"{__name__}:BenchmarkVllmChatModel"
        if settings.recover_qwen_tool_calls
        else f"{__name__}:BenchmarkChatOpenAI",
        "max_tokens": settings.max_tokens,
        "timeout": settings.timeout,
        "temperature": settings.temperature,
        "seed": settings.seed,
        "top_p": settings.top_p,
        "max_retries": 0,
        "streaming": False,
    }
    if trace_id is not None:
        values["benchmark_trace_id"] = trace_id
    if settings.thinking:
        values["extra_body"] = {"thinking": {"type": settings.thinking}}
    # Revalidate so AppConfig rebuilds its native name -> model indexes; merely
    # replacing models[0] leaves get_model_config() pointing at the template.
    payload = app.model_dump(mode="python")
    payload["models"][0].update(values)
    app = AppConfig.model_validate(payload)
    if (
        app.summarization.model_name
        and app.summarization.model_name != app.models[0].name
    ):
        raise ValueError(
            "benchmark summarization must use the selected model, not an unrecorded endpoint"
        )
    if benchmark is not None:
        app = configure_dataset_app(
            app, resolve_dataset_plugin(benchmark, settings.dataset_plugins)
        )
    return app


def failure_status(state: dict) -> str:
    """Classify observed native failures without imposing execution gates."""
    for message in reversed(json_value(state.get("messages") or [])):
        if message.get("type") != "ai":
            continue
        error_type = (message.get("additional_kwargs") or {}).get("error_type")
        if error_type:
            # Native LLMErrorHandlingMiddleware serializes type(exc).__name__.
            # These exact errors follow a returned, invalid policy generation;
            # keep unknown/provider/transport errors on the infrastructure path.
            return native_model_error_status(error_type)
        if message.get("invalid_tool_calls") or (
            "DSML" in str(message.get("content", "")) and not message.get("tool_calls")
        ):
            return "protocol_error"
    return "unfinished"


async def run_task(task: Task, settings: Settings, *, output_dir: Path) -> dict:
    from deerflow.runtime.user_context import reset_current_user, set_current_user

    identity = uuid4().hex
    token = set_current_user(SimpleNamespace(id=f"bench-{identity}"))
    try:
        return await _run_task(task, settings, output_dir=output_dir, identity=identity)
    finally:
        reset_current_user(token)


async def _run_task(
    task: Task, settings: Settings, *, output_dir: Path, identity: str
) -> dict:
    from deerflow.config.app_config import set_app_config
    from deerflow.config.paths import get_paths
    from deerflow.sandbox.sandbox_provider import reset_sandbox_provider
    from deerflow.sp.runtime import make_sp_agent

    plugin = resolve_dataset_plugin(task.benchmark, settings.dataset_plugins)
    output_dir.mkdir(parents=True, exist_ok=False)
    thread_id, run_id = f"bench-{identity}", f"run-{identity}"
    context = {
        "thread_id": thread_id,
        "run_id": run_id,
        "episode_id": f"episode-{identity}",
        "user_id": f"bench-{identity}",
        "non_interactive": settings.non_interactive,
    }
    result = dict(
        task_id=task.id,
        benchmark=task.benchmark,
        split=task.split,
        protocol=PROTOCOL,
        **context,
        status="unfinished",
        detail="",
        native_returned=False,
        input_sha256=task.input_sha256(),
    )
    started = time.monotonic()
    abort = threading.Event()
    context["__run_abort_event"] = abort
    state = {}
    observer = None
    if settings.trace_model_calls:
        from .reference_trace import ReferenceTrace

        observer = ReferenceTrace(
            output_dir / "model-events.jsonl",
            context["episode_id"],
            os.environ.get(settings.api_key_env),
        )
        _episode_traces[identity] = observer
    if settings.rollout_index is not None:
        result.update(
            rollout_index=settings.rollout_index,
            attempt=output_dir.name,
            model=settings.model,
            thinking=settings.thinking,
        )
        from .offline import write_json

        write_json(
            output_dir / "attempt.json",
            {
                **result,
                "status": "started",
                "temperature": settings.temperature,
                "top_p": settings.top_p,
                "seed": settings.seed,
                "max_tokens": settings.max_tokens,
                "timeout": settings.timeout,
                "max_actions": settings.max_iterations,
            },
        )
    app = effective_app(
        settings, task.benchmark, trace_id=identity if observer else None
    )
    set_app_config(app)
    # This entry point runs tasks serially. Rebuild the native provider so its
    # static public-skill mount follows the current dataset's skill root.
    reset_sandbox_provider()
    config = {
        "configurable": {
            **context,
            "model_name": app.models[0].name,
            "max_concurrent_subagents": 1,
            "sp_max_actions": settings.max_iterations,
        },
        "context": context,
    }
    if observer:
        config["configurable"].update(
            sp_training_trace_observer=observer, sp_passive_trace=True
        )
    inputs = {}
    phase = "input"

    async def execute():
        nonlocal state
        # Deliberately no executor_provider/action_executor override: the SP
        # default DR2SPExecutorProvider owns native role execution and tools.
        graph = make_sp_agent(config, app_config=app)
        with (
            nullcontext(None)
            if observer
            else (output_dir / "trace.jsonl").open("x", encoding="utf-8")
        ) as trace:
            async for kind, payload in graph.astream(
                inputs,
                config={
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": max(256, settings.max_iterations * 16),
                },
                context=context,
                stream_mode=["values", "custom"],
            ):
                if kind == "values":
                    state = payload
                if trace is None:
                    continue
                trace.write(
                    json.dumps(
                        {"kind": kind, "data": json_value(payload)}, ensure_ascii=False
                    )
                    + "\n"
                )
                trace.flush()
            if trace is not None:
                os.fsync(trace.fileno())

    try:
        if settings.rollout_index is not None:
            from dcc_harness.data import material_inventory

            result["materials"] = material_inventory(task)
        inputs = build_inputs(plugin, task.public_input(), thread_id)
        phase = "inference"
        await asyncio.wait_for(execute(), timeout=settings.timeout)
        result["native_returned"] = True
        phase = "delivery"
        text, artifact = extract_delivery(
            state, thread_id=thread_id, run_id=run_id, native_returned=True
        )
        result.update(delivery=text, final_artifact=artifact)
        accepted_finish = (
            state.get("sp_current_stage") == "finished"
            and (state.get("sp_last_handler_result") or {}).get("next_step") == "finish"
        )
        result["delivery_source"] = (
            "finish_artifact"
            if artifact
            else "finish_text"
            if accepted_finish
            else "native_text"
        )
        result["delivery_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        result["status"] = "completed"
    except DeliveryError as exc:
        result.update(
            status=failure_status(state) if exc.status == "unfinished" else exc.status,
            detail=str(exc),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        result.update(
            status="input_error" if phase == "input" else "protocol_error",
            detail=type(exc).__name__,
        )
    except TimeoutError as exc:
        result.update(
            status="timeout"
            if settings.rollout_index is not None
            else "infrastructure_error",
            detail=type(exc).__name__,
        )
    except (ConnectionError, ImportError) as exc:
        result.update(status="infrastructure_error", detail=type(exc).__name__)
    except Exception as exc:
        # Do not dump SDK request headers or credentials. Full native state and
        # tool observations are retained independently for diagnosis.
        kind = (
            "input_error"
            if phase == "input"
            else "infrastructure_error"
            if type(exc).__module__.startswith(("openai", "httpx", "httpcore"))
            else "runtime_error"
        )
        result.update(status=kind, detail=type(exc).__name__)
    finally:
        # Use the native cooperative abort signal when workers unwind after
        # timeout or external cancellation; never leave a second agent loop.
        abort.set()
    result.update(
        elapsed_seconds=time.monotonic() - started,
        native_iterations=state.get("sp_loop_iteration"),
        native_handler_result=(
            {
                k: v
                for k, v in (state.get("sp_last_handler_result") or {}).items()
                if k
                in {
                    "action_id",
                    "action_type",
                    "next_step",
                    "completion_status",
                    "stop_reason",
                }
            }
            if observer
            else json_value(state.get("sp_last_handler_result"))
        ),
    )
    if observer:
        from deerflow.sp.training_trace import record_central_scope_end

        record_central_scope_end(
            lambda event: observer({**event, "status": result["status"]}), state
        )
        result["trace_summary"] = observer.close()
        with observer.path.open("rb") as events:
            result["trace_sha256"] = hashlib.file_digest(events, "sha256").hexdigest()
    else:
        (output_dir / "state.json").write_text(
            json.dumps(json_value(state), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    tool_log = (
        get_paths().thread_dir(thread_id, user_id=context["user_id"])
        / "benchmark-tools.jsonl"
    )
    result["tool_events"] = (
        [json.loads(line) for line in tool_log.read_text(encoding="utf-8").splitlines()]
        if not observer and tool_log.exists()
        else []
    )
    with (output_dir / "result.tmp").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(output_dir / "result.tmp", output_dir / "result.json")
    return result
