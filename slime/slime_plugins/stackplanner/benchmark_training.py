"""External model providers for the native DCCv2 benchmark graph.

Only validated native deliveries reach the host-side reward. Model aliases
use the public provider and subagent-override interfaces; SP is never patched.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import replace
import hashlib
import json
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from .dcc_episode import DCCEpisode
from .generate import (
    EpisodeDeadlineExceeded,
    _abort_factory,
    _aborted_sample,
    _adapter_service,
    _episode_id,
    _exception_policy_termination,
    _finish_policy_failure,
    _load_function,
    _load_training_config,
    _model_kwargs,
    _rollout_id,
    _runtime_id,
)
from .model_factory import EpisodeModelFactory, make_openai_model_builder
from .rewards import EpisodeOutcome, RewardResult

if TYPE_CHECKING:
    from slime.utils.types import Sample

_PROVIDERS: dict[str, tuple] = {}
_PROVIDER_LOCK = threading.Lock()
_WORKER_LOCK = threading.Lock()


def native_execution_budgets(config):
    """Use the same trusted native action/recovery limits in train and eval."""
    budgets = {
        "sp_max_actions": config.max_iterations,
        "sp_report_recovery_max_attempts": config.report_recovery_max_attempts,
        "sp_delegate_recovery_max_attempts": config.delegate_recovery_max_attempts,
        "sp_capped_delegate_recovery_max_attempts": config.capped_delegate_recovery_max_attempts,
        "sp_source_prefetch_enabled": config.prefetch_public_sources,
    }
    if config.prefetch_public_sources:
        budgets.update(
            sp_source_prefetch_tokenizer=config.tokenizer or config.hf_checkpoint,
            sp_source_prefetch_context_tokens=config.max_context_tokens,
            sp_source_prefetch_response_tokens=config.max_response_tokens,
        )
    return budgets


class EpisodeStopped(asyncio.CancelledError):
    """Propagate cooperative shutdown through native model-error recovery.

    An aborted episode cannot produce another model result. Treat this as
    cancellation so ordinary provider-error fallbacks cannot reopen recovery
    while run_graph_safely drains the graph after its original deadline/error.
    """


class _EpisodeModelStopped(RuntimeError):
    """Carry shutdown through LangChain's ordinary model result bookkeeping."""


@contextlib.asynccontextmanager
async def worker_gate():
    """Serialize global SP caches without binding a lock to a child loop."""
    while not _WORKER_LOCK.acquire(blocking=False):
        await asyncio.sleep(0.01)
    try:
        yield
    finally:
        _WORKER_LOCK.release()


async def _drain_native_children(run_id):
    from deerflow.subagents import executor

    loop = executor._isolated_subagent_loop
    if loop is None or not loop.is_running():
        return

    async def drain():
        pending = []
        for task in asyncio.all_tasks():
            if task is asyncio.current_task():
                continue
            for frame in task.get_stack():
                owner = frame.f_locals.get("self")
                if isinstance(owner, executor.SubagentExecutor) and owner.run_id == run_id:
                    pending.append(task)
                    break
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    if loop is asyncio.get_running_loop():
        await drain()
    else:
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(drain(), loop))


async def run_graph_safely(coroutine, *, timeout, abort, run_id):
    """Keep globals installed until graph threads and child tasks have unwound.

    Cancelling asyncio.to_thread does not stop its thread. Shield graph ownership
    and signal native cooperative abort, then await its actual completion. Native
    isolated-loop futures mark cancellation before their Task has exited, so also
    join the run's actual executor Tasks before restoring process globals.
    """
    graph = asyncio.create_task(coroutine)
    try:
        # wait_for propagates both its own timeout and a TimeoutError raised by
        # the graph as the same exception. Only the former exhausts the episode
        # budget. Preserve endpoint timeouts as infrastructure failures.
        done, _ = await asyncio.wait({graph}, timeout=timeout)
        if not done:
            raise EpisodeDeadlineExceeded("native benchmark episode budget exhausted")
        return graph.result()
    except BaseException:
        abort.set()
        while not graph.done():
            try:
                await asyncio.shield(graph)
            except asyncio.CancelledError:
                if graph.done():
                    break
            except Exception:
                break
        if graph.done() and not graph.cancelled():
            graph.exception()  # Retrieve a failure without replacing the original.
        raise
    finally:
        abort.set()
        await _drain_native_children(run_id)


class BenchmarkTrainingModel(BaseChatModel):
    """Lazy factory proxy; construction may precede the specialist's loop.

    Native providers receive no SP action/task identifiers. Session allocation
    therefore leaves those fields unknown rather than inventing action linkage.
    Each provider instance gets a distinct factory attempt/session.
    """

    provider_key: str
    _delegate: object = PrivateAttr(default=None)
    _delegate_lock: object = PrivateAttr(default_factory=threading.Lock)

    def __init__(self, **kwargs):
        super().__init__(provider_key=kwargs.pop("provider_key"))
        self._registration()  # Reject stale aliases before building a graph.

    def _registration(self):
        with _PROVIDER_LOCK:
            registration = _PROVIDERS.get(self.provider_key)
        if registration is None:
            raise RuntimeError("benchmark model alias expired")
        return registration

    @property
    def _llm_type(self):
        return "stackplanner-benchmark-training"

    def _model(self, kwargs):
        factory, role, thread_id, run_id, requested, abort = self._registration()
        if abort.is_set():
            raise _EpisodeModelStopped("native benchmark episode stopped")
        with self._delegate_lock:
            if self._delegate is None:
                self._delegate = factory(
                    role=role,
                    model_name=requested,
                    episode_id=factory.episode_id,
                    thread_id=thread_id,
                    run_id=run_id,
                    action_id=None,
                    task_id=None,
                    continuation_attempt=0,
                    app_config=None,
                )
        model = self._delegate
        tools = kwargs.pop("tools", None)
        if tools is not None:
            model = model.bind_tools(tools, **kwargs)
            kwargs.clear()
        return model

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)

    def public_syntax_grammar_capability(self):
        """Expose the actual lazy provider's declared ability without a request."""
        try:
            capability = getattr(self._model({}), "public_syntax_grammar_capability", None)
            return capability() if callable(capability) else None
        except _EpisodeModelStopped as exc:
            raise EpisodeStopped(str(exc)) from exc

    def invoke(self, input, config=None, *, stop=None, **kwargs):
        try:
            return super().invoke(input, config=config, stop=stop, **kwargs)
        except _EpisodeModelStopped as exc:
            raise EpisodeStopped(str(exc)) from exc

    async def ainvoke(self, input, config=None, *, stop=None, **kwargs):
        try:
            return await super().ainvoke(input, config=config, stop=stop, **kwargs)
        except _EpisodeModelStopped as exc:
            # Some LangChain versions mishandle CancelledError returned by
            # agenerate's gather(return_exceptions=True). Translate only after
            # that bookkeeping, before native provider-error middleware.
            raise EpisodeStopped(str(exc)) from exc

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        model = self._model(kwargs)
        message = model.invoke(messages, stop=stop, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        model = self._model(kwargs)
        abort = self._registration()[-1]
        request = asyncio.create_task(model.ainvoke(messages, stop=stop, **kwargs))
        try:
            while not request.done():
                if abort.is_set():
                    raise _EpisodeModelStopped("native benchmark episode stopped")
                await asyncio.wait({request}, timeout=0.02)
            return ChatResult(generations=[ChatGeneration(message=await request)])
        finally:
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)


@contextlib.contextmanager
def model_aliases(app, factory, roles, *, thread_id, run_id, abort=None):
    """Revalidate native config indexes and unregister all ephemeral aliases."""
    payload = app.model_dump(mode="python")
    template = payload["models"][0]
    keys, aliases = [], {}
    abort = abort if abort is not None else threading.Event()
    try:
        models = []
        for role in ("central", *roles, "summarizer"):
            key = uuid4().hex
            name = f"training-{role}-{key}"
            aliases[role] = name
            # Do not carry endpoint credentials or arbitrary provider kwargs
            # into the proxy. Preserve only native capability/schema metadata.
            model = {k: template[k] for k in ("supports_vision", "supports_thinking", "supports_reasoning_effort", "context_window", "max_tokens", "profile") if k in template}
            model.update(name=name, model=template["model"], provider_key=key, use=f"{__name__}:BenchmarkTrainingModel")
            models.append(model)
            with _PROVIDER_LOCK:
                _PROVIDERS[key] = (factory, role, thread_id, run_id, template["model"], abort)
            keys.append(key)
        payload["models"] = models
        payload["summarization"]["model_name"] = aliases["summarizer"]
        payload["subagents"]["max_turns"] = factory.config.subagent_max_turns
        payload["subagents"]["timeout_seconds"] = factory.config.subagent_timeout_seconds
        for role, registry_name in roles.items():
            overrides = payload["subagents"]["agents"].setdefault(registry_name, {})
            overrides["model"] = aliases[role]
            overrides["max_turns"] = factory.config.subagent_max_turns
            overrides["timeout_seconds"] = factory.config.subagent_timeout_seconds
        yield type(app).model_validate(payload)
    finally:
        with _PROVIDER_LOCK:
            for key in keys:
                _PROVIDERS.pop(key, None)


def _check_native_imports(config):
    import dcc_harness
    import deerflow
    from .config import _REPOSITORY_ROOT

    root = Path(config.stackplanner_path).expanduser()
    if not root.is_absolute():
        root = _REPOSITORY_ROOT / root
    for module, expected in ((dcc_harness, root), (deerflow, root / "backend/packages/harness")):
        if not module.__file__ or not Path(module.__file__).resolve().is_relative_to(expected.resolve()):
            raise RuntimeError("native DCCv2 import path mismatch; set PYTHONPATH before importing the runtime")


@contextlib.contextmanager
def native_scope(app, user_id, abort=None):
    """Swap native globals while the worker gate owns their lifecycle."""
    from deerflow.config import app_config as configs
    from deerflow.runtime.user_context import set_current_user, reset_current_user
    from deerflow.sandbox import sandbox_provider as sandboxes

    names = ("_app_config", "_app_config_path", "_app_config_mtime", "_app_config_signature", "_app_config_is_custom")
    saved = {name: getattr(configs, name) for name in names}
    with sandboxes._provider_lock:
        previous_sandbox = sandboxes._default_sandbox_provider
    token = set_current_user(SimpleNamespace(id=user_id))
    configs.push_current_app_config(app)
    configs.set_app_config(app)
    sandboxes.set_sandbox_provider(None)
    try:
        yield
    finally:
        if abort is not None:
            abort.set()
        try:
            sandboxes.shutdown_sandbox_provider()
        finally:
            sandboxes.set_sandbox_provider(previous_sandbox)
            for name, value in saved.items():
                setattr(configs, name, value)
            configs.pop_current_app_config()
            reset_current_user(token)


async def generate(args, base_sample, sampling_params, evaluation=False) -> list[Sample]:
    """Return actor trajectories from one isolated native benchmark episode."""
    del sampling_params
    async with worker_gate():
        return await _generate_episode(args, base_sample, evaluation)


async def _generate_episode(args, base_sample, evaluation):
    config = _load_training_config()
    episode_id = f"{_episode_id(base_sample)}.{uuid4().hex}"
    thread_id, run_id = _runtime_id("thread", episode_id), _runtime_id("run", episode_id)
    user_id = _runtime_id("user", episode_id)
    factory = None
    output = None
    persistent_output = None
    abort = threading.Event()
    state = {}
    try:
        _check_native_imports(config)
        from deerflow.config.app_config import AppConfig
        from deerflow.sp.runtime import make_sp_agent, SP_SUBAGENT_REGISTRY_NAMES
        from dcc_harness.datasets.benchmark_plugins import configure_dataset_app, build_inputs
        from dcc_harness.evaluation.benchmarks import extract_delivery, DeliveryError
        from dcc_harness.evaluation.benchmark_runner import failure_status
        from .benchmark_data import task_from_sample, training_plugin, training_bundle_scope
        from .config import _REPOSITORY_ROOT

        task = task_from_sample(base_sample)
        if task.split != "train":
            raise ValueError("benchmark training requires train tasks")
        path = Path(config.deer_flow_config_path).expanduser()
        if not path.is_absolute():
            path = _REPOSITORY_ROOT / path
        app = AppConfig.from_file(str(path))
        plugin = training_plugin(task)
        app = configure_dataset_app(app, plugin)
        service = _adapter_service(args, config)
        capture_trace = bool(
            config.record_dcc_trace
            or config.credit_method != "grpo"
            or config.dcc_credit != "terminal"
            or config.dcc_merge != "off"
        )
        dcc_episode = None
        if capture_trace:
            prepared_prompt = plugin.prepare_task(task.public_input())
            dcc_episode = DCCEpisode(
                config,
                base_sample,
                prompt=prepared_prompt,
                episode_id=episode_id,
                require_shared_context=False,
            )
            dcc_episode.native_input_sha256 = task.input_sha256()
        task_dataset = str(
            ((base_sample.metadata or {}).get("benchmark_task") or {})
            .get("metadata", {})
            .get("dcc", {})
            .get("dataset", "")
        )
        factory = EpisodeModelFactory(
            config=config,
            episode_id=episode_id,
            policy_roles=set(SP_SUBAGENT_REGISTRY_NAMES),
            adapter=service.adapter,
            model_version=str(args.hf_checkpoint),
            dataset=task_dataset,
            trace_observer=dcc_episode.observe if dcc_episode is not None else None,
            actor_model_builder=make_openai_model_builder(
                base_url=f"http://{config.adapter_host}:{service.app_handle.port}/v1",
                model=config.actor_model_name,
                model_kwargs=_model_kwargs(config, evaluation=evaluation),
                trace_decisions=dcc_episode is not None,
                context_window=config.max_context_tokens if dcc_episode is not None else None,
            ),
            frozen_model_builder=make_openai_model_builder(
                base_url=getattr(args, "stackplanner_frozen_base_url", None) or config.frozen_base_url,
                model=config.frozen_model,
                api_key_env=config.frozen_api_key_env or None,
                model_kwargs=_model_kwargs(config, evaluation=evaluation, frozen=True),
                recover_qwen_tool_calls=True,
                syntax_grammar_backend=config.frozen_syntax_grammar_backend,
                trace_decisions=dcc_episode is not None,
                context_window=config.max_context_tokens if dcc_episode is not None else None,
            ),
        )
        # Auxiliary calls must remain frozen even with role overrides.
        if factory.router.route("summarizer").backend.value != "frozen":
            raise ValueError("benchmark auxiliary summarization must use frozen service")
        persistent_output = config.run_dir / "benchmark-episodes" / run_id
        staging = os.environ.get("SP_EPISODE_STAGING_ROOT")
        output = Path(staging) / config.run_id / run_id if staging else persistent_output
        output.mkdir(parents=True, exist_ok=False)
        context = dict(episode_id=episode_id, thread_id=thread_id, run_id=run_id, user_id=user_id, non_interactive=True, __run_abort_event=abort)
        status, delivery, artifact = "unfinished", "", None
        with training_bundle_scope(task, base_sample.metadata, config.reward_config), model_aliases(app, factory, SP_SUBAGENT_REGISTRY_NAMES, thread_id=thread_id, run_id=run_id, abort=abort) as app:
            with native_scope(app, user_id, abort):
                inputs = build_inputs(plugin, task.public_input(), thread_id)
                if config.training_prompt_prefix and not evaluation:
                    from .prompt_guidance import attach_public_guidance

                    inputs = attach_public_guidance(inputs, config.training_prompt_prefix)
                trace_cfg = {"sp_training_trace_observer": dcc_episode.observe} if dcc_episode is not None else {}
                runtime = {
                    "configurable": {
                        **context,
                        "model_name": app.models[0].name,
                        "max_concurrent_subagents": config.max_parallel_delegates,
                        **native_execution_budgets(config),
                        **trace_cfg,
                    },
                    "context": context,
                }
                graph = make_sp_agent(runtime, app_config=app)
                state = {}
                from .quote_diagnostics import native_quote_event, quote_review_counts

                from .semantic_diagnostics import native_semantic_event, semantic_review_counts

                quote_reviews = []
                semantic_reviews = []

                async def execute():
                    nonlocal state
                    with ((output / "trace.jsonl").open("x", encoding="utf-8", buffering=1) as trace,
                          (output / "quote-review.jsonl").open("x", encoding="utf-8") as quote_trace,
                          (output / "semantic-review.jsonl").open("x", encoding="utf-8") as semantic_trace):
                        async for kind, payload in graph.astream(inputs, config={"configurable": {"thread_id": thread_id}, "recursion_limit": max(256, config.max_iterations * 16)}, context=context, stream_mode=["values", "custom"]):
                            if kind == "values":
                                state = payload
                            quote_event = native_quote_event(kind, payload)
                            if quote_event is not None:
                                quote_reviews.append(quote_event)
                                quote_trace.write(json.dumps(quote_event) + "\n")
                            semantic_event = native_semantic_event(kind, payload)
                            if semantic_event is not None:
                                semantic_reviews.append(semantic_event)
                                semantic_trace.write(json.dumps(semantic_event) + "\n")
                            # Deliberately persist structural evidence only. Raw
                            # graph payloads can contain credentials from tools.
                            trace.write(json.dumps({"kind": kind, "iteration": state.get("sp_loop_iteration"), "stage": state.get("sp_current_stage")}) + "\n")

                await run_graph_safely(execute(), timeout=config.episode_timeout_seconds, abort=abort, run_id=run_id)
                try:
                    delivery, artifact = extract_delivery(state, thread_id=thread_id, run_id=run_id, native_returned=True)
                    status = "completed"
                except DeliveryError as exc:
                    status = failure_status(state) if exc.status == "unfinished" else exc.status
                    if status == "infrastructure_error":
                        raise RuntimeError("native model infrastructure failure") from exc
        record = {"episode_id": episode_id, "thread_id": thread_id, "run_id": run_id, "status": status, "input_sha256": task.input_sha256(), "delivery_sha256": hashlib.sha256(delivery.encode()).hexdigest()}
        (output / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        (output / "delivery.txt").write_text(delivery, encoding="utf-8")
        if status != "completed":
            return await _finish_policy_failure(factory, base_sample=base_sample, episode_id=episode_id, termination=status)
        reward = _load_function(config.reward_function)(EpisodeOutcome(episode_id=episode_id, prompt=plugin.prepare_task(task.public_input()), final_answer=delivery, status=status, artifacts=(str(artifact.get("virtual_path")),) if artifact else (), verifier={"benchmark_task": task}), config.reward_config)
        if not isinstance(reward, RewardResult):
            raise TypeError("benchmark reward must return RewardResult")
        # Host telemetry is diagnostic only; keep the native scalar unchanged.
        reward = replace(reward, components={**reward.components, **quote_review_counts(quote_reviews), **semantic_review_counts(semantic_reviews)})
        (output / "reward.json").write_text(json.dumps({"value": reward.value, "components": reward.components, "infrastructure_failure": reward.infrastructure_failure, "detail": reward.detail}, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        if reward.infrastructure_failure:
            raise RuntimeError("benchmark reward infrastructure failure")
        samples = await factory.finish(base_sample=base_sample, rollout_id=_rollout_id(base_sample, episode_id), group_index=getattr(base_sample, "group_index", None), reward=reward.value, reward_components=reward.components, wait_timeout=30)
        if not samples:
            raise RuntimeError("native benchmark produced no actor trajectory")
        if dcc_episode is not None:
            delivery_path = str(artifact.get("virtual_path")) if isinstance(artifact, dict) and artifact.get("virtual_path") else None
            dcc_episode.attach(
                samples,
                policy=str(args.hf_checkpoint),
                reward=reward.value,
                delivery=delivery,
                delivery_path=delivery_path,
                termination=status,
            )
        return samples
    except asyncio.CancelledError:
        await _abort_factory(factory, episode_id=episode_id)
        _persist_failure(output, "cancelled", "CancelledError")
        raise
    except Exception as exc:
        termination = _exception_policy_termination(exc)
        if factory is not None and termination:
            try:
                _persist_failure(output, termination, type(exc).__name__)
                return await _finish_policy_failure(factory, base_sample=base_sample, episode_id=episode_id, termination=termination)
            except asyncio.CancelledError:
                await _abort_factory(factory, episode_id=episode_id)
                _persist_failure(output, "cancelled", "CancelledError")
                raise
            except Exception:
                pass
        await _abort_factory(factory, episode_id=episode_id)
        diagnostics = _failure_diagnostics(exc, state)
        _persist_failure(output, "infrastructure_error", type(exc).__name__, diagnostics=diagnostics)
        samples = _aborted_sample(base_sample, episode_id=episode_id, reason=type(exc).__name__)
        for sample in samples:
            sample.metadata["infrastructure_failure"]["diagnostics"] = diagnostics
        return samples
    except BaseException:
        await _abort_factory(factory, episode_id=episode_id)
        raise
    finally:
        abort.set()
        if output is not None and persistent_output is not None and output != persistent_output and output.exists():
            # Buffer fine-grained native traces locally, then persist each
            # episode once rather than issuing a network write on every event.
            shutil.copytree(output, persistent_output)
            shutil.rmtree(output)


def _failure_diagnostics(exc, state):
    """Keep failure origins while excluding messages, paths and tool contents."""
    import traceback

    chain, seen = [], set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append({
            "kind": type(current).__name__,
            "frames": [
                {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                for frame in traceback.extract_tb(current.__traceback__)[-4:]
            ],
        })
        current = current.__cause__ or current.__context__
    model_errors = []
    for message in state.get("messages") or []:
        kwargs = message.get("additional_kwargs", {}) if isinstance(message, dict) else getattr(message, "additional_kwargs", {})
        kind = kwargs.get("error_type") if isinstance(kwargs, dict) else None
        if isinstance(kind, str) and kind.isidentifier():
            model_errors.append(kind)
    return {"exceptions": chain, "model_error_types": model_errors}


def _persist_failure(output, status, kind, *, diagnostics=None):
    if output is not None:
        record = {"status": status, "kind": kind}
        if diagnostics is not None:
            record["diagnostics"] = diagnostics
        (output / "failure.json").write_text(json.dumps(record), encoding="utf-8")
