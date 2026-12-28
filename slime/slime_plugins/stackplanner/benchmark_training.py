"""External model providers for the native DCCv2 benchmark graph.

Only validated native deliveries reach the host-side reward. Model aliases
use the public provider and subagent-override interfaces; SP is never patched.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import functools
import os
import shutil
import threading
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from slime.utils.local_metrics import measure_phase

from .generate import (
    EpisodeDeadlineExceeded,
    FrozenProviderInfrastructureError,
    _abort_factory,
    _aborted_sample,
    _adapter_service,
    _episode_app,
    _episode_id,
    _exception_policy_termination,
    _finish_policy_failure,
    _load_function,
    _load_training_config,
    _model_kwargs,
    _observe_tools,
    _rollout_id,
    _runtime_id,
)
from .model_factory import EpisodeModelFactory, close_current_loop_client, make_openai_model_builder
from .rewards import EpisodeOutcome, RewardResult
from .routing import Backend
from .sampling import validate_builtin_sampling

if TYPE_CHECKING:
    from slime.utils.types import Sample

_PROVIDERS: dict[str, tuple] = {}
_PROMPT_TOKENIZERS: dict[str, dict] = {}
_PROVIDER_LOCK = threading.Lock()
_WORKER_LOCK = threading.Lock()


def native_execution_budgets(config, *, public_files=(), app=None, max_read_chars=0):
    """Use the same trusted native action/recovery limits in train and eval."""
    budgets = {
        "sp_max_actions": config.max_iterations,
        "sp_enable_post_read_verification": True,
        "sp_max_post_read_verifications": 2,
        "sp_monotonic_post_read_fallback": True,
        "sp_skip_empty_memory_preflight": True,
        "sp_dedup_duplicate_query": True,
        "sp_report_recovery_max_attempts": config.report_recovery_max_attempts,
        "sp_delegate_recovery_max_attempts": config.delegate_recovery_max_attempts,
        "sp_capped_delegate_recovery_max_attempts": config.capped_delegate_recovery_max_attempts,
        "sp_source_prefetch_enabled": config.prefetch_public_sources,
    }
    if config.prefetch_public_sources:
        # Plan line boundaries from the already loaded public inputs. These
        # are hints only. Actual evidence must still pass through native tools.
        window = config.max_context_tokens
        if app is not None:
            # Only a delegate may prefetch. Mixed routing must fit every
            # eligible delegate, including stricter native model profiles.
            delegates = {agent.model for agent in app.subagents.agents.values()}
            window = min((m.context_window for m in app.models if m.name in delegates and m.context_window),
                         default=window)
            max_read_chars = app.sandbox.read_file_output_max_chars
        page_ends = {}
        for item in public_files:
            if not max_read_chars or len(item.text) <= max_read_chars:
                continue
            used = 0
            for line_no, line in enumerate(item.text.splitlines(), 1):
                if used and used + len(line) > max_read_chars:
                    page_ends.setdefault(item.name, []).append(line_no - 1)
                    used = 0
                used += len(line) + 1  # Ranged reads join lines with a newline.
        budgets.update(
            sp_source_prefetch_page_ends=page_ends,
            sp_source_prefetch_tokenizer=config.tokenizer or config.hf_checkpoint,
            sp_source_prefetch_context_tokens=window,
            sp_source_prefetch_response_tokens=config.max_response_tokens,
        )
    return budgets


class EpisodeStopped(asyncio.CancelledError):
    """Propagate cooperative shutdown through native model-error recovery.

    An aborted episode cannot produce another model result. Treat this as
    cancellation so ordinary provider-error fallbacks cannot reopen recovery
    while run_graph_safely drains the graph after its original deadline/error.
    """


class _LocalPromptBudgetError(RuntimeError):
    """A declared local template cannot safely send this request."""


def _local_prompt_tokens(model, messages, declaration, **kwargs):
    """Count a declared Qwen3 text/chat wire projection, without a request.

    The caller must attest that the frozen server uses this local tokenizer and
    its unmodified default template. This is not endpoint identity discovery.
    """
    from collections.abc import Mapping

    from deerflow.models.vllm_provider import VllmChatModel, _TOOL_PROTOCOL_CORRECTION
    from langchain_core.messages import HumanMessage
    from deerflow.sp.source_prefetch import _TOKENIZER_LOCK, _cached_tokenizer

    bound = getattr(model, "bound", model)
    from deerflow.models.interface_recorder import wrap_recorded_model_class

    if type(bound) not in (VllmChatModel, wrap_recorded_model_class(VllmChatModel)) or bound.use_responses_api or bound.streaming:
        raise _LocalPromptBudgetError("unsupported local prompt provider")
    request_kwargs = {**getattr(model, "kwargs", {}), **kwargs}
    payload = bound._get_request_payload(messages, **request_kwargs)
    extras = payload.get("extra_body") or {}
    template_kwargs = extras.get("chat_template_kwargs") or {}
    if (set(extras) - {"chat_template_kwargs", "top_k", "min_p", "repetition_penalty"}
            or set(template_kwargs) != {"enable_thinking"}
            or type(template_kwargs["enable_thinking"]) is not bool
            or any(key in payload or key in extras for key in ("chat_template", "add_generation_prompt", "continue_final_message"))):
        raise _LocalPromptBudgetError("unsupported local chat template options")
    for message in payload["messages"]:
        if (message.get("role") not in {"system", "user", "assistant", "tool"}
                or not isinstance(message.get("content") or "", str)
                or message.get("reasoning") or message.get("reasoning_content")):
            raise _LocalPromptBudgetError("unsupported local prompt message")
    with _TOKENIZER_LOCK:
        tokenizer = _cached_tokenizer(declaration["tokenizer"])
        prompt_variants = [payload["messages"]]
        if payload.get("tools"):
            # VllmChatModel may append one protocol-correction user message.
            # Reserve that real alternate wire without issuing an extra call.
            correction = bound._get_request_payload([*messages, HumanMessage(content=_TOOL_PROTOCOL_CORRECTION)], **request_kwargs)
            prompt_variants.append(correction["messages"])
        counts = []
        for variant in prompt_variants:
            encoded = tokenizer.apply_chat_template(
                variant, tools=payload.get("tools"), tokenize=True,
                add_generation_prompt=True, **template_kwargs,
            )
            ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
            if ids and isinstance(ids[0], (list, tuple)):
                if len(ids) != 1:
                    raise _LocalPromptBudgetError("local prompt requires one sequence")
                ids = ids[0]
            counts.append(len(ids))
    return max(counts), payload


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


async def _drain_task(task):
    """Keep ownership of live tool work through repeated cancellation."""
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                break
        except Exception:
            break
    if task.done() and not task.cancelled():
        task.exception()  # Retrieve a failure without replacing the original.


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
        await _drain_task(graph)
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

    # The delegate knows the final model payload; the outer alias does not.
    records_at_provider: ClassVar[bool] = True
    provider_key: str
    local_prompt_token_counting: bool = False
    _delegate: object = PrivateAttr(default=None)
    _delegate_lock: object = PrivateAttr(default_factory=threading.Lock)

    def __init__(self, **kwargs):
        super().__init__(provider_key=kwargs.pop("provider_key"), local_prompt_token_counting=kwargs.pop("local_prompt_token_counting", False))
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

    def local_prompt_token_counter(self):
        """Optional history counter; final requests also count tools and reserve."""
        if not self.local_prompt_token_counting:
            return None
        return lambda messages: self._check_prompt_budget(self._model({}), messages, {}, enforce=False)

    def _check_prompt_budget(self, model, messages, kwargs, *, enforce=True):
        with _PROVIDER_LOCK:
            declaration = _PROMPT_TOKENIZERS.get(self.provider_key)
        if declaration is None:
            return None
        factory, _, _, _, _, abort = self._registration()
        try:
            count, payload = _local_prompt_tokens(model, messages, declaration, **kwargs)
            if enforce:
                reserve = payload.get("max_completion_tokens", payload.get("max_tokens"))
                if type(reserve) is not int or reserve <= 0:
                    raise _LocalPromptBudgetError("local prompt requires an explicit output budget")
                if count + reserve + declaration["safety_margin"] > declaration["context_tokens"]:
                    raise _LocalPromptBudgetError("local prompt exceeds declared context budget")
            return count
        except Exception:
            # Never include prompt text, local paths or server diagnostics.
            factory._local_prompt_budget_failed = True
            abort.set()
            raise _EpisodeModelStopped("local prompt budget check failed") from None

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
        self._check_prompt_budget(model, messages, {"stop": stop, **kwargs})
        message = model.invoke(messages, stop=stop, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        model = self._model(kwargs)
        if self.local_prompt_token_counting:
            await asyncio.to_thread(self._check_prompt_budget, model, messages, {"stop": stop, **kwargs})
        abort = self._registration()[-1]
        if abort.is_set():
            raise _EpisodeModelStopped("native benchmark episode stopped")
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
    payload = _episode_app(app).model_dump(mode="python")
    template = payload["models"][0]
    # Native compression must run before the serving limit, including for
    # frozen specialists and the compressor itself. Keep stricter native caps.
    config = factory.config
    profile = template.get("profile") or {}
    caps = [int(n) for n in (template.get("context_window"), profile.get("max_input_tokens")) if n is not None]
    windows = {}
    for role in ("central", *roles, "summarizer"):
        limit = config.max_context_tokens
        if config.frozen_max_context_tokens is not None and factory.router.route(role).backend is Backend.FROZEN:
            limit = config.frozen_max_context_tokens
        windows[role] = min([limit, *caps])
    declarations = payload.get("benchmark_prompt_tokenizers")
    if declarations is None:
        declarations = {}
    if not isinstance(declarations, dict) or set(declarations) - set(windows):
        raise ValueError("benchmark_prompt_tokenizers must map known roles")
    for role, declaration in declarations.items():
        if (factory.router.route(role).backend is not Backend.FROZEN
                or not isinstance(declaration, dict)
                or set(declaration) != {"tokenizer", "template"}
                or declaration.get("template") != "qwen3"
                or not isinstance(declaration.get("tokenizer"), str) or not declaration["tokenizer"]):
            raise ValueError("local prompt counting requires an explicit frozen Qwen3 tokenizer declaration")
    window = min(windows.values())
    response = factory.config.max_response_tokens
    summary = payload["summarization"]
    if not 0 < response < window:
        raise ValueError("benchmark response budget must fit within the model context")
    if summary["output_token_reserve"] + summary["context_safety_margin"] >= window:
        summary["output_token_reserve"] = response
    keys, aliases = [], {}
    abort = abort if abort is not None else threading.Event()
    try:
        models = []
        for role, capacity in windows.items():
            key = uuid4().hex
            name = f"training-{role}-{key}"
            aliases[role] = name
            # Do not carry endpoint credentials or arbitrary provider kwargs
            # into the proxy. Preserve only native capability/schema metadata.
            model = {k: template[k] for k in ("supports_vision", "supports_thinking", "supports_reasoning_effort", "profile") if k in template}
            model.update(context_window=capacity, max_tokens=response, local_prompt_token_counting=role in declarations)
            model.update(name=name, model=template["model"], provider_key=key, use=f"{__name__}:BenchmarkTrainingModel")
            models.append(model)
            with _PROVIDER_LOCK:
                _PROVIDERS[key] = (factory, role, thread_id, run_id, template["model"], abort)
                if role in declarations:
                    _PROMPT_TOKENIZERS[key] = {
                        **declarations[role], "context_tokens": capacity,
                        "safety_margin": summary["context_safety_margin"],
                    }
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
                _PROMPT_TOKENIZERS.pop(key, None)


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
    from deerflow.runtime.user_context import reset_current_user, set_current_user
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


@functools.cache
def _isolated_worker():
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    if not ray.is_initialized():
        raise RuntimeError("isolated benchmark episodes require an initialized Ray runtime")
    # Keep loopback adapters and staged files on this node. A failed tool
    # session may have side effects, so Ray must never retry a whole episode.
    node = NodeAffinitySchedulingStrategy(node_id=ray.get_runtime_context().get_node_id(), soft=False)
    return ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(_run_isolated).options(scheduling_strategy=node)


def _run_isolated(args, sample, evaluation):
    async def run_owned():
        try:
            return await _run_local(args, sample, evaluation, _load_training_config())
        finally:
            await close_current_loop_client()

    return asyncio.run(run_owned())


async def _run_local(args, sample, evaluation, config):
    async with worker_gate():
        with measure_phase("episode_execution", sample.index, step_key="phase/sample_index"):
            return await _generate_episode(args, sample, evaluation, config)


async def generate(args, base_sample, sampling_params, evaluation=False) -> list[Sample]:
    """Return actor trajectories from one isolated native benchmark episode."""
    validate_builtin_sampling(args, sampling_params, evaluation=evaluation)
    config = _load_training_config()
    with measure_phase("episode_total", base_sample.index, step_key="phase/sample_index"):
        if not config.isolate_benchmark_episodes:
            return await _run_local(args, base_sample, evaluation, config)
        # Slime's existing generation semaphore bounds submissions. Keep the
        # full trainer namespace and its process-local objects on the manager.
        names = (
            "sglang_router_ip", "sglang_router_port", "hf_checkpoint", "sglang_tool_call_parser",
            "sglang_reasoning_parser", "generation_kwargs", "stackplanner_frozen_base_url",
            "use_rollout_routing_replay", "num_layers", "moe_router_topk", "partial_rollout",
        )
        worker_args = SimpleNamespace(**{name: getattr(args, name, None) for name in names})
        ref = _isolated_worker().remote(worker_args, base_sample, evaluation)
        result = asyncio.wrap_future(ref.future())
        try:
            return await asyncio.shield(result)
        except asyncio.CancelledError:
            await _drain_task(result)
            raise


# A tool episode cannot be reissued from a token prefix.
generate.abort_mode = "drain"


def _context_overflows(factory):
    # The native graph may absorb a provider failure into its recovery state.
    calls = factory.provider_calls() if factory is not None else ()
    return [asdict(call) for call in calls if call.state == "context_overflow"]


async def _generate_episode(args, base_sample, evaluation, config):
    episode_id = f"{_episode_id(base_sample)}.{uuid4().hex}"
    thread_id, run_id = _runtime_id("thread", episode_id), _runtime_id("run", episode_id)
    user_id = _runtime_id("user", episode_id)
    factory = None
    output = None
    persistent_output = None
    abort = threading.Event()
    state = {}
    status = "unfinished"
    try:
        _check_native_imports(config)
        from dcc_harness.datasets.benchmark_plugins import build_inputs, configure_dataset_app, verify_public_source_files
        from dcc_harness.evaluation.benchmark_runner import failure_status
        from dcc_harness.evaluation.benchmarks import DeliveryError, extract_delivery
        from deerflow.config.app_config import AppConfig
        from deerflow.sp.runtime import SP_SUBAGENT_REGISTRY_NAMES, make_sp_agent

        from .benchmark_data import task_from_sample, training_bundle_scope, training_plugin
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
        factory = EpisodeModelFactory(
            config=config,
            episode_id=episode_id,
            sample_index=getattr(base_sample, "index", None),
            group_index=getattr(base_sample, "group_index", None),
            policy_roles=set(SP_SUBAGENT_REGISTRY_NAMES),
            adapter=service.adapter,
            checkpoint_identity=str(args.hf_checkpoint),
            actor_model_builder=make_openai_model_builder(base_url=f"http://{config.adapter_host}:{service.app_handle.port}/v1", model=config.actor_model_name, model_kwargs=_model_kwargs(config, evaluation=evaluation)),
            frozen_model_builder=make_openai_model_builder(
                base_url=getattr(args, "stackplanner_frozen_base_url", None) or config.frozen_base_url,
                model=config.frozen_model,
                api_key_env=config.frozen_api_key_env or None,
                model_kwargs=_model_kwargs(config, evaluation=evaluation, frozen=True),
                recover_qwen_tool_calls=True,
                syntax_grammar_backend=config.frozen_syntax_grammar_backend,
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
        delivery, artifact = "", None
        with training_bundle_scope(task, base_sample.metadata, config.reward_config), model_aliases(app, factory, SP_SUBAGENT_REGISTRY_NAMES, thread_id=thread_id, run_id=run_id, abort=abort) as app:
            with native_scope(app, user_id, abort):
                inputs = build_inputs(plugin, task.public_input(), thread_id, public_file_auditor=config.public_file_auditor)
                if config.training_prompt_prefix and not evaluation:
                    from .prompt_guidance import attach_public_guidance

                    inputs = attach_public_guidance(inputs, config.training_prompt_prefix)
                budgets = native_execution_budgets(config, public_files=task.files, app=app)
                runtime = {"configurable": {**context, "model_name": app.models[0].name, "max_concurrent_subagents": config.max_parallel_delegates, **budgets}, "context": context}
                graph = make_sp_agent(runtime, app_config=app)
                state = {}
                from .quote_diagnostics import native_quote_event, quote_review_counts
                from .semantic_diagnostics import native_semantic_event, semantic_review_counts

                quote_reviews = []
                semantic_reviews = []

                async def execute():
                    nonlocal state
                    with (_observe_tools(episode_id) as observe,
                          (output / "trace.jsonl").open("x", encoding="utf-8", buffering=1) as trace,
                          (output / "quote-review.jsonl").open("x", encoding="utf-8") as quote_trace,
                          (output / "semantic-review.jsonl").open("x", encoding="utf-8") as semantic_trace):
                        async for kind, payload in graph.astream(inputs, config={"configurable": {"thread_id": thread_id}, "recursion_limit": max(512, config.max_iterations * 32)}, context=context, stream_mode=["values", "custom"]):
                            if kind == "values":
                                state = payload
                            elif kind == "custom" and observe is not None:
                                observe(payload)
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

                try:
                    try:
                        await run_graph_safely(execute(), timeout=config.episode_timeout_seconds, abort=abort, run_id=run_id)
                    except Exception:
                        # A later graph error must not turn a source edit into
                        # a removable/retryable infrastructure failure. Task
                        # cancellation (BaseException) still propagates.
                        if config.public_file_auditor is not None:
                            verify_public_source_files(task.public_input(), thread_id)
                        raise
                    if config.public_file_auditor is not None:
                        verify_public_source_files(task.public_input(), thread_id)
                    delivery, artifact = extract_delivery(state, thread_id=thread_id, run_id=run_id, native_returned=True)
                    if getattr(factory, "_local_prompt_budget_failed", False):
                        raise EpisodeStopped("local prompt budget check failed")
                    status = "completed"
                except DeliveryError as exc:
                    status = failure_status(state) if exc.status == "unfinished" else exc.status
                    if status == "infrastructure_error" or (status != "source_integrity_error" and _context_overflows(factory)):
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
        return samples
    except asyncio.CancelledError:
        if getattr(factory, "_local_prompt_budget_failed", False) and not asyncio.current_task().cancelling():
            return await _finish_local_prompt_failure(config, factory, base_sample, episode_id, output)
        await _abort_factory(factory, episode_id=episode_id)
        _persist_failure(output, "cancelled", "CancelledError")
        raise
    except FrozenProviderInfrastructureError as exc:
        _persist_failure(output, "infrastructure_error", type(exc).__name__,
                         diagnostics={"provider_errors": exc.provider_errors})
        raise
    except Exception as exc:
        if getattr(factory, "_local_prompt_budget_failed", False):
            return await _finish_local_prompt_failure(config, factory, base_sample, episode_id, output)
        if status not in {"completed", "source_integrity_error"} and (errors := _context_overflows(factory)):
            # Replaying an oversized request cannot help and may repeat tools.
            await _abort_factory(factory, episode_id=episode_id)
            _persist_failure(output, "infrastructure_error", "context_overflow", diagnostics={"provider_errors": errors})
            if config.infrastructure_failure_policy == "fail":
                raise RuntimeError("benchmark provider context overflow") from None
            samples = _aborted_sample(base_sample, episode_id=episode_id, reason="context_overflow")
            samples[0].metadata["infrastructure_failure"].update(retryable=False, provider_errors=errors)
            return samples
        termination = _exception_policy_termination(exc)
        if factory is not None and termination:
            try:
                _persist_failure(output, termination, type(exc).__name__)
                return await _finish_policy_failure(factory, base_sample=base_sample, episode_id=episode_id, termination=termination)
            except asyncio.CancelledError:
                await _abort_factory(factory, episode_id=episode_id)
                _persist_failure(output, "cancelled", "CancelledError")
                raise
            except FrozenProviderInfrastructureError as failure:
                _persist_failure(output, "infrastructure_error", type(failure).__name__,
                                 diagnostics={"provider_errors": failure.provider_errors})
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


async def _finish_local_prompt_failure(config, factory, base_sample, episode_id, output):
    await _abort_factory(factory, episode_id=episode_id)
    _persist_failure(output, "infrastructure_error", "local_prompt_budget")
    if config.infrastructure_failure_policy == "fail":
        raise RuntimeError("benchmark local prompt budget check failed") from None
    samples = _aborted_sample(base_sample, episode_id=episode_id, reason="local_prompt_budget")
    samples[0].metadata["infrastructure_failure"]["retryable"] = False
    return samples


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
