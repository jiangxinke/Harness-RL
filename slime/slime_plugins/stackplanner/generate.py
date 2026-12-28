"""slime custom-generate hook that runs the production StackPlanner graph.

The hook is loaded by slime in each rollout worker.  It starts one local
OpenAI-compatible adapter per worker, invokes DeerFlow's production
``make_sp_agent`` graph in process, computes reward from the complete episode,
and returns the actor-generated Central/subagent trajectories as a fan-out.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import secrets
import tempfile
import threading
from collections.abc import Mapping
from contextlib import aclosing, contextmanager
from pathlib import Path
from typing import Any

from .config import TrainingConfig
from .model_factory import EpisodeModelFactory, make_openai_model_builder
from .rewards import EpisodeOutcome, RewardResult
from .routing import Backend
from .sampling import validate_builtin_sampling

logger = logging.getLogger(__name__)


class FrozenProviderInfrastructureError(RuntimeError):
    """Stop an invalid episode after a confirmed frozen provider service error."""

    def __init__(self, provider_errors: list[dict[str, Any]]) -> None:
        super().__init__("unresolved frozen provider service error")
        self.provider_errors = provider_errors


def _load_function(path: str):
    module_path, separator, name = path.replace(":", ".").rpartition(".")
    if not separator:
        raise ValueError(f"function path must include a module: {path!r}")
    import importlib

    return getattr(importlib.import_module(module_path), name)


def _load_training_config() -> TrainingConfig:
    path = os.environ.get("SP_TRAINING_RESOLVED_CONFIG")
    if not path:
        raise RuntimeError("SP_TRAINING_RESOLVED_CONFIG is required")
    return TrainingConfig.load(path)


def _episode_id(sample: Any) -> str:
    if getattr(sample, "session_id", None):
        suffix = str(sample.session_id)
    elif getattr(sample, "index", None) is not None:
        suffix = f"{sample.index}-{getattr(sample, 'group_index', 0)}"
    else:
        suffix = secrets.token_hex(12)
    run_id = os.environ.get("SP_TRAINING_RUN_ID", "run")
    return f"{run_id}.{suffix}"


def _runtime_id(kind: str, episode_id: str) -> str:
    """Return a stable StackPlanner filesystem-safe ID for one episode."""

    digest = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:32]
    return f"{kind}-{digest}"


def _save_tool_observation(directory: str, observer: Any) -> None:
    temporary = None
    try:
        snapshot = observer.snapshot()
        encoded = json.dumps(snapshot, sort_keys=True) + "\n"
        root = Path(directory)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=root, suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
        target = root / f"{snapshot['episode_hash']}-{secrets.token_hex(8)}.json"
        os.replace(temporary, target)
    except Exception:
        logger.warning("StackPlanner tool observation snapshot could not be written")
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


@contextmanager
def _observe_tools(episode_id: str):
    directory = os.environ.get("SP_TRAINING_TOOL_OBSERVATION_DIR")
    if not directory:
        yield None
        return
    from .tool_observer import ToolObserver

    observer = ToolObserver(episode_id)
    observing = True

    def observe(payload):
        nonlocal observing
        if observing:
            try:
                observer.observe(payload)
            except Exception:
                observing = False
                logger.warning("StackPlanner tool observation event could not be processed")

    try:
        yield observe
    finally:
        _save_tool_observation(directory, observer)


async def _invoke_episode(graph: Any, inputs: Any, *, invoke_config: dict, context: dict, episode_id: str) -> Any:
    # Cancelling a graph cannot stop a delegated worker blocked in to_thread.
    # The native executor checks this signal while waiting for the specialist.
    abort_event = threading.Event()
    context = {**context, "__run_abort_event": abort_event}
    with _observe_tools(episode_id) as observe:
        try:
            if observe is None:
                return await graph.ainvoke(inputs, config=invoke_config, context=context)
            final_state = None
            stream = graph.astream(inputs, config=invoke_config, context=context, stream_mode=["values", "custom"])
            async with aclosing(stream):
                async for mode, payload in stream:
                    if mode == "values":
                        final_state = payload
                    elif mode == "custom":
                        observe(payload)
            if final_state is None:
                raise RuntimeError("Native episode stream returned no values state")
            return final_state
        finally:
            abort_event.set()


def _prompt_text(sample: Any, *, training_prefix: str = "") -> str:
    prompt = getattr(sample, "prompt", "")
    if isinstance(prompt, str):
        prompt_text = prompt
    elif not isinstance(prompt, list):
        prompt_text = str(prompt)
    else:
        parts: list[str] = []
        for message in prompt:
            if not isinstance(message, Mapping):
                continue
            if str(message.get("role") or "") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(str(block.get("text") or "") for block in content if isinstance(block, Mapping) and block.get("text"))
        prompt_text = "\n".join(parts)
    prefix = training_prefix.strip()
    return f"{prefix}\n\n{prompt_text}" if prefix else prompt_text


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text") or block.get("content") or "") if isinstance(block, Mapping) else str(block) for block in content)
    return str(content or "")


def _final_answer(state: Mapping[str, Any]) -> str:
    for message in reversed(list(state.get("messages") or [])):
        if getattr(message, "type", None) == "ai":
            return _message_text(message).strip()
    return ""


def _artifacts(state: Mapping[str, Any]) -> tuple[str, ...]:
    refs = state.get("sp_current_artifact_refs")
    if not isinstance(refs, Mapping):
        return ()
    values: list[str] = []
    for ref in refs.values():
        if not isinstance(ref, Mapping):
            continue
        value = ref.get("virtual_path") or ref.get("artifact_url") or ref.get("artifact_id")
        if value:
            values.append(str(value))
    return tuple(dict.fromkeys(values))


def _policy_termination(state: Mapping[str, Any]) -> str | None:
    result = state.get("sp_last_handler_result")
    if not isinstance(result, Mapping):
        return None
    termination = str(result.get("termination") or "").strip()
    if termination:
        return termination
    if result.get("next_step") == "error_fatal":
        return "policy_error"
    return None


class EpisodeDeadlineExceeded(TimeoutError):
    """The host's episode budget elapsed, rather than a provider RPC timing out."""


def _exception_policy_termination(exc: BaseException) -> str | None:
    """Classify only known policy-control exceptions; unknowns stay infra."""

    if isinstance(exc, EpisodeDeadlineExceeded):
        return "episode_deadline_exhausted"
    class_names = {cls.__name__ for cls in type(exc).__mro__}
    if "GraphRecursionError" in class_names:
        return "graph_recursion_capped"
    if "ActionValidationError" in class_names:
        return "invalid_action"
    if class_names & {"SPCentralInvalidToolCall", "SPCentralToolProtocolError"}:
        return "invalid_tool_call"
    if "SPCentralEmptyResponse" in class_names:
        return "empty_model_response"
    return None


def _rollout_id(sample: Any, episode_id: str) -> int:
    if getattr(sample, "index", None) is not None:
        return int(sample.index)
    return abs(hash(episode_id)) % (2**31)


async def _finish_policy_failure(
    factory: EpisodeModelFactory,
    *,
    base_sample: Any,
    episode_id: str,
    termination: str,
) -> list[Any]:
    snapshot = getattr(factory, "provider_calls", None)
    calls = snapshot(seal=True) if snapshot is not None else ()
    failures = [call for call in calls if call.route.backend is Backend.FROZEN and call.state == "service_error"]
    if failures:
        diagnostics = [dataclasses.asdict(call) for call in failures]
        await _abort_factory(factory, episode_id=episode_id)
        if factory.config.infrastructure_failure_policy == "fail":
            raise FrozenProviderInfrastructureError(diagnostics) from None
        samples = _aborted_sample(base_sample, episode_id=episode_id, reason="frozen-provider-service-error")
        samples[0].metadata["infrastructure_failure"]["provider_errors"] = diagnostics
        return samples
    samples = await factory.finish(
        base_sample=base_sample,
        rollout_id=_rollout_id(base_sample, episode_id),
        group_index=getattr(base_sample, "group_index", None),
        reward=0.0,
        reward_components={"policy_completed": 0.0},
        termination=termination,
        wait_timeout=30,
    )
    if not samples:
        raise RuntimeError(f"StackPlanner {termination} episode produced no actor trajectory")
    return samples


def _reward_result(
    config: TrainingConfig,
    *,
    episode_id: str,
    prompt: str,
    state: Mapping[str, Any],
    sample: Any,
) -> RewardResult:
    reward_function = _load_function(config.reward_function)
    metadata = getattr(sample, "metadata", None)
    verifier = dict(metadata.get("verifier") or {}) if isinstance(metadata, Mapping) else {}
    result = reward_function(
        EpisodeOutcome(
            episode_id=episode_id,
            prompt=prompt,
            final_answer=_final_answer(state),
            label=getattr(sample, "label", None),
            status="completed",
            artifacts=_artifacts(state),
            verifier=verifier,
        ),
        config.reward_config,
    )
    if not isinstance(result, RewardResult):
        raise TypeError("episode reward function must return RewardResult")
    return result


def evaluation_sampling_settings(config: TrainingConfig) -> dict[str, Any]:
    """Share the actual evaluation sampler settings with inference manifests."""
    return {"temperature": config.eval_temperature, "top_p": config.eval_top_p,
            "top_k": config.eval_top_k, "min_p": config.eval_min_p, "seed": config.seed}


def _model_kwargs(config: TrainingConfig, *, evaluation: bool = False, frozen: bool = False) -> dict[str, Any]:
    thinking = config.enable_thinking
    if frozen and config.frozen_enable_thinking is not None:
        thinking = config.frozen_enable_thinking
    kwargs = {
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_response_tokens,
        "timeout": float(config.episode_timeout_seconds),
        "max_retries": 0,
        "streaming": False,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": thinking}},
    }
    if evaluation or (frozen and config.frozen_use_eval_sampling):
        sampling = evaluation_sampling_settings(config)
        kwargs.update({key: sampling[key] for key in ("temperature", "top_p", "seed")})
        kwargs["extra_body"].update({key: sampling[key] for key in ("top_k", "min_p") if sampling[key] is not None})
    if frozen and config.frozen_repetition_penalty is not None:
        kwargs["extra_body"]["repetition_penalty"] = config.frozen_repetition_penalty
    return kwargs


def _episode_app(app):
    # Debounced user memory can invoke a provider after the episode aliases
    # expire. Keep task-local state, but never persist or inject user history.
    memory = app.memory.model_copy(update={"enabled": False, "injection_enabled": False})
    return app.model_copy(update={"memory": memory})


def _app_config(config: TrainingConfig):
    from deerflow.config.app_config import AppConfig

    path = os.environ.get("DEER_FLOW_CONFIG_PATH")
    if not path:
        raise RuntimeError("DEER_FLOW_CONFIG_PATH is required for StackPlanner training")
    app_config = AppConfig.from_file(path)
    if not app_config.models:
        raise ValueError("StackPlanner training config must contain at least one model")
    # The injected actor/frozen models perform every policy call. The config
    # model remains the schema/tool-capability source and must be resolvable.
    return _episode_app(app_config)


@dataclasses.dataclass(slots=True)
class _WorkerAdapterService:
    adapter: Any
    app_handle: Any


_SERVICES: dict[tuple, _WorkerAdapterService] = {}
_SERVICES_LOCK = threading.Lock()


def _adapter_service(args: Any, config: TrainingConfig) -> _WorkerAdapterService:
    replay_key = None
    if getattr(args, "use_rollout_routing_replay", False):
        replay_key = (args.num_layers, args.moe_router_topk, getattr(args, "partial_rollout", False))
    key = (str(args.sglang_router_ip), int(args.sglang_router_port), replay_key, str(args.hf_checkpoint), config.enable_thinking)
    if getattr(args, "actor_lora_sync", None) == "adapter":
        key += (args.save,)
    with _SERVICES_LOCK:
        existing = _SERVICES.get(key)
        if existing is not None:
            if existing.adapter.max_concurrent_generations != config.actor_request_concurrency:
                raise ValueError("actor_request_concurrency changed for an active adapter")
            return existing

        from slime.agent.adapters import OpenAIAdapter
        from slime.agent.aiohttp_threaded import FilteredAccessLogger, run_app_in_thread
        from slime.utils.processing_utils import load_tokenizer

        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        turn_annotator = None
        if config.capability_decoupling:
            turn_annotator = _load_function(config.capability_annotator_function)
        adapter = OpenAIAdapter(
            stackplanner_tito=True,
            enable_thinking=config.enable_thinking,
            signal_terminal_sessions=True,
            max_concurrent_generations=config.actor_request_concurrency,
            tokenizer=tokenizer,
            sglang_url=f"http://{args.sglang_router_ip}:{args.sglang_router_port}",
            rollout_args=args,
            tool_parser=getattr(args, "sglang_tool_call_parser", None) or None,
            reasoning_parser=getattr(args, "sglang_reasoning_parser", None) or None,
            turn_annotator=turn_annotator,
            generation_kwargs=getattr(args, "generation_kwargs", None),
        )
        handle = run_app_in_thread(
            adapter.app,
            host=config.adapter_host,
            port=config.adapter_port,
            thread_name="stackplanner-openai-adapter",
            runner_kwargs={
                "handler_cancellation": True,
                "access_log_class": FilteredAccessLogger,
            },
        )
        service = _WorkerAdapterService(adapter, handle)
        _SERVICES[key] = service
        return service


async def _abort_factory(factory: EpisodeModelFactory | None, *, episode_id: str) -> None:
    if factory is None:
        return
    try:
        await factory.abort(wait_timeout=30)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("StackPlanner episode %s could not abort its actor trajectories", episode_id)


def _aborted_sample(sample: Any, *, episode_id: str, reason: str) -> list[Any]:
    from slime.utils.types import Sample

    sample.tokens = [0, 0]
    sample.response = ""
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    sample.reward = 0.0
    sample.remove_sample = True
    sample.rollout_id = _rollout_id(sample, episode_id)
    sample.status = Sample.Status.ABORTED
    sample.metadata = {
        **(getattr(sample, "metadata", None) or {}),
        "episode_id": episode_id,
        "rollout_id": sample.rollout_id,
        "infrastructure_failure": {
            "kind": reason,
            "retryable": True,
        },
    }
    return [sample]


async def generate(
    args: Any,
    base_sample: Any,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> list[Any]:
    """Run one token-correct production StackPlanner episode for slime."""

    validate_builtin_sampling(args, sampling_params, evaluation=evaluation)
    del sampling_params
    config = _load_training_config()
    prompt_text = _prompt_text(
        base_sample,
        training_prefix=config.training_prompt_prefix,
    )
    episode_id = _episode_id(base_sample)
    # Episode IDs retain human-readable run/sample lineage and may contain
    # dots or other characters that StackPlanner deliberately rejects in
    # filesystem-backed thread IDs. The digest preserves stable isolation.
    thread_id = _runtime_id("thread", episode_id)
    run_id = _runtime_id("run", episode_id)
    factory: EpisodeModelFactory | None = None
    search_failures: list[dict[str, str]] = []
    search_failure_token = None
    try:
        from dcc_harness.search_r1 import SEARCH_R1_FAILURES

        search_failure_token = SEARCH_R1_FAILURES.set(search_failures)
        service = _adapter_service(args, config)
        app_config = _app_config(config)
        from deerflow.sp.runtime import SP_SUBAGENT_REGISTRY_NAMES, make_sp_agent
        from langchain_core.messages import HumanMessage

        actor_endpoint = f"http://{config.adapter_host}:{service.app_handle.port}/v1"
        actor_builder = make_openai_model_builder(
            base_url=actor_endpoint,
            model=config.actor_model_name,
            model_kwargs=_model_kwargs(config, evaluation=evaluation),
        )
        frozen_builder = make_openai_model_builder(
            base_url=getattr(args, "stackplanner_frozen_base_url", None) or config.frozen_base_url,
            model=config.frozen_model,
            api_key_env=config.frozen_api_key_env or None,
            model_kwargs=_model_kwargs(config, evaluation=evaluation, frozen=True),
            recover_qwen_tool_calls=True,
            syntax_grammar_backend=config.frozen_syntax_grammar_backend,
        )
        factory = EpisodeModelFactory(
            config=config,
            episode_id=episode_id,
            sample_index=getattr(base_sample, "index", None),
            group_index=getattr(base_sample, "group_index", None),
            policy_roles=set(SP_SUBAGENT_REGISTRY_NAMES),
            adapter=service.adapter,
            actor_model_builder=actor_builder,
            frozen_model_builder=frozen_builder,
            checkpoint_identity=str(args.hf_checkpoint),
        )
        runtime_config = {
            "configurable": {
                "model_name": app_config.models[0].name,
                "episode_id": episode_id,
                "thread_id": thread_id,
                "run_id": run_id,
                "max_concurrent_subagents": config.max_parallel_delegates,
                "sp_max_loop_iterations": config.max_iterations,
                "sp_max_actions": config.max_iterations,
                "non_interactive": True,
                "sp_skip_empty_memory_preflight": True,
                "sp_dedup_duplicate_query": True,
                "thinking_enabled": config.enable_thinking,
                "sp_subagent_thinking_enabled": config.enable_thinking,
                "sp_training_model_factory": factory,
                "sp_training_force_initial_delegate": config.training_force_initial_delegate,
            },
            "context": {
                "episode_id": episode_id,
                "thread_id": thread_id,
                "run_id": run_id,
            },
        }
        graph = make_sp_agent(runtime_config, app_config=app_config)
        state = await asyncio.wait_for(
            _invoke_episode(
                graph,
                {
                    "messages": [
                        HumanMessage(
                            content=prompt_text,
                            id=f"user-{episode_id}",
                        )
                    ]
                },
                invoke_config={
                    "configurable": {
                        "thread_id": thread_id,
                    },
                    "recursion_limit": max(512, config.max_iterations * 32),
                },
                context={
                    "episode_id": episode_id,
                    "thread_id": thread_id,
                    "run_id": run_id,
                },
                episode_id=episode_id,
            ),
            timeout=config.episode_timeout_seconds,
        )
        if search_failures:
            raise RuntimeError(f"search infrastructure failure: {search_failures[:3]}")
        policy_termination = _policy_termination(state)
        if policy_termination is not None:
            return await _finish_policy_failure(
                factory,
                base_sample=base_sample,
                episode_id=episode_id,
                termination=policy_termination,
            )
        reward = _reward_result(
            config,
            episode_id=episode_id,
            prompt=prompt_text,
            state=state,
            sample=base_sample,
        )
        if reward.infrastructure_failure:
            await _abort_factory(factory, episode_id=episode_id)
            return _aborted_sample(
                base_sample,
                episode_id=episode_id,
                reason=reward.detail or "verifier-infrastructure",
            )
        samples = await factory.finish(
            base_sample=base_sample,
            rollout_id=_rollout_id(base_sample, episode_id),
            group_index=getattr(base_sample, "group_index", None),
            reward=reward.value,
            reward_components=reward.components,
            wait_timeout=30,
        )
        if not samples:
            raise RuntimeError("StackPlanner episode produced no actor trajectory")
        return samples
    except asyncio.CancelledError:
        await _abort_factory(factory, episode_id=episode_id)
        raise
    except FrozenProviderInfrastructureError:
        raise
    except Exception as exc:
        policy_termination = _exception_policy_termination(exc)
        if factory is not None and policy_termination is not None and not search_failures:
            try:
                return await _finish_policy_failure(
                    factory,
                    base_sample=base_sample,
                    episode_id=episode_id,
                    termination=policy_termination,
                )
            except asyncio.CancelledError:
                await _abort_factory(factory, episode_id=episode_id)
                raise
            except FrozenProviderInfrastructureError:
                raise
            except Exception:
                logger.exception(
                    "StackPlanner episode %s could not drain a %s trajectory",
                    episode_id,
                    policy_termination,
                )
        await _abort_factory(factory, episode_id=episode_id)
        logger.exception("StackPlanner episode %s failed", episode_id)
        return _aborted_sample(
            base_sample,
            episode_id=episode_id,
            reason=f"search-infrastructure:{search_failures[:3]}" if search_failures else f"{type(exc).__name__}:{str(exc)[:160]}",
        )
    except BaseException:
        await _abort_factory(factory, episode_id=episode_id)
        raise
    finally:
        if search_failure_token is not None:
            SEARCH_R1_FAILURES.reset(search_failure_token)


# Stateful tools must finish once; an interrupted graph cannot replay a token prefix.
generate.abort_mode = "drain"
