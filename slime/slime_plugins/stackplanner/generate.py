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
import logging
import math
import os
import secrets
import threading
from collections.abc import Callable, Mapping
from typing import Any

from .config import TrainingConfig
from .dcc_episode import DCCEpisode, actual_delivery
from .model_factory import EpisodeModelFactory, make_openai_model_builder
from .rewards import EpisodeOutcome, RewardResult

logger = logging.getLogger(__name__)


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
    if state.get("sp_recovery_exhausted"):
        return "recovery_exhausted"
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
    dcc: DCCEpisode | None = None,
) -> list[Any]:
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
    if dcc is not None:
        dcc.attach(samples, policy=factory.model_version, reward=0.0, delivery="", delivery_path=None,
                   termination=termination)
    return samples


def _reward_result(
    config: TrainingConfig,
    *,
    episode_id: str,
    prompt: str,
    state: Mapping[str, Any],
    sample: Any,
    final_answer: str | None = None,
    events: tuple[dict[str, Any], ...] = (),
) -> RewardResult:
    reward_function = _load_function(config.reward_function)
    metadata = getattr(sample, "metadata", None)
    verifier = dict(metadata.get("verifier") or {}) if isinstance(metadata, Mapping) else {}
    result = reward_function(
        EpisodeOutcome(
            episode_id=episode_id,
            prompt=prompt,
            final_answer=_final_answer(state) if final_answer is None else final_answer,
            label=getattr(sample, "label", None),
            status="completed",
            artifacts=_artifacts(state),
            events=events,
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


def _app_config(config: TrainingConfig):
    from deerflow.config.app_config import AppConfig

    path = os.environ.get("DEER_FLOW_CONFIG_PATH")
    if not path:
        raise RuntimeError("DEER_FLOW_CONFIG_PATH is required for StackPlanner training")
    app_config = AppConfig.from_file(path)
    if not app_config.models:
        raise ValueError("StackPlanner training config must contain at least one model")
    # Keep DCC model calls inside the active episode policy. StackPlanner's
    # explicit sp_summarize action remains available to Central.
    if config.dcc_merge != "off":
        limits = {"max_turns": config.subagent_max_turns, "timeout_seconds": config.subagent_timeout_seconds}
        subagents = app_config.subagents.model_copy(update={k: v for k, v in limits.items() if v is not None})
        app_config = app_config.model_copy(update={
            "subagents": subagents,
            "summarization": app_config.summarization.model_copy(update={"enabled": False}),
            "title": app_config.title.model_copy(update={"model_name": None}),
        })
    return app_config


async def _invoke_stackplanner(
    config: TrainingConfig,
    app_config: Any,
    *,
    episode_id: str,
    thread_id: str,
    prompt: str,
    model_factory: Callable[..., Any],
    dcc: DCCEpisode | None,
    search_failures: list[dict[str, str]],
) -> Mapping[str, Any]:
    from dcc_harness.search_r1 import SEARCH_R1_FAILURES
    from deerflow.sp.runtime import make_sp_agent
    from langchain_core.messages import HumanMessage

    uploads, trace_config = {}, {}
    if dcc is not None:
        uploads = await asyncio.to_thread(dcc.stage_uploads, thread_id)
        trace_config = {"sp_training_trace_observer": dcc.observe}
    context = {
        "episode_id": episode_id,
        "thread_id": thread_id,
        "run_id": _runtime_id("run", episode_id),
        "non_interactive": True,
    }
    runtime_config = {
        "configurable": {
            **context,
            "model_name": app_config.models[0].name,
            "max_concurrent_subagents": config.max_parallel_delegates,
            "sp_max_loop_iterations": config.max_iterations,
            "sp_training_model_factory": model_factory,
            "sp_training_force_initial_delegate": config.training_force_initial_delegate,
            **trace_config,
        },
        "context": context,
    }
    search_failure_token = SEARCH_R1_FAILURES.set(search_failures)
    try:
        graph = make_sp_agent(runtime_config, app_config=app_config)
        invoke_task = asyncio.create_task(
            graph.ainvoke(
                {"messages": [HumanMessage(content=prompt, id=f"user-{episode_id}", additional_kwargs=uploads)]},
                config={"configurable": {"thread_id": thread_id}, "recursion_limit": max(100, config.max_iterations * 8)},
                context=context,
            )
        )
        try:
            done, _ = await asyncio.wait({invoke_task}, timeout=config.episode_timeout_seconds)
            if not done:
                invoke_task.cancel()
                await asyncio.gather(invoke_task, return_exceptions=True)
                raise EpisodeDeadlineExceeded("StackPlanner episode budget exhausted")
            state = invoke_task.result()
        except asyncio.CancelledError:
            invoke_task.cancel()
            await asyncio.gather(invoke_task, return_exceptions=True)
            raise
    finally:
        SEARCH_R1_FAILURES.reset(search_failure_token)
    if dcc is not None:
        from deerflow.sp.training_trace import record_central_scope_end

        record_central_scope_end(dcc.observe, state)
    if search_failures:
        raise RuntimeError(f"search infrastructure failure: {search_failures[:3]}")
    return state


async def _dcc_reward_result(
    config: TrainingConfig,
    dcc: DCCEpisode,
    *,
    state: Mapping[str, Any],
    sample: Any,
    delivery: str,
) -> RewardResult:
    if dcc.bundle is not None and config.reward_function.replace(":", ".") == (
        "slime_plugins.stackplanner.rewards.deterministic_reward"
    ):
        result = await asyncio.to_thread(dcc.score, delivery, config.reward_config)
    else:
        result = await asyncio.to_thread(
            _reward_result, config, episode_id=dcc.id, prompt=dcc.prompt, state=state,
            sample=sample, final_answer=delivery, events=dcc.snapshot(),
        )
    if not result.infrastructure_failure and (not math.isfinite(result.value) or not 0 <= result.value <= 1):
        raise ValueError("DCC terminal score must be finite and in [0, 1]")
    return result


async def generate_strong_episode(
    args: Any, base_sample: Any, *, episode_id: str, config: TrainingConfig | None = None,
) -> dict[str, Any]:
    """Collect one strong reference trajectory without opening a Slime actor session."""
    del args
    config = config if config is not None else _load_training_config()
    prompt = _prompt_text(base_sample, training_prefix=config.training_prompt_prefix)
    dcc = await asyncio.to_thread(DCCEpisode, config, base_sample, prompt, episode_id)
    thread_id = _runtime_id("thread", episode_id)
    builder = make_openai_model_builder(
        base_url=config.dcc_strong_base_url,
        model=config.dcc_strong_model,
        context_window=config.max_context_tokens,
        api_key_env=config.dcc_strong_api_key_env or None,
        model_kwargs={**_model_kwargs(config), "temperature": config.dcc_strong_temperature},
    )

    def strong_model_factory(*, role: str, model_name: str, **_: Any) -> Any:
        return builder(role=role, requested_model=model_name, session_id=None)

    search_failures: list[dict[str, str]] = []
    try:
        state = await _invoke_stackplanner(
            config, _app_config(config), episode_id=episode_id, thread_id=thread_id,
            prompt=dcc.prompt, model_factory=strong_model_factory, dcc=dcc, search_failures=search_failures,
        )
    except Exception as exc:
        termination = _exception_policy_termination(exc)
        last_model_event = next((event for event in reversed(dcc.snapshot()) if event.get("scope") == "central"
                                 and event.get("kind") in {"model_response", "model_error"}), {})
        if not search_failures and last_model_event.get("context_overflow"):
            return dcc.manifest(policy=config.dcc_strong_model, reward=None, delivery="", delivery_path=None,
                                termination="context_overflow", posterior_reference=True)
        if termination is None or search_failures:
            raise
    else:
        termination = _policy_termination(state)
        if termination is None:
            delivery, delivery_path = await asyncio.to_thread(actual_delivery, state, thread_id, _final_answer(state))
            reward = await _dcc_reward_result(
                config, dcc, state=state, sample=base_sample, delivery=delivery,
            )
            if reward.infrastructure_failure:
                raise RuntimeError(reward.detail or "strong DCC verifier infrastructure failure")
            return dcc.manifest(
                policy=config.dcc_strong_model, reward=reward.value, delivery=delivery,
                delivery_path=delivery_path, termination="completed", posterior_reference=True,
            )
    return dcc.manifest(
        policy=config.dcc_strong_model, reward=0.0, delivery="", delivery_path=None,
        termination=termination, posterior_reference=True,
    )


@dataclasses.dataclass(slots=True)
class _WorkerAdapterService:
    adapter: Any
    app_handle: Any


_SERVICES: dict[tuple[str, str], _WorkerAdapterService] = {}
_SERVICES_LOCK = threading.Lock()


def _adapter_service(args: Any, config: TrainingConfig, policy=None) -> _WorkerAdapterService:
    url = policy["sglang_url"].rstrip("/") if policy else f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    checkpoint = policy["checkpoint"] if policy else args.hf_checkpoint
    key = (url, checkpoint)
    with _SERVICES_LOCK:
        existing = _SERVICES.get(key)
        if existing is not None:
            return existing

        from slime.agent.adapters import OpenAIAdapter
        from slime.agent.aiohttp_threaded import FilteredAccessLogger, run_app_in_thread
        from slime.utils.processing_utils import load_tokenizer

        tokenizer = load_tokenizer(checkpoint, trust_remote_code=True)
        turn_annotator = None
        if config.capability_decoupling:
            turn_annotator = _load_function(config.capability_annotator_function)
        adapter = OpenAIAdapter(
            tokenizer=tokenizer,
            sglang_url=url,
            tool_parser=getattr(args, "sglang_tool_call_parser", None) or None,
            reasoning_parser=getattr(args, "sglang_reasoning_parser", None) or None,
            turn_annotator=turn_annotator,
            generation_kwargs=getattr(args, "generation_kwargs", None),
        )
        handle = run_app_in_thread(
            adapter.app,
            host=config.adapter_host,
            port=0 if policy else config.adapter_port,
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


def _aborted_sample(
    sample: Any, *, episode_id: str, reason: str, dcc_capability: bool = False,
    dcc: DCCEpisode | None = None, policy: str = "", delivery: str = "", delivery_path: str | None = None,
) -> list[Any]:
    from slime.utils.types import Sample

    sample.tokens = [0, 0]
    sample.response = ""
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    if dcc_capability:
        sample.train_metadata = {"capability_labels": [None]}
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
    if dcc is not None and dcc.snapshot():
        dcc.attach([sample], policy=policy, reward=None, delivery=delivery, delivery_path=delivery_path,
                   termination="infrastructure_failure")
    return [sample]


async def generate(
    args: Any,
    base_sample: Any,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> list[Any]:
    """Run one token-correct production StackPlanner episode for slime."""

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
    factory: EpisodeModelFactory | None = None
    dcc: DCCEpisode | None = None
    search_failures: list[dict[str, str]] = []
    try:
        from dcc_harness.search_r1 import SEARCH_R1_FAILURES
        from deerflow.sp.runtime import SP_SUBAGENT_REGISTRY_NAMES

        service = _adapter_service(args, config)
        app_config = _app_config(config)
        if config.dcc_merge != "off":
            dcc = await asyncio.to_thread(
                DCCEpisode, config, base_sample, prompt_text, episode_id, require_shared_context=not evaluation,
            )
            prompt_text = dcc.prompt

        actor_endpoint = f"http://{config.adapter_host}:{service.app_handle.port}/v1"
        actor_kwargs = _model_kwargs(config, evaluation=evaluation)
        if dcc is not None:
            actor_kwargs["custom_get_token_ids"] = lambda text: service.adapter.tokenizer.encode(text, add_special_tokens=False)
        actor_builder = make_openai_model_builder(
            base_url=actor_endpoint,
            model=config.actor_model_name,
            model_kwargs=actor_kwargs,
            trace_decisions=dcc is not None,
            context_window=config.max_context_tokens if dcc is not None else None,
        )
        frozen_builder = make_openai_model_builder(
            base_url=getattr(args, "stackplanner_frozen_base_url", None) or config.frozen_base_url,
            model=config.frozen_model,
            api_key_env=config.frozen_api_key_env or None,
            model_kwargs=_model_kwargs(config, evaluation=evaluation, frozen=True),
            recover_qwen_tool_calls=True,
            syntax_grammar_backend=config.frozen_syntax_grammar_backend,
            context_window=config.max_context_tokens if dcc is not None else None,
        )
        actor_routes = {}
        for role, policy in (config.dcc_role_policies.items() if dcc else ()):
            routed = _adapter_service(args, config, policy)
            builder = make_openai_model_builder(
                base_url=f"http://{config.adapter_host}:{routed.app_handle.port}/v1", model=policy["id"],
                model_kwargs={
                    **actor_kwargs,
                    "custom_get_token_ids": lambda text, tok=routed.adapter.tokenizer: tok.encode(text, add_special_tokens=False),
                },
                trace_decisions=True, context_window=config.max_context_tokens,
            )
            actor_routes[role] = routed.adapter, builder, policy["id"]
        factory = EpisodeModelFactory(
            config=config,
            episode_id=episode_id,
            policy_roles=set(SP_SUBAGENT_REGISTRY_NAMES),
            dataset=dcc.context[0] if dcc else "",
            actor_routes=actor_routes,
            adapter=service.adapter,
            actor_model_builder=actor_builder,
            frozen_model_builder=frozen_builder,
            model_version=config.dcc_actor_policy or str(args.hf_checkpoint),
            trace_observer=dcc.observe if dcc is not None else None,
        )
        state = await _invoke_stackplanner(
            config, app_config, episode_id=episode_id, thread_id=thread_id,
            prompt=prompt_text, model_factory=factory, dcc=dcc, search_failures=search_failures,
        )
        policy_termination = _policy_termination(state)
        if policy_termination is not None:
            return await _finish_policy_failure(
                factory,
                base_sample=base_sample,
                episode_id=episode_id,
                termination=policy_termination,
                dcc=dcc,
            )
        delivery, delivery_path = "", None
        if dcc is None:
            reward = _reward_result(config, episode_id=episode_id, prompt=prompt_text, state=state, sample=base_sample)
        else:
            delivery, delivery_path = await asyncio.to_thread(actual_delivery, state, thread_id, _final_answer(state))
            reward = await _dcc_reward_result(
                config, dcc, state=state, sample=base_sample, delivery=delivery,
            )
        if reward.infrastructure_failure:
            await _abort_factory(factory, episode_id=episode_id)
            return _aborted_sample(
                base_sample,
                episode_id=episode_id,
                reason=reward.detail or "verifier-infrastructure",
                dcc_capability=config.dcc_merge != "off" and config.capability_decoupling,
                dcc=dcc, policy=factory.model_version, delivery=delivery, delivery_path=delivery_path,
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
        if dcc is not None:
            dcc.attach(samples, policy=factory.model_version, reward=reward.value, delivery=delivery,
                       delivery_path=delivery_path, termination="completed")
        return samples
    except asyncio.CancelledError:
        await _abort_factory(factory, episode_id=episode_id)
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
                    dcc=dcc,
                )
            except asyncio.CancelledError:
                await _abort_factory(factory, episode_id=episode_id)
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
            dcc_capability=config.dcc_merge != "off" and config.capability_decoupling,
            dcc=dcc, policy=str(args.hf_checkpoint),
        )
    except BaseException:
        await _abort_factory(factory, episode_id=episode_id)
        raise
