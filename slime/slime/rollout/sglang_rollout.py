import asyncio
import copy
import inspect
import json
import logging
import uuid
from argparse import Namespace
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from typing import Any

import numpy as np
from tqdm import tqdm

from slime.backends.sglang_utils.response import parse_generate_response
from slime.backends.sglang_utils.server_control import abort_servers_until_idle
from slime.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput, iter_samples
from slime.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter, should_drop_dynamic_filter_output
from slime.rollout.sample_hooks import apply_rollout_sample_hooks
from slime.utils.async_utils import cancel_and_drain, gather_or_cancel, run
from slime.utils.data import Dataset
from slime.utils.eval_config import EvalDatasetConfig
from slime.utils.http_utils import get, get_rollout_num_engines, post
from slime.utils.misc import SingletonMeta, load_function
from slime.utils.processing_utils import (
    build_processor_kwargs,
    encode_image_for_rollout_engine,
    load_processor,
    load_tokenizer,
)
from slime.utils.trace_utils import build_sglang_meta_trace_attrs, trace_function, trace_span
from slime.utils.types import Sample

from .rm_hub import async_rm, batched_async_rm

__all__ = ["generate_rollout", "get_model_url", "supports_sample_resumption"]

logger = logging.getLogger(__name__)

_PROCESSOR_PROMPT_KEYS = {"input_ids", "attention_mask"}
_REQUEST_ABORT = object()


def supports_sample_resumption(generate_func: Callable) -> bool:
    """Whether a generator explicitly accepts a retained flat Sample.

    ``resume_mode`` must be ``token_prefix`` or ``turn_boundary``. This is
    independent of ``abort_mode``: cancellation does not authorize restarting
    a custom episode or replaying its tools. Segmented results cannot restore
    a live episode through this per-sample interface.
    """
    return getattr(generate_func, "resume_mode", None) in ("token_prefix", "turn_boundary")


def _is_finished(samples) -> bool:
    leaves = list(iter_samples(samples))
    return bool(leaves) and all(
        sample.remove_sample or sample.status in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED) for sample in leaves
    )


def _defer_unstarted(state, samples):
    # Only these scheduler exits prove the generator was never invoked.
    # A zero-token abort from inside a tool episode is not such proof.
    for sample in samples:
        if (
            isinstance(sample, Sample)
            and sample.status == Sample.Status.PENDING
            and not sample.remove_sample
            and not sample.response_length
            and not sample.response
            and not getattr(sample, "_generation_started", False)
        ):
            state.deferred[id(sample)] = sample


def validate_resumable_group(args, group):
    """Only flat, explicitly resumable unfinished samples may run again."""
    unfinished = [leaf for leaf in iter_samples(group) if not _is_finished(leaf)]
    if not unfinished or any(leaf.status not in (Sample.Status.PENDING, Sample.Status.ABORTED) for leaf in unfinished):
        raise RuntimeError("Interrupted group contains an unsupported sample status")
    if any(isinstance(sample, list) for sample in group):
        raise RuntimeError("Segmented interrupted output requires a live session to resume")
    for sample in unfinished:
        path = sample.generate_function_path or getattr(args, "custom_generate_function_path", None)
        if not supports_sample_resumption(load_function(path) if path else generate):
            raise RuntimeError("Interrupted custom generation requires an explicit resume_mode")
    return unfinished


def _prepare_prompt_ids(sample: Sample, tokenizer, processor: Any) -> list[int]:
    raw_multimodal_inputs = sample.multimodal_inputs or {}
    has_multimodal_inputs = any(value is not None for value in raw_multimodal_inputs.values())
    reuse_existing_input_ids = bool(sample.tokens) and (
        sample.multimodal_train_inputs is not None or not has_multimodal_inputs
    )

    if processor and has_multimodal_inputs and not reuse_existing_input_ids:
        processor_output = processor(text=sample.prompt, **build_processor_kwargs(raw_multimodal_inputs))
        prompt_ids = processor_output["input_ids"][0]
        if sample.multimodal_train_inputs is None:
            sample.multimodal_train_inputs = {
                k: v for k, v in processor_output.items() if k not in _PROCESSOR_PROMPT_KEYS
            } or None
        return prompt_ids

    if reuse_existing_input_ids:
        return sample.tokens

    return tokenizer.encode(sample.prompt, add_special_tokens=False)


def get_model_url(args: Namespace, model_name: str, endpoint: str = "/generate") -> str:
    """Return the router URL for a named model.

    Use this in custom rollout functions to route requests to a specific
    model when multiple models are deployed via ``--sglang-config``::

        url = get_model_url(args, "ref", "/generate")
        resp = await post(url, json=payload)

    Falls back to the default router if *model_name* is not found or
    ``sglang_model_routers`` is not set.
    """
    routers = getattr(args, "sglang_model_routers", None)
    if routers and model_name in routers:
        ip, port = routers[model_name]
        return f"http://{ip}:{port}{endpoint}"
    return f"http://{args.sglang_router_ip}:{args.sglang_router_port}{endpoint}"


class GenerateState(metaclass=SingletonMeta):
    """
    The global state for the generation process.
    """

    def __init__(self, args: Namespace) -> None:
        # persistent state for the generation process
        self.args = args
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)

        self.concurrency = args.sglang_server_concurrency * get_rollout_num_engines(args)
        if self.concurrency <= 0:
            raise ValueError("Generation requires a rollout engine with positive server concurrency.")
        self.semaphore = asyncio.Semaphore(self.concurrency)
        self.sampling_params: dict[str, Any] = dict(
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            top_k=args.rollout_top_k,
            max_new_tokens=args.rollout_max_response_len,
            stop=args.rollout_stop,
            stop_token_ids=args.rollout_stop_token_ids,
            skip_special_tokens=args.rollout_skip_special_tokens,
            no_stop_trim=True,
            spaces_between_special_tokens=False,
        )
        if args.rollout_top_p != 1.0:
            self.sampling_params["custom_params"] = {"return_top_p_token_ids": True}

        if getattr(args, "sglang_enable_deterministic_inference", False):
            sampling_seed_base = args.rollout_seed
            self.group_sampling_seeds = [sampling_seed_base + i for i in range(args.n_samples_per_prompt)]

        # dp rank balancing
        self.dp_counts = [0] * (args.sglang_dp_size or 1)
        self.dp_rank = 0

        self.reset()

    @contextmanager
    def dp_rank_context(self):
        candidates = [i for i, count in enumerate(self.dp_counts) if count == min(self.dp_counts)]
        dp_rank = int(np.random.choice(candidates))
        self.dp_counts[dp_rank] += 1
        self.dp_rank = dp_rank
        try:
            yield dp_rank
        finally:
            self.dp_counts[dp_rank] -= 1
            assert self.dp_counts[dp_rank] >= 0

    def reset(self) -> None:
        self.remaining_batch_size = 0
        self.pendings = set()
        self.deferred: dict[int, Sample] = {}
        self.aborted = False
        self.cancellable_tasks = set()
        self.active_server_generations = 0
        self.active_drains = 0

    def submit_generate_tasks(self, samples: list[list[Sample]]) -> None:
        for group in samples:
            self.pendings.add(
                asyncio.create_task(
                    # submit a group of samples as a single task.
                    generate_and_rm_group(
                        self.args,
                        group,
                        sampling_params=self.sampling_params.copy(),
                        evaluation=False,
                    )
                )
            )
        self.remaining_batch_size += len(samples)


def _prepare_generate_payload(args, sample: Sample, sampling_params, state: GenerateState) -> dict | None:
    """Build the same native request for standard and streaming generation."""
    if args.ci_test:
        assert isinstance(sample.prompt, str)
    assert sample.status in (Sample.Status.PENDING, Sample.Status.ABORTED), f"Sample status is {sample.status}"
    sample._validate_response_metadata_lengths()

    params = sampling_params.copy()
    params["max_new_tokens"] -= sample.response_length
    if params["max_new_tokens"] < 0:
        raise ValueError("max_new_tokens is smaller than the existing response length")
    if params["max_new_tokens"] == 0:
        sample.status = Sample.Status.TRUNCATED
        return None

    payload = {"sampling_params": params, "return_logprob": True}
    if args.use_rollout_routing_replay:
        payload["return_routed_experts"] = True

    media = sample.multimodal_inputs or {}
    if sample.response_length:
        # The image API reprocesses placeholders from text. Sending only the
        # prompt drops the prefix, while expanded IDs can expand a second time.
        if sample.multimodal_train_inputs or any(media.get(key) for key in ("images", "videos", "audios")):
            raise RuntimeError(
                "Native multimodal token-prefix resumption is unsupported. "
                "Use uninterrupted generation or a custom generator that preserves the full context."
            )
        if len(sample.tokens) < sample.response_length:
            raise ValueError("Cannot resume without the retained response token IDs")
        payload["input_ids"] = list(sample.tokens)
        return payload

    prompt_ids = _prepare_prompt_ids(sample, state.tokenizer, state.processor)
    if images := media.get("images"):
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in images]
        payload["text"] = sample.prompt
    else:
        payload["input_ids"] = list(prompt_ids)
    if not sample.tokens:
        sample.tokens = list(prompt_ids)
    return payload


def _copy_response(sample: Sample) -> Sample:
    """Isolate fields mutated by append_response_tokens until replay metadata passes validation."""
    result = copy.copy(sample)
    for key in ("tokens", "loss_mask", "rollout_log_probs", "weight_versions", "spec_info", "prefix_cache_info"):
        setattr(result, key, copy.copy(getattr(sample, key)))
    return result


async def generate(args: Namespace, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    """Generate using traditional SGLang router with token-based workflow"""
    state = GenerateState(args)
    payload = _prepare_generate_payload(args, sample, sampling_params, state)
    if payload is None:
        return sample
    sampling_params = payload["sampling_params"]
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    # Use session_id for consistent hashing routing (SGLang Model Gateway)
    headers = None
    if sample.session_id:
        if getattr(args, "router_policy", None) == "consistent_hashing":
            headers = {"X-SMG-Routing-Key": sample.session_id}

    with trace_span(sample, "sglang_generate", attrs={"max_new_tokens": sampling_params["max_new_tokens"]}) as span:
        output = await post(url, payload, headers=headers)
        tokens, log_probs, _ = parse_generate_response(output, allow_abort=True)
        if len(tokens) > sampling_params["max_new_tokens"]:
            raise ValueError("SGLang response exceeded max_new_tokens.")
        span.update(build_sglang_meta_trace_attrs(output["meta_info"]))

    text = output.get("text")
    if text is None and tokens:
        text = state.tokenizer.decode(tokens, skip_special_tokens=sampling_params.get("skip_special_tokens", True))
    result = _copy_response(sample)
    result.append_response_tokens(
        args,
        tokens=tokens,
        log_probs=log_probs,
        meta_info=output["meta_info"],
        text=text,
    )
    sample.__dict__.update(result.__dict__)
    return sample


generate.resume_mode = "token_prefix"


async def _run_request_abortable_generate(
    state: GenerateState,
    sample: Sample,
    generate_call: Awaitable[Sample | list[Sample]],
) -> Sample | list[Sample]:
    """Consume only cancellation deliberately issued by this rollout's abort.

    The dispatch contract is from THUDM/slime PR #2272. Generators own any
    worker cleanup by request ID, as in PR #2340; this wrapper never falls
    back to a server-wide abort for a request-abortable generation.
    """
    task = asyncio.current_task()
    assert task is not None
    state.cancellable_tasks.add(task)
    try:
        return await generate_call
    except asyncio.CancelledError as error:
        if error.args != (_REQUEST_ABORT,) or getattr(task, "cancelling", lambda: 1)() != 1:
            raise
        if hasattr(task, "uncancel"):
            task.uncancel()
        sample.status = Sample.Status.ABORTED
        return sample
    finally:
        state.cancellable_tasks.discard(task)


async def _run_server_abort_generate(
    state: GenerateState,
    generate_call: Awaitable[Sample | list[Sample]],
) -> Sample | list[Sample]:
    state.active_server_generations = getattr(state, "active_server_generations", 0) + 1
    try:
        return await generate_call
    finally:
        state.active_server_generations -= 1


@trace_function("generate_and_rm", target="sample")
async def generate_and_rm(
    args: Namespace,
    sample: Sample | list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
    *,
    same_policy_retry: bool = False,
) -> Sample | list[Sample]:
    if _is_finished(sample):
        for leaf in iter_samples(sample):
            assert leaf.response is not None
            if not args.group_rm:
                assert leaf.reward is not None
        return sample
    if isinstance(sample, list):
        raise RuntimeError("Segmented generation results cannot restart an interrupted episode from its inputs.")

    custom_func_path = sample.generate_function_path or args.custom_generate_function_path
    generate_func = load_function(custom_func_path) if custom_func_path is not None else generate
    if (
        sample.status == Sample.Status.ABORTED
        or sample.response_length > 0
        or getattr(sample, "_generation_started", False)
    ) and not supports_sample_resumption(generate_func):
        raise RuntimeError(
            "Interrupted custom generation requires explicit resume_mode='token_prefix' or 'turn_boundary'; "
            "cannot restart an episode or replay tools."
        )

    state = GenerateState(args)

    # generate
    async with state.semaphore:
        if state.aborted:
            _defer_unstarted(state, [sample])
            sample.status = Sample.Status.ABORTED
            return sample

        with state.dp_rank_context() as _:
            sample._generation_started = True
            prefix_length, prefix_mask = sample.response_length, sample.loss_mask
            mask_prefix = (
                not same_policy_retry and args.partial_rollout and args.mask_offpolicy_in_partial_rollout
                and prefix_length > 0
            )
            if mask_prefix:
                sample.loss_mask = [0] * prefix_length
            try:
                if custom_func_path is not None and "evaluation" in inspect.signature(generate_func).parameters:
                    generate_call = generate_func(args, sample, sampling_params, evaluation=evaluation)
                else:
                    generate_call = generate_func(args, sample, sampling_params)
                mode = getattr(generate_func, "abort_mode", None)
                if mode == "request":
                    sample = await _run_request_abortable_generate(state, sample, generate_call)
                elif args.partial_rollout and mode == "drain":
                    # A live tool graph owns its side effects until it returns.
                    state.active_drains = getattr(state, "active_drains", 0) + 1
                    try:
                        sample = await generate_call
                    finally:
                        state.active_drains -= 1
                else:
                    sample = await _run_server_abort_generate(state, generate_call)
            except (Exception, asyncio.CancelledError):
                # A rejected continuation must leave the saved prefix reusable.
                if mask_prefix and sample.response_length == prefix_length:
                    sample.loss_mask = prefix_mask
                raise

    sample = await apply_rollout_sample_hooks(args, sample, evaluation=evaluation)
    for leaf in iter_samples(sample):
        leaf._generation_started = True
        if leaf.generate_function_path is None:
            leaf.generate_function_path = custom_func_path

    if not _is_finished(sample):
        return sample

    # for the rm that need the whole group, we will not do the rm here
    if args.group_rm:
        return sample

    if isinstance(sample, list):
        await _score_batch(args, sample)
    elif sample.reward is None:
        with trace_span(sample, "reward_model"):
            sample.reward = await async_rm(args, sample)
    return sample


async def _score_batch(args, samples):
    leaves = list(iter_samples(samples))
    missing = [leaf for leaf in leaves if leaf.reward is None]
    if not missing:
        return
    # Group scorers need the full context, including previously scored leaves.
    targets = leaves if args.group_rm else missing
    with trace_span(targets, "group_reward_model" if args.group_rm else "reward_model"):
        rewards = await batched_async_rm(args, targets)
        if isinstance(rewards, (dict, str, bytes)):
            raise TypeError("Batched rewards must contain one result per sample")
        rewards = list(rewards)
        if len(rewards) != len(targets):
            raise ValueError(f"Expected {len(targets)} rewards, received {len(rewards)}")
        if any(leaf.reward is None and reward is None for leaf, reward in zip(targets, rewards, strict=True)):
            raise ValueError("Missing reward for a completed sample")
    for sample, reward in zip(targets, rewards, strict=True):
        if sample.reward is None:
            sample.reward = reward


@trace_function(
    "generate_and_rm_group",
    target="group",
    attrs_getter=lambda args, group, sampling_params, evaluation=False, **kwargs: {"group_size": len(group)},
)
async def generate_and_rm_group(
    args: Namespace,
    group: list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
    *,
    same_policy_retry: bool = False,
) -> list[Sample] | list[list[Sample]]:
    # ``generate_and_rm`` may return either a ``Sample`` or a ``list[Sample]``
    # depending on whether the ``--custom-generate-function-path`` callable
    # emits one trainable sample or several (e.g. multi-turn agent rollouts
    # that fan out into multiple prefix-chained samples). The asyncio.gather
    # below preserves whichever shape each task produced, so the group is
    # ``list[Sample]`` for plain rollouts and ``list[list[Sample]]`` for
    # the fan-out case.
    state = GenerateState(args)

    if state.aborted:
        _defer_unstarted(state, group)
        return group

    # Generate a unique session_id for each sample in the group
    for sample in group:
        if isinstance(sample, list):
            if not _is_finished(sample):
                raise RuntimeError(
                    "Segmented generation results cannot restart an interrupted episode from its inputs."
                )
            continue
        if sample.session_id is None:
            sample.session_id = str(uuid.uuid4())

    coros = []
    for idx, sample in enumerate(group):
        current_sampling_params = sampling_params.copy()
        if getattr(args, "sglang_enable_deterministic_inference", False):
            seed = state.group_sampling_seeds[idx]
            current_sampling_params["sampling_seed"] = seed
        coros.append(
            generate_and_rm(args, sample, current_sampling_params, evaluation=evaluation, same_policy_retry=same_policy_retry)
        )

    group = await gather_or_cancel(coros)

    # for the rm that need the whole group, we will do the rm here
    if not state.aborted and args.group_rm and _is_finished(group):
        await _score_batch(args, group)

    return group


async def abort(args: Namespace, rollout_id: int) -> list[list[Sample]]:
    aborted_samples = []

    state = GenerateState(args)
    assert not state.aborted
    state.aborted = True

    cancellable_tasks = list(getattr(state, "cancellable_tasks", ()))
    for task in cancellable_tasks:
        if not getattr(task, "cancelling", lambda: 0)():
            task.cancel(_REQUEST_ABORT)

    # A router-wide abort would also kill live tools in a mixed batch.
    if getattr(state, "active_server_generations", 0) and not getattr(state, "active_drains", 0):
        response = await get(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/workers")
        urls = [worker["url"] for worker in response["workers"]]
        await abort_servers_until_idle(urls)

    await asyncio.gather(*cancellable_tasks, return_exceptions=True)

    # make sure all the pending tasks are finished
    count = 0
    deferred = getattr(state, "deferred", {})
    while state.pendings:
        done, _ = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)

        for task in done:
            state.pendings.remove(task)
            group = task.result()
            # Keep untouched prompts with their completed siblings. A queued
            # prompt needs its first dispatch, not an episode resume contract.
            dispatched = []
            for sample in group:
                if deferred.pop(id(sample), None) is sample:
                    sample.status = Sample.Status.PENDING
                else:
                    dispatched.append(sample)
            if group and (not dispatched or _is_finished(dispatched)):
                aborted_samples.append(group)
                count += len(list(iter_samples(group)))
                continue
            if not args.partial_rollout:
                continue
            validate_resumable_group(args, dispatched)
            for sample in iter_samples(group):
                if sample.response and "start_rollout_id" not in sample.metadata:
                    sample.metadata["start_rollout_id"] = rollout_id
            aborted_samples.append(group)
            count += len(group)

    logger.info("Retained %d samples from abort drain", count)

    return aborted_samples


async def generate_rollout_async(
    args: Namespace, rollout_id: int, data_source: Callable[[int], list[list[Sample]]]
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to fetch

    Returns:
        tuple[RolloutFnTrainOutput, list[list[Sample]]]:
            - data: a list of groups of samples generated by the rollout, length equals `rollout_batch_size`
            - aborted_samples: completed surplus plus safe partial groups retained during abort
    """
    assert args.rollout_global_dataset

    state = GenerateState(args)

    # instantiate data filters
    dynamic_filter = (
        load_function(args.dynamic_sampling_filter_path) if args.dynamic_sampling_filter_path is not None else None
    )

    metric_gatherer = MetricGatherer()

    # target_data_size is the total number of valid samples to get
    target_data_size = args.rollout_batch_size

    data = []
    # Without an all-samples hook, release filtered groups between sampling rounds.
    all_data = [] if args.rollout_all_samples_process_path is not None else None
    retained_groups = []
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc="Rollout generation")
    try:
        while len(data) < target_data_size:
            while state.remaining_batch_size < target_data_size:
                count = args.over_sampling_batch_size
                # A filter may leave a single group missing. Starting a full
                # batch of non-resumable tool episodes would discard live work
                # on abort. Keep explicit oversampling and prefix reuse intact.
                path = getattr(args, "custom_generate_function_path", None)
                if (state.remaining_batch_size and count == target_data_size
                        and path and not supports_sample_resumption(load_function(path))):
                    count -= state.remaining_batch_size
                samples = data_source(count)
                if not samples:
                    raise RuntimeError("The rollout data source returned no groups before the batch was full.")
                state.submit_generate_tasks(samples)

            # wait for the generation to finish
            done, _ = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                state.pendings.remove(task)
                group: list[Sample] = task.result()

                if not _is_finished(group):
                    raise RuntimeError("Rollout returned unfinished samples; a resumable consumer must retain them.")

                assert len(group) == args.n_samples_per_prompt
                if all_data is not None:
                    all_data.append(group)

                dynamic_filter_output = call_dynamic_filter(dynamic_filter, args, group)
                if should_drop_dynamic_filter_output(
                    dynamic_filter_output,
                    remaining_batch_size=state.remaining_batch_size,
                    target_data_size=target_data_size,
                ):
                    metric_gatherer.on_dynamic_filter_drop(reason=dynamic_filter_output.reason)
                    state.remaining_batch_size -= 1
                    continue

                # add the samples to the data
                if len(data) < target_data_size:
                    data.append(group)
                    pbar.update(args.n_samples_per_prompt)
                else:
                    retained_groups.append(group)

        aborted_samples = retained_groups + await abort(args, rollout_id)
    finally:
        pbar.close()
        # A failed filter, generator, or abort must not leak work into the next rollout.
        if state.pendings:
            state.aborted = True
            await cancel_and_drain(state.pendings)
        state.reset()

    logger.info("Rollout %d groups selected=%d retained=%d", rollout_id, len(data), len(aborted_samples))

    assert len(data) == args.rollout_batch_size, f"Got {len(data)} samples, expected {args.rollout_batch_size}"

    def first_index(group):
        return next(iter_samples(group)).index

    data.sort(key=first_index)
    if all_data is not None:
        all_data.sort(key=first_index)

    if args.rollout_sample_filter_path is not None:
        filter_func = load_function(args.rollout_sample_filter_path)
        filter_func(args, data)

    # There can be circumstances where users want to process all samples including filtered ones.
    if all_data is not None:
        process_func = load_function(args.rollout_all_samples_process_path)
        process_func(args, all_data, data_source)

    return RolloutFnTrainOutput(samples=data, metrics=metric_gatherer.collect()), aborted_samples


EVAL_PROMPT_DATASET = {}


async def eval_rollout(args: Namespace, rollout_id: int) -> tuple[dict[str, dict[str, list[Any]]], list[list[Sample]]]:
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    datasets = getattr(args, "eval_datasets", None) or []
    results_list = await gather_or_cancel(eval_rollout_single_dataset(args, rollout_id, cfg) for cfg in datasets)
    results = {}
    for r in results_list:
        results.update(r)
    return RolloutFnEvalOutput(data=results), []


async def eval_rollout_single_dataset(
    args: Namespace, rollout_id: int, dataset_cfg: EvalDatasetConfig
) -> dict[str, dict[str, list[Any]]]:
    """An example to implement the eval_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        dataset_cfg: configuration of the dataset
    """
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    global EVAL_PROMPT_DATASET

    eval_multimodal_keys = (
        dataset_cfg.multimodal_keys if dataset_cfg.multimodal_keys is not None else args.multimodal_keys
    )
    eval_apply_chat_template = (
        dataset_cfg.apply_chat_template if dataset_cfg.apply_chat_template is not None else args.apply_chat_template
    )
    eval_apply_chat_template_kwargs = (
        dataset_cfg.apply_chat_template_kwargs
        if dataset_cfg.apply_chat_template_kwargs is not None
        else args.apply_chat_template_kwargs
    )

    cache_key = dataset_cfg.cache_key + (
        args.hf_checkpoint,
        eval_apply_chat_template,
        json.dumps(eval_multimodal_keys, sort_keys=True) if eval_multimodal_keys is not None else None,
        (
            json.dumps(eval_apply_chat_template_kwargs, sort_keys=True)
            if eval_apply_chat_template_kwargs is not None
            else None
        ),
    )
    if cache_key not in EVAL_PROMPT_DATASET:
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        EVAL_PROMPT_DATASET[cache_key] = Dataset(
            path=dataset_cfg.path,
            tokenizer=tokenizer,
            processor=processor,
            max_length=args.eval_max_prompt_len,
            prompt_key=dataset_cfg.input_key,
            label_key=dataset_cfg.label_key,
            multimodal_keys=eval_multimodal_keys,
            metadata_key=dataset_cfg.metadata_key,
            tool_key=dataset_cfg.tool_key,
            apply_chat_template=eval_apply_chat_template,
            apply_chat_template_kwargs=eval_apply_chat_template_kwargs,
        )
    dataset = EVAL_PROMPT_DATASET[cache_key]

    base_sampling_params = dict(
        temperature=dataset_cfg.temperature,
        top_p=dataset_cfg.top_p,
        top_k=dataset_cfg.top_k,
        max_new_tokens=dataset_cfg.max_response_len,
        stop=args.rollout_stop,
        stop_token_ids=args.rollout_stop_token_ids,
        skip_special_tokens=(
            dataset_cfg.skip_special_tokens
            if dataset_cfg.skip_special_tokens is not None
            else args.rollout_skip_special_tokens
        ),
        no_stop_trim=dataset_cfg.no_stop_trim if dataset_cfg.no_stop_trim is not None else True,
        spaces_between_special_tokens=False,
    )
    if dataset_cfg.repetition_penalty is not None:
        base_sampling_params["repetition_penalty"] = dataset_cfg.repetition_penalty

    repeats = dataset_cfg.n_samples_per_eval_prompt
    total = len(dataset.samples) * repeats
    indices = iter(range(total))
    data = []

    async def worker():
        # Workers share an iterator on one event loop, taking the next index before awaiting.
        for sample_index in indices:
            prompt_index, repeat = divmod(sample_index, repeats)
            sample = copy.deepcopy(dataset.samples[prompt_index])
            sample.index = sample_index
            sample.group_index = prompt_index
            sample.metadata = dataset_cfg.inject_metadata(getattr(sample, "metadata", None))
            sample.custom_rm_path = dataset_cfg.custom_rm_path
            sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)
            sampling_params = base_sampling_params.copy()
            if getattr(args, "sglang_enable_deterministic_inference", False):
                sampling_params["sampling_seed"] = args.rollout_seed + repeat
            result = await generate_and_rm(args, sample, sampling_params=sampling_params, evaluation=True)
            data.extend(iter_samples(result))
            pbar.update(1)

    # Allow the next wave of requests to start while rewards complete outside the generation semaphore.
    workers = min(total, 2 * GenerateState(args).concurrency) if total else 0
    with tqdm(total=total, desc=f"Eval {dataset_cfg.name}") as pbar:
        await gather_or_cancel(worker() for _ in range(workers))

    logger.info("Evaluation %d collected %d samples", rollout_id, len(data))
    data.sort(key=lambda sample: sample.index)

    reward_key = args.eval_reward_key or args.reward_key
    return {
        dataset_cfg.name: {
            "n_samples_per_eval_prompt": dataset_cfg.n_samples_per_eval_prompt,
            "rewards": [sample.reward if not reward_key else sample.reward[reward_key] for sample in data],
            "truncated": [sample.status == Sample.Status.TRUNCATED for sample in data],
            "samples": data,
        }
    }


def generate_rollout(
    args: Namespace, rollout_id: int, data_source: Any, evaluation: bool = False
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to get and store samples
        evaluation: bool, whether the rollout is for evaluation or not

    Returns:
        RolloutFnTrainOutput | RolloutFnEvalOutput: the output of the rollout
    """
    assert args.rollout_global_dataset
    if evaluation:
        output, _ = run(eval_rollout(args, rollout_id))
        return output

    output, aborted_samples = run(generate_rollout_async(args, rollout_id, data_source.get_samples))
    if aborted_samples:
        data_source.add_samples(aborted_samples)
    return output
