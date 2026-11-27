"""Seed DCC graphs with strong references and train on weak rollout advantages."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from functools import lru_cache
from itertools import chain, groupby
from math import isfinite
from typing import Any
from uuid import uuid4

from .dcc_episode import DCCEpisode
from .dcc_graph import build_distance_graph, build_exact_graph, terminal_advantages
from .dcc_replay import ReplayHistory, extend_replay
from .routing import is_central_role
from .trajectory import validate_sample

_STATE_KEY = "stackplanner_dcc"
# A resumed trainer can sample the same rollout index after an async prefetch.
_SAMPLING_SESSION = uuid4().hex


def _leaves(samples: list[Any]) -> Iterator[Any]:
    for sample in samples:
        if isinstance(sample, list):
            yield from _leaves(sample)
        else:
            yield sample


def _input_segments(sample):
    validate_sample(sample)
    metadata = sample.train_metadata or {}
    decisions = metadata.get("decision_id")
    if decisions is None and not any(sample.loss_mask):
        decisions = [None] * sample.response_length
    if not isinstance(decisions, list) or len(decisions) != sample.response_length:
        raise ValueError("DCC requires response-aligned sampled decision IDs")
    if any(enabled and (not isinstance(decision, str) or not decision or not isfinite(logprob))
           for enabled, decision, logprob in zip(sample.loss_mask, decisions, sample.rollout_log_probs, strict=True)):
        raise ValueError("DCC loss mask selects a token without its sampled decision or behavior logprob")
    return decisions


def _alignment(sample, decisions, mask):
    values = (sample.tokens, sample.rollout_log_probs, decisions, mask)
    encoded = json.dumps(values, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _central_loss_sample(sample):
    central = is_central_role((sample.metadata or {}).get("role"))
    if not central and any(sample.loss_mask or ()):
        raise ValueError("DCC permits only Central agent tokens in the training loss")
    return central


def _credit_episode(samples, episode, edge_by_decision):
    served = {}
    for event in episode["trace"]:
        if event.get("kind") != "sampled_response":
            continue
        decision = event["decision_id"]
        role = event.get("role")
        if not (is_central_role(role) or (role is None and decision in edge_by_decision)):
            continue
        if decision in served:
            raise ValueError(f"Multiple captured responses for DCC decision {decision}")
        served[decision] = (event["prompt_ids"], list(zip(event["output_ids"], event["output_log_probs"], strict=True)))

    seen = set()
    for sample in samples:
        central = _central_loss_sample(sample)
        decisions = _input_segments(sample)
        edges = [None] * sample.response_length
        if central:
            response_start = len(sample.tokens) - sample.response_length
            rows = zip(decisions, range(response_start, len(sample.tokens)), sample.rollout_log_probs, strict=True)
            for decision, group in groupby(rows, key=lambda row: row[0]):
                if decision is None:
                    continue
                positions = [(position, logprob) for _, position, logprob in group]
                actual = [(sample.tokens[position], logprob) for position, logprob in positions]
                prefix = sample.tokens[:positions[0][0]]
                if decision in seen or decision not in edge_by_decision or served.get(decision) != (prefix, actual):
                    raise ValueError(f"DCC decision {decision} does not match its sampled response after Slime trajectory splitting")
                seen.add(decision)
            edges = [edge_by_decision.get(decision) for decision in decisions]
        sample.train_metadata = {
            **(sample.train_metadata or {}),
            "decision_id": decisions,
            "dcc_process_reward": [edge["reward"] if edge is not None else None for edge in edges],
            "dcc_advantage": [edge["advantage"] if edge is not None else 0.0 for edge in edges],
            "dcc_alignment": _alignment(sample, decisions, sample.loss_mask),
        }

    if any(tokens and decision not in seen for decision, (_, tokens) in served.items()):
        raise ValueError("Slime lost a sampled DCC response while splitting the trajectories")


def _has_reference_graph(entry):
    if entry is None:
        return False
    history = entry["history"]
    return history.get("reference_only", False) and any(
        episode.get("posterior_reference") is True for episode in history["episodes"]
    )


async def _sample_references(args, config, examples):
    from .generate import generate_strong_episode

    jobs = [
        (context, sample, index)
        for context, sample in examples.items()
        for index in range(config.dcc_strong_rollouts)
    ]
    pending = iter(enumerate(jobs))
    results = [None] * len(jobs)
    attempt_id = uuid4().hex

    async def worker():
        for position, (context, sample, index) in pending:
            identity = hashlib.sha256(json.dumps((context, index), ensure_ascii=False).encode("utf-8")).hexdigest()
            reference = await generate_strong_episode(
                args, sample, config=config, episode_id=f"{config.run_id}.dcc-reference-{attempt_id}-{identity}",
            )
            if reference["context"] != context or reference.get("posterior_reference") is not True:
                raise ValueError(f"DCC strong rollout returned a mismatched graph context for task {context[1]!r}")
            results[position] = reference

    async with asyncio.TaskGroup() as workers:
        for _ in range(min(config.dcc_strong_concurrency, len(jobs))):
            workers.create_task(worker())
    return results


def _initialize_reference_graphs(args, config, data_source, contexts, rollout_id):
    from slime.utils.async_utils import run

    from .generate import _prompt_text

    if getattr(data_source, "_dcc_reference_initialized", False):
        return {}
    dataset = getattr(data_source, "dataset", None)
    if not getattr(dataset, "samples", None):
        raise ValueError("DCC requires the training dataset to initialize every graph before weak sampling")
    examples = {}
    for sample in dataset.samples:
        prompt = _prompt_text(sample, training_prefix=config.training_prompt_prefix)
        context = DCCEpisode(config, sample, prompt, "reference-context").context
        saved = contexts.get(context)
        if _has_reference_graph(saved):
            if saved["history"]["success_threshold"] != config.dcc_success_threshold:
                raise ValueError(f"DCC task {context[1]!r} requires its checkpointed success threshold")
        else:
            examples.setdefault(context, sample)
    metrics = {}
    if examples:
        if not config.dcc_strong_model or not config.dcc_strong_base_url:
            raise ValueError("Some DCC contexts need initialization; configure the strong-model endpoint")
        if config.dcc_strong_api_key_env and not os.environ.get(config.dcc_strong_api_key_env):
            raise RuntimeError(f"DCC strong endpoint credential {config.dcc_strong_api_key_env} is missing")
        references = run(_sample_references(args, config, examples))
        assign_batch(config, [], rollout_id=rollout_id, contexts=contexts,
                     observed_episodes=references, reference_phase=True)
        metrics = {
            "dcc/reference_contexts": len(examples),
            "dcc/reference_episodes": len(references),
            "dcc/successful_references": sum(
                episode["terminal_score"] is not None and episode["terminal_score"] >= config.dcc_success_threshold
                for episode in references
            ),
        }
    data_source._dcc_reference_initialized = True
    return metrics


def assign_batch(
    config, samples: list[Any], *, rollout_id: int, contexts: dict | None = None,
    observed_episodes: Iterable[dict] = (), reference_phase: bool = False,
) -> dict[str, int]:
    """Append observed trajectories and assign credit when running training."""
    if reference_phase and samples:
        raise ValueError("Strong DCC reference rollouts must enter as graph records")
    contexts = {} if contexts is None else contexts
    by_episode = defaultdict(list)
    manifests = {}
    carriers = {}
    for sample in _leaves(samples):
        metadata = sample.metadata or {}
        episode = metadata.get("dcc_episode")
        if metadata.get("infrastructure_failure") and episode is None:
            continue
        episode_id = metadata.get("episode_id")
        by_episode[episode_id].append(sample)
        if episode is not None:
            if episode_id != episode["id"] or episode_id in manifests:
                raise ValueError("DCC requires one trace per production episode")
            manifests[episode_id] = episode
            carriers[episode_id] = sample
    if by_episode.keys() != manifests.keys():
        raise ValueError("DCC rollout batch is missing a production trace")

    groups = defaultdict(dict)
    for episode in chain(observed_episodes, manifests.values()):
        if bool(episode.get("posterior_reference")) != reference_phase:
            raise ValueError("DCC reference and weak samples must enter through their respective collection phases")
        record = episode.get("record_id", episode["id"])
        existing = groups[episode["context"]].setdefault(record, episode)
        if existing != episode:
            raise ValueError(f"Conflicting observations for DCC episode {record}")

    metrics = {"dcc/contexts": len(groups), "dcc/posterior_contexts": 0, "dcc/actions": 0,
               "dcc/scored_actions": 0, "dcc/compared_actions": 0, "dcc/replayed_contexts": 0}
    credit_training_samples = not config.rollout_only
    updates = {}
    for context, episodes in groups.items():
        saved = contexts.get(context)
        if not reference_phase and not _has_reference_graph(saved):
            raise ValueError(f"DCC weak rollout has an uninitialized graph context for task {context[1]!r}")
        previous = ReplayHistory.from_checkpoint(saved["history"]) if saved is not None else None
        prior_policies = {episode["id"]: episode["policy"] for episode in previous.episodes} if previous else {}
        records = [
            {**episode, "id": record, "production_episode_id": episode["id"],
             "policy": prior_policies.get(record, f"{episode['policy']}@{_SAMPLING_SESSION}:rollout:{rollout_id}")}
            for record, episode in episodes.items()
        ]
        if saved is not None and saved["graph"].get("score") is not False:
            # Old partitions may have isolated states whose potential was unavailable.
            records = chain(previous.episodes, records)
            previous = None
        history, rollouts, repartition = extend_replay(
            previous, records, success_threshold=config.dcc_success_threshold, reference_only=True,
        )
        checks = history.checks
        prior_graph = saved["graph"] if saved is not None and not repartition else None
        if config.dcc_merge == "distance":
            graph = build_distance_graph(rollouts, checks, alpha=config.dcc_distance_alpha,
                                         threshold=config.dcc_distance_threshold, score=False, previous=prior_graph)
        else:
            graph = build_exact_graph(rollouts, checks, score=False, previous=prior_graph)
        graph["checks"] = [asdict(check) for check in checks]
        graph["empty_check_reason"] = history.empty_reason
        updates[context] = {"history": history.to_checkpoint(), "graph": graph}

        by_decision = defaultdict(dict)
        current_edges = [edge for edge in graph["edges"] if edge["episode_id"] in episodes]
        if credit_training_samples:
            # Training consumes terminal-only credit outside the empirical graph.
            advantages = terminal_advantages(graph["trajectories"])
            for edge in current_edges:
                by_decision[edge["episode_id"]][edge["decision_id"]] = {
                    "reward": None, "advantage": advantages.get(edge["rollout"], 0.0),
                }
        carrier = None
        for record, episode in episodes.items():
            episode_id = episode["id"]
            if episode_id in manifests and manifests[episode_id].get("record_id", episode_id) == record:
                if carrier is None:
                    carrier = carriers[episode_id]
                if credit_training_samples and episode["terminal_score"] is not None:
                    _credit_episode(by_episode[episode_id], episode, by_decision[record])
        if carrier is not None:
            carrier.metadata["dcc_graph"] = graph
        metrics["dcc/posterior_contexts"] += int(graph["posterior_checks_available"])
        metrics["dcc/actions"] += len(current_edges)
        metrics["dcc/scored_actions"] += sum(edge["reward"] is not None for edge in current_edges)
        metrics["dcc/compared_actions"] += sum(edge["comparison_group"] is not None for edge in current_edges)
        metrics["dcc/replayed_contexts"] += int(saved is not None and repartition)
    contexts.update(updates)
    metrics["dcc/graph_contexts"] = len(contexts)
    metrics["dcc/graph_episodes"] = sum(len(entry["history"]["episodes"]) for entry in contexts.values())
    metrics["dcc/graph_actions"] = sum(len(entry["graph"]["edges"]) for entry in contexts.values())
    return metrics


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    from slime.rollout.sglang_rollout import generate_rollout as base_generate

    from .generate import _load_training_config

    if evaluation:
        return base_generate(args, rollout_id, data_source, evaluation=True)
    config = _load_training_config()
    # Slime saves and restores data-source metadata with the dataset cursor.
    contexts = data_source.metadata.setdefault(_STATE_KEY, {})
    reference_metrics = _initialize_reference_graphs(args, config, data_source, contexts, rollout_id)
    observed = []

    def observe_samples(samples):
        for sample in _leaves(samples):
            if (episode := (sample.metadata or {}).get("dcc_episode")) is not None:
                observed.append(episode)

    result = base_generate(args, rollout_id, data_source, observe_samples=observe_samples)
    metrics = assign_batch(config, result.samples, rollout_id=rollout_id, contexts=contexts, observed_episodes=observed)
    metrics.update(reference_metrics)
    if config.ole_enabled:
        from .ole import select_prompt_groups

        state = data_source.metadata.setdefault("stackplanner_ole", {})
        metrics.update(select_prompt_groups(args, config, result.samples, state, rollout_id=rollout_id))
    result.metrics = {**(result.metrics or {}), **metrics}
    return result


def process_rewards(args, samples):
    """Keep terminal reward for metrics and verify metadata after sample transforms."""
    rewards = []
    for sample in samples:
        _central_loss_sample(sample)
        rewards.append(sample.get_reward_value(args))
        if (sample.metadata or {}).get("infrastructure_failure"):
            sample.train_metadata = {
                **(sample.train_metadata or {}),
                "decision_id": [None] * sample.response_length,
                "dcc_process_reward": [None] * sample.response_length,
                "dcc_advantage": [0.0] * sample.response_length,
            }
            continue
        decisions = _input_segments(sample)
        metadata = sample.train_metadata or {}
        if any(not isinstance(values, list) or len(values) != len(decisions)
               for values in (metadata.get("dcc_process_reward"), metadata.get("dcc_advantage"))):
            raise ValueError("DCC training requires decision-aligned rewards and advantages from its rollout batch")
        source_mask = metadata.get("original_actor_loss_mask", sample.loss_mask)
        if (not isinstance(source_mask, list) or len(source_mask) != len(decisions)
                or any(enabled and not source for enabled, source in zip(sample.loss_mask, source_mask, strict=True))
                or _alignment(sample, decisions, source_mask) != metadata.get("dcc_alignment")):
            raise ValueError("DCC sample transform changed sampled tokens, decision IDs, behavior logprobs or mask eligibility")
    return rewards, rewards


def token_advantages(args, batch):
    """Slice the one DCC advantage per sampled token exactly like behavior logprob."""
    import torch
    from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

    if not args.use_rollout_logprobs:
        raise ValueError("DCC policy loss requires sampled behavior logprobs")
    advantages = []
    for metadata, total, length, mask, logprob in zip(
        batch["metadata"], batch["total_lengths"], batch["response_lengths"], batch["loss_masks"],
        batch["rollout_log_probs"], strict=True,
    ):
        values = torch.as_tensor(metadata["dcc_advantage"], dtype=torch.float32, device=logprob.device)
        if len(values) != length or mask.numel() != length:
            raise ValueError("DCC advantages must align with the full response and loss mask")
        full = values.masked_fill(mask == 0, 0.0)
        local = slice_log_prob_with_cp(full, total, length)
        if local.shape != logprob.shape:
            raise ValueError("DCC advantages and behavior logprobs are not aligned on this context-parallel rank")
        advantages.append(local)
    batch["advantages"] = advantages
    batch["returns"] = advantages


@lru_cache(maxsize=1)
def _fixed_budget():
    from .generate import _load_training_config

    config = _load_training_config()
    return config.dcc_loss_token_budget or config.max_iterations * config.max_response_tokens


def fixed_budget_pg_reducer(total_lengths, response_lengths, loss_masks, calculate_per_token_loss):
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    if calculate_per_token_loss:
        raise ValueError("DCC policy loss uses a fixed response-token denominator per rollout")
    budget = _fixed_budget()
    sum_tokens = get_sum_of_sample_mean(total_lengths, response_lengths, loss_masks, calculate_per_token_loss=True)
    return lambda token_losses: sum_tokens(token_losses) / budget
