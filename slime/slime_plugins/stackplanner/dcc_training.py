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
from pathlib import Path
from typing import Any
from uuid import uuid4

from .dcc_archive import archive_paths, load_references
from .dcc_episode import DCCEpisode
from .dcc_graph import FOREST_SCHEMA, build_graph, terminal_advantages
from .dcc_replay import ReplayHistory, extend_replay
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


def _credit_settings(config):
    return (config.dcc_credit, config.dcc_merge, config.dcc_conclusion_weight, config.dcc_similarity_threshold, config.dcc_merge_model,
            config.dcc_success_threshold, tuple(sorted(config.dcc_train_roles or ())), config.role_overrides)


def _alignment(sample, decisions, mask):
    values = (sample.tokens, sample.rollout_log_probs, decisions, mask)
    encoded = json.dumps(values, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _credit_episode(samples, episode, credit_by_decision, eligible, config):
    served = {}
    for event in episode["trace"]:
        if event.get("kind") != "sampled_response" or event.get("trainable") is not True:
            continue
        decision = event["decision_id"]
        if decision in served:
            raise ValueError(f"Multiple sampled responses for decision {decision}")
        served[decision] = event
    seen = set()
    for sample in samples:
        decisions = _input_segments(sample)
        metadata = sample.metadata or {}
        policy = metadata.get("model_version")
        role = metadata.get("role")
        if metadata.get("episode_id") != episode["id"]:
            raise ValueError("DCC sample and episode identity differ")
        credits = [None] * sample.response_length
        versions, checkpoints = set(), set()
        start = len(sample.tokens) - sample.response_length
        for decision, indices in groupby(range(len(decisions)), key=decisions.__getitem__):
            positions = list(indices)
            if not any(sample.loss_mask[i] for i in positions):
                continue
            event = served.get(decision)
            if (event is None or decision in seen or event.get("role") != role or event.get("policy_id") != policy
                or event["prompt_ids"] != sample.tokens[:start + positions[0]]
                or event["output_ids"] != [sample.tokens[start+i] for i in positions]
                or event["output_log_probs"] != [sample.rollout_log_probs[i] for i in positions]):
                raise ValueError(f"DCC token lineage mismatch at {decision}")
            seen.add(decision)
            version = event.get("policy_version")
            versions.add(version)
            checkpoints.add(event.get("policy_checkpoint"))
            for i in positions:
                if eligible and version is not None:
                    credit = credit_by_decision[decision]
                    if credit["behavior_policy_version"] != version:
                        raise ValueError(f"Behavior version differs for sampled decision {decision}")
                    credits[i] = credit
                else:
                    sample.loss_mask[i] = 0
        sample.train_metadata = {
            **(sample.train_metadata or {}), "dcc_schema": FOREST_SCHEMA, "dcc_episode_id": episode["id"], "behavior_policy": policy,
            "dcc_settings": _credit_settings(config),
            "behavior_checkpoints": sorted(c for c in checkpoints if c),
            "behavior_versions": sorted(v for v in versions if v is not None), "decision_id": decisions,
            "dcc_process_reward": [credit["reward"] if credit is not None else None for credit in credits],
            "dcc_advantage": [credit["advantage"] if credit is not None else 0.0 for credit in credits],
            "dcc_alignment": _alignment(sample, decisions, sample.loss_mask),
        }
    if any(event["output_ids"] and decision not in seen for decision, event in served.items()):
        raise ValueError("Slime lost a sampled DCC response while splitting trajectories")


def _team_policy(episode, rollout_id, config, cohort_versions):
    versions = defaultdict(set)
    for event in episode["trace"]:
        if event["kind"] == "sampled_response" and event.get("output_ids"):
            versions[event.get("policy_id")].add(event.get("policy_version"))
    configured = {spec["id"]: spec["version"] for spec in config.dcc_role_policies.values()}
    for policy, expected in configured.items():
        versions[policy].add(expected)
    for policy, observed in cohort_versions.items():
        if policy not in versions:
            versions[policy].update(observed)
    valid = bool(versions) and all(key and len(values) == 1 and None not in values for key, values in versions.items())
    fingerprint = json.dumps([episode.get("team_config"), sorted((k, next(iter(v))) for k, v in versions.items())]
                             if valid else [episode["id"]], sort_keys=True)
    policy = hashlib.sha256(fingerprint.encode()).hexdigest()
    return f"{policy}@{_SAMPLING_SESSION}:rollout:{rollout_id}", valid


def route_training_samples(args, samples):
    from .generate import _load_function, _load_training_config

    config = _load_training_config()
    target = config.dcc_actor_policy or str(args.hf_checkpoint)
    selected = []
    for sample in samples:
        meta = sample.train_metadata or {}
        if (sample.metadata or {}).get("infrastructure_failure"):
            continue
        if meta.get("dcc_schema") != FOREST_SCHEMA:
            raise ValueError("Rebuild DCC sample credit from raw traces before using a legacy rollout cache")
        if meta.get("dcc_settings") != _credit_settings(config):
            raise ValueError("DCC replay requires the same advantage and merge settings as collection")
        if meta["behavior_policy"] != target or not any(sample.loss_mask):
            continue
        if config.dcc_actor_version and meta["behavior_versions"] != [config.dcc_actor_version]:
            continue
        root = Path(__file__).resolve().parents[3]
        checkpoints = [(root / Path(path).expanduser()).resolve() for path in meta["behavior_checkpoints"]]
        if checkpoints != [Path(args.hf_checkpoint).expanduser().resolve()]:
            raise ValueError(f"Behavior policy {target} was served from a different base checkpoint")
        selected.append(sample)
    if len({v for sample in selected for v in sample.train_metadata["behavior_versions"]}) > 1:
        raise ValueError("Select one sampled behavior version for each DCC optimizer update")
    if not selected:
        raise ValueError(f"No trainable DCC tokens for policy {target} and the selected behavior version")
    if config.capability_decoupling and not config.capability_probe_bootstrap:
        return _load_function(config.capability_loss_function)(args, selected)
    return selected


def _has_reference_graph(entry):
    if entry is None:
        return False
    history = entry["history"]
    return history.get("reference_only", False) and (entry.get("references_frozen") or any(
        episode.get("posterior_reference") is True for episode in history["episodes"]
    ))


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
    inputs = archive_paths(config.dcc_strong_traces)
    examples = {}
    archive_examples = {}
    for sample in dataset.samples:
        prompt = _prompt_text(sample, training_prefix=config.training_prompt_prefix)
        episode = DCCEpisode(config, sample, prompt, "reference-context")
        context = episode.context
        saved = contexts.get(context)
        if _has_reference_graph(saved):
            if ("reference_inputs" in saved and inputs and tuple(saved["reference_inputs"]) != inputs
                or tuple(sorted(config.dcc_strong_episode_ids)) != tuple(saved.get("reference_episode_ids", ()))):
                raise ValueError("Configured reference selection differs from the frozen DCC selection")
            if inputs and any(tuple(ref.get("reference_inputs", ())) != inputs for ref in saved["history"]["episodes"]
                              if ref.get("posterior_reference")):
                raise ValueError(f"Configured strong trace sources differ from the frozen graph for {context[1]!r}")
            if saved["history"]["success_threshold"] != config.dcc_success_threshold:
                raise ValueError(f"DCC task {context[1]!r} requires its checkpointed success threshold")
        elif inputs:
            archive_examples.setdefault(context, episode)
        else:
            examples.setdefault(context, sample)
    metrics = {}
    references = []
    if archive_examples:
        references = load_references(inputs, archive_examples, config.dcc_strong_episode_ids)
    elif examples and config.dcc_strong_model:
        if config.dcc_strong_api_key_env and not os.environ.get(config.dcc_strong_api_key_env):
            raise RuntimeError(f"DCC strong endpoint credential {config.dcc_strong_api_key_env} is missing")
        references = run(_sample_references(args, config, examples))
    if archive_examples or examples:
        assign_batch(config, [], rollout_id=rollout_id, contexts=contexts,
                     observed_episodes=references, reference_phase=True, reference_contexts=(*examples, *archive_examples))
        metrics = {
            "dcc/reference_contexts": len(examples) + len(archive_examples),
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
    observed_episodes: Iterable[dict] = (), reference_phase: bool = False, reference_contexts=(),
) -> dict[str, int | float]:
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

    if any(entry["graph"].get("schema") != FOREST_SCHEMA for entry in contexts.values()):
        raise ValueError("Recompute DCC graphs and rewards from raw rollout traces")
    groups = defaultdict(dict, {key: {} for key in reference_contexts})
    for episode in chain(observed_episodes, manifests.values()):
        if bool(episode.get("posterior_reference")) != reference_phase:
            raise ValueError("DCC reference and weak samples must enter through their respective collection phases")
        record = episode.get("record_id", episode["id"])
        existing = groups[episode["context"]].setdefault(record, episode)
        if existing != episode:
            raise ValueError(f"Conflicting observations for DCC episode {record}")

    metrics = {"dcc/contexts": len(groups), "dcc/posterior_contexts": 0, "dcc/actions": 0,
               "dcc/weak_decisions": 0, "dcc/weak_delayed_decisions": 0, "dcc/weak_delay_blocked_decisions": 0,
               "dcc/scored_actions": 0, "dcc/compared_actions": 0, "dcc/replayed_contexts": 0}
    role_counts = defaultdict(lambda: [0, 0, 0])
    credit_training_samples = bool(samples)
    score_graph = config.dcc_credit != "terminal"
    updates = {}
    for context, episodes in groups.items():
        saved = contexts.get(context)
        if not reference_phase and not _has_reference_graph(saved):
            raise ValueError(f"DCC weak rollout has an uninitialized graph context for task {context[1]!r}")
        previous = ReplayHistory.from_checkpoint(saved["history"]) if saved is not None else None
        prior_policies = {episode["id"]: episode["policy"] for episode in previous.episodes} if previous else {}
        cohort_versions = defaultdict(set)
        for episode in episodes.values():
            for event in episode["trace"]:
                if event.get("kind") == "sampled_response" and event.get("output_ids"):
                    cohort_versions[event.get("policy_id")].add(event.get("policy_version"))
        records, eligible = [], {}
        for record, episode in episodes.items():
            if reference_phase:
                policy, valid = episode["policy"], False
            else:
                policy, valid = _team_policy(episode, rollout_id, config, cohort_versions)
            eligible[record] = valid
            records.append({**episode, "id": record, "production_episode_id": episode["id"],
                            "model": episode.get("model", episode["policy"]),
                            "policy": prior_policies.get(record, policy), "policy_complete": valid})
        if saved is not None and (saved["graph"].get("score") is not score_graph
                                  or saved["graph"].get("schema") != FOREST_SCHEMA):
            raise ValueError("Recompute DCC graph and rewards from raw rollout traces")
        history, rollouts, repartition = extend_replay(
            previous, records, success_threshold=config.dcc_success_threshold, reference_only=True,
        )
        checks = history.checks
        prior_graph = saved["graph"] if saved is not None and not repartition else None
        graph = build_graph(rollouts, checks, merge=config.dcc_merge, threshold=config.dcc_similarity_threshold,
                            conclusion_weight=config.dcc_conclusion_weight, model=config.dcc_merge_model,
                            score=score_graph, previous=prior_graph)
        graph["checks"] = [asdict(check) for check in checks]
        graph["empty_check_reason"] = history.empty_reason
        updates[context] = {"history": history.to_checkpoint(), "graph": graph, "references_frozen": True,
                            "reference_inputs": archive_paths(config.dcc_strong_traces) or (saved or {}).get("reference_inputs", ()),
                            "reference_episode_ids": tuple(sorted(config.dcc_strong_episode_ids))}

        by_decision = defaultdict(dict)
        current_edges = [edge for edge in graph["edges"] if edge["episode_id"] in episodes]
        if credit_training_samples and not reference_phase:
            terminal = terminal_advantages(graph["trajectories"]) if not score_graph else {}
            for edge in current_edges:
                if config.dcc_credit == "local":
                    reward, advantage = edge["reward"], edge["advantage"]
                elif config.dcc_credit == "conserved":
                    # Only fully scored trajectories participate in this control.
                    reward = edge["conserved_reward"]
                    advantage = edge["conserved_return"] if reward is not None else edge["trajectory_advantage"]
                else:
                    reward, advantage = None, terminal[edge["rollout"]]
                by_decision[edge["episode_id"]][edge["decision_id"]] = {"reward": reward, "advantage": advantage,
                                                                       "behavior_policy_version": edge["behavior_policy_version"]}
        carrier = None
        for record, episode in episodes.items():
            episode_id = episode["id"]
            if episode_id in manifests and manifests[episode_id].get("record_id", episode_id) == record:
                if carrier is None:
                    carrier = carriers[episode_id]
                if credit_training_samples and episode["terminal_score"] is not None:
                    _credit_episode(by_episode[episode_id], episode, by_decision[record], eligible[record], config)
        if carrier is not None:
            carrier.metadata["dcc_graph"] = graph
        metrics["dcc/posterior_contexts"] += int(graph["posterior_checks_available"])
        metrics["dcc/actions"] += len(current_edges)
        if not reference_phase:
            for edge in current_edges:
                counts = role_counts[edge["actor_lane"] or "unknown"]
                counts[0] += 1
                counts[1] += int(edge.get("process_reward") is not None)
                counts[2] += int(edge["comparison_group"] is not None)
            metrics["dcc/weak_decisions"] += len(current_edges)
            metrics["dcc/weak_delayed_decisions"] += sum(bool(edge.get("delayed_receipts")) for edge in current_edges)
            metrics["dcc/weak_delay_blocked_decisions"] += sum(bool(edge["delayed_receipts"] and edge["reward_missing"]) for edge in current_edges)
        metrics["dcc/scored_actions"] += sum(edge["reward"] is not None for edge in current_edges)
        metrics["dcc/compared_actions"] += sum(edge["comparison_group"] is not None for edge in current_edges)
        metrics["dcc/replayed_contexts"] += int(saved is not None and repartition)
    for role, (total, scored, compared) in role_counts.items():
        metrics[f"dcc/{role}/reward_coverage"] = scored / total
        metrics[f"dcc/{role}/comparison_coverage"] = compared / total
    contexts.update(updates)
    if metrics["dcc/weak_decisions"]:
        metrics["dcc/weak_delay_blocked_fraction"] = metrics["dcc/weak_delay_blocked_decisions"] / metrics["dcc/weak_decisions"]
    metrics["dcc/graph_contexts"] = len(contexts)
    metrics["dcc/graph_episodes"] = sum(len(entry["history"]["episodes"]) for entry in contexts.values())
    for entry in contexts.values():
        for key, count in entry["graph"]["statistics"].items():
            if key != "intermediate_node_share":
                name = "dcc/graph_" + ("actions" if key == "action_edges" else key)
                metrics[name] = metrics.get(name, 0) + count
    denominator = metrics.get("dcc/graph_intermediate_nodes", 0)
    if denominator:
        metrics["dcc/graph_intermediate_node_share"] = metrics["dcc/graph_intermediate_shared_nodes"] / denominator
    return metrics


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    from slime.rollout.sglang_rollout import generate_rollout as base_generate

    from .generate import _load_training_config

    if evaluation:
        return base_generate(args, rollout_id, data_source, evaluation=True)
    config = _load_training_config()
    # Slime saves and restores data-source metadata with the dataset cursor.
    contexts = data_source.metadata.setdefault(_STATE_KEY, {})
    if any(entry["graph"].get("schema") != FOREST_SCHEMA for entry in contexts.values()):
        raise ValueError("Recompute DCC graph and rewards from raw rollout traces")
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
        rewards.append(sample.get_reward_value(args))
        if (sample.metadata or {}).get("infrastructure_failure"):
            sample.train_metadata = {
                **(sample.train_metadata or {}),
                "decision_id": [None] * sample.response_length,
                "dcc_process_reward": [None] * sample.response_length,
                "dcc_advantage": [0.0] * sample.response_length,
            }
            continue
        metadata = sample.train_metadata or {}
        if metadata.get("dcc_schema") != FOREST_SCHEMA:
            raise ValueError("Recompute DCC token advantages from raw rollout traces")
        decisions = _input_segments(sample)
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
        if metadata.get("dcc_schema") != FOREST_SCHEMA and mask.any():
            raise ValueError("Recompute DCC training metadata from raw rollout traces")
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
