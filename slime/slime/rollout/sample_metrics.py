"""Actor-token diagnostics for any rollout using optional role and capability labels."""

import math
from array import array
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from .reward_normalization import actor_episode_groups


def compute_actor_sample_metrics(samples: list[Any]) -> dict[str, int]:
    """Count eligible tokens before the trainer applies removal masks."""
    counts: Counter[str] = Counter(infrastructure_failure_count=0, removed_sample_count=0)
    for sample in samples:
        metadata = sample.metadata if isinstance(sample.metadata, Mapping) else {}
        role_key = f"role_tokens/{metadata.get('role') or 'unknown'}"
        failed = bool(metadata.get("infrastructure_failure"))
        removed = bool(sample.remove_sample)
        counts["infrastructure_failure_count"] += failed
        counts["removed_sample_count"] += removed
        if failed or removed:
            counts[role_key] += 0
            continue

        mask = sample.loss_mask
        counts[role_key] += sample.response_length if mask is None else sum(map(bool, mask))
        training = sample.train_metadata
        labels = training.get("capability_labels") if isinstance(training, dict) else None
        if isinstance(labels, list) and len(labels) == sample.response_length:
            for index, label in enumerate(labels):
                if label and (mask is None or mask[index]):
                    counts[f"capability_tokens/{label}"] += 1
    return dict(counts)


def compute_group_reward_metrics(
    samples: list[Any],
    rewards: list[float],
    n_samples_per_prompt: int,
    *,
    episode_groups: Iterable[dict[object, list[int]]] | None = None,
) -> dict[str, int | float]:
    """Measure reward signal over actor-eligible episodes unless supplied.

    Singletons have zero variance. Empty groups and ambiguous segment
    rewards cannot establish a variance and stay out of the rate. Evaluation
    supplies outcome groups that retain failures and episodes without tokens.
    """
    if len(samples) != len(rewards):
        raise ValueError("Group metrics require one reward per sample")

    counts: Counter[str] = Counter({"reward_groups/effective": 0})
    episode_sum = 0.0
    measured_groups = 0
    groups = actor_episode_groups(samples, n_samples_per_prompt) if episode_groups is None else episode_groups
    for episodes in groups:
        counts["reward_groups/total"] += 1
        counts["reward_groups/eligible_episodes"] += len(episodes)
        counts["reward_groups/empty"] += not episodes
        counts["reward_groups/singleton"] += len(episodes) == 1
        if not episodes:
            continue
        scores = []
        for positions in episodes.values():
            value = float(rewards[positions[0]])
            if not math.isfinite(value) or any(float(rewards[i]) != value for i in positions[1:]):
                counts["reward_groups/ambiguous"] += 1
                break
            scores.append(value)
        else:
            measured_groups += 1
            episode_sum += sum(scores)
            # GRPO subtracts a baseline after conversion to float32. A difference
            # that disappears at that precision cannot produce an advantage.
            if len(set(array("f", scores))) > 1:
                counts["reward_groups/effective"] += 1
            else:
                counts[f"zero_std/count_{round(scores[0], 1)}"] += 1

    metrics: dict[str, int | float] = dict(counts)
    if measured_groups:
        metrics["reward_groups/zero_variance_rate"] = (
            measured_groups - counts["reward_groups/effective"]
        ) / measured_groups
        if not counts["reward_groups/ambiguous"]:
            metrics["episode_reward/mean"] = episode_sum / counts["reward_groups/eligible_episodes"]
    return metrics


def eval_episode_groups(samples: list[Any], n_samples_per_prompt: int) -> Iterable[dict[object, list[int]]]:
    """Group evaluation outcomes without filtering failures or actor masks.

    As in the training identity contract, a shared group/rollout pair denotes
    segments of one episode. Missing rollout IDs denote separate observations.
    Legacy groups use episode order, so fanout cannot move prompt boundaries.
    """
    chunk_size = max(int(n_samples_per_prompt), 1)
    groups: dict[object, dict[object, list[int]]] = {}
    legacy_groups: dict[object, object] = {}
    for position, sample in enumerate(samples):
        rollout_id = getattr(sample, "rollout_id", None)
        episode_key = ("rollout", rollout_id) if rollout_id is not None else ("sample", position)
        group_index = getattr(sample, "group_index", None)
        if group_index is not None:
            group_key = ("group", group_index)
        else:
            if episode_key not in legacy_groups:
                legacy_groups[episode_key] = ("legacy", len(legacy_groups) // chunk_size)
            group_key = legacy_groups[episode_key]
        groups.setdefault(group_key, {}).setdefault(episode_key, []).append(position)
    return groups.values()


def project_eval_rewards(samples: list[Any], rewards: list[float], n_samples_per_prompt: int):
    """Preserve selected eval scores, accepting one per segment or episode."""
    groups = list(eval_episode_groups(samples, n_samples_per_prompt))
    positions = sorted((p for group in groups for p in group.values()), key=lambda p: p[0])
    if len(rewards) == len(samples):
        sample_rewards = list(rewards)
        episode_rewards = []
        for siblings in positions:
            value = sample_rewards[siblings[0]]
            if any(float(sample_rewards[i]) != float(value) for i in siblings[1:]):
                raise ValueError("Samples sharing an evaluation episode have inconsistent episode rewards")
            episode_rewards.append(value)
    elif len(rewards) == len(positions):
        episode_rewards = list(rewards)
        sample_rewards = [None] * len(samples)
        for value, siblings in zip(episode_rewards, positions, strict=True):
            for position in siblings:
                sample_rewards[position] = value
    else:
        raise ValueError("Evaluation requires one selected reward per segment or episode")
    return episode_rewards, sample_rewards, groups, positions
