"""Reward normalization helpers for rollouts that fan out into Samples.

The training backend permits one logical rollout (episode) to emit multiple
Samples.  Reward statistics must therefore operate on unique rollout ids and
only then broadcast the resulting advantage to the rollout's Samples; treating
every Sample as an observation biases GRPO toward episodes with more segments.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def excluded_from_actor_loss(sample: Any) -> bool:
    """Exclude failed segments even when a plugin only supplied failure metadata."""
    metadata = getattr(sample, "metadata", None)
    failed = isinstance(metadata, Mapping) and metadata.get("infrastructure_failure")
    return bool(getattr(sample, "remove_sample", False) or failed)


def _has_valid_actor_tokens(sample: Any) -> bool:
    if excluded_from_actor_loss(sample):
        return False
    loss_mask = getattr(sample, "loss_mask", None)
    if loss_mask is not None:
        return any(loss_mask)
    response_length = getattr(sample, "response_length", None)
    # Legacy/custom lightweight samples can omit the optional token fields.
    return response_length is None or response_length > 0


def actor_episode_groups(samples: list[Any], n_samples_per_prompt: int) -> Iterable[dict[object, list[int]]]:
    """Map each prompt to eligible episodes and their original segment positions.

    Build the group key before filtering to retain empty groups and legacy
    boundaries. Missing rollout IDs denote distinct single-segment episodes.
    """
    chunk_size = max(int(n_samples_per_prompt), 1)
    groups: dict[object, dict[object, list[int]]] = {}
    for position, sample in enumerate(samples):
        group_index = getattr(sample, "group_index", None)
        group_key = ("group", group_index) if group_index is not None else ("legacy", position // chunk_size)
        episodes = groups.setdefault(group_key, {})
        if _has_valid_actor_tokens(sample):
            rollout_id = getattr(sample, "rollout_id", None)
            key = ("rollout", rollout_id) if rollout_id is not None else ("sample", position)
            episodes.setdefault(key, []).append(position)
    return groups.values()


def post_process_rewards(args: Any, samples: list[Any]) -> tuple[list[float], list[float]]:
    """Default episode-aware reward hook shared by the trainer and plugins."""
    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    estimator = args.advantage_estimator
    if estimator in {"grpo", "gspo", "cispo", "reinforce_plus_plus_baseline"} and args.rewards_normalization:
        normalized = normalize_group_rewards_by_rollout(
            samples,
            raw_rewards,
            n_samples_per_prompt=args.n_samples_per_prompt,
            normalize_std=estimator != "reinforce_plus_plus_baseline" and args.grpo_std_normalization,
        )
        return raw_rewards, normalized
    return raw_rewards, raw_rewards


def normalize_group_rewards_by_rollout(
    samples: list[Any],
    raw_rewards: list[float],
    *,
    n_samples_per_prompt: int,
    normalize_std: bool,
) -> list[float]:
    """Normalize rewards per prompt while counting each rollout once.

    ``group_index`` identifies the prompt/GRPO group and ``rollout_id``
    identifies one sampled episode.  Multiple Samples with the same pair are
    trajectory segments (for example Central plus sub-agent trajectories), so
    they receive the same normalized reward and do not change group statistics.

    Removed segments, infrastructure failures and segments without actor loss
    tokens receive zero and cannot affect the eligible episodes' statistics.
    Eligibility is applied after group construction, preserving prompt and
    legacy chunk boundaries. Normal model failures remain reward observations.

    Legacy/custom inputs without these ids retain the ordinary fixed-size
    grouping behavior: each Sample is treated as a distinct rollout and groups
    are formed in chunks of ``n_samples_per_prompt``.
    """
    if len(samples) != len(raw_rewards):
        raise ValueError(f"samples/rewards length mismatch: {len(samples)} != {len(raw_rewards)}")
    if not samples:
        return []

    import torch

    normalized = [0.0] * len(samples)
    for rollout_positions in actor_episode_groups(samples, n_samples_per_prompt):
        if not rollout_positions:
            continue
        episode_rewards: list[float] = []
        for rollout_key, sibling_positions in rollout_positions.items():
            sibling_rewards = [float(raw_rewards[position]) for position in sibling_positions]
            if any(reward != sibling_rewards[0] for reward in sibling_rewards[1:]):
                raise ValueError(
                    f"Samples sharing {rollout_key!r} have inconsistent episode rewards: {sibling_rewards}"
                )
            episode_rewards.append(sibling_rewards[0])

        rewards = torch.tensor(episode_rewards, dtype=torch.float)
        # Center differences from one observation, rather than the potentially
        # rounded common offset. Otherwise identical FP32 rewards (e.g. eight
        # 0.8s) can acquire an artificial advantage after division by 1e-6.
        # Subtracting an anchor preserves genuine small reward differences.
        rewards = rewards - rewards[0]
        rewards = rewards - rewards.mean()
        # torch.std's unbiased estimate is undefined for a singleton group.
        # Its only centered advantage is exactly zero.
        if normalize_std and rewards.numel() > 1:
            rewards = rewards / (rewards.std() + 1e-6)

        for advantage, sibling_positions in zip(rewards.tolist(), rollout_positions.values(), strict=True):
            for position in sibling_positions:
                normalized[position] = advantage

    return normalized
