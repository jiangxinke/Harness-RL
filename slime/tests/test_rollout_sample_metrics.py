from __future__ import annotations

from types import SimpleNamespace

from slime.rollout.sample_metrics import compute_actor_sample_metrics, compute_group_reward_metrics


def test_role_capability_and_infrastructure_counts_follow_actor_mask():
    samples = [
        SimpleNamespace(
            metadata={"role": "central"},
            train_metadata={
                "capability_labels": ["action_choice", "user_output", None]
            },
            loss_mask=[1, 0, 0],
            response_length=3,
            remove_sample=False,
        ),
        SimpleNamespace(
            metadata={
                "role": "researcher",
                "infrastructure_failure": {"kind": "timeout"},
            },
            train_metadata=None,
            loss_mask=[0, 0],
            response_length=2,
            remove_sample=True,
        ),
    ]

    assert compute_actor_sample_metrics(samples) == {
        "role_tokens/central": 1,
        "role_tokens/researcher": 0,
        "capability_tokens/action_choice": 1,
        "infrastructure_failure_count": 1,
        "removed_sample_count": 1,
    }


def test_metrics_exclude_removed_and_failed_segments_before_masking():
    def segment(*, removed=False, failed=False, mask=None):
        return SimpleNamespace(
            metadata={"infrastructure_failure": failed},
            train_metadata={"capability_labels": ["tool", "answer"]},
            loss_mask=mask,
            response_length=2,
            remove_sample=removed,
        )

    samples = [segment(), segment(removed=True), segment(failed=True), segment(mask=[0, 1])]
    assert compute_actor_sample_metrics(samples) == {
        "role_tokens/unknown": 3,
        "capability_tokens/tool": 1,
        "capability_tokens/answer": 2,
        "infrastructure_failure_count": 1,
        "removed_sample_count": 1,
    }
    assert samples[1].loss_mask is None


def test_constant_groups_ignore_filtered_segments_and_count_fanout_once():
    samples = [
        SimpleNamespace(group_index=0, rollout_id=0),
        SimpleNamespace(group_index=0, rollout_id=0),
        SimpleNamespace(group_index=0, rollout_id=1, remove_sample=True),
        SimpleNamespace(group_index=1, rollout_id=0, metadata={"infrastructure_failure": True}),
        SimpleNamespace(group_index=1, rollout_id=1, loss_mask=[0]),
        SimpleNamespace(group_index=2, rollout_id=0),
        SimpleNamespace(group_index=2, rollout_id=1),
    ]
    assert compute_group_reward_metrics(samples, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], 2) == {
        "reward_groups/total": 3,
        "reward_groups/eligible_episodes": 3,
        "reward_groups/empty": 1,
        "reward_groups/singleton": 1,
        "zero_std/count_1.0": 1,
        "reward_groups/effective": 1,
        "reward_groups/zero_variance_rate": 0.5,
        "episode_reward/mean": 2 / 3,
    }


def test_legacy_prompt_boundaries_are_set_before_filtering():
    samples = [SimpleNamespace(), SimpleNamespace(loss_mask=[]), SimpleNamespace(), SimpleNamespace()]
    metrics = compute_group_reward_metrics(samples, [0.0, 1.0, 0.8, 0.8], 2)
    assert metrics["reward_groups/total"] == 2
    assert metrics["reward_groups/singleton"] == 1
    assert metrics["zero_std/count_0.0"] == metrics["zero_std/count_0.8"] == 1


def test_custom_segment_rewards_are_never_silently_reduced_to_the_first_sibling():
    samples = [SimpleNamespace(group_index=0, rollout_id=0)] * 2
    metrics = compute_group_reward_metrics(samples, [1.0, 0.0], 2)
    assert not any(key.startswith("zero_std/") for key in metrics)
    assert metrics["reward_groups/ambiguous"] == 1
    assert "episode_reward/mean" not in metrics
    assert "reward_groups/zero_variance_rate" not in metrics


def test_episode_mean_does_not_weight_longer_trajectories_more():
    ids = [(0, 0)] * 3 + [(0, 1), (1, 0), (1, 1)]
    samples = [SimpleNamespace(group_index=g, rollout_id=r) for g, r in ids]
    metrics = compute_group_reward_metrics(samples, [1, 1, 1, 0, 0, 0], 2)
    assert metrics["reward_groups/eligible_episodes"] == 4
    assert metrics["episode_reward/mean"] == 0.25
    assert metrics["reward_groups/effective"] == 1
    assert metrics["reward_groups/zero_variance_rate"] == 0.5


def test_no_reward_signal_when_difference_rounds_away_in_grpo():
    metrics = compute_group_reward_metrics([SimpleNamespace(), SimpleNamespace()], [1.0, 1.0 - 1e-10], 2)
    assert metrics["reward_groups/effective"] == 0
    assert metrics["reward_groups/zero_variance_rate"] == 1.0


def test_empty_groups_cannot_supply_an_episode_mean_or_variance():
    metrics = compute_group_reward_metrics([SimpleNamespace(loss_mask=[0])], [0.0], 1)
    assert metrics["reward_groups/effective"] == 0
    assert "episode_reward/mean" not in metrics
    assert "reward_groups/zero_variance_rate" not in metrics
