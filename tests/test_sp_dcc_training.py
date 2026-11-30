from __future__ import annotations

from types import SimpleNamespace

import pytest

from slime.utils.types import Sample
from slime_plugins.stackplanner.config import TrainingConfig
from slime_plugins.stackplanner.dcc_training import (
    _credit_episode,
    process_rewards,
)


def _sample(role, decision_id, *, loss_mask):
    return Sample(
        tokens=[101, 202],
        response_length=1,
        rollout_log_probs=[-0.5],
        loss_mask=[loss_mask],
        reward=1.0,
        metadata={"role": role, "model_version": "actor", "episode_id": "ep"},
        train_metadata={"decision_id": [decision_id]},
    )


def _served(role, decision_id):
    return {
        "kind": "sampled_response",
        "role": role,
        "policy_id": "actor", "policy_version": "v1", "trainable": True,
        "decision_id": decision_id,
        "prompt_ids": [101],
        "output_ids": [202],
        "output_log_probs": [-0.5],
    }


@pytest.mark.parametrize("role", ["central", "researcher"])
def test_dcc_credits_actual_sampled_tokens_for_each_role(role):
    sample = _sample(role, "call", loss_mask=1)
    episode = {"id": "ep", "trace": [_served(role, "call")]}
    credit = {"call": {"reward": 0.25, "advantage": 0.75, "behavior_policy_version": "v1"}}
    _credit_episode([sample], episode, credit, True, TrainingConfig())
    process_rewards(SimpleNamespace(reward_key=None), [sample])
    assert sample.train_metadata["dcc_process_reward"] == [0.25]
    assert sample.train_metadata["dcc_advantage"] == [0.75]
    assert sample.train_metadata["behavior_versions"] == ["v1"]


def test_dcc_rejects_credit_from_a_different_behavior_version():
    sample = _sample("coder", "call", loss_mask=1)
    credit = {"call": {"reward": 1, "advantage": 1, "behavior_policy_version": "v0"}}
    with pytest.raises(ValueError, match="Behavior version"):
        _credit_episode([sample], {"id": "ep", "trace": [_served("coder", "call")]}, credit, True, TrainingConfig())


def test_old_training_cache_requires_raw_rollouts():
    sample = _sample("central", "call", loss_mask=1)
    sample.train_metadata["dcc_schema"] = 10
    with pytest.raises(ValueError, match="raw rollout"):
        process_rewards(SimpleNamespace(reward_key=None), [sample])
