from __future__ import annotations

from types import SimpleNamespace

import pytest

from slime.utils.types import Sample
from slime_plugins.stackplanner.dcc_training import (
    _alignment,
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
        metadata={"role": role},
        train_metadata={"decision_id": [decision_id]},
    )


def _served(role, decision_id):
    return {
        "kind": "sampled_response",
        "role": role,
        "decision_id": decision_id,
        "prompt_ids": [101],
        "output_ids": [202],
        "output_log_probs": [-0.5],
    }


def test_dcc_credits_central_tokens_and_tolerates_masked_specialists():
    central = _sample("central-agent", "central-turn", loss_mask=1)
    specialist = _sample("researcher", "researcher-turn", loss_mask=0)
    episode = {
        "trace": [
            _served("central", "central-turn"),
            _served("researcher", "researcher-turn"),
        ]
    }

    _credit_episode(
        [central, specialist],
        episode,
        {"central-turn": {"reward": 0.25, "advantage": 0.75}},
    )
    process_rewards(SimpleNamespace(reward_key=None), [central, specialist])

    assert central.train_metadata["dcc_process_reward"] == [0.25]
    assert central.train_metadata["dcc_advantage"] == [0.75]
    assert specialist.loss_mask == [0]
    metadata = specialist.train_metadata or {}
    assert all(value is None for value in metadata.get("dcc_process_reward", ()))
    assert not any(metadata.get("dcc_advantage", ()))


@pytest.mark.parametrize("stage", ["credit", "reward"])
def test_dcc_rejects_specialist_tokens_selected_for_training(stage):
    specialist = _sample("researcher", "researcher-turn", loss_mask=1)
    with pytest.raises(ValueError, match="[Cc]entral"):
        if stage == "credit":
            _credit_episode(
                [specialist],
                {"trace": [_served("researcher", "researcher-turn")]},
                {"researcher-turn": {"reward": 0.25, "advantage": 0.75}},
            )
        else:
            specialist.train_metadata.update(
                dcc_process_reward=[0.25],
                dcc_advantage=[0.75],
                dcc_alignment=_alignment(
                    specialist, ["researcher-turn"], specialist.loss_mask
                ),
            )
            process_rewards(SimpleNamespace(reward_key=None), [specialist])
