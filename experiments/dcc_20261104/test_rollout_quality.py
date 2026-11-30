"""A broken dataset must stop an update even if other datasets look healthy."""

import pytest

from experiments.dcc_20261104.mixing import rollout_quality_issues


def episode(index, *, dataset="clause", completed=True, empty=0, reward=None):
    metadata = {"termination": "completed" if completed else "recovery_exhausted"}
    if completed:
        metadata["reward_components"] = {"empty_prediction": empty}
    return {"index": index, "dataset": dataset, "reward": index % 2 if reward is None else reward,
            "samples": [{"metadata": metadata}]}


def test_one_failed_dataset_cannot_hide_behind_another_datasets_completion_rate():
    batch = [episode(i, completed=False) for i in range(8)]
    batch += [episode(i, dataset="nba") for i in range(56)]
    assert rollout_quality_issues(batch, {"minimum_completion_rate": .8}) == [
        "clause: completion_rate=0 violates minimum_completion_rate=0.8"]
    assert len(batch) == 64


def test_complete_native_batch_passes_without_changing_samples():
    batch = [episode(i) for i in range(64)]
    assert not rollout_quality_issues(batch, {"minimum_completion_rate": .95,
        "maximum_empty_prediction_rate": 0, "minimum_active_question_group_rate": .5})
    assert len(batch) == 64 and sum(row["reward"] for row in batch) == 32


def test_empty_answers_and_missing_diagnostics_do_not_look_like_healthy_delivery():
    batch = [episode(i, empty=int(i == 0)) for i in range(8)]
    assert "empty_prediction_rate=0.125" in rollout_quality_issues(batch, {"maximum_empty_prediction_rate": 0})[0]
    batch[0]["samples"][0]["metadata"]["reward_components"] = {}
    assert "lack empty-answer diagnostics" in rollout_quality_issues(batch, {"maximum_empty_prediction_rate": 0})[0]


def test_zero_variance_questions_stop_without_requesting_a_new_sample_batch():
    batch = [episode(i, reward=.2) for i in range(64)]
    assert "active_question_group_rate=0" in rollout_quality_issues(batch, {"minimum_active_question_group_rate": .5})[0]


@pytest.mark.parametrize("limits", [{"unknown_metric": .5}, {"minimum_completion_rate": float("nan")},
                                   {"minimum_completion_rate": True}, {"minimum_completion_rate": 1.1}])
def test_invalid_limits_are_rejected(limits):
    with pytest.raises(ValueError):
        rollout_quality_issues([episode(0)], limits)
