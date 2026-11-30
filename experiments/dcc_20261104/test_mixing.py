import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from mixing import (
    dataset_configuration,
    dataset_metrics,
    sample_questions,
    scheduled_learning_rate,
)


def mixed_rows():
    return [
        {"_training_dataset": name, "_training_config": name + ".json"}
        for name in ["clause", "finre", "nba"]
        for _ in range(20)
    ]


def test_balancing_prevents_large_dataset_dominance_and_resumes_exactly():
    rows = mixed_rows()
    rng = random.Random(42)
    totals = Counter()
    for step in range(3):
        selected = sample_questions(rows, rng, step)
        assert len(selected) == len(set(selected)) == 8
        counts = Counter(rows[i]["_training_dataset"] for i in selected)
        assert sorted(counts.values()) == [2, 3, 3]
        totals.update(counts)
    assert set(totals.values()) == {8}
    state = json.loads(json.dumps(rng.getstate()))

    def restore(x):
        return tuple(restore(y) for y in x) if isinstance(x, list) else x

    resumed = random.Random()
    resumed.setstate(restore(state))
    assert sample_questions(rows, resumed, 3) == sample_questions(rows, rng, 3)


def test_mixed_and_untagged_rows_cannot_silently_mix():
    with pytest.raises(ValueError, match="declare a dataset"):
        sample_questions(mixed_rows() + [{}], random.Random(42), 0)


def test_worker_configuration_restores_after_failure(tmp_path, monkeypatch):
    path = tmp_path / "finre.json"
    path.write_text("{}")
    monkeypatch.setenv("SP_TRAINING_RESOLVED_CONFIG", "original.json")
    with (
        pytest.raises(RuntimeError),
        dataset_configuration({"_training_config": str(path)}),
    ):
        assert os.environ["SP_TRAINING_RESOLVED_CONFIG"] == str(path)
        raise RuntimeError("failed episode")
    assert os.environ["SP_TRAINING_RESOLVED_CONFIG"] == "original.json"


def test_dataset_metrics_do_not_hide_failed_dataset():
    rows = [
        {
            "dataset": ds,
            "reward": reward,
            "samples": [{"metadata": {"termination": term}}],
        }
        for ds, reward, term in [("nba", 1, "completed"), ("finre", 0, "unfinished")]
    ]
    out = dataset_metrics(rows)
    assert out["nba"]["reward_mean"] == 1
    assert out["finre"]["termination_counts"] == {"unfinished": 1}


def test_learning_rate_warms_up_and_decays_without_restarting():
    rates = [scheduled_learning_rate(3e-6, step, 150) for step in range(150)]
    assert rates[0] == pytest.approx(3e-6 / 5)
    assert rates[4] == pytest.approx(3e-6)
    assert rates[-1] == pytest.approx(3e-7)
    assert all(0 < x <= 3e-6 for x in rates)


def test_empty_arrays_and_unfinished_episodes_have_visible_denominators():
    rows = [{"dataset": "clause", "reward": reward, "samples": [{"metadata": {
        "termination": ending, "reward_components": components}}]}
        for reward, ending, components in [
            (0., "completed", {"empty_prediction": 1., "rouge_l": 0.}),
            (.5, "completed", {"empty_prediction": 0., "rouge_l": .8}),
            (0., "episode_deadline_exhausted", {"policy_completed": 0.})]]
    out = dataset_metrics(rows)["clause"]
    assert out["episodes"] == 3
    assert out["completion_rate"] == pytest.approx(2 / 3)
    assert out["empty_predictions"] == 1
    assert out["empty_prediction_rate"] == pytest.approx(1 / 3)
    assert out["reward_component_episodes"]["empty_prediction"] == 2
    assert out["reward_component_episodes"]["policy_completed"] == 1


def test_native_classification_accuracy_includes_policy_failures_in_denominator():
    batch = [
        {"dataset": "finre", "reward": reward, "samples": [{"metadata": {
            "termination": ending, "reward_components": components}}]}
        for reward, ending, components in [
            (1, "completed", {"accuracy": 1}),
            (.1, "completed", {"accuracy": 0}),
            (0, "recovery_exhausted", {"policy_completed": 0})]
    ]
    measured = dataset_metrics(batch)["finre"]
    assert measured["reward_components"]["accuracy"] == .5
    assert measured["native_accuracy_all_episodes"] == pytest.approx(1 / 3)
    assert measured["native_accuracy_observed_episodes"] == 2
