import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from mixing import CoverageSampler


def rows():
    return [
        {
            "_training_dataset": name,
            "_training_config": name + ".json",
            "_training_stratum": str(index % 3),
            "metadata": {"benchmark_task": {"id": name + str(index)}},
        }
        for name in ["nba", "finre"]
        for index in range(12)
    ]


def test_complete_dataset_epochs_without_replacement_and_no_clause():
    data = rows()
    sampler = CoverageSampler(data, 42)
    selected = []
    for step in range(3):
        batch = sampler.sample(step)
        assert len(batch) == len(set(batch)) == 8
        assert Counter(data[i]["_training_dataset"] for i in batch) == {
            "nba": 4,
            "finre": 4,
        }
        selected.extend(batch)
    assert len(set(selected)) == len(data)
    assert sampler.statistics()["nba"]["question_epochs"] == 1


def test_checkpoint_resumes_exactly_and_prefetch_does_not_mutate_saved_state():
    data = rows()
    sampler = CoverageSampler(data, 42)
    sampler.sample(0)
    consumed = sampler.state_dict()
    expected = sampler.sample(1)
    assert consumed != sampler.state_dict()
    restored = CoverageSampler(data, 42, json.loads(json.dumps(consumed)))
    assert restored.sample(1) == expected
    assert restored.state_dict() == sampler.state_dict()


def test_epoch_boundaries_never_duplicate_a_question_within_the_same_batch():
    data = rows()[:5] + rows()[12:17]
    sampler = CoverageSampler(data, 15)
    for step in range(20):
        batch = sampler.sample(step)
        assert len(batch) == len(set(batch)) == 8


def test_changed_inventory_and_corrupt_queues_are_rejected():
    data = rows()
    sampler = CoverageSampler(data, 42)
    sampler.sample(0)
    state = sampler.state_dict()
    with pytest.raises(ValueError, match="inventory"):
        CoverageSampler(data[:-1], 42, state)
    state["pending"]["nba"] = [12]
    with pytest.raises(ValueError, match="foreign"):
        CoverageSampler(data, 42, state)


def test_changed_public_input_is_rejected_on_resume():
    data = rows()
    state = CoverageSampler(data, 42).state_dict()
    data[0]["prompt"] = "different public evidence"
    with pytest.raises(ValueError, match="inventory"):
        CoverageSampler(data, 42, state)


def test_changed_reward_configuration_is_rejected_on_resume(tmp_path):
    config = tmp_path / "train.json"
    config.write_text('{"reward_function":"native"}')
    data = rows()
    for row in data:
        row["_training_config"] = str(config)
    state = CoverageSampler(data, 42).state_dict()
    config.write_text('{"reward_function":"shaped"}')
    with pytest.raises(ValueError, match="inventory"):
        CoverageSampler(data, 42, state)


def test_proportional_strata_are_spread_across_the_complete_epoch():
    data = [{"_training_dataset": name, "_training_config": name + ".json",
             "_training_stratum": "minority" if index < 12 else "majority",
             "metadata": {"benchmark_task": {"id": name + str(index)}}}
            for name in ["nba", "finre"] for index in range(48)]
    for seed in range(10):
        sampler = CoverageSampler(data, seed)
        for quarter in range(4):
            selected = [index for step in range(3) for index in sampler.sample(quarter * 3 + step)]
            for name in ["nba", "finre"]:
                assert Counter(data[index]["_training_stratum"] for index in selected
                               if data[index]["_training_dataset"] == name) == {"minority": 3, "majority": 9}


def test_legacy_coverage_protocol_remains_explicit_and_cannot_silently_change():
    data = rows()
    legacy = CoverageSampler(data, 42, protocol="coverage-stratified-v1")
    legacy.sample(0)
    state = legacy.state_dict()
    assert state["version"] == 1
    assert CoverageSampler(data, 42, state, protocol="coverage-stratified-v1").sample(1) == legacy.sample(1)
    with pytest.raises(ValueError, match="inventory"):
        CoverageSampler(data, 42, state)
