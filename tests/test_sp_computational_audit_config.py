"""Computational public auditing is an explicit benchmark-only configuration."""

import pytest
from slime_plugins.stackplanner.config import TrainingConfig


def test_default_does_not_choose_a_computational_auditor():
    config = TrainingConfig.from_mapping({"run_id": "default"})
    assert config.public_file_auditor is None


def test_benchmark_computational_auditor_round_trip():
    config = TrainingConfig.from_mapping({"run_id": "compute", "experiment": "BENCHMARK", "public_file_auditor": "coder", "custom_generate_function": "slime_plugins.stackplanner.benchmark_training.generate"})
    assert config.public_file_auditor == "coder"
    assert TrainingConfig.from_mapping(config.as_dict()).public_file_auditor == "coder"


@pytest.mark.parametrize("value", ["researcher", "reporter", "", True, "CODER"])
def test_unknown_computational_auditor_fails_before_model_work(value):
    with pytest.raises(ValueError, match="public_file_auditor"):
        TrainingConfig.from_mapping({"run_id": "invalid", "experiment": "BENCHMARK", "public_file_auditor": value})


def test_computational_auditor_requires_benchmark_experiment():
    with pytest.raises(ValueError, match="BENCHMARK"):
        TrainingConfig.from_mapping({"run_id": "invalid", "public_file_auditor": "coder"})
