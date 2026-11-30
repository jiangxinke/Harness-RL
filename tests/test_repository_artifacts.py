"""Keep experiment source pushable while excluding generated artifacts."""

import pytest

from scripts.check_repository_artifacts import allowed_experiment_file


@pytest.mark.parametrize("name", ["train.py", "test_training.py", "launch.sh", "README.md",
                                  "results.csv", "results.json", "workflow.txt", "plan.json"])
def test_experiment_sources_and_reviewed_summaries_are_allowed(name):
    assert allowed_experiment_file("experiments/run/" + name)


@pytest.mark.parametrize("name", ["predictions.jsonl", "trace.json", "server.log", "delivery.txt",
                                  "adapter_model.safetensors", "optimizer.pt", "rollouts.zip",
                                  "runtime.json", "credentials.json", "nested/results.json"])
def test_experiment_runtime_payloads_remain_excluded(name):
    assert not allowed_experiment_file("experiments/run/" + name)
