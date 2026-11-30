"""Prevent a useful finding plus many false positives from earning equal reward."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from rewards import CLAUSE_REWARDS, DEFAULT_CLAUSE_REWARD


def test_default_reward_penalizes_extra_unmatched_findings(monkeypatch):
    module_name, function_name = CLAUSE_REWARDS[DEFAULT_CLAUSE_REWARD].split(":")
    reward = getattr(importlib.import_module(module_name), function_name)
    native = importlib.import_module("slime_plugins.stackplanner.benchmark_data")
    plugin_module = importlib.import_module("dcc_harness.datasets.clause")

    class Plugin:
        def parse_answer(self, task, answer):
            return json.loads(answer)

        def score_task(self, task, answer, context):
            count = len(json.loads(answer))
            return {"n": 2, "m": count, "FN": 1, "FP": count - 1,
                    "matched_groups": 1, "text_scores": {"rouge-l": .8}}

    task = SimpleNamespace(public_input=lambda: None)
    monkeypatch.setattr(native, "prepare_training_rows", lambda tasks: None)
    monkeypatch.setattr(native, "_clause_training_context", lambda options: None)
    monkeypatch.setattr(plugin_module, "create_plugin", Plugin)

    def measure(count):
        outcome = SimpleNamespace(
            status="completed", final_answer=json.dumps([{}] * count),
            verifier={"benchmark_task": task},
        )
        result = reward(outcome, {})
        assert not result.infrastructure_failure
        return result

    concise, overreported = measure(1), measure(21)
    assert concise.components["rouge_l"] == overreported.components["rouge_l"] == .8
    assert concise.value == pytest.approx(.8 * 2 / 3)
    assert 0 < overreported.value < concise.value / 5
