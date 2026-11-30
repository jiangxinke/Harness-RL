import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from task_interfaces import ADAPTERS, exclude_evaluation_rows, fixed_selection


def test_frozen_selection_does_not_depend_on_file_order_or_answers():
    nba = next(a for a in ADAPTERS if a.name == "nba")
    tasks = [
        SimpleNamespace(id=f"rulearena-nba-comp{c}-{i:03d}", metadata={})
        for c in range(3)
        for i in range(10)
    ]
    selected = fixed_selection(tasks, nba, 20261111)
    assert [t.id for t in selected] == [
        t.id for t in fixed_selection(list(reversed(tasks)), nba, 20261111)
    ]
    assert len({t.id for t in selected}) == 21
    assert [sum(f"-comp{c}-" in t.id for t in selected) for c in range(3)] == [7, 7, 7]


def test_training_exclusion_covers_ids_groups_and_exact_contracts():
    heldout = [
        SimpleNamespace(
            id="eval",
            group_id="g",
            benchmark="clause",
            metadata={"input_sha256": "doc"},
        )
    ]

    def row(id, group, digest):
        return {
            "metadata": {
                "benchmark_task": {
                    "id": id,
                    "group_id": group,
                    "benchmark": "clause",
                    "metadata": {"input_sha256": digest},
                }
            }
        }

    kept = row("safe", "other", "other")
    assert exclude_evaluation_rows(
        [row("eval", "x", "x"), row("x", "g", "x"), row("y", "z", "doc"), kept], heldout
    ) == [kept]


def test_finre_interface_cannot_accidentally_train_finmr_or_finsm():
    finre = next(a for a in ADAPTERS if a.name == "finre")
    for name in ["finauditing_finre", "finauditing_finmr", "finauditing_finsm"]:
        row = {"metadata": {"benchmark_task": {"metadata": {"dcc": {"dataset": name}}}}}
        assert finre.accepts(row) is (name == "finauditing_finre")


def test_rougel_reward_keeps_infrastructure_errors_and_alignment_diagnostics(
    monkeypatch,
):
    import types
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Result:
        value: float
        components: dict
        infrastructure_failure: bool = False
        detail: str = ""

    holder = types.ModuleType("slime_plugins.stackplanner.benchmark_data")
    result = Result(0.14, {"custom_f1": 0.2, "rouge_l": 0.7})
    holder.clause_reward = lambda *args: result
    monkeypatch.setitem(
        sys.modules, "slime_plugins.stackplanner.benchmark_data", holder
    )
    spec = importlib.util.spec_from_file_location(
        "mixed_rewards", Path(__file__).with_name("rewards.py")
    )
    rewards = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rewards)
    assert rewards.clause_rougel_reward(None, {}).value == pytest.approx(0.7)
    result = Result(0, {}, infrastructure_failure=True)
    assert rewards.clause_rougel_reward(None, {}) is result
