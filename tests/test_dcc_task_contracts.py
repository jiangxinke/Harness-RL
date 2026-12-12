"""Native synthetic bundle contracts; no model, RAGFlow, or judge is replaced."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from dcc_harness.data import load_tasks
from dcc_harness.preprocessing.document_splits import make_definition as document_split
from dcc_harness.preprocessing.models import Asset, Sample
from dcc_harness.preprocessing.pipeline import prepare, render
from dcc_harness.preprocessing.splits import export_splits, make_definition as nba_split
from slime_plugins.stackplanner import benchmark_data
from slime_plugins.stackplanner.rewards import EpisodeOutcome


@pytest.fixture(params=["rulearena_nba", "finauditing_finre"])
def service_free_bundle(request, tmp_path, monkeypatch):
    """Use native builders directly, including files mode without a prior RAG index."""
    for name in ("DCC_CONFIG", "DCC_BUNDLE", "RAGFLOW_API_KEY", "RAGFLOW_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    nba = request.param == "rulearena_nba"
    gold = (
        {"answer": True, "illegal_operation": "A", "problematic_team": "B", "relevant_rules": []}
        if nba
        else {"answer": "Reversal"}
    )
    samples = [
        Sample(
            id=f"private-fixture-{index}",
            dataset=request.param,
            split="test",
            question="Audit the supplied evidence.",
            documents=(
                Asset(
                    "evidence",
                    text=(
                        f"Team Situations:\nTeam {index}.\n\nPlayer Situations:\nPlayer {index}."
                        "\n\nOperations:\nOperation A."
                        if nba
                        else f'<report company="{index}">Synthetic evidence.\r\n</report>'
                    ),
                ),
            ),
            rules=(Asset("rules", text="Shared public reference rules."),),
            gold=gold,
            metadata={"complexity": 0, "private_marker": "private-label-metadata"},
        )
        for index in range(10)
    ]
    original = tmp_path / "original"
    settings = {"document_mode": "inline" if nba else "files"}
    prepare(settings, original, samples=samples)
    render(original, settings)
    definition = (nba_split if nba else document_split)(original)
    export_splits(original, definition, tmp_path / "partitions")
    bundle = tmp_path / "partitions/train"
    tasks = load_tasks(bundle / "public/tasks.jsonl")
    benchmark_data._load_dcc_training_context.cache_clear()
    yield bundle, tasks, nba
    benchmark_data._load_dcc_training_context.cache_clear()


def test_native_service_free_conversion_and_local_reward(service_free_bundle):
    bundle, tasks, nba = service_free_bundle
    assert len(tasks) == 8
    assert not list(bundle.parent.rglob("index.json"))
    rows = benchmark_data.prepare_training_rows(tasks, bundle=bundle)
    restored = benchmark_data.task_from_sample(rows[0])
    assert restored == tasks[0]
    plugin = benchmark_data.training_plugin(restored)
    assert plugin.name == ("dcc_inline" if nba else "dcc_files")
    assert not plugin.tools
    public = json.dumps(asdict(restored.public_input()))
    assert "private-label-metadata" not in public
    assert restored.id not in rows[0]["prompt"]
    if not nba:
        evidence = next(item for item in restored.files if item.name == "dcc-document-0.txt")
        assert b"\r\n" in evidence.text.encode()
        assert "Reversal" not in rows[0]["prompt"]
    answer = "Answer: True. Illegal Operation: A. Problematic Team: B." if nba else "Reversal"
    result = benchmark_data.dcc_reward(
        EpisodeOutcome("synthetic-fixture", "", answer, verifier={"benchmark_task": restored}),
        {"bundle": str(bundle)},
    )
    assert not result.infrastructure_failure, result.detail
    assert result.value == 1
    assert result.components["accuracy"] == 1


@pytest.mark.parametrize("changed_file", ["private/gold.jsonl", "evidence"])
def test_warm_training_context_rechecks_changed_test_partition(service_free_bundle, changed_file):
    bundle, tasks, _nba = service_free_bundle
    row = benchmark_data.prepare_training_rows(tasks, bundle=bundle)[0]
    assert benchmark_data.task_from_sample(row) == tasks[0]
    heldout = bundle.parent / "test"
    if changed_file == "evidence":
        sample = json.loads((heldout / "public/samples.jsonl").read_text().splitlines()[0])
        path = heldout / sample["documents"][0]["path"]
    else:
        path = heldout / changed_file
    path.write_bytes(path.read_bytes() + b"tampered-test-bytes")
    with pytest.raises(ValueError):
        benchmark_data.task_from_sample(row)


def test_full_test_selection_reads_real_native_manifests(service_free_bundle, tmp_path, monkeypatch):
    """Existing selection unit tests substitute dcc_harness.data; exercise its real loader here."""
    bundle, train, _nba = service_free_bundle
    experiment = Path(__file__).resolve().parents[1] / "experiments/dcc_20261104"
    monkeypatch.syspath_prepend(str(experiment))
    spec = importlib.util.spec_from_file_location("dcc_task_contract_evaluation", experiment / "evaluate.py")
    evaluation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)
    heldout = load_tasks(bundle.parent / "test/public/tasks.jsonl")
    source = tmp_path / "combined.jsonl"
    source.write_text("".join(json.dumps(task.to_dict()) + "\n" for task in [*train, *heldout]))
    selection = tmp_path / "selection.json"
    configuration = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "selection_mode": "full-test",
        "training_use": False,
        "ids": [task.id for task in reversed(heldout)],
    }
    selection.write_text(json.dumps(configuration))
    assert evaluation.select_tasks(selection) == list(reversed(heldout))
    for changed in ([heldout[0].id], [*configuration["ids"], train[0].id]):
        selection.write_text(json.dumps({**configuration, "ids": changed}))
        with pytest.raises(ValueError, match="every test question"):
            evaluation.select_tasks(selection)
    selection.write_text(json.dumps(configuration))
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="frozen fingerprint"):
        evaluation.select_tasks(selection)
