"""Native synthetic bundle contracts; no model, RAGFlow, or judge is replaced."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
from copy import deepcopy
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


def test_native_task_reconstruction_accepts_bundle_symlink_alias(service_free_bundle, tmp_path):
    bundle, tasks, _nba = service_free_bundle
    row = deepcopy(benchmark_data.prepare_training_rows(tasks, bundle=bundle)[0])
    alias = tmp_path / "sidecar"
    alias.symlink_to(bundle.parent, target_is_directory=True)
    row["metadata"]["dcc_bundle"]["path"] = str(alias / "train")
    assert benchmark_data.task_from_sample(row) == tasks[0]


@pytest.mark.parametrize("configured_alias", [False, True])
def test_native_bundle_alias_scope_preserves_local_reward_and_environment(
    service_free_bundle, tmp_path, monkeypatch, configured_alias
):
    bundle, tasks, nba = service_free_bundle
    row = deepcopy(benchmark_data.prepare_training_rows(tasks, bundle=bundle)[0])
    alias = tmp_path / "sidecar"
    alias.symlink_to(bundle.parent, target_is_directory=True)
    reference = str(alias / "train")
    row["metadata"]["dcc_bundle"]["path"] = reference
    configuration = {"bundle": reference if configured_alias else str(bundle)}
    monkeypatch.setenv("DCC_BUNDLE", "previous-episode-bundle")
    with benchmark_data.training_bundle_scope(tasks[0], row["metadata"], configuration):
        assert os.environ["DCC_BUNDLE"] == reference
        answer = "Answer: True. Illegal Operation: A. Problematic Team: B." if nba else "Reversal"
        result = benchmark_data.dcc_reward(
            EpisodeOutcome("synthetic-alias-fixture", "", answer, verifier={"benchmark_task": tasks[0]}),
            configuration,
        )
        assert not result.infrastructure_failure, result.detail
        assert result.value == 1
    assert os.environ["DCC_BUNDLE"] == "previous-episode-bundle"
    with pytest.raises(RuntimeError, match="episode cancelled"):
        with benchmark_data.training_bundle_scope(tasks[0], row["metadata"], configuration):
            raise RuntimeError("episode cancelled")
    assert os.environ["DCC_BUNDLE"] == "previous-episode-bundle"


@pytest.mark.parametrize(
    "field",
    ["public_sha256", "gold_sha256", "tasks_sha256", "split_definition_sha256", "extra", "missing"],
)
def test_bundle_alias_keeps_every_other_identity_field_strict(service_free_bundle, tmp_path, field):
    bundle, tasks, _nba = service_free_bundle
    row = deepcopy(benchmark_data.prepare_training_rows(tasks, bundle=bundle)[0])
    alias = tmp_path / "sidecar"
    alias.symlink_to(bundle.parent, target_is_directory=True)
    identity = row["metadata"]["dcc_bundle"]
    identity["path"] = str(alias / "train")
    if field == "missing":
        del identity["public_sha256"]
    else:
        identity[field] = "tampered"
    with pytest.raises(ValueError, match="sample dcc_bundle"):
        benchmark_data.task_from_sample(row)


@pytest.mark.parametrize("other", ["test", "identical-copy"])
def test_bundle_alias_does_not_authorize_another_real_bundle(service_free_bundle, tmp_path, other):
    bundle, tasks, _nba = service_free_bundle
    row = deepcopy(benchmark_data.prepare_training_rows(tasks, bundle=bundle)[0])
    alias = tmp_path / "sidecar"
    alias.symlink_to(bundle.parent, target_is_directory=True)
    row["metadata"]["dcc_bundle"]["path"] = str(alias / "train")
    if other == "test":
        configured = bundle.parent / "test"
    else:
        copied = tmp_path / "same-bytes-other-bundle"
        shutil.copytree(bundle.parent, copied)
        configured = copied / "train"
        assert (configured / "manifest.json").read_bytes() == (bundle / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="reward bundle must match"):
        with benchmark_data.training_bundle_scope(tasks[0], row["metadata"], {"bundle": str(configured)}):
            pytest.fail("a different real bundle entered the episode scope")


def test_native_task_reconstruction_rejects_alias_to_test_partition(service_free_bundle, tmp_path):
    bundle, tasks, _nba = service_free_bundle
    row = deepcopy(benchmark_data.prepare_training_rows(tasks, bundle=bundle)[0])
    alias = tmp_path / "train"
    alias.symlink_to(bundle.parent / "test", target_is_directory=True)
    row["metadata"]["dcc_bundle"]["path"] = str(alias)
    with pytest.raises(ValueError, match="exported train partition"):
        benchmark_data.task_from_sample(row)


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
