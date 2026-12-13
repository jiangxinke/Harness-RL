"""Trusted file-auditor selection preserves public inputs and native delivery."""

import copy
import json
from pathlib import Path

import pytest
from dcc_harness.data import InputFile, PublicTask
from dcc_harness.datasets.benchmark_plugins import BenchmarkPlugin, build_inputs, stage_files
from dcc_harness.preprocessing.output_contracts import public_output_contract

ROOT = Path(__file__).resolve().parents[1]


def public_task(*, document_ids=()):
    return PublicTask(
        "dcc_files",
        "Check the supplied original filing using its taxonomy.",
        files=(
            InputFile("facts.txt", "<facts>original public evidence</facts>\n"),
            InputFile("rules.txt", (ROOT / "configs/dcc/prompts/finauditing/finre.md").read_text()),
            InputFile("dcc-context.json", json.dumps({"retrieval": {"document_ids": list(document_ids)}})),
        ),
    )


def plugin(tmp_path):
    return BenchmarkPlugin(
        name="dcc_files",
        prepare_task=lambda task: task.prompt,
        prepare_inputs=stage_files,
        skills_path=tmp_path,
    )


def test_default_public_auditor_and_sources_remain_researcher(tmp_path, monkeypatch):
    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path / "native"))
    task = public_task()
    inputs = build_inputs(plugin(tmp_path), task, "default-audit")
    assert inputs["sp_task_contract"]["source_requirements"]["audit_agent"] == "researcher"
    assert "task_kind" not in inputs["sp_task_contract"]["source_requirements"]


def test_host_can_choose_computational_file_auditor_without_changing_public_task(tmp_path, monkeypatch):
    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path / "native"))
    task = public_task()
    before = copy.deepcopy(task)
    default = public_output_contract(task)
    inputs = build_inputs(plugin(tmp_path), task, "compute-audit", public_file_auditor="coder")
    contract = inputs["sp_task_contract"]
    assert task == before
    assert contract["authoritative"] is True and contract["immutable"] is True
    assert contract["source_requirements"]["audit_agent"] == "coder"
    assert contract["source_requirements"]["task_kind"] == "data_processing"
    assert contract["source_requirements"]["files"] == default["source_requirements"]["files"]
    assert contract["source_requirements"]["document_ids"] == []
    assert contract["output_schema"] == default["output_schema"]
    assert contract["output_parse_mode"] == default["output_parse_mode"]
    assert "PRIVATE" not in json.dumps(inputs["sp_task_contract"])


def test_computational_auditor_preserves_rendered_original_nba_contract():
    from string import Template

    template = (ROOT / "configs/dcc/prompts/rulearena-nba/task.md").read_text()
    task = PublicTask("dcc_inline", Template(template).substitute(rules="Original public CBA rules.", document_text="Original public transaction."), files=(InputFile("rules.txt", "Original public CBA rules.\n"),))
    original = public_output_contract(task)
    computational = public_output_contract(task, public_file_auditor="coder")
    assert original["source_requirements"]["audit_agent"] == "researcher"
    assert computational["source_requirements"]["audit_agent"] == "coder"
    assert computational["source_requirements"]["files"] == original["source_requirements"]["files"]
    assert computational["output_schema"] == original["output_schema"]
    assert computational["output_parse_mode"] == "text"


@pytest.mark.parametrize("value", ["researcher", "reporter", "", True, "CODER"])
def test_computational_auditor_rejects_unknown_explicit_selection(value):
    with pytest.raises(ValueError, match="public_file_auditor"):
        public_output_contract(public_task(), public_file_auditor=value)


@pytest.mark.parametrize(
    "task",
    [
        PublicTask("clause", "Check this contract.", files=(InputFile("document.txt", "text"),)),
        PublicTask("cuad", "Check this contract.", document="contract"),
        PublicTask("dcc_files", "Unrecognized custom output instructions.", files=(InputFile("evidence.txt", "text"),)),
        public_task(document_ids=("scoped-rag-document",)),
    ],
)
def test_computational_auditor_rejects_unsupported_or_retrieval_contracts(task):
    with pytest.raises(ValueError, match="file.*audit|inline.*file"):
        public_output_contract(task, public_file_auditor="coder")


@pytest.mark.parametrize("mutation", ["replace", "delete", "symlink"])
def test_computational_audit_detects_changed_original_source(tmp_path, monkeypatch, mutation):
    from dcc_harness.datasets.benchmark_plugins import verify_public_source_files
    from dcc_harness.evaluation.benchmarks import DeliveryError

    from deerflow.config.paths import get_paths
    from deerflow.runtime.user_context import get_effective_user_id

    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path / "native"))
    task = public_task()
    build_inputs(plugin(tmp_path), task, "immutable-source", public_file_auditor="coder")
    verify_public_source_files(task, "immutable-source")
    path = get_paths().sandbox_uploads_dir("immutable-source", user_id=get_effective_user_id()) / "facts.txt"
    if mutation == "replace":
        path.write_text("<facts>modified public evidence</facts>\n")
    elif mutation == "delete":
        path.unlink()
    else:
        other = tmp_path / "replacement.txt"
        other.write_text(task.files[0].text)
        path.unlink()
        path.symlink_to(other)
    with pytest.raises(DeliveryError) as error:
        verify_public_source_files(task, "immutable-source")
    assert error.value.status == "source_integrity_error"


def test_computational_audit_checks_original_bytes_before_inference(tmp_path, monkeypatch):
    from dcc_harness.evaluation.benchmarks import DeliveryError

    from deerflow.config.paths import get_paths
    from deerflow.runtime.user_context import get_effective_user_id

    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path / "native"))

    def wrong_bytes(task, thread_id):
        result = stage_files(task, thread_id)
        path = get_paths().sandbox_uploads_dir(thread_id, user_id=get_effective_user_id()) / "facts.txt"
        path.write_bytes(b"x" * path.stat().st_size)
        return result

    selected = plugin(tmp_path)
    # BenchmarkPlugin is a frozen dataclass in the native API.
    from dataclasses import replace

    selected = replace(selected, prepare_inputs=wrong_bytes)
    with pytest.raises(DeliveryError, match="source_integrity_error"):
        build_inputs(selected, public_task(), "wrong-source", public_file_auditor="coder")
