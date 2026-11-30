"""Reporting must retain failed deliveries and conditional metric denominators."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("dcc_summary", Path(__file__).with_name("summarize_evaluations.py"))
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


def pair(tmp_path, kind="nba"):
    paths = {}
    for arm in ("base", "final"):
        root = tmp_path / arm
        (root / "inference").mkdir(parents=True)
        (root / "scoring-example").mkdir()
        inputs = [{"task_id": key, "split": "test", "input_sha256": "public-" + key} for key in ("one", "two")]
        manifest = {"task_inputs": inputs, "central_adapter": None if arm == "base" else "adapter", "temperature": 0.0}
        (root / "inference/manifest.json").write_text(json.dumps(manifest))
        predictions = [{**row, "status": "completed" if row["task_id"] == "one" else "empty_response"} for row in inputs]
        (root / "inference/predictions.jsonl").write_text("\n".join(map(json.dumps, predictions)))
        metrics = {"accuracy": 1.0, "miss": 0.25, "extra": 0.0, "matched_groups": 1}
        scores = [{"task_id": "one", "status": "scored", "metrics": metrics},
                  {"task_id": "two", "status": "inference_failed"}]
        (root / "scoring-example/scores.jsonl").write_text("\n".join(map(json.dumps, scores)))
        aggregate = {"all_documents_macro": {"documents": 1, "miss": 0.25, "extra": 0.0,
                                              "text_score_documents": 1, "text_scores": {"rouge-l": 0.8}}}
        report = {"expected_tasks": 2, "status_counts": {"scored": 1, "inference_failed": 1},
                  "status": "evaluation_failed", "benchmarks": {kind: {"aggregate": aggregate}}}
        (root / "report.json").write_text(json.dumps(report))
        (root / "repair-protocol.json").write_text(json.dumps({"completed_updates": 0 if arm == "base" else 50,
                                                               "source_revision": "code", "native_revision": "native"}))
        (root / "EVALUATION_COMPLETE").touch()
        paths[arm] = str(root)
    return {"datasets": {"Example": {"kind": kind, "expected": 2, **paths}}}


def test_failed_answers_remain_in_accuracy_denominator(tmp_path):
    report, rows = summary.summarize(pair(tmp_path))
    arm = report["datasets"]["Example"]["final"]
    assert arm["correct"] == 1
    assert arm["accuracy_all_selected"] == 0.5
    assert arm["accuracy_scored_only"] == 1.0
    assert arm["native_report_status"] == "evaluation_failed"
    assert len(rows) == 4
    assert sum(row["inference_status"] == "empty_response" for row in rows) == 2


@pytest.mark.parametrize("field,value", [("temperature", 0.8), ("task_inputs", [])])
def test_mismatched_comparison_is_rejected(tmp_path, field, value):
    config = pair(tmp_path)
    path = tmp_path / "final/inference/manifest.json"
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        summary.summarize(config)


def test_duplicate_question_is_not_a_complete_selection(tmp_path):
    config = pair(tmp_path)
    path = tmp_path / "final/inference/predictions.jsonl"
    first = path.read_text().splitlines()[0]
    path.write_text(first + "\n" + first)
    with pytest.raises(ValueError, match="unique task IDs"):
        summary.summarize(config)


def test_clause_text_denominator_remains_conditional(tmp_path):
    report, _ = summary.summarize(pair(tmp_path, kind="clause"))
    arm = report["datasets"]["Example"]["final"]
    assert arm["expected"] == 2
    assert arm["conditional_metrics"]["documents"] == 1
    assert arm["conditional_metrics"]["text_score_documents"] == 1
    assert "scored documents only" in summary.markdown(report)


def test_intermediate_adapter_cannot_be_reported_as_final50(tmp_path):
    config = pair(tmp_path)
    path = tmp_path / "final/repair-protocol.json"
    data = json.loads(path.read_text())
    data["completed_updates"] = 47
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="update count"):
        summary.summarize(config)
