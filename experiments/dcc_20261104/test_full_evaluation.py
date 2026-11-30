"""Full evaluation keeps failed questions and rejects overlapping shards."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("full_summary", Path(__file__).with_name("summarize_full_evaluation.py"))
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


def test_empty_prediction_counts_accept_json_whitespace_and_reject_nonarrays():
    assert summary.empty_json_array(" [ \n ] ")
    assert not summary.empty_json_array("")
    assert not summary.empty_json_array("null")
    assert not summary.empty_json_array("[{}]")


def test_nba_reports_failed_questions_in_level_accuracy():
    ids = ["rulearena-nba-comp0-000", "rulearena-nba-comp0-001", "rulearena-nba-comp0-002"]
    predictions = dict(zip(ids, [{"status": "completed", "delivery": "answer"},
                                {"status": "completed", "delivery": "wrong"},
                                {"status": "recovery_exhausted"}]))
    scores = dict(zip(ids, [{"status": "scored", "metrics": {"accuracy": 1}},
                           {"status": "scored", "metrics": {"accuracy": 0}},
                           {"status": "inference_failed"}]))
    report = summary.group_summary(ids, predictions, scores, "nba")
    assert report["accuracy"] == 1 / 3
    assert report["scored_accuracy"] == 1 / 2
    assert report["completion_rate"] == 2 / 3
    assert summary.stratum(ids[0], "nba") == "Level 1 (complexity 0)"


def shard(root, identity, index=0, count=2):
    (root / "inference").mkdir(parents=True)
    (root / "EVALUATION_COMPLETE").touch()
    (root / "inference/manifest.json").write_text(json.dumps({
        "task_inputs": [{"task_id": identity, "input_sha256": "public"}]}))
    (root / "inference/predictions.jsonl").write_text(json.dumps({
        "task_id": identity, "input_sha256": "public", "status": "completed"}) + "\n")
    (root / "scores.jsonl").write_text(json.dumps({"task_id": identity, "status": "scored"}) + "\n")
    (root / "report.json").write_text("{}")
    (root / "protocol-provenance.json").write_text(json.dumps({
        "root_revision": "a" * 40, "version": "v1", "dataset": "nba", "arm": "base",
        "training_performed": False, "adapter_updates": None, "full_selection_count": 2,
        "shard_index": index, "shard_count": count}))
    return root


def test_full_coverage_rejects_missing_or_duplicated_questions(tmp_path):
    first, second = shard(tmp_path / "first", "a"), shard(tmp_path / "second", "b", index=1)
    predictions, _, _, _ = summary.load_arm([first, second], ["a", "b"])
    assert set(predictions) == {"a", "b"}
    with pytest.raises(ValueError, match="missing or foreign"):
        summary.load_arm([first], ["a", "b"])
    with pytest.raises(ValueError, match="duplicate"):
        summary.load_arm([first, first], ["a", "b"])


def test_shards_must_use_the_same_protocol(tmp_path):
    first, second = shard(tmp_path / "first", "a"), shard(tmp_path / "second", "b", index=1)
    path = second / "inference/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["max_iterations"] = 40
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="protocol differs"):
        summary.load_arm([first, second], ["a", "b"])


def test_full_report_rejects_mixed_harness_revisions(tmp_path):
    first, second = shard(tmp_path / "first", "a"), shard(tmp_path / "second", "b", index=1)
    path = second / "protocol-provenance.json"
    protocol = json.loads(path.read_text())
    protocol["root_revision"] = "b" * 40
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="source or model arm differs"):
        summary.load_arm([first, second], ["a", "b"])


def test_full_report_rejects_repeated_shard_indices(tmp_path):
    first, second = shard(tmp_path / "first", "a"), shard(tmp_path / "second", "b")
    with pytest.raises(ValueError, match="shard provenance differs"):
        summary.load_arm([first, second], ["a", "b"])


@pytest.mark.parametrize(("key", "value"), [("temperature", 0.6), ("top_p", 0.95), ("top_k", 20), ("min_p", 0.0), ("seed", 17)])
def test_shards_reject_different_sampling_parameters(tmp_path, key, value):
    first, second = shard(tmp_path / "first", "a"), shard(tmp_path / "second", "b", index=1)
    path = second / "inference/manifest.json"
    manifest = json.loads(path.read_text())
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="generation protocol differs"):
        summary.load_arm([first, second], ["a", "b"])


def test_old_sampling_manifests_accept_explicit_legacy_defaults(tmp_path):
    first, second = shard(tmp_path / "first", "a"), shard(tmp_path / "second", "b", index=1)
    path = second / "inference/manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(top_p=1.0, top_k=None, min_p=None)
    path.write_text(json.dumps(manifest))
    _, _, settings, _ = summary.load_arm([first, second], ["a", "b"])
    assert settings["top_p"] == 1.0
    assert settings["top_k"] is None and settings["min_p"] is None
