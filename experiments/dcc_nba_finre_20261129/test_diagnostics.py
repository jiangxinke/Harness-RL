"""CPU-only checks of validation diagnostics, privacy and native denominators."""

import copy
import json

import pytest

from experiments.dcc_nba_finre_20261129 import diagnostics as api
from experiments.dcc_nba_finre_20261129 import selection as native
from experiments.dcc_nba_finre_20261129.test_selection import (
    COUNTS,
    suite,
    task,
    write,
    write_rows,
)


def bundle(path, name, tasks, labels):
    dataset = api.DATASETS[name]
    write_rows(path / "public/tasks.jsonl", tasks)
    write_rows(
        path / "private/gold.jsonl",
        [
            {"id": row["id"], "dataset": dataset, "gold": {"answer": label}}
            for row, label in zip(tasks, labels, strict=True)
        ],
    )
    write_rows(
        path / "public/samples.jsonl",
        [
            {
                "id": row["id"],
                "dataset": dataset,
                "documents": [{"sha256": "document-" + row["id"]}],
            }
            for row in tasks
        ],
    )
    write(
        path / "manifest.json",
        {
            "public_sha256": native.sha256(path / "public/samples.jsonl"),
            "gold_sha256": native.sha256(path / "private/gold.jsonl"),
        },
    )


def diagnostic_suite(root, *, failures=None, correct=None):
    summary = suite(root, failures=failures, correct=correct)
    recipe = native.read(root / "recipe.json")
    for name in native.NAMES:
        entry = recipe["evaluation"][name]["validation"]
        source = native.read(entry["selection"])["source"]
        tasks = native.rows(source)
        labels = (
            [True, False, True, False]
            if name == "nba"
            else [
                "CombinationErr",
                "Inappropriateness",
                "Reversal",
                "Inappropriateness",
            ]
        )
        label_by_id = dict(zip([row["id"] for row in tasks], labels, strict=True))
        path = root / "bundles" / name / "test"
        bundle(path, name, tasks, labels)
        train_labels = [True, False] if name == "nba" else list(api.CLASSES[name])
        bundle(
            path.parent / "train",
            name,
            [task(name, "train", i).to_dict() for i in range(len(train_labels))],
            train_labels,
        )
        entry["bundle"] = str(path)
        manifest = native.read(path / "manifest.json")
        for shard in (root / name).glob("shard-*"):
            report = native.read(shard / "report.json")
            for provenance in report["evaluation_provenance"].values():
                provenance.update(manifest)
                provenance["bundle"] = str(path)
            write(shard / "report.json", report)
            scores = native.rows(shard / "scores.jsonl")
            for score in scores:
                if name == "finre" and score["status"] == "scored":
                    label = label_by_id[score["task_id"]]
                    score["metrics"].update(
                        gold_label=label,
                        predicted_label=label
                        if score["metrics"]["accuracy"]
                        else next(c for c in api.CLASSES[name] if c != label),
                    )
            write_rows(shard / "scores.jsonl", scores)
    write(root / "recipe.json", recipe)
    return summary


def test_native_failures_receive_gold_class_and_remain_in_denominator(tmp_path):
    summary = diagnostic_suite(tmp_path / "run", failures={"finre": {2}})
    report, loaded = api.diagnose(summary, expected_counts=COUNTS)
    fin = report["datasets"]["finre"]
    assert fin["questions"] == 4
    assert fin["correct"] == 1
    assert fin["policy_failures"] == 1
    assert fin["failure_rate"] == 0.25
    assert fin["classes"]["Reversal"] == {
        "questions": 1,
        "correct": 0,
        "recall": 0,
        "failed": 1,
        "document_groups": 1,
    }
    assert fin["confusion_matrix"]["Reversal"]["failed"] == 1
    assert fin["macro_recall"] == pytest.approx(1 / 3)
    assert fin["fixed_training_prior"] == pytest.approx(
        {
            "CombinationErr": 2 / 7,
            "Inappropriateness": 3 / 7,
            "Reversal": 2 / 7,
        }
    )
    assert fin["training_prior_weighted_recall"] == pytest.approx(2 / 7)
    assert fin["document_groups"]["equal_group_native_accuracy"] == 0.25
    assert report["prior_evidence"]["finre"]["task_group_document_overlap"] == 0
    assert len(loaded["datasets"]["finre"]["values"]) == 4
    encoded = json.dumps(report)
    assert "finre-validation-" not in encoded
    assert "Audit " not in encoded
    assert "label\\u2028working text" not in encoded


def test_nba_diagnostic_markers_never_replace_native_success():
    classes = {"a": "True", "b": "True", "c": "False", "d": "False"}
    b = {"classes": classes, "groups": {k: "g" if k != "d" else "h" for k in classes}}
    scores = {k: {"status": "scored"} for k in classes}
    scores["d"] = {"status": "inference_failed"}
    preds = {
        "a": {
            "status": "completed",
            "delivery": "**Answer: True.** Illegal Operation: Z.",
        },
        "b": {"status": "completed", "delivery": "Answer: True. Answer: False."},
        "c": {"status": "completed", "delivery": "missing marker"},
        "d": {"status": "recovery_exhausted", "delivery": ""},
    }
    out = api._aggregate(
        "nba", dict.fromkeys(classes, 0), scores, preds, b, {"True": 0.5, "False": 0.5}
    )
    assert out["native_accuracy"] == 0
    assert out["confusion_matrix"]["True"]["True"] == 1
    assert out["confusion_matrix"]["True"]["ambiguous"] == 1
    assert out["confusion_matrix"]["False"]["invalid"] == 1
    assert out["confusion_matrix"]["False"]["failed"] == 1
    assert out["document_groups"]["count"] == 2
    assert out["document_groups"]["group_count_by_question_count"] == {"1": 1, "3": 1}
    weighted = api._aggregate(
        "nba",
        {"a": 1, "b": 0, "c": 0, "d": 0},
        scores,
        preds,
        b,
        {"True": 0.5, "False": 0.5},
    )
    assert weighted["native_accuracy"] == 0.25
    assert weighted["document_groups"]["equal_group_native_accuracy"] == pytest.approx(
        1 / 6
    )


def test_paired_flip_rate_is_not_total_accuracy_difference(tmp_path):
    summary = diagnostic_suite(tmp_path / "run")
    _, a = api.diagnose(summary, expected_counts=COUNTS)
    b = copy.deepcopy(a)
    for name in native.NAMES:
        b["datasets"][name]["values"] = {
            key: 1 - value for key, value in a["datasets"][name]["values"].items()
        }
    out = api.compare(a, b)
    assert out["finre"]["second_wins"] == out["finre"]["second_losses"] == 2
    assert out["finre"]["correctness_flips"] == 4
    assert out["finre"]["correctness_flip_rate"] == 1
    assert out["finre"]["native_accuracy_change"] == 0
    b["identities"]["finre"] = {}
    with pytest.raises(ValueError, match="public tasks"):
        api.compare(a, b)


def test_held_out_test_is_rejected_before_recipe_or_gold_access(tmp_path, monkeypatch):
    summary = tmp_path / "summary.json"
    write(summary, {"provenance": {"phase": "test", "recipe": "/must-not-open"}})
    monkeypatch.setattr(
        api, "_bundle", lambda *a: pytest.fail("opened private test labels")
    )
    with pytest.raises(ValueError, match="validation only"):
        api.diagnose(summary)


@pytest.mark.parametrize(
    "mutation",
    ["missing_score", "changed_gold", "wrong_class", "overlap", "changed_group"],
)
def test_corrupt_or_unbound_native_evidence_is_rejected(tmp_path, mutation):
    root = tmp_path / "run"
    summary = diagnostic_suite(root)
    if mutation == "missing_score":
        path = root / "finre/shard-0/scores.jsonl"
        write_rows(path, native.rows(path)[:-1])
    elif mutation == "changed_gold":
        path = root / "bundles/finre/test/private/gold.jsonl"
        path.write_text(path.read_text() + "\n")
    elif mutation == "wrong_class":
        path = root / "finre/shard-0/scores.jsonl"
        rows = native.rows(path)
        rows[0]["metrics"]["gold_label"] = "Reversal"
        write_rows(path, rows)
    elif mutation == "overlap":
        path = root / "bundles/finre/train/public/tasks.jsonl"
        rows = native.rows(path)
        rows[0]["group_id"] = task("finre", "validation", 0).group_id
        write_rows(path, rows)
    else:
        path = root / "bundles/finre/test/public/tasks.jsonl"
        rows = native.rows(path)
        rows[0]["group_id"] = "tampered-group"
        write_rows(path, rows)
    with pytest.raises(ValueError):
        api.diagnose(summary, expected_counts=COUNTS)


def test_explicit_prior_does_not_read_training_gold_and_rejects_bad_mass(tmp_path):
    root = tmp_path / "run"
    summary = diagnostic_suite(root)
    for name in native.NAMES:
        (root / "bundles" / name / "train/private/gold.jsonl").unlink()
    priors = {name: dict.fromkeys(api.CLASSES[name], 1) for name in native.NAMES}
    report, _ = api.diagnose(summary, priors=priors, expected_counts=COUNTS)
    assert report["datasets"]["finre"]["fixed_training_prior"]["Reversal"] == 1 / 3
    for bad in [
        {"True": 1},
        {"True": 1, "False": float("nan")},
        {"True": 1, "False": -1},
    ]:
        with pytest.raises(ValueError, match="prior"):
            api._prior("nba", bad)


def test_cli_serializes_aggregates_without_private_per_question_evidence(
    tmp_path, monkeypatch
):
    summary = diagnostic_suite(tmp_path / "run", failures={"finre": {2}})
    real_diagnose = api.diagnose
    monkeypatch.setattr(
        api,
        "diagnose",
        lambda path, **kw: real_diagnose(
            path,
            expected_counts=COUNTS,
            **kw,
        ),
    )
    output = tmp_path / "report.json"
    api.main(["--summary", "trial=" + str(summary), "--output", str(output)])
    encoded = output.read_text()
    report = json.loads(encoded)
    assert report["comparisons"] == {}
    assert report["evaluations"]["trial"]["datasets"]["finre"]["questions"] == 4
    for token in [
        "finre-validation-0",
        "nba-validation-0",
        "Audit ",
        "gold_label",
        '"values"',
    ]:
        assert token not in encoded
