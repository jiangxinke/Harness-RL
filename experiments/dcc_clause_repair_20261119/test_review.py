"""Checkpoint publication races and failed validation must not hide good models."""

import json
import subprocess
from pathlib import Path

import pytest

from experiments.dcc_clause_repair_20261119 import review, selection


def checkpoint(root, step, *, published=True, recorded_step=None):
    path = root / f"step{step:03d}"
    path.mkdir(parents=True)
    (path / "adapter_model.safetensors").write_bytes(b"weights")
    (path / "adapter_config.json").write_text("{}")
    if published:
        (path / "recovery.json").write_text(json.dumps({"step": step if recorded_step is None else recorded_step}))
    return path


def test_local_published_checkpoint_survives_shared_storage_publication_race(tmp_path):
    local, shared = tmp_path / "local", tmp_path / "shared"
    ready = checkpoint(local, 40)
    checkpoint(shared, 40, published=False)
    assert review.resolve_checkpoint([shared, local], 40) == ready
    with pytest.raises(FileNotFoundError, match="published"):
        review.resolve_checkpoint([shared], 40)
    checkpoint(local, 50, recorded_step=49)
    with pytest.raises(ValueError, match="publication record"):
        review.resolve_checkpoint([local], 50)


def test_failed_independent_candidate_does_not_block_safe_selection(tmp_path, monkeypatch):
    base = {"matched_documents": 12, "alignment_f1_macro": .2,
            "rouge_l_all_questions_zero_for_no_match": .34, "matched_document_rouge_l": .59,
            "alignment_f1_times_rouge_l_macro": .12}
    improved = {**base, "matched_documents": 13, "alignment_f1_macro": .24,
                "rouge_l_all_questions_zero_for_no_match": .4, "matched_document_rouge_l": .65,
                "alignment_f1_times_rouge_l_macro": .15}
    for step in (5, 40, 50):
        checkpoint(tmp_path / "checkpoints", step)

    def execute(config, name, template, adapter=None):
        if name == "step040-validation":
            raise subprocess.CalledProcessError(1, ["evaluate"])
        return Path(name)

    monkeypatch.setattr(review, "execute", execute)
    monkeypatch.setattr(review, "load_run", lambda path, *args, **kwargs: (
        {"task_inputs": []}, improved if path.name.startswith("step005") else base))
    result = review.run({"review_root": str(tmp_path / "review"), "baseline": "baseline",
                         "steps": [5, 40, 50], "checkpoint_roots": [str(tmp_path / "checkpoints")],
                         "validation_commands": [["evaluate"], ["evaluate"]]})
    assert result["selected"]["step"] == 5
    assert [item["step"] for item in result["excluded"]] == [40]
    assert [item["step"] for item in result["candidates"]] == [5, 50]
    assert (tmp_path / "review/checkpoint-selection.json").is_file()
    assert "test" not in result


def test_command_arrays_bind_the_requested_adapter_and_output(tmp_path):
    path = tmp_path / "path with spaces"
    command = ["python", "eval.py", "--output", "{output}", "--adapter", "{adapter}"]
    assert review.render_command(command, path, "checkpoint")[-3:] == [str(path), "--adapter", "checkpoint"]
    with pytest.raises(ValueError, match="raw"):
        review.render_command(command, path)
    with pytest.raises(ValueError, match="selected adapter"):
        review.render_command(["eval", "--output", "{output}"], path, "checkpoint")


@pytest.mark.parametrize("bad_arm", ["failed-delivery", "wrong-adapter"])
def test_completed_arm_failure_does_not_hide_an_independent_qualified_arm(tmp_path, monkeypatch, bad_arm):
    base = {"matched_documents": 12, "alignment_f1_macro": .2,
            "rouge_l_all_questions_zero_for_no_match": .34, "matched_document_rouge_l": .59,
            "alignment_f1_times_rouge_l_macro": .12, "empty_arrays": 0}
    improved = {**base, "alignment_f1_times_rouge_l_macro": .15}
    specs = []
    for arm in [bad_arm, "qualified"]:
        output = tmp_path / arm
        output.mkdir()
        (output / "EVALUATION_COMPLETE").write_text("finished\n")
        specs.append({"arm": arm, "step": 3, "adapter": arm, "run_directory": str(output)})

    def load(path, *args):
        if path.name == "baseline":
            return {"task_inputs": []}, base
        if path.name == "failed-delivery":
            raise ValueError("validation has unfinished or empty native deliveries")
        adapter = "other-weights" if path.name == "wrong-adapter" else path.name
        return {"central_adapter": adapter}, improved

    monkeypatch.setattr(review, "load_run", load)
    result = review.review_completed_arms(tmp_path / "baseline", specs)
    assert result["selected"]["arm"] == "qualified"
    assert result["selected"]["step"] == 3
    assert [row["arm"] for row in result["excluded"]] == [bad_arm]


def test_arm_selection_waits_for_every_declared_candidate(tmp_path):
    specs = [{"arm": "pending", "step": 4, "adapter": "adapter", "run_directory": str(tmp_path)}]
    with pytest.raises(ValueError, match="must finish"):
        review.review_completed_arms(tmp_path / "baseline", specs)
    (tmp_path / "EVALUATION_COMPLETE").write_text("finished\n")
    with pytest.raises(ValueError, match="unique"):
        review.review_completed_arms(tmp_path / "baseline", specs + specs)


def test_real_source_unicode_line_separators_do_not_split_saved_jsonl(tmp_path):
    inference = tmp_path / "inference"
    inference.mkdir()
    ids = [str(i) for i in range(21)]
    (inference / "manifest.json").write_text(json.dumps({"task_inputs": [
        {"task_id": key, "benchmark": "clause", "split": "validation"} for key in ids]}))
    delivery = '[{"text":"One.\u2028Two.","explanation":"Source evidence."}]'
    predictions = [{"task_id": key, "status": "completed", "delivery": delivery} for key in ids]
    scores = [{"task_id": key, "status": "scored", "answer": json.loads(delivery), "metrics": {
        "n": 1, "m": 1, "FP": 0, "FN": 0, "text_scores": {"rouge-l": .8}}} for key in ids]
    for path, rows in [(inference / "predictions.jsonl", predictions), (tmp_path / "scores.jsonl", scores)]:
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    _, measured = selection.load_run(tmp_path)
    assert measured["matched_documents"] == 21
    assert measured["matched_document_rouge_l"] == pytest.approx(.8)


def test_completed_evaluation_cannot_be_reused_for_another_adapter(tmp_path):
    output = tmp_path / "evaluation/selected-test"
    (output / "inference").mkdir(parents=True)
    (output / "EVALUATION_COMPLETE").write_text("done\n")
    (output / "inference/manifest.json").write_text(json.dumps({"central_adapter": "step005"}))
    cfg = {"evaluation_root": str(output.parent)}
    assert review.execute(cfg, "selected-test", [], "step005") == output
    with pytest.raises(ValueError, match="different requested adapter"):
        review.execute(cfg, "selected-test", [], "step050")
    with pytest.raises(ValueError, match="different requested adapter"):
        review.execute(cfg, "selected-test", [])


@pytest.mark.parametrize("change", [{"FN": 4}, {"FP": -1}, {"text_scores": {"rouge-l": float("nan")}}])
def test_invalid_native_score_cannot_enter_checkpoint_gates(change):
    metrics = {"n": 2, "m": 1, "FP": 0, "FN": 1, "text_scores": {"rouge-l": .8}, **change}
    with pytest.raises(ValueError):
        selection.quality([{"task_id": "a", "status": "scored", "metrics": metrics}], expected=1)


def test_selection_cli_records_a_missing_candidate_instead_of_crashing(tmp_path, monkeypatch):
    import sys

    base = {"matched_documents": 12, "alignment_f1_macro": .2,
            "rouge_l_all_questions_zero_for_no_match": .34, "matched_document_rouge_l": .59,
            "alignment_f1_times_rouge_l_macro": .12}

    def load(path, *args):
        if path.name == "missing":
            raise FileNotFoundError("not yet published")
        return {}, base

    monkeypatch.setattr(selection, "load_run", load)
    output = tmp_path / "selection.json"
    monkeypatch.setattr(sys, "argv", ["selection", "--baseline", "baseline", "--candidate", "40=missing", "--output", str(output)])
    selection.main()
    result = json.loads(output.read_text())
    assert result["status"] == "no_checkpoint_passed"
    assert result["excluded"] == [{"step": 40, "reason": "not yet published"}]
