"""Failed and no-match questions must remain in CLAUSE diagnostic denominators."""

import json

import pytest

from experiments.dcc_clause_repair_20261119.cohort_diagnostic import diagnose


def cohort(root):
    inference = root / "inference"
    inference.mkdir()
    ids = ["nli_omission_match", "nli_omission_nomatch", "cuad_structural_failure"]
    (inference / "manifest.json").write_text(json.dumps({"task_inputs": [
        {"task_id": key, "benchmark": "clause"} for key in ids]}))
    answer = [{"text": "Source.\u2028Continuation.", "explanation": "Issue."}]
    predictions = [{"task_id": key, "status": "completed", "delivery": json.dumps(answer, ensure_ascii=False)}
                   for key in ids[:2]] + [{"task_id": ids[2], "status": "recovery_exhausted"}]
    scores = [{"task_id": ids[0], "status": "scored", "answer": answer, "metrics": {
        "n": 1, "m": 1, "FP": 0, "FN": 0, "text_scores": {"rouge-l": .9}}},
        {"task_id": ids[1], "status": "scored", "answer": answer, "metrics": {
            "n": 1, "m": 1, "FP": 1, "FN": 1, "text_scores": None}},
        {"task_id": ids[2], "status": "inference_failed"}]
    write(inference / "predictions.jsonl", predictions)
    write(root / "scores.jsonl", scores)
    return predictions, scores


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def test_failures_and_no_matches_remain_in_all_question_denominator(tmp_path):
    cohort(tmp_path)
    report = diagnose(tmp_path)
    total = report["all"]
    assert total["questions"] == 3 and total["completed_deliveries"] == 2
    assert total["quality"]["matched_document_rouge_l"] == .9
    assert total["quality"]["rouge_l_all_questions_zero_for_no_match"] == pytest.approx(.3)
    assert total["quality"]["alignment_f1_macro"] == pytest.approx(1 / 3)
    assert report["by_category"]["structural"]["failed_deliveries"] == 1
    assert report["by_source"]["CUAD"]["quality"]["matched_document_rouge_l"] is None
    assert report["by_source"]["NLI"]["quality"]["rouge_l_all_questions_zero_for_no_match"] == pytest.approx(.45)


@pytest.mark.parametrize("problem", ["missing", "duplicate", "scorer-error", "scored-failure", "changed-answer"])
def test_incomplete_or_inconsistent_records_are_not_silently_zeroed(tmp_path, problem):
    predictions, scores = cohort(tmp_path)
    if problem == "missing":
        scores.pop()
    elif problem == "duplicate":
        scores[-1] = scores[0]
    elif problem == "scorer-error":
        scores[-1]["status"] = "scoring_failed"
    elif problem == "scored-failure":
        predictions[0]["status"] = "episode_deadline_exhausted"
    else:
        scores[0]["answer"] = []
    write(tmp_path / "scores.jsonl", scores)
    write(tmp_path / "inference/predictions.jsonl", predictions)
    with pytest.raises(ValueError):
        diagnose(tmp_path)
