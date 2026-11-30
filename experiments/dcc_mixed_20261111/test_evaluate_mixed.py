import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_mixed import eligible_for_delivery_recovery, read_rows, summarize_dataset


def test_failures_stay_in_accuracy_denominator():
    preds = [
        {
            "task_id": str(i),
            "status": "completed" if i < 20 else "protocol_error",
            "delivery": "answer" if i < 20 else "",
        }
        for i in range(21)
    ]
    scores = [
        {
            "task_id": str(i),
            "status": "scored" if i < 20 else "not_scored",
            "metrics": {"accuracy": 1},
        }
        for i in range(21)
    ]
    result = summarize_dataset("finre", preds, scores)
    assert result["accuracy"] == pytest.approx(20 / 21)
    assert result["empty_text"] == 1


def test_no_retry_of_completed_wrong_answers_or_policy_failures():
    assert eligible_for_delivery_recovery({"status": "recovery_exhausted"})
    for status in ["completed", "protocol_error", "empty_response", "action_capped"]:
        assert not eligible_for_delivery_recovery({"status": status})


def test_summary_rejects_missing_task_instead_of_reporting_smaller_denominator():
    with pytest.raises(ValueError, match="every selected task"):
        summarize_dataset("nba", [], [])


def test_nba_levels_count_failed_tasks_in_their_denominator():
    ids = [f"rulearena-nba-comp{level}-{index}" for level in range(3) for index in range(7)]
    predictions = [{"task_id": tid, "status": "completed", "delivery": "answer"} for tid in ids]
    scores = [{"task_id": tid, "status": "scored", "metrics": {"accuracy": 1, "complexity": index // 7}} for index, tid in enumerate(ids)]
    predictions[0].update(status="protocol_error", delivery="")
    scores[0].update(status="not_scored", metrics={})
    result = summarize_dataset("nba", predictions, scores)
    assert result["levels"]["1"] == {"questions": 7, "correct": 6, "accuracy": pytest.approx(6 / 7)}
    assert result["accuracy"] == pytest.approx(20 / 21)


def test_jsonl_accepts_unicode_line_separators_inside_delivered_text(tmp_path):
    import json

    rows = [{"delivery": "clause\u2028part\u0085two"}, {"delivery": "second"}]
    path = tmp_path / "predictions.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    assert read_rows(path) == rows
