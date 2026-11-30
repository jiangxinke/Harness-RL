import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "nba_finre_evaluation", Path(__file__).with_name("evaluate.py")
)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def shard(root, predictions, scores):
    (root / "inference").mkdir(parents=True)
    (root / "inference/predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in predictions)
    )
    (root / "scores.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in scores)
    )
    (root / "EVALUATION_COMPLETE").touch()
    return root


def test_failures_remain_in_full_denominator_and_missing_or_duplicate_tasks_fail(
    tmp_path,
):
    tasks = [
        SimpleNamespace(
            id=str(i),
            input_sha256=lambda: "public",
            metadata={"dcc": {"dataset": "finauditing_finre"}},
        )
        for i in range(2)
    ]
    predictions = [
        {
            "task_id": str(i),
            "input_sha256": "public",
            "status": "completed" if i == 0 else "episode_deadline_exhausted",
            "delivery": "Reversal" if i == 0 else "",
        }
        for i in range(2)
    ]
    scores = [
        {
            "task_id": "0",
            "status": "scored",
            "metrics": {
                "accuracy": 1,
                "gold_label": "Reversal",
                "predicted_label": "Reversal",
            },
        },
        {"task_id": "1", "status": "inference_failed"},
    ]
    first = shard(tmp_path / "first", predictions[:1], scores[:1])
    second = shard(tmp_path / "second", predictions[1:], scores[1:])
    result = evaluation.summarize(tasks, [first, second])
    assert (
        result["accuracy"] == 0.5 and result["questions"] == 2 and result["scored"] == 1
    )
    assert result["prediction_status_counts"]["episode_deadline_exhausted"] == 1
    with pytest.raises(ValueError, match="missing"):
        evaluation.summarize(tasks, [first])
    with pytest.raises(ValueError, match="duplicate"):
        evaluation.summarize(tasks, [first, second, first])
