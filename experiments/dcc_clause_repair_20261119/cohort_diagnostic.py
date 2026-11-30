"""Read-only full-cohort diagnostics, retaining failed deliveries as zero.

This report never selects a checkpoint or changes native predictions/scores.
Scorer errors are rejected rather than counted as zero-quality predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from experiments.dcc_clause_repair_20261119.selection import quality


def read_rows(path):
    # U+2028 inside a JSON string is not a physical JSONL record boundary.
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def indexed(rows, identities):
    if len(rows) != len(identities) or {row["task_id"] for row in rows} != set(identities):
        raise ValueError("every fixed task must occur exactly once")
    return {row["task_id"]: row for row in rows}


def summarize(predictions, scores):
    expected = len(predictions)
    scored = [row for row in scores if row["status"] == "scored"]
    measured = quality(scored, expected=len(scored)) if scored else {
        "matched_documents": 0, "alignment_f1_macro": 0.0,
        "alignment_f1_times_rouge_l_macro": 0.0,
        "rouge_l_all_questions_zero_for_no_match": 0.0,
        "matched_document_rouge_l": None, "empty_arrays": 0,
    }
    for key in ("alignment_f1_macro", "alignment_f1_times_rouge_l_macro",
                "rouge_l_all_questions_zero_for_no_match"):
        measured[key] *= len(scored) / expected
    completed = sum(row["status"] == "completed" for row in predictions)
    return {
        "questions": expected, "completed_deliveries": completed,
        "failed_deliveries": expected - completed,
        "completion_rate": completed / expected,
        "prediction_status_counts": dict(Counter(row["status"] for row in predictions)),
        "score_status_counts": dict(Counter(row["status"] for row in scores)),
        "scored_questions": len(scored), "quality": measured,
    }


def diagnose(directory):
    manifest = json.loads((directory / "inference/manifest.json").read_text())
    tasks = manifest["task_inputs"]
    identities = [row["task_id"] for row in tasks]
    if not identities or len(set(identities)) != len(identities):
        raise ValueError("manifest must bind unique, nonempty task identities")
    if any(row.get("benchmark") != "clause" for row in tasks):
        raise ValueError("expected a CLAUSE-only cohort")
    predictions = indexed(read_rows(directory / "inference/predictions.jsonl"), identities)
    scores = indexed(read_rows(directory / "scores.jsonl"), identities)
    by_category, by_source = defaultdict(list), defaultdict(list)
    for identity in identities:
        prediction, score = predictions[identity], scores[identity]
        if score["status"] == "scored":
            if prediction["status"] != "completed" or not prediction.get("delivery", "").strip():
                raise ValueError("a scored task must have an original completed delivery")
            # Validate schema/identity, including the zero-match case, before
            # counting it in any aggregate or subgroup.
            quality([score], expected=1)
            if "answer" in score and json.loads(prediction["delivery"]) != score["answer"]:
                raise ValueError("scored answer differs from the original prediction")
        elif score["status"] != "inference_failed" or prediction["status"] == "completed":
            raise ValueError("unresolved scorer errors cannot be converted to zero-reward model failures")
        # Native failures lack private metric metadata. Recover only the public
        # source/category from the saved identity, not from answer contents.
        source, category = identity.split("_", 2)[:2]
        native = score.get("metrics") or {}
        source = native.get("source", source.upper())
        category = native.get("category", category)
        by_source[source].append(identity)
        by_category[category].append(identity)

    def subset(keys):
        return summarize([predictions[key] for key in keys], [scores[key] for key in keys])

    return {
        "purpose": "Fixed-cohort diagnosis only; no checkpoint selection or prediction/score rewriting",
        "denominator_policy": "Every fixed question retained; native inference failure and no match contribute zero to all-question quality",
        "conditional_metric": "matched_document_rouge_l averages only matched documents",
        "source_revision": manifest.get("harness_revision"),
        "all": subset(identities),
        "by_source": {key: subset(value) for key, value in sorted(by_source.items())},
        "by_category": {key: subset(value) for key, value in sorted(by_category.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = diagnose(args.run)
    if args.output.exists():
        raise FileExistsError("choose a fresh diagnostic output; preserve earlier reports")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["all"], allow_nan=False))


if __name__ == "__main__":
    main()
