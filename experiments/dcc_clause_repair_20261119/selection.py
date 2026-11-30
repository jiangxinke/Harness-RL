"""CLAUSE checkpoint gates: a conditional text score cannot hide lost coverage."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

PROVENANCE_KEYS = (
    "task_inputs", "delivery_contract", "mode", "context_tokens", "max_response_tokens", "frozen_model",
    "temperature", "top_p", "top_k", "min_p", "seed", "enable_thinking", "frozen_enable_thinking", "frozen_repetition_penalty",
    "max_iterations", "episode_timeout_seconds", "episode_deadline_policy", "infrastructure_retries",
    "recovery_limits", "prefetch_public_sources", "execution_guidance_sha256", "guidance_delivery", "clause_quote_review", "clause_semantic_review", "clause_syntax_grammar", "clause_syntax_grammar_backend", "clause_capped_repetition_feedback", "clause_source_ready_no_reread", "clause_compact_reporter", "harness_revision",
)


def quality(scores, expected=21):
    if len(scores) != expected or len({row["task_id"] for row in scores}) != expected:
        raise ValueError("CLAUSE scoring must cover every fixed question exactly once")
    if any(row["status"] != "scored" for row in scores):
        raise ValueError("all fixed questions must have completed native scores")
    metrics = [row["metrics"] for row in scores]
    f1s = []
    weighted_scores = []
    for row in metrics:
        n, m = row["n"], row["m"]
        if any(not isinstance(row[key], (int, float)) or not math.isfinite(row[key])
               or row[key] < 0 for key in ("n", "m", "FP", "FN")):
            raise ValueError("alignment counts must be finite and nonnegative")
        if row["FP"] > m or row["FN"] > n:
            raise ValueError("alignment errors exceed their denominators")
        rouge = (row.get("text_scores") or {}).get("rouge-l", 0.0)
        if not isinstance(rouge, (int, float)) or not math.isfinite(rouge) or not 0 <= rouge <= 1:
            raise ValueError("ROUGE-L must be finite and within [0, 1]")
        precision = (m - row["FP"]) / m if m else 0.0
        recall = (n - row["FN"]) / n if n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        weighted_scores.append(f1 * (row.get("text_scores") or {}).get("rouge-l", 0.0))
    matched = [row["text_scores"]["rouge-l"] for row in metrics if row.get("text_scores")]
    return {
        "matched_documents": len(matched),
        "alignment_f1_macro": statistics.mean(f1s),
        "alignment_f1_times_rouge_l_macro": statistics.mean(weighted_scores),
        "rouge_l_all_questions_zero_for_no_match": statistics.mean((row.get("text_scores") or {}).get("rouge-l", 0.0) for row in metrics),
        "matched_document_rouge_l": statistics.mean(matched) if matched else None,
        "empty_arrays": sum(row["m"] == 0 for row in metrics),
    }


def choose_checkpoint(baseline, candidates):
    """Return no selection when every checkpoint regresses on a protected metric.

    Inputs must come from the same fixed validation questions and workflow.
    Test scores must never enter checkpoint selection. Callers bind identities
    before reducing native score rows with quality().
    """
    protected = ("matched_documents", "alignment_f1_macro", "rouge_l_all_questions_zero_for_no_match", "matched_document_rouge_l")
    objective = "alignment_f1_times_rouge_l_macro"
    accepted = [item for item in candidates if item["quality"].get("empty_arrays", 0) <= baseline.get("empty_arrays", 0)
        and item["quality"][objective] > baseline.get(objective, 0.0) + 1e-12 and all(
        (item["quality"].get(key) or 0.0) + 1e-12 >= (baseline.get(key) or 0.0) for key in protected
    )]
    if not accepted:
        return None
    return max(accepted, key=lambda item: (
        item["quality"]["alignment_f1_times_rouge_l_macro"],
        item["quality"]["rouge_l_all_questions_zero_for_no_match"],
        item["quality"]["matched_document_rouge_l"] or 0.0,
        -item["step"],
    ))


def load_run(directory, baseline_manifest=None, *, split="validation"):
    manifest = json.loads((directory / "inference/manifest.json").read_text())
    manifest.setdefault("clause_quote_review", False)
    manifest.setdefault("clause_semantic_review", False)
    manifest.setdefault("clause_syntax_grammar", False)
    manifest.setdefault("clause_syntax_grammar_backend", None)
    manifest.setdefault("clause_capped_repetition_feedback", False)
    manifest.setdefault("clause_source_ready_no_reread", False)
    manifest.setdefault("clause_compact_reporter", False)
    manifest.setdefault("guidance_delivery", "legacy-prelude-v1" if manifest.get("execution_guidance_sha256") else "none")
    if baseline_manifest is not None:
        for key in PROVENANCE_KEYS:
            if manifest.get(key) != baseline_manifest.get(key):
                raise ValueError(f"validation runs differ in {key}")
    identities = [item["task_id"] for item in manifest["task_inputs"]]
    if len(identities) != 21 or len(set(identities)) != 21:
        raise ValueError("validation manifest must bind the fixed 21 unique questions")
    if any(item.get("benchmark") != "clause" or item.get("split") != split for item in manifest["task_inputs"]):
        raise ValueError(f"expected only CLAUSE {split} inputs; never select checkpoints on final test")
    # Iterate physical JSONL records: Unicode source separators such as U+2028
    # are legal within quoted evidence and must never become record boundaries.
    with (directory / "inference/predictions.jsonl").open(encoding="utf-8") as stream:
        predictions = [json.loads(line) for line in stream if line.strip()]
    with (directory / "scores.jsonl").open(encoding="utf-8") as stream:
        scores = [json.loads(line) for line in stream if line.strip()]
    if ({row["task_id"] for row in predictions} != set(identities)
            or len(predictions) != len(identities)
            or {row["task_id"] for row in scores} != set(identities)):
        raise ValueError("predictions/scores do not bind the same fixed validation identities")
    if any(row["status"] != "completed" or not row.get("delivery", "").strip() for row in predictions):
        raise ValueError("validation has unfinished or empty native deliveries")
    return manifest, quality(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", action="append", default=[], metavar="STEP=RUN_DIRECTORY")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, baseline = load_run(args.baseline)
    candidates, excluded = [], []
    seen = set()
    for spec in args.candidate:
        number, separator, path = spec.partition("=")
        step = int(number)
        if not separator or step < 1 or step in seen:
            parser.error("candidate steps must be unique positive integers")
        seen.add(step)
        try:
            _, measured = load_run(Path(path), manifest)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            excluded.append({"step": step, "reason": str(exc)})
            continue
        candidates.append({"step": step, "run_directory": path, "quality": measured})
    selected = choose_checkpoint(baseline, candidates)
    result = {"baseline": baseline, "candidates": candidates, "excluded": excluded,
              "selected": selected, "status": "selected" if selected else "no_checkpoint_passed"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "selected_step": selected["step"] if selected else None}))


if __name__ == "__main__":
    main()
