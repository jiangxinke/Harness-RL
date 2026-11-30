"""CLAUSE-only objective with public quotation diagnostics, never score rewriting."""

from __future__ import annotations

import json
from dataclasses import replace


def quotation_diagnostics(document, prediction):
    """Strict contiguous quote rates; multi-span quotes may legitimately miss.

    These diagnostics never filter answers or change the reward. Official
    alignment still owns sentence matching, FP/FN and all evaluation metrics.
    """
    normalized_document = " ".join(document.split())
    texts = [item["text"] for item in prediction]
    count = len(texts)
    return {
        "quote_diagnostic_available": 1,
        "empty_prediction": float(count == 0),
        "finding_count": count,
        "exact_contiguous_quote_rate": sum(text.strip() in document for text in texts) / count if count else 0.0,
        "whitespace_contiguous_quote_rate": sum(" ".join(text.split()) in normalized_document for text in texts) / count if count else 0.0,
        "duplicate_finding_rate": 1 - len(set(texts)) / count if count else 0.0,
    }


def clause_repair_reward(outcome, config):
    from slime_plugins.stackplanner.benchmark_data import clause_reward

    result = clause_reward(outcome, config)
    if result.infrastructure_failure or outcome.status != "completed" or not outcome.final_answer.strip():
        return result
    try:
        prediction = json.loads(outcome.final_answer)
    except (ValueError, TypeError):
        return result
    if not isinstance(prediction, list) or any(
        not isinstance(item, dict) or set(item) != {"text", "explanation"}
        or not isinstance(item["text"], str) or not item["text"].strip()
        or not isinstance(item["explanation"], str)
        for item in prediction
    ):
        return result
    task = outcome.verifier["benchmark_task"]
    if isinstance(task, dict):
        from dcc_harness.data import Task

        task = Task.from_dict(task)
    diagnostics = quotation_diagnostics(task.files[0].text, prediction)
    return replace(result, components={**result.components, **diagnostics})
