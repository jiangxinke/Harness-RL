"""Merge disjoint full-test shards without regenerating or judging answers.

Report selected-question accuracy and coverage by NBA source complexity, Fin
subtask and CLAUSE category. Existing training IDs are disclosed separately.
Official conditional metrics are recomputed from cached per-question scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def index_unique(values, key):
    result = {}
    for row in values:
        identity = row[key]
        if identity in result:
            raise ValueError(f"duplicate {key}: {identity}")
        result[identity] = row
    return result


def empty_json_array(text):
    try:
        return json.loads(text) == []
    except (ValueError, TypeError):
        return False


def stratum(identity, kind):
    if kind == "nba":
        match = re.fullmatch(r"rulearena-nba-comp([012])-\d+", identity)
        if match is None:
            raise ValueError("unrecognized NBA source complexity")
        return f"Level {int(match[1]) + 1} (complexity {match[1]})"
    if kind == "finauditing":
        match = re.fullmatch(r"finauditing-(finre|finsm|finmr)-\d+", identity)
        if match is None:
            raise ValueError("unrecognized FinAuditing subtask")
        return {"finre": "FinRE", "finsm": "FinSM", "finmr": "FinMR"}[match[1]]
    match = re.match(r"(cuad|nli)_([^_]+)_", identity)
    if match is None:
        raise ValueError("unrecognized CLAUSE category")
    return match[1].upper() + "/" + match[2]


def group_summary(identities, predictions, scores, kind):
    total = len(identities)
    scored = [scores[key] for key in identities if scores[key].get("status") == "scored"]
    metrics = [row["metrics"] for row in scored]
    result = {
        "selected": total, "predictions": len(identities), "scored": len(scored),
        "delivered": sum(predictions[key]["status"] == "completed" for key in identities),
        "inference_status_counts": dict(Counter(predictions[key]["status"] for key in identities)),
        "scoring_status_counts": dict(Counter(scores[key]["status"] for key in identities)),
        "empty_text": sum(not predictions[key].get("delivery", "").strip() for key in identities),
        "empty_json_arrays": sum(empty_json_array(predictions[key].get("delivery", "")) for key in identities),
    }
    result["completion_rate"] = result["delivered"] / total if total else None
    if kind == "nba":
        correct = sum(float(metric["accuracy"]) for metric in metrics)
        result.update(correct=correct, accuracy=correct / total if total else None,
                      scored_accuracy=correct / len(metrics) if metrics else None)
    elif kind == "finauditing":
        from dcc_harness.evaluation.dcc.finauditing import (
            _finmr_aggregate,
            _finre_aggregate,
            _finsm_aggregate,
        )
        official = {}
        for dataset, aggregate in (("finre", _finre_aggregate), ("finsm", _finsm_aggregate),
                                   ("finmr", _finmr_aggregate)):
            selected = [key for key in identities if f"-{dataset}-" in key]
            values = [metric for metric in metrics if metric["dataset"] == "finauditing_" + dataset]
            if not selected:
                continue
            report = aggregate(values, {}, SimpleNamespace(provenance={})) if values else {}
            entry = {"selected": len(selected), "scored": len(values), "conditional_official_metrics": report}
            if dataset in {"finre", "finmr"}:
                correct = sum(float(value["accuracy"]) if dataset == "finre" else value["judge_label"] == "A"
                              for value in values)
                entry.update(correct=correct, accuracy=correct / len(selected))
            official[dataset] = entry
        result["subtasks"] = official
    elif metrics:
        from dcc_harness.clause_metrics import aggregate_documents
        result["conditional_official_metrics"] = aggregate_documents(metrics)
    return result


def load_arm(paths, expected):
    predictions, scores, manifests, provenance, protocols = [], [], [], [], []
    for path in map(Path, paths):
        if not (path / "EVALUATION_COMPLETE").is_file():
            raise ValueError(f"evaluation is incomplete: {path.name}")
        manifest = json.loads((path / "inference/manifest.json").read_text())
        part = rows(path / "inference/predictions.jsonl")
        expected_part = {entry["task_id"]: entry for entry in manifest["task_inputs"]}
        if set(expected_part) != {entry["task_id"] for entry in part}:
            raise ValueError("shard manifest and predictions differ")
        for entry in part:
            if entry["input_sha256"] != expected_part[entry["task_id"]]["input_sha256"]:
                raise ValueError("prediction public-input fingerprint differs")
        predictions.extend(part)
        scores.extend(rows(path / "scores.jsonl"))
        manifests.append(manifest)
        provenance.append(json.loads((path / "report.json").read_text()).get("evaluation_provenance", {}))
        protocols.append(json.loads((path / "protocol-provenance.json").read_text()))
    predictions = index_unique(predictions, "task_id")
    scores = index_unique(scores, "task_id")
    if set(predictions) != set(expected) or set(scores) != set(expected):
        raise ValueError("full evaluation has missing or foreign questions")
    setting_keys = ("context_tokens", "max_response_tokens", "temperature", "top_p", "top_k", "min_p", "seed", "enable_thinking",
                    "frozen_enable_thinking", "max_iterations", "recovery_limits", "prefetch_public_sources",
                    "execution_guidance_sha256", "guidance_delivery", "clause_quote_review", "clause_semantic_review")
    legacy_sampling = {"top_p": 1.0, "top_k": None, "min_p": None}
    settings = {key: manifests[0].get(key, legacy_sampling.get(key)) for key in setting_keys}
    if any({key: manifest.get(key, legacy_sampling.get(key)) for key in setting_keys} != settings for manifest in manifests):
        raise ValueError("generation protocol differs across shards")
    execution_keys = ("root_revision", "version", "dataset", "arm", "training_performed", "adapter_updates")
    execution = {key: protocols[0].get(key) for key in execution_keys}
    if not re.fullmatch(r"[0-9a-f]{40}", execution.get("root_revision") or ""):
        raise ValueError("full evaluation requires a pinned source revision")
    if any({key: protocol.get(key) for key in execution_keys} != execution for protocol in protocols):
        raise ValueError("execution source or model arm differs across shards")
    if execution["training_performed"] is not False:
        raise ValueError("full evaluation must not include new training")
    if (any(protocol.get("full_selection_count") != len(expected)
            or protocol.get("shard_count") != len(paths) for protocol in protocols)
            or {protocol.get("shard_index") for protocol in protocols} != set(range(len(paths)))):
        raise ValueError("full evaluation shard provenance differs from selection")
    settings.update(source_revision=execution["root_revision"], execution_version=execution["version"])
    return predictions, scores, settings, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    result, question_rows = {}, []
    lines = ["# Full evaluation", "", "No training was run for this evaluation. Failed questions remain in selected-question denominators.",
             "NBA Level 1/2/3 correspond to source complexity 0/1/2. FinMR uses the judge recorded in scoring provenance.", ""]
    for name, dataset in config["datasets"].items():
        selection = json.loads(Path(dataset["selection"]).read_text())
        if selection.get("selection_mode") != "full-test":
            raise ValueError("full report requires full-test selections")
        identities = selection["ids"]
        if len(identities) != len(set(identities)):
            raise ValueError("selection contains duplicate IDs")
        trained = {row["id"] for row in rows(dataset["training_source"])} if dataset.get("training_source") else set()
        arms, paired = {}, {}
        for arm, paths in dataset["arms"].items():
            predictions, scores, settings, provenance = load_arm(paths, identities)
            paired[arm] = (predictions, settings)
            groups = {"all": identities, "previously_trained": [key for key in identities if key in trained],
                      "unseen": [key for key in identities if key not in trained]}
            for key in identities:
                groups.setdefault(stratum(key, dataset["kind"]), []).append(key)
            arms[arm] = {"settings": settings, "scoring_provenance": provenance,
                         "groups": {group: group_summary(keys, predictions, scores, dataset["kind"])
                                    for group, keys in groups.items() if keys}}
            lines.extend([f"## {name} / {arm}", "", "| Group | Selected | Delivered | Scored | Accuracy |",
                          "|---|---:|---:|---:|---:|"])
            for group, summary in arms[arm]["groups"].items():
                accuracy = summary.get("accuracy")
                if accuracy is None and len(summary.get("subtasks", {})) == 1:
                    accuracy = next(iter(summary["subtasks"].values())).get("accuracy")
                shown = f"{100 * accuracy:.2f}%" if accuracy is not None else "see native metrics"
                lines.append(f"| {group} | {summary['selected']} | {summary['delivered']} | {summary['scored']} | {shown} |")
            lines.append("")
            overall = arms[arm]["groups"]["all"]
            lines.extend(["| Delivery diagnostic | Count |", "|---|---:|",
                          f"| Completed | {overall['delivered']} / {overall['selected']} |",
                          f"| Empty text (including failed deliveries) | {overall['empty_text']} |",
                          f"| Literal empty JSON arrays | {overall['empty_json_arrays']} |"])
            for status, count in sorted(overall["inference_status_counts"].items()):
                if status != "completed":
                    lines.append(f"| {status} | {count} |")
            lines.extend(["", "An empty array is not automatically an error; source verification and native scoring determine its validity.", ""])
            if dataset["kind"] == "finauditing":
                lines.extend(["| Subtask | Selected | Scored | Correct / selected |", "|---|---:|---:|---:|"])
                for subtask, entry in overall["subtasks"].items():
                    accuracy = (f"{entry['correct']:g}/{entry['selected']} ({100 * entry['accuracy']:.2f}%)"
                                if "accuracy" in entry else "see native metrics")
                    lines.append(f"| {subtask} | {entry['selected']} | {entry['scored']} | {accuracy} |")
                lines.extend(["", "Native FinSM/FinMR metrics below are conditional on the disclosed scored counts.", "",
                              "| Subtask | Native metric | Value |", "|---|---|---:|"])
                for subtask, entry in overall["subtasks"].items():
                    if subtask == "finre":
                        continue
                    for metric, value in entry["conditional_official_metrics"].get("official_metrics", {}).items():
                        if isinstance(value, (str, int, float)):
                            lines.append(f"| {subtask} | {metric} | {value} |")
                lines.append("")
            elif dataset["kind"] == "clause":
                lines.extend(["Native CLAUSE metrics retain their scored-document and matched-document denominators.", "",
                              "| Group | Scored documents | Miss | Extra | Text-score documents |",
                              "|---|---:|---:|---:|---:|"])
                for group, entry in arms[arm]["groups"].items():
                    native = entry.get("conditional_official_metrics", {}).get("all_documents_macro", {})
                    lines.append(f"| {group} | {native.get('documents', 0)} | {native.get('miss')} | {native.get('extra')} | {native.get('text_score_documents', 0)} |")
                native = overall.get("conditional_official_metrics", {}).get("all_documents_macro", {})
                lines.extend(["", "| Conditional text metric | Value |", "|---|---:|"])
                for metric, value in native.get("text_scores", {}).items():
                    lines.append(f"| {metric} | {value} |")
                lines.append("")
            for key in identities:
                metric = scores[key].get("metrics", {})
                question_rows.append({"dataset": name, "arm": arm, "task_id": key,
                                      "stratum": stratum(key, dataset["kind"]), "previously_trained": key in trained,
                                      "inference_status": predictions[key]["status"], "score_status": scores[key]["status"],
                                      "accuracy": metric.get("accuracy"), "judge_label": metric.get("judge_label"),
                                      "empty_array": empty_json_array(predictions[key].get("delivery", ""))})
        if len(paired) == 2:
            first, second = paired.values()
            if first[1] != second[1] or any(first[0][key]["input_sha256"] != second[0][key]["input_sha256"] for key in identities):
                raise ValueError("paired arms differ in public input or generation settings")
        result[name] = arms
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    with (args.output / "per-question.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(question_rows[0]))
        writer.writeheader()
        writer.writerows(question_rows)
    (args.output / "RESULTS_COMPLETE").write_text("Complete question coverage verified across disjoint shards.\n")


if __name__ == "__main__":
    main()
