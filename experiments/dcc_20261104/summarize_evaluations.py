"""Summarize paired native reports without rescoring or dropping failed questions.

Paths live in a private --config: {"datasets": {"NBA": {"kind": "nba",
"base": "/path/base", "final": "/path/final"}, ...}}. Every arm must contain
the complete fixed selection, including its failed rows. Results stay outside Git.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def indexed(rows, expected):
    result = {row["task_id"]: row for row in rows}
    if len(result) != len(rows) or len(result) != expected:
        raise ValueError(f"requires {expected} unique task IDs; got {len(rows)} rows / {len(result)} IDs")
    return result


def read_arm(root, expected=21):
    root = Path(root)
    manifest = read_json(root / "inference/manifest.json")
    inputs = indexed(manifest["task_inputs"], expected)
    if any(row.get("split") != "test" or not row.get("input_sha256") for row in inputs.values()):
        raise ValueError("requires held-out inputs with recorded public-input fingerprints")
    predictions = indexed([json.loads(s) for s in (root / "inference/predictions.jsonl").read_text().splitlines()], expected)
    candidates = list(root.glob("scoring-*/scores.jsonl"))
    if len(candidates) != 1:
        raise ValueError(f"requires one unambiguous native scoring run: {root}")
    scores = indexed([json.loads(s) for s in candidates[0].read_text().splitlines()], expected)
    if set(inputs) != set(predictions) or set(inputs) != set(scores):
        raise ValueError("input, prediction and score task IDs differ")
    for key, row in predictions.items():
        if row.get("input_sha256") != inputs[key]["input_sha256"]:
            raise ValueError(f"prediction public input differs: {key}")
    report = read_json(root / "report.json")
    scored = sum(row["status"] == "scored" for row in scores.values())
    if report["expected_tasks"] != expected or report["status_counts"].get("scored", 0) != scored:
        raise ValueError("native report and per-question counts differ")
    return {"root": root, "manifest": manifest, "inputs": inputs, "predictions": predictions,
            "scores": scores, "report": report, "protocol": read_json(root / "repair-protocol.json")}


def arm_summary(arm, kind):
    scores = list(arm["scores"].values())
    scored = [row for row in scores if row["status"] == "scored"]
    total = len(scores)
    summary = {
        "run": arm["root"].name,
        "completed_updates": arm["protocol"]["completed_updates"],
        "expected": total, "scored": len(scored), "failed": total - len(scored),
        "inference_status_counts": dict(Counter(r["status"] for r in arm["predictions"].values())),
        "native_report_status": arm["report"]["status"],
        "native_report": str(arm["root"] / "report.json"),
        "evaluation_finished": (arm["root"] / "EVALUATION_COMPLETE").is_file(),
        "protocol": arm["protocol"],
    }
    aggregate = next(iter(arm["report"]["benchmarks"].values()))["aggregate"]
    if kind == "nba":
        correct = sum(row["metrics"]["accuracy"] for row in scored)
        summary["correct"] = correct
        summary["accuracy_all_selected"] = correct / total
        summary["accuracy_scored_only"] = correct / len(scored) if scored else None
    elif kind == "finauditing":
        summary["subtasks"] = aggregate["datasets"]
        summary["subtask_expected"] = {
            name: sum(key.startswith("finauditing-" + name + "-") for key in arm["inputs"])
            for name in ("finre", "finsm", "finmr")
        }
        if sum(summary["subtask_expected"].values()) != total:
            raise ValueError("unrecognized FinAuditing task ID")
    elif kind == "clause":
        summary["conditional_metrics"] = aggregate["all_documents_macro"]
        summary["metric_scope"] = "miss/extra: scored documents; text metrics: matched documents only"
    else:
        raise ValueError(f"unknown dataset kind: {kind}")
    return summary


def summarize(config):
    summary = {"generated_at": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    rows = []
    safe_metrics = {"accuracy", "complexity", "judge_label", "n", "m", "FN", "FP", "miss", "extra",
                    "matched_groups", "text_scores", "dataset"}
    for name, spec in config["datasets"].items():
        arms = {label: read_arm(spec[label], spec.get("expected", 21)) for label in ("base", "final")}
        comparable = [{k: v for k, v in a["manifest"].items() if k != "central_adapter"} for a in arms.values()]
        if comparable[0] != comparable[1]:
            raise ValueError(f"{name}: paired questions or inference settings differ")
        for key in ("source_revision", "native_revision"):
            if arms["base"]["protocol"][key] != arms["final"]["protocol"][key]:
                raise ValueError(f"{name}: paired {key} differs")
        if arms["base"]["manifest"]["central_adapter"] is not None or not arms["final"]["manifest"]["central_adapter"]:
            raise ValueError(f"{name}: requires base and Central LoRA arms")
        if arms["final"]["protocol"]["completed_updates"] != spec.get("updates", 50):
            raise ValueError(f"{name}: final adapter update count differs")
        summary["datasets"][name] = {"kind": spec["kind"], "paired_inputs_and_settings_verified": True,
            "settings": {k: v for k, v in comparable[0].items() if k not in {"task_inputs", "execution_guidance"}},
            **{label: arm_summary(arm, spec["kind"]) for label, arm in arms.items()}}
        for label, arm in arms.items():
            for key, prediction in arm["predictions"].items():
                score = arm["scores"][key]
                metrics = {k: v for k, v in score.get("metrics", {}).items() if k in safe_metrics}
                delivery = prediction.get("delivery")
                try:
                    parsed = json.loads(delivery) if isinstance(delivery, str) else None
                except ValueError:
                    parsed = None
                rows.append({"dataset": name, "arm": label, "task_id": key,
                    "input_sha256": prediction["input_sha256"], "inference_status": prediction["status"],
                    "score_status": score["status"], "inference_attempt": prediction.get("inference_attempt", 1),
                    "delivery_characters": len(delivery) if isinstance(delivery, str) else 0,
                    "empty_json_array": isinstance(parsed, list) and not parsed,
                    "metrics_json": json.dumps(metrics, ensure_ascii=False)})
    return summary, rows


def markdown(summary):
    interim = any(d["final"]["completed_updates"] != 50 for d in summary["datasets"].values())
    title = "Interim fixed held-out evaluation" if interim else "Fixed held-out evaluation"
    lines = ["# " + title, "", "Each arm attempts the same 21 selected questions. Failed deliveries remain in the selection.", "",
        "| Dataset / metric | Base | Central LoRA |", "|---|---:|---:|"]
    for name, dataset in summary["datasets"].items():
        a, b = dataset["base"], dataset["final"]
        if b["completed_updates"] != 50:
            name += f" ({b['completed_updates']} updates; intermediate)"
        lines.append(f"| {name}: scored / selected | {a['scored']}/{a['expected']} | {b['scored']}/{b['expected']} |")
        if dataset["kind"] == "nba":
            lines.append(f"| {name}: correct / all selected | {a['correct']:g}/{a['expected']} ({a['accuracy_all_selected']:.2%}) | {b['correct']:g}/{b['expected']} ({b['accuracy_all_selected']:.2%}) |")
        elif dataset["kind"] == "finauditing":
            for subtask, metric in [("finre", "accuracy"), ("finsm", "HR@avg"), ("finmr", "ACC(%)")]:
                values = []
                for arm in (a, b):
                    data = arm["subtasks"]["finauditing_" + subtask]
                    value = data["official_metrics"][metric]
                    formatted = f"{value:.2%}" if subtask == "finre" else str(value) + ("%" if subtask == "finmr" else "")
                    values.append(f"{formatted} ({data['evaluated_samples']}/{arm['subtask_expected'][subtask]} scored)")
                lines.append(f"| {name} {subtask}: {metric} | {values[0]} | {values[1]} |")
            empty = []
            for arm in (a, b):
                data = arm["subtasks"]["finauditing_finsm"]
                empty.append(f"{data['n_empty_predictions']}/{data['evaluated_samples']}")
            lines.append(f"| {name} finsm: empty parsed predictions / scored | {empty[0]} | {empty[1]} |")
        elif dataset["kind"] == "clause":
            for metric in ("miss", "extra"):
                lines.append(f"| {name}: {metric}, scored documents only | {a['conditional_metrics'][metric]:.4f} | {b['conditional_metrics'][metric]:.4f} |")
    lines += ["", "FinAuditing subtasks use different metrics; there is no combined accuracy. Scored includes empty or incorrect predictions accepted by the native scorer. FinMR uses the official prompt with a custom Qwen3 judge, rather than the original gpt-5-mini.",
        "", "CLAUSE miss and extra are conditional on scored documents, and lower is better. The two arms may score different subsets. Text similarities use only matched documents; consult summary.json for their smaller denominators.",
        "", "Incomplete native reports retain evaluation_failed status. EVALUATION_COMPLETE means all selected attempts and scoring finished, including failed answers.", "", "## Runs", ""]
    for name, dataset in summary["datasets"].items():
        for label in ("base", "final"):
            arm = dataset[label]
            lines.append(f"- {name} {label}: {arm['run']}; updates={arm['completed_updates']}; failures={arm['failed']}; statuses={json.dumps(arm['inference_status_counts'])}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary, rows = summarize(read_json(args.config))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (args.output / "summary.md").write_text(markdown(summary))
    with (args.output / "per-question.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output / "summary.md")


if __name__ == "__main__":
    main()
