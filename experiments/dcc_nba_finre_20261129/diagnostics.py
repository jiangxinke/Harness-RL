"""Read-only, host-only diagnostics for completed NBA/FinRE validation runs.

Example: python -m experiments.dcc_nba_finre_20261129.diagnostics \
  --summary raw=/path/to/raw/summary.json --summary rl=/path/to/rl/summary.json \
  --compare raw,rl --output /tmp/validation-diagnostics.json

No inference, scoring, checkpoint selection or test access occurs here. Native
scores stay authoritative and every policy failure remains in its denominator.
Only aggregate statistics are emitted; question text, IDs and per-item labels
never enter the output. ``--prior`` optionally supplies a JSON object mapping
dataset names to fixed class counts/probabilities from training-only evidence.
Otherwise the prior is derived from the validation bundle and its train sibling.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from experiments.dcc_nba_finre_20261129 import selection as native

DATASETS = {"nba": "rulearena_nba", "finre": "finauditing_finre"}
CLASSES = {
    "nba": ("False", "True"),
    "finre": ("CombinationErr", "Inappropriateness", "Reversal"),
}


def _unique(rows, key="id"):
    result = {}
    for row in rows:
        if row[key] in result:
            raise ValueError("duplicate identity in diagnostic evidence")
        result[row[key]] = row
    return result


def _class(name, value):
    if name == "nba" and type(value) is bool:
        return str(value)
    if name == "finre" and value in CLASSES[name]:
        return value
    raise ValueError("unsupported diagnostic gold class")


def _bundle(path, name):
    """Private labels are consumed on this host, never sent to any model."""
    path = Path(path).resolve()
    manifest = native.read(path / "manifest.json")
    for filename, field in (
        ("private/gold.jsonl", "gold_sha256"),
        ("public/samples.jsonl", "public_sha256"),
    ):
        if native.sha256(path / filename) != manifest[field]:
            raise ValueError("bundle fingerprint differs from its manifest")
    gold = _unique(
        row
        for row in native.rows(path / "private/gold.jsonl")
        if row["dataset"] == DATASETS[name]
    )
    samples = _unique(
        row
        for row in native.rows(path / "public/samples.jsonl")
        if row["dataset"] == DATASETS[name]
    )
    tasks = _unique(
        row for row in native.rows(path / "public/tasks.jsonl") if row["id"] in gold
    )
    if not gold or set(gold) != set(samples) or set(gold) != set(tasks):
        raise ValueError("bundle gold/public task inventories differ")
    if any(not task.get("group_id") for task in tasks.values()):
        raise ValueError("document group identity is missing")
    return {
        "path": str(path),
        "manifest": manifest,
        "classes": {
            key: _class(name, row["gold"]["answer"]) for key, row in gold.items()
        },
        "groups": {key: row["group_id"] for key, row in tasks.items()},
        "documents": {
            doc["sha256"] for row in samples.values() for doc in row["documents"]
        },
    }


def _prior(name, counts):
    if (
        set(counts) != set(CLASSES[name])
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v < 0
            for v in counts.values()
        )
        or not sum(counts.values())
        or not math.isfinite(sum(counts.values()))
    ):
        raise ValueError("prior requires finite nonnegative mass for every class")
    total = sum(counts.values())
    return {key: counts[key] / total for key in CLASSES[name]}


def _predicted_class(name, score, prediction):
    if score["status"] == "inference_failed":
        return "failed"
    if name == "finre":
        value = score["metrics"].get("predicted_label")
        return value if value in CLASSES[name] else "invalid"
    # NBA's native scorer supplies exact substring success, not a decision
    # parser. This marker-only confusion is descriptive and never rescored.
    markers = set(
        re.findall(
            r"\bAnswer:\s*(True|False)\b",
            prediction.get("delivery", "").replace("**", ""),
        )
    )
    return (
        next(iter(markers))
        if len(markers) == 1
        else ("ambiguous" if markers else "invalid")
    )


def _aggregate(name, values, scores, predictions, bundle, prior):
    classes = bundle["classes"]
    counts = Counter(classes.values())
    if any(not counts[c] for c in CLASSES[name]):
        raise ValueError("validation must contain each reported class")
    columns = (*CLASSES[name], "invalid", "ambiguous", "failed")
    confusion = {c: dict.fromkeys(columns, 0) for c in CLASSES[name]}
    group_values = defaultdict(list)
    group_classes = defaultdict(set)
    for key, target in classes.items():
        score = scores[key]
        if (
            name == "finre"
            and score["status"] == "scored"
            and score["metrics"].get("gold_label") != target
        ):
            raise ValueError("native class binding differs from bundle gold")
        confusion[target][_predicted_class(name, score, predictions[key])] += 1
        group_values[bundle["groups"][key]].append(values[key])
        group_classes[target].add(bundle["groups"][key])
    per_class = {}
    for target in CLASSES[name]:
        correct = sum(values[key] for key, c in classes.items() if c == target)
        per_class[target] = {
            "questions": counts[target],
            "correct": correct,
            "recall": correct / counts[target],
            "failed": confusion[target]["failed"],
            "document_groups": len(group_classes[target]),
        }
    n = len(values)
    failures = sum(row["status"] == "inference_failed" for row in scores.values())
    group_sizes = Counter(len(items) for items in group_values.values())
    return {
        "questions": n,
        "correct": sum(values.values()),
        "native_accuracy": sum(values.values()) / n,
        "class_recall_definition": "native_exact_success_rate_conditioned_on_gold_class",
        "classes": per_class,
        "confusion_matrix": confusion,
        "confusion_definition": (
            "Native predicted_label; failed inference and invalid completed outputs have separate columns."
            if name == "finre"
            else "Unique Answer boolean marker; descriptive only, distinct from native exact success."
        ),
        "macro_recall": sum(c["recall"] for c in per_class.values()) / len(per_class),
        "fixed_training_prior": prior,
        "training_prior_weighted_recall": sum(
            prior[c] * per_class[c]["recall"] for c in CLASSES[name]
        ),
        "one_correct_weighted_change": {c: prior[c] / counts[c] for c in CLASSES[name]},
        "question_weight_effective_n_ignoring_group_dependence": 1
        / sum(prior[c] ** 2 / counts[c] for c in CLASSES[name]),
        "document_groups": {
            "count": len(group_values),
            "group_count_by_question_count": {
                str(size): count for size, count in sorted(group_sizes.items())
            },
            "equal_group_native_accuracy": sum(
                sum(items) / len(items) for items in group_values.values()
            )
            / len(group_values),
        },
        "policy_failures": failures,
        "failure_rate": failures / n,
        "prediction_status_counts": dict(
            Counter(p["status"] for p in predictions.values())
        ),
    }


def diagnose(summary_path, *, priors=None, expected_counts=None):
    """Return aggregate output and private in-memory evidence for paired checks."""
    summary = native.read(summary_path)
    # Reject held-out test before opening recipe, bundle labels or test files.
    if summary.get("provenance", {}).get("phase") != "validation":
        raise ValueError(
            "diagnostics accepts validation only; held-out test is unsupported"
        )
    loaded = native.load_evaluation(
        summary_path, "validation", expected_counts=expected_counts
    )
    recipe = native.read(summary["provenance"]["recipe"])
    report = {
        "summary": str(Path(summary_path).resolve()),
        "phase": "validation",
        "artifact_snapshot_sha256": loaded["artifact_snapshot_sha256"],
        "datasets": {},
        "prior_evidence": {},
    }
    for name in native.NAMES:
        entry = recipe["evaluation"][name]["validation"]
        bundle = _bundle(entry["bundle"], name)
        if set(bundle["classes"]) != set(loaded["identities"][name]):
            raise ValueError("validation bundle differs from frozen full selection")
        if bundle["groups"] != {
            task["id"]: task["group_id"] for task in loaded["tasks"][name]
        }:
            raise ValueError("bundle groups differ from frozen public selection")
        for scorer in loaded["scorers"][name].values():
            if (
                Path(scorer["bundle"]).resolve() != Path(bundle["path"])
                or scorer["gold_sha256"] != bundle["manifest"]["gold_sha256"]
                or scorer["public_sha256"] != bundle["manifest"]["public_sha256"]
            ):
                raise ValueError("native scorer bundle binding differs")
        if priors is not None:
            prior = _prior(name, priors[name])
            evidence = {
                "origin": "explicit_fixed_training_only_prior",
                "counts_or_mass": priors[name],
            }
        else:
            train = _bundle(Path(bundle["path"]).parent / "train", name)
            if (
                set(train["classes"]) & set(bundle["classes"])
                or set(train["groups"].values()) & set(bundle["groups"].values())
                or train["documents"] & bundle["documents"]
            ):
                raise ValueError("training and validation task/group/document overlap")
            counts = Counter(train["classes"].values()) + Counter(
                bundle["classes"].values()
            )
            prior = _prior(name, counts)
            evidence = {
                "origin": "original_training_region_train_plus_validation",
                "training_questions": len(train["classes"]),
                "validation_questions": len(bundle["classes"]),
                "class_counts": dict(counts),
                "task_group_document_overlap": 0,
                "train_gold_sha256": train["manifest"]["gold_sha256"],
                "validation_gold_sha256": bundle["manifest"]["gold_sha256"],
            }
        predictions, scores = {}, {}
        for shard in summary["provenance"]["shards"][name]:
            predictions.update(
                native.index_unique(
                    native.rows(Path(shard) / "inference/predictions.jsonl")
                )
            )
            scores.update(
                native.index_unique(native.rows(Path(shard) / "scores.jsonl"))
            )
        report["datasets"][name] = _aggregate(
            name, loaded["datasets"][name]["values"], scores, predictions, bundle, prior
        )
        report["prior_evidence"][name] = evidence
    return report, loaded


def compare(first, second):
    """Second-run wins/losses, keeping every exact native question and failure."""
    native.require_same_protocol([first, second])
    result = {}
    for name in native.NAMES:
        a = first["datasets"][name]["values"]
        b = second["datasets"][name]["values"]
        wins = sum(b[k] > a[k] for k in a)
        losses = sum(b[k] < a[k] for k in a)
        result[name] = {
            "questions": len(a),
            "second_wins": wins,
            "second_losses": losses,
            "both_correct": sum(a[k] == b[k] == 1 for k in a),
            "both_wrong": sum(a[k] == b[k] == 0 for k in a),
            "correctness_flips": wins + losses,
            "correctness_flip_rate": (wins + losses) / len(a),
            "native_accuracy_change": (wins - losses) / len(a),
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", action="append", required=True, metavar="LABEL=PATH"
    )
    parser.add_argument("--compare", action="append", metavar="FIRST,SECOND")
    parser.add_argument(
        "--prior", type=Path, help="fixed training-only class mass JSON"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    priors = native.read(args.prior) if args.prior else None
    evaluations, private = {}, {}
    for value in args.summary:
        label, separator, path = value.partition("=")
        if (
            not separator
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", label)
            or label in evaluations
        ):
            parser.error("--summary requires a unique plain LABEL=PATH")
        evaluations[label], private[label] = diagnose(path, priors=priors)
    pairs = (
        [value.split(",") for value in args.compare]
        if args.compare
        else list(combinations(private, 2))
    )
    comparisons = {}
    for pair in pairs:
        if (
            len(pair) != 2
            or any(label not in private for label in pair)
            or pair[0] == pair[1]
        ):
            parser.error("--compare requires two different supplied labels")
        comparisons[pair[0] + "_vs_" + pair[1]] = compare(
            *(private[label] for label in pair)
        )
    result = {
        "version": "nba-finre-validation-diagnostics-v1",
        "limitations": [
            "Training-prior weighting is descriptive, not an estimate of held-out test accuracy.",
            "Small document/class groups and repeated checkpoint selection limit generalization claims.",
            "No question text, task lists, or per-question labels are emitted.",
        ],
        "evaluations": evaluations,
        "comparisons": comparisons,
    }
    # Exclusive creation prevents accidental replacement of an earlier audit.
    native.write_new(args.output, result)
    print(
        json.dumps(
            {"output": str(args.output.resolve()), "evaluations": list(evaluations)}
        )
    )


if __name__ == "__main__":
    main()
