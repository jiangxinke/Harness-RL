"""Evaluate every selected NBA/FinRE task across independent serving replicas."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "dcc_20261104"))
from evaluate import select_tasks
from serving import load_endpoints, route_row


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize(expected, parts):
    predictions, scores = {}, {}
    for path in parts:
        if not (path / "EVALUATION_COMPLETE").is_file():
            raise ValueError("cannot summarize an incomplete shard")
        for target, source in (
            (predictions, path / "inference/predictions.jsonl"),
            (scores, path / "scores.jsonl"),
        ):
            for row in read_rows(source):
                if row["task_id"] in target:
                    raise ValueError("duplicate task across evaluation shards")
                target[row["task_id"]] = row
    tasks = {task.id: task for task in expected}
    if set(predictions) != set(tasks) or set(scores) != set(tasks):
        raise ValueError("missing or foreign task in complete evaluation")
    if any(
        predictions[key]["input_sha256"] != tasks[key].input_sha256() for key in tasks
    ):
        raise ValueError("prediction input differs from the frozen task")
    correct = sum(
        row.get("metrics", {}).get("accuracy", 0)
        for row in scores.values()
        if row["status"] == "scored"
    )
    result = {
        "questions": len(tasks),
        "correct": correct,
        "accuracy": correct / len(tasks),
        "scored": sum(row["status"] == "scored" for row in scores.values()),
        "prediction_status_counts": dict(
            Counter(row["status"] for row in predictions.values())
        ),
        "scoring_status_counts": dict(
            Counter(row["status"] for row in scores.values())
        ),
        "empty_predictions": sum(
            not row.get("delivery", "").strip() for row in predictions.values()
        ),
    }
    metrics = [row["metrics"] for row in scores.values() if row["status"] == "scored"]
    if tasks[next(iter(tasks))].metadata["dcc"]["dataset"] == "finauditing_finre":
        result["confusion_matrix"] = {
            gold: dict(
                Counter(
                    m.get("predicted_label") or "invalid"
                    for m in metrics
                    if m.get("gold_label") == gold
                )
            )
            for gold in ("Reversal", "Inappropriateness", "CombinationErr")
        }
    else:
        import re

        result["complexity"] = {}
        for level in range(3):
            ids = [key for key in tasks if re.search(rf"-comp{level}-", key)]
            count = sum(
                scores[key].get("metrics", {}).get("accuracy", 0)
                for key in ids
                if scores[key]["status"] == "scored"
            )
            result["complexity"][str(level)] = {
                "questions": len(ids),
                "correct": count,
                "accuracy": count / len(ids) if ids else None,
            }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("validation", "test"), default="validation")
    parser.add_argument("--workers-per-shard", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers_per_shard < 1:
        parser.error("workers must be positive")
    recipe = json.loads(args.recipe.read_text())
    if set(recipe["evaluation"]) != {"nba", "finre"}:
        raise ValueError("this protocol requires exactly NBA and FinRE")
    endpoints = load_endpoints(args.endpoints, "unused:1")
    args.output.mkdir(parents=True, exist_ok=True)
    common = Path(__file__).parents[1] / "dcc_20261104/evaluate.py"

    def run(name, spec, index, endpoint):
        phase = spec[args.phase]
        root = args.output / name / ("shard-" + str(index))
        root.mkdir(parents=True, exist_ok=True)
        routed = route_row(
            {"_training_config": spec["config"]}, endpoint["server"], args.local_root
        )
        command = [
            sys.executable,
            str(common),
            "--config",
            routed["_training_config"],
            "--selection",
            phase["selection"],
            "--bundle",
            phase["bundle"],
            "--execution-guidance",
            spec["guidance"],
            "--server",
            endpoint["server"],
            "--output",
            str(root),
            "--local-root",
            str(args.local_root / name / str(index)),
            "--workers",
            str(args.workers_per_shard),
            "--shard-count",
            str(len(endpoints)),
            "--shard-index",
            str(index),
        ]
        if args.adapter:
            command += ["--adapter", str(args.adapter)]
            if endpoint.get("host"):
                command += ["--serving-node", endpoint["host"]]
        with (root / "driver.log").open("a") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        (root / "protocol-provenance.json").write_text(
            json.dumps(
                {
                    "root_revision": os.environ.get("SP_HARNESS_REVISION"),
                    "version": "nba-finre-full-v1",
                    "dataset": name,
                    "arm": "rl" if args.adapter else "raw",
                    "training_performed": False,
                    "adapter_updates": str(args.adapter) if args.adapter else 0,
                    "shard_count": len(endpoints),
                    "shard_index": index,
                    "full_selection_count": phase["count"],
                },
                indent=2,
            )
        )
        return root

    parts = {name: [] for name in recipe["evaluation"]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2 * len(endpoints)) as pool:
        pending = {
            pool.submit(run, name, spec, index, endpoint): name
            for name, spec in recipe["evaluation"].items()
            for index, endpoint in enumerate(endpoints)
        }
        for future in concurrent.futures.as_completed(pending):
            parts[pending[future]].append(future.result())
    result = {
        name: summarize(select_tasks(Path(spec[args.phase]["selection"])), parts[name])
        for name, spec in recipe["evaluation"].items()
    }
    result["provenance"] = {
        "recipe": str(args.recipe),
        "phase": args.phase,
        "adapter": str(args.adapter) if args.adapter else None,
        "retry_policy": "bounded infrastructure retries only; retain all policy failures",
        "shards": {
            name: [str(path) for path in paths] for name, paths in parts.items()
        },
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "EVALUATIONS_COMPLETE").write_text(
        "Every selected task accounted for exactly once.\n"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
