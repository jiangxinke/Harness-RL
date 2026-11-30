"""Evaluate one shared adapter on the three pre-registered 21-question sets."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "dcc_20261104"))
from serving import load_endpoints, route_row


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def eligible_for_delivery_recovery(prediction):
    # Transport retries already live in evaluate.py. This additional public
    # rule matches the previous full evaluation, without retrying policy errors.
    return prediction["status"] == "recovery_exhausted"


def summarize_dataset(name, predictions, scores, expected=21):
    if (
        len(predictions) != expected
        or len({p["task_id"] for p in predictions}) != expected
    ):
        raise ValueError(
            "canonical predictions must cover every selected task exactly once"
        )
    if {s["task_id"] for s in scores} != {p["task_id"] for p in predictions}:
        raise ValueError("scores and predictions have different identities")
    scored = [s["metrics"] for s in scores if s["status"] == "scored"]
    result = {
        "questions": expected,
        "prediction_status_counts": dict(Counter(p["status"] for p in predictions)),
        "scored": len(scored),
        "empty_text": sum(not p.get("delivery", "").strip() for p in predictions),
    }
    if name == "clause":
        from dcc_harness.clause_metrics import aggregate_documents

        result["native_metrics"] = aggregate_documents(scored) if scored else {}
        macro = result["native_metrics"].get("all_documents_macro", {})
        result["rouge_l"] = (
            macro.get("text_scores", {}).get("rouge-l")
            if len(scored) == expected
            else None
        )
        result["text_score_documents"] = macro.get("text_score_documents", 0)
        # Show all-question coverage as well; do not present a conditional
        # matched-document metric as accuracy over 21 tasks.
        result["rouge_l_all_questions_zero_for_no_match"] = (
            statistics.mean(
                (s.get("text_scores") or {}).get("rouge-l", 0) for s in scored
            )
            if len(scored) == expected
            else None
        )
    else:
        result["correct"] = sum(s.get("accuracy", 0) for s in scored)
        result["accuracy"] = result["correct"] / expected
        if name == "nba":
            def level_of(score):
                level = (score.get("metrics") or {}).get("complexity")
                if level is None:
                    match = re.search(r"-comp([0-2])-", score["task_id"])
                    if not match:
                        raise ValueError("NBA task has no complexity identity")
                    level = int(match[1])
                return level

            result["levels"] = {
                str(level + 1): {
                    "questions": sum(level_of(s) == level for s in scores),
                    "correct": sum(
                        (s.get("metrics") or {}).get("accuracy", 0)
                        for s in scores
                        if level_of(s) == level and s["status"] == "scored"
                    ),
                }
                for level in range(3)
            }
            for level in result["levels"].values():
                level["accuracy"] = level["correct"] / level["questions"] if level["questions"] else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--endpoints", type=Path, help="private engine list; datasets run on separate replicas")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--serving-node")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--phase", choices=["test", "validation"], default="test")
    parser.add_argument("--workers-per-dataset", type=int, default=4)
    parser.add_argument("--scoring-python", required=True)
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text())
    endpoints = load_endpoints(args.endpoints, args.server, args.serving_node)
    args.output.mkdir(parents=True, exist_ok=True)
    common = Path(__file__).parents[1] / "dcc_20261104/evaluate.py"

    def evaluate(name, spec, endpoint):
        root = args.output / name
        selection = (
            spec["validation_selection"]
            if args.phase == "validation"
            else spec["selection"]
        )
        cfg = json.loads(Path(spec["config"]).read_text())
        routed = route_row({"_training_config": spec["config"]}, endpoint["server"], args.local_root)
        guidance = args.local_root / (name + "-execution-guidance.txt")
        guidance.parent.mkdir(parents=True, exist_ok=True)
        guidance.write_text(cfg["training_prompt_prefix"])
        base = [
            sys.executable,
            str(common),
            "--config",
            routed["_training_config"],
            "--selection",
            selection,
            "--server",
            endpoint["server"],
            "--workers",
            str(args.workers_per_dataset),
            "--local-root",
            str(args.local_root / name),
            "--scoring-device",
            "cpu",
            "--execution-guidance",
            str(guidance),
        ]
        if name == "clause":
            base += ["--scoring-python", args.scoring_python]
        if spec.get("bundle"):
            base += ["--bundle", spec["bundle"]]
        if args.adapter:
            base += ["--adapter", str(args.adapter)]
        if endpoint.get("host"):
            base += ["--serving-node", endpoint["host"]]
        root.mkdir(parents=True, exist_ok=True)
        with (root / "driver.log").open("a") as log:
            subprocess.run(
                [*base, "--output", str(root / "first-pass")],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        predictions = read_rows(root / "first-pass/inference/predictions.jsonl")
        scores = read_rows(root / "first-pass/scores.jsonl")
        primary = {p["task_id"]: p for p in predictions}
        canonical = {
            p["task_id"]: {"prediction": p, "score": s, "phase": "first_pass"}
            for p, s in zip(predictions, scores, strict=True)
        }
        assert all(
            p["task_id"] == s["task_id"]
            for p, s in zip(predictions, scores, strict=True)
        )
        ids = json.loads(Path(selection).read_text())["ids"]
        # One predeclared recovery for native delivery-recovery exhaustion. Never regenerate
        # a completed answer, and never retry based on its correctness score.
        for index, tid in enumerate(ids):
            if not eligible_for_delivery_recovery(primary[tid]):
                continue
            recovery = root / ("failure-recovery-" + str(index))
            with (root / "driver.log").open("a") as log:
                subprocess.run(
                    [
                        *base,
                        "--output",
                        str(recovery),
                        "--shard-count",
                        "21",
                        "--shard-index",
                        str(index),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            pred = read_rows(recovery / "inference/predictions.jsonl")[0]
            score = read_rows(recovery / "scores.jsonl")[0]
            assert pred["task_id"] == score["task_id"] == tid
            canonical[tid] = {
                "prediction": pred,
                "score": score,
                "phase": "failure_recovery",
                "first_pass": canonical[tid],
            }
        with (root / "canonical.jsonl").open("w") as handle:
            for tid in ids:
                handle.write(json.dumps(canonical[tid], ensure_ascii=False) + "\n")
        return summarize_dataset(
            name,
            [canonical[t]["prediction"] for t in ids],
            [canonical[t]["score"] for t in ids],
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(evaluate, name, spec, endpoints[index % len(endpoints)]): name
            for index, (name, spec) in enumerate(recipe["evaluation"].items())
        }
        result = {
            futures[f]: f.result() for f in concurrent.futures.as_completed(futures)
        }
    result["provenance"] = {
        "adapter": str(args.adapter) if args.adapter else None,
        "recipe": str(args.recipe),
        "execution_guidance_version": recipe.get("execution_guidance_version", "v1"),
        "phase": args.phase,
        "questions_per_dataset": 21,
        "recovery_policy": "at most one extra execution for native recovery_exhausted; no completed-answer, policy-error or score-based regeneration",
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "EVALUATIONS_COMPLETE").write_text(
        "63 fixed task/model predictions; consult completion counts\n"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
