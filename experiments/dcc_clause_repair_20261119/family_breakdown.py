"""Compare complete, protocol-matched CLAUSE runs by defect family.

This is an offline diagnostic. It never changes predictions, native scores,
question lists, or checkpoint selection.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .diagnose import write_csv
from .selection import load_run, quality


def summarize(directory, *, baseline_manifest=None, split="validation"):
    manifest, overall = load_run(directory, baseline_manifest, split=split)
    with (directory / "scores.jsonl").open(encoding="utf-8") as stream:
        scores = [json.loads(line) for line in stream if line.strip()]
    groups = defaultdict(list)
    for score in scores:
        family = score["metrics"].get("category")
        if not isinstance(family, str) or not family:
            raise ValueError("Every CLAUSE score must declare its defect family")
        groups[family].append(score)
    rows = []
    for family, members in sorted(groups.items()):
        counts = {key: sum(row["metrics"][key] for row in members) for key in ("n", "m", "FP", "FN")}
        rows.append({
            "family": family,
            "questions": len(members),
            **quality(members, expected=len(members)),
            "gold_findings": counts["n"],
            "predicted_findings": counts["m"],
            "unmatched_predictions": counts["FP"],
            "missed_gold_findings": counts["FN"],
            "micro_precision": (counts["m"] - counts["FP"]) / counts["m"] if counts["m"] else 0.0,
            "micro_recall": (counts["n"] - counts["FN"]) / counts["n"] if counts["n"] else 0.0,
        })
    return manifest, {"overall": overall, "families": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", action="append", default=[], metavar="LABEL=RUN_DIRECTORY")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, baseline = summarize(args.baseline, split=args.split)
    result = {"split": args.split, "runs": {"raw": baseline}, "note": (
        "Fixed historical questions reused for diagnosis; small family groups are descriptive. "
        "Native ROUGE-L averages only matched documents; all-question ROUGE retains zero-match questions."
    )}
    for spec in args.candidate:
        label, separator, path = spec.partition("=")
        if not separator or not label or label in result["runs"]:
            parser.error("Candidate labels must be nonempty and unique: LABEL=RUN_DIRECTORY")
        _, summary = summarize(Path(path), baseline_manifest=manifest, split=args.split)
        result["runs"][label] = summary
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_csv(args.output / "families.csv", [
        {"model": label, **row}
        for label, run in result["runs"].items() for row in run["families"]
    ])
    print(json.dumps({label: run["overall"] for label, run in result["runs"].items()}))


if __name__ == "__main__":
    main()
