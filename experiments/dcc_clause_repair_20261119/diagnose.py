"""Export measured CLAUSE learning/coverage curves without prompts or host metadata."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

try:
    from .selection import load_run
except ImportError:
    from selection import load_run


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export(baseline, candidates, metrics, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest, quality = load_run(baseline)
    rows = [{"step": 0, **quality}]
    for step, directory in candidates:
        _, quality = load_run(directory, manifest)
        rows.append({"step": step, **quality})
    rows.sort(key=lambda row: row["step"])
    if len({row["step"] for row in rows}) != len(rows):
        raise ValueError("duplicate validation step")
    write_csv(output / "validation.csv", rows)

    training = []
    for line in metrics.read_text().splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        value = {key: data[key] for key in (
            "step", "reward_mean", "reward_std", "zero_reward_rate", "nonzero_advantage_rate",
            "kl", "loss", "grad_norm", "learning_rate", "policy_lag",
        ) if key in data}
        components = data.get("datasets", {}).get("clause", {}).get("reward_components", {})
        value.update({"component_" + key: components[key] for key in (
            "custom_f1", "rouge_l", "precision", "recall", "exact_contiguous_quote_rate",
            "whitespace_contiguous_quote_rate", "quote_review_feedback_requests", "quote_review_exhausted",
            "quote_review_flagged_items", "quote_issue_unmatched_outer_wrapper",
            "quote_issue_unmatched_line_prefix", "quote_issue_not_verbatim_source",
            "semantic_review_requests", "semantic_review_completed", "semantic_review_exhausted",
            "semantic_review_unavailable", "semantic_review_pending",
        ) if key in components})
        training.append(value)
    write_csv(output / "training.csv", training)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    steps = [row["step"] for row in rows]
    for key, label in (
        ("matched_document_rouge_l", "Native ROUGE-L (matched documents only)"),
        ("rouge_l_all_questions_zero_for_no_match", "ROUGE-L (all 21, no match = 0)"),
        ("alignment_f1_macro", "Alignment F1 (all 21)"),
    ):
        axes[0, 0].plot(steps, [row[key] for row in rows], "o-", label=label)
    axes[0, 0].set(title="Validation score and denominator", ylim=(0, 1))
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[0, 1].plot(steps, [row["matched_documents"] for row in rows], "o-", color="#2563eb")
    axes[0, 1].set(title="Validation questions with a matched finding", ylabel="Questions", ylim=(0, 21))
    if training:
        ts = [row["step"] for row in training]
        rewards = [row["reward_mean"] for row in training]
        axes[1, 0].plot(ts, rewards, color="#f59e0b", alpha=.35, label="Measured batch reward")
        # A window never crosses an unobserved optimizer update.
        smoothed = []
        for index in range(len(training)):
            start = index
            while start > 0 and index - start < 4 and ts[start] == ts[start - 1] + 1:
                start -= 1
            smoothed.append(sum(rewards[start:index + 1]) / (index - start + 1))
        axes[1, 0].plot(ts, smoothed, color="#d97706", label="Trailing 5-update mean")
        axes[1, 0].set(title="Training reward (different questions each update)", ylabel="F1 times ROUGE-L")
        axes[1, 0].legend(fontsize=8, frameon=False)
        axes[1, 1].plot(ts, [row["zero_reward_rate"] for row in training], color="#dc2626")
        axes[1, 1].set(title="Zero-reward training trajectories", ylabel="Fraction", ylim=(0, 1))
    for axis in axes.flat:
        axis.set_xlabel("GRPO optimizer updates")
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("CLAUSE: measured learning and coverage", fontweight="bold")
    fig.text(.5, .012, "Fixed historical validation set; reused for diagnosis. Training rewards are not held-out scores.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    for extension in ("png", "pdf"):
        fig.savefig(output / ("clause_diagnosis." + extension), dpi=170, facecolor="white")
    plt.close(fig)
    return {"validation": rows, "observed_training_updates": len(training)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", action="append", default=[], metavar="STEP=RUN_DIRECTORY")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = []
    for spec in args.candidate:
        step, separator, path = spec.partition("=")
        if not separator or int(step) <= 0:
            parser.error("candidate must be a positive STEP=RUN_DIRECTORY")
        candidates.append((int(step), Path(path)))
    result = export(args.baseline, candidates, args.metrics, args.output)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"validation_steps": [row["step"] for row in result["validation"]],
                      "observed_training_updates": result["observed_training_updates"]}))


if __name__ == "__main__":
    main()
