"""Export measured GRPO metrics and checkpoint scores without rerunning inference."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ("nba", "clause", "finre")
LABELS = {"nba": "NBA", "clause": "CLAUSE", "finre": "FinRE"}
COLORS = {"overall": "#334155", "nba": "#2563eb", "clause": "#d97706", "finre": "#059669"}


def read_metrics(paths):
    by_step = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            step = row["step"]
            if not isinstance(step, int) or isinstance(step, bool) or step < 1:
                raise ValueError(f"invalid optimizer step: {step!r}")
            if step in by_step and by_step[step] != row:
                raise ValueError(f"conflicting records for step {step}; do not combine different runs")
            by_step[step] = row
    rows = [by_step[step] for step in sorted(by_step)]
    if not rows:
        raise ValueError("no measured training steps")
    for row in rows:
        for key in ("reward_mean", "loss", "kl", "grad_norm"):
            if not math.isfinite(row[key]):
                raise ValueError(f"nonfinite {key} at step {row['step']}")
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def weighted_reward(rows, dataset=None):
    values = [row["datasets"][dataset] if dataset else row for row in rows]
    count = sum(value["episodes"] for value in values)
    return sum(value["reward_mean"] * value["episodes"] for value in values) / count


def reward_average(rows, window, dataset=None):
    # Windows contain measured updates only; never smooth across a missing step.
    result = []
    for index, row in enumerate(rows):
        start = index
        while start > 0 and index - start + 1 < window:
            if rows[start]["step"] != rows[start - 1]["step"] + 1:
                break
            start -= 1
        result.append(weighted_reward(rows[start:index + 1], dataset))
    return result


def style_axis(axis, title, ylabel):
    axis.set(title=title, xlabel="GRPO optimizer updates", ylabel=ylabel)
    axis.grid(alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)


def save_figure(figure, output, stem, note):
    figure.text(0.5, 0.015, note, ha="center", fontsize=9, color="#475569")
    figure.tight_layout(rect=(0, 0.055, 1, 0.94))
    for suffix in ("png", "pdf", "svg"):
        figure.savefig(output / f"{stem}.{suffix}", dpi=180, facecolor="white")
    plt.close(figure)


def plot_rewards(rows, output, window, title):
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    figure.suptitle(title, fontsize=15, fontweight="bold")
    steps = [row["step"] for row in rows]
    for axis, dataset in zip(axes.flat, (None, *NAMES), strict=True):
        values = [row["datasets"][dataset]["reward_mean"] if dataset else row["reward_mean"] for row in rows]
        color = COLORS[dataset or "overall"]
        axis.plot(steps, values, color=color, alpha=0.25, linewidth=1, label="Measured batch mean")
        axis.plot(steps, reward_average(rows, window, dataset), color=color, linewidth=2.2,
                  label=f"{window}-update weighted mean")
        style_axis(axis, LABELS[dataset] if dataset else "Mixed training reward", "Training reward")
        axis.set_ylim(-0.02, 1.02)
        axis.legend(frameon=False, fontsize=8)
    save_figure(figure, output, "training_rewards",
                "Light: raw observations. Dark: trailing, episode-weighted average. Training rewards are not held-out scores.")


def plot_optimization(rows, output):
    figure, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    figure.suptitle("GRPO optimization diagnostics", fontsize=15, fontweight="bold")
    steps = [row["step"] for row in rows]
    for axis, key, title in zip(axes.flat, ("loss", "kl", "grad_norm", "learning_rate"),
                                ("Policy loss", "KL diagnostic", "Gradient norm", "Learning rate")):
        axis.plot(steps, [row.get(key, float("nan")) for row in rows], color="#2563eb", linewidth=1.5)
        style_axis(axis, title, key)
        if key == "learning_rate":
            axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axis = axes.flat[4]
    for key, label, color in (("zero_reward_rate", "Zero-reward trajectories", "#dc2626"),
                              ("nonzero_advantage_rate", "Nonzero-advantage trajectories", "#059669")):
        axis.plot(steps, [row[key] for row in rows], label=label, color=color, alpha=0.8)
    style_axis(axis, "Reward / advantage coverage", "Fraction")
    axis.set_ylim(-0.02, 1.02)
    axis.legend(frameon=False, fontsize=8)
    axis = axes.flat[5]
    for key, label, color in (("rollout_seconds", "Rollout", "#d97706"),
                              ("backward_seconds", "Backward + update", "#7c3aed")):
        axis.plot(steps, [row.get(key, float("nan")) for row in rows], label=label, color=color)
    style_axis(axis, "Recorded step timings", "Seconds")
    axis.legend(frameon=False, fontsize=8)
    save_figure(figure, output, "optimization_metrics",
                "These are logged diagnostics. Policy loss alone is not evidence of task-quality improvement.")


def validation_rows(inputs):
    result = []
    seen = set()
    for spec in inputs:
        step_text, separator, filename = spec.partition("=")
        if not separator:
            raise ValueError("--validation expects STEP=SUMMARY_JSON")
        step = int(step_text)
        if step < 0 or step in seen:
            raise ValueError(f"invalid or repeated validation step: {step}")
        seen.add(step)
        data = json.loads(Path(filename).read_text())
        for name in NAMES:
            value = data[name]
            result.append({
                "step": step, "dataset": name, "split": "validation",
                "questions": value["questions"], "scored": value["scored"],
                "empty_text": value["empty_text"], "correct": value.get("correct"),
                "accuracy": value.get("accuracy"), "rouge_l": value.get("rouge_l"),
                "text_score_documents": value.get("text_score_documents"),
                "rouge_l_all_questions_zero_for_no_match": value.get("rouge_l_all_questions_zero_for_no_match"),
            })
    return sorted(result, key=lambda row: (row["step"], row["dataset"]))


def plot_validation(rows, output):
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    figure.suptitle("Measured checkpoint validation scores (21 questions per dataset)", fontsize=14, fontweight="bold")
    for axis, name in ((axes[0, 0], "nba"), (axes[0, 1], "finre")):
        values = [row for row in rows if row["dataset"] == name]
        axis.plot([row["step"] for row in values], [row["accuracy"] for row in values], "o-", color=COLORS[name])
        style_axis(axis, LABELS[name], "Validation accuracy")
        axis.set_ylim(-0.02, 1.02)
    values = [row for row in rows if row["dataset"] == "clause"]
    steps = [row["step"] for row in values]
    axis = axes[1, 0]
    for key, label, color in (("rouge_l", "Native matched-document ROUGE-L", COLORS["clause"]),
                              ("rouge_l_all_questions_zero_for_no_match", "All 21; no match = 0", "#7c3aed")):
        axis.plot(steps, [row[key] for row in values], "o-", label=label, color=color)
    style_axis(axis, "CLAUSE: score and denominator", "ROUGE-L")
    axis.set_ylim(-0.02, 1.02)
    axis.legend(frameon=False, fontsize=8)
    axis = axes[1, 1]
    axis.plot(steps, [row["text_score_documents"] for row in values], "o-", color=COLORS["clause"])
    style_axis(axis, "CLAUSE: documents with a text match", "Matched documents / 21")
    axis.set_ylim(0, 21)
    save_figure(figure, output, "validation_scores",
                "Markers are actual evaluations; connecting lines guide the eye. Step 0 = raw model. Final test is a separate split.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, action="append", required=True)
    parser.add_argument("--validation", action="append", default=[], metavar="STEP=SUMMARY_JSON")
    parser.add_argument("--final-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--title", default="Qwen3-30B-A3B: mixed GRPO training rewards")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    rows = read_metrics(args.metrics)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    wide, long = [], []
    smoothed = {name: reward_average(rows, args.window, name) for name in (None, *NAMES)}
    episodes, round_seconds = 0, 0.0
    for index, row in enumerate(rows):
        # Export aggregates only; nested replica maps contain private endpoints.
        item = {key: value for key, value in row.items() if not isinstance(value, (dict, list))}
        episodes += row["episodes"]
        round_seconds += row["round_seconds"]
        item.update(cumulative_recorded_episodes=episodes, cumulative_logged_round_hours=round_seconds / 3600,
                    reward_mean_smoothed=smoothed[None][index])
        for name in NAMES:
            value = row["datasets"][name]
            item[f"{name}.reward_mean"] = value["reward_mean"]
            item[f"{name}.reward_mean_smoothed"] = smoothed[name][index]
            item[f"{name}.episodes"] = value["episodes"]
            dataset = {"step": row["step"], "dataset": name,
                       **{key: val for key, val in value.items() if not isinstance(val, (dict, list))},
                       "reward_mean_smoothed": smoothed[name][index]}
            for key, val in value.get("reward_components", {}).items():
                dataset[f"reward_component_{key}"] = val
            long.append(dataset)
        wide.append(item)
    write_csv(output / "training_steps.csv", wide)
    write_csv(output / "dataset_training.csv", long)
    (output / "training_metrics.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in wide))
    plot_rewards(rows, output, args.window, args.title)
    plot_optimization(rows, output)
    validation = validation_rows(args.validation)
    if validation:
        write_csv(output / "validation_scores.csv", validation)
        plot_validation(validation, output)
    final = []
    if args.final_report:
        report = json.loads(args.final_report.read_text())
        for arm, field, step in (("raw", "baseline_test", 0), ("rl", "mixed_rl_test", report["selected_step"])):
            for name in NAMES:
                value = report[field][name]
                final.append({"arm": arm, "step": step, "dataset": name, "split": "test",
                              **{key: value.get(key) for key in ("questions", "scored", "empty_text", "correct", "accuracy", "rouge_l",
                                                               "text_score_documents", "rouge_l_all_questions_zero_for_no_match")}})
        write_csv(output / "final_test_comparison.csv", final)
    window = min(args.window, len(rows))
    summary = {
        "observed_updates": len(rows), "first_step": rows[0]["step"], "last_step": rows[-1]["step"],
        "missing_steps": sorted(set(range(rows[0]["step"], rows[-1]["step"] + 1)) - {row["step"] for row in rows}),
        "recorded_episodes": episodes, "smoothing_window": args.window,
        "logged_round_hours_excluding_downtime_and_checkpoint_overhead": round_seconds / 3600,
        "reward_comparison": {name or "overall": {
            "first_window_weighted_mean": weighted_reward(rows[:window], name),
            "last_window_weighted_mean": weighted_reward(rows[-window:], name),
            "window_updates": window,
        } for name in (None, *NAMES)},
        "kl_range": [min(row["kl"] for row in rows), max(row["kl"] for row in rows)],
        "loss_mean": mean(row["loss"] for row in rows),
        "validation_steps": sorted({row["step"] for row in validation}),
        "final_test": final,
        "notes": ["Only measured observations are exported; no missing-step values are invented.",
                  "Training reward, checkpoint validation and final test are separate measurements.",
                  "CLAUSE native matched-document ROUGE-L has a variable denominator; coverage and all-question score are included.",
                  "Replica endpoint maps are excluded from exported metrics."],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: summary[key] for key in ("observed_updates", "missing_steps", "recorded_episodes", "reward_comparison", "validation_steps")}, indent=2))


if __name__ == "__main__":
    main()
