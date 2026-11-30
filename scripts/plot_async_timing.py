"""Plot recorded async pipeline timings without querying GPUs or model services."""

import argparse
import csv
import json
import math
from pathlib import Path

FIELDS = (
    "step", "policy_lag", "rollout_replicas", "round_seconds", "backward_seconds",
    "rollout_wait_seconds", "rollout_seconds", "rollout_overlap_seconds",
)


def read_records(source):
    records = []
    with Path(source).open() as handle:
        original = [json.loads(line) for line in handle if line.strip()]
    if not original:
        raise ValueError("No recorded updates were supplied")
    for row in original:
        if row.get("fully_async") is not True:
            raise ValueError("Every plotted update must explicitly confirm async execution")
        item = {key: row[key] for key in FIELDS}
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and math.isfinite(value) for value in item.values()):
            raise ValueError("Every timing and count must be a finite number")
        for key in ("step", "rollout_replicas"):
            if not isinstance(item[key], int) or item[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not isinstance(item["policy_lag"], int) or item["policy_lag"] not in (0, 1):
            raise ValueError("policy_lag must be zero or one")
        for key in ("round_seconds", "backward_seconds", "rollout_seconds"):
            if item[key] <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ("rollout_wait_seconds", "rollout_overlap_seconds"):
            if item[key] < 0:
                raise ValueError(f"{key} must be nonnegative")
        other = item["round_seconds"] - item["backward_seconds"] - item["rollout_wait_seconds"]
        if other < 0:
            raise ValueError("Timing phases exceed measured step time")
        expected = max(0, item["rollout_seconds"] - item["rollout_wait_seconds"])
        if not math.isclose(expected, item["rollout_overlap_seconds"], abs_tol=0.001, rel_tol=0):
            raise ValueError("Recorded overlap disagrees with trainer definition")
        item["other_seconds"] = other
        item["learner_phase_share_pct"] = 100 * item["backward_seconds"] / item["round_seconds"]
        item["hidden_rollout_time_pct"] = 100 * item["rollout_overlap_seconds"] / item["rollout_seconds"]
        records.append(item)
    steps = [row["step"] for row in records]
    if steps != list(range(steps[0], steps[-1] + 1)):
        raise ValueError("Recorded steps must be unique, ordered and contiguous; no points are filled in")
    return records


def timing_summary(rows):
    if not rows:
        return None
    total = sum(row["round_seconds"] for row in rows)
    rollout = sum(row["rollout_seconds"] for row in rows)
    return {
        "updates": len(rows),
        "step_wall_seconds": total,
        "learner_phase_share_pct": 100 * sum(row["backward_seconds"] for row in rows) / total,
        "rollout_wait_share_pct": 100 * sum(row["rollout_wait_seconds"] for row in rows) / total,
        "hidden_rollout_time_pct": 100 * sum(row["rollout_overlap_seconds"] for row in rows) / rollout,
        "mean_rollout_wait_minutes": sum(row["rollout_wait_seconds"] for row in rows) / len(rows) / 60,
        "mean_learner_phase_minutes": sum(row["backward_seconds"] for row in rows) / len(rows) / 60,
    }


def plot(records, output, *, source, run, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MultipleLocator

    steps = [row["step"] for row in records]
    steady = [row for row in records if row["policy_lag"] == 1]
    replicas = sorted({row["rollout_replicas"] for row in records})
    all_summary, steady_summary = timing_summary(records), timing_summary(steady)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "async_timing.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {
        "measurement_type": "trainer wall-clock timing, not GPU/SM utilization",
        "run": run,
        "source": str(source),
        "source_records": len(records),
        "available_steps": [steps[0], steps[-1]],
        "rollout_replicas_observed": replicas,
        "all_available": all_summary,
        "steady_policy_lag_one": steady_summary,
        "definitions": {
            "learner_phase_share": "sum(backward_seconds) / sum(round_seconds)",
            "hidden_rollout_time": "sum(rollout_overlap_seconds) / sum(rollout_seconds)",
            "backward_seconds_scope": "learner update phase including its computation, communication and waits; not hardware busy time",
        },
        "limitations": [
            "No hardware utilization samples are read; phase timings are not GPU/SM utilization.",
            "No matched synchronous control is supplied; no measured speedup is claimed.",
            "Only the complete supplied contiguous step interval is plotted; absent earlier/later steps are not reconstructed.",
            "The lag-one summary uses only its labeled subset; this label does not prove a stable training regime.",
            "A missing lag-one subset is reported as null, not an invented steady-state result.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1", "axes.labelcolor": "#334155",
        "xtick.color": "#64748B", "ytick.color": "#64748B",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    blue, teal, orange = "#2563EB", "#0D9488", "#F59E0B"
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.085, right=.97, top=.79, bottom=.16, hspace=.24)
    fig.suptitle(title, x=.085, y=.97, ha="left", fontsize=20,
                 fontweight="bold", color="#0F172A")
    fig.text(.085, .91,
             f"{len(records)} recorded updates | steps {steps[0]}-{steps[-1]} | rollout replicas: "
             + ", ".join(map(str, replicas)), color="#64748B", fontsize=11)
    if steady_summary is None:
        label = "No lag=1 updates: steady-policy-lag-one summary unavailable"
    else:
        label = (
            f"Lag=1 summaries ({len(steady)} updates)     Learner phase: {steady_summary['learner_phase_share_pct']:.1f}%"
            f"     Rollout time hidden: {steady_summary['hidden_rollout_time_pct']:.1f}%"
            f"     Residual wait: {steady_summary['mean_rollout_wait_minutes']:.1f} min/update"
        )
    fig.text(.085, .855, label, fontsize=11, color="#0F172A",
             bbox={"boxstyle": "round,pad=.65", "facecolor": "#F1F5F9", "edgecolor": "none"})
    x = np.array(steps)
    axes[0].plot(x, [row["learner_phase_share_pct"] for row in records], color=blue,
                 linewidth=2, marker="o", markersize=3, label="Learner phase / step wall time")
    axes[0].plot(x, [row["hidden_rollout_time_pct"] for row in records], color=teal,
                 linewidth=1.8, marker="o", markersize=2.7, linestyle="--",
                 label="Overlap / batch rollout time")
    axes[0].set_ylabel("Timing share (%)")
    axes[0].set_ylim(-3, 104)
    axes[0].yaxis.set_major_locator(MultipleLocator(25))
    axes[0].legend(loc="lower right", frameon=False, fontsize=9, ncol=2)
    axes[1].stackplot(x, np.array([row["backward_seconds"] for row in records]) / 60,
                     np.array([row["rollout_wait_seconds"] for row in records]) / 60,
                     np.array([row["other_seconds"] for row in records]) / 60,
                     colors=[blue, orange, "#CBD5E1"], alpha=.8,
                     labels=["Learner update phase", "Waiting for rollout", "Publication / other"])
    axes[1].set_ylabel("Step wall time (min)")
    axes[1].set_xlabel("Completed optimizer update")
    axes[1].legend(loc="upper right", frameon=False, fontsize=9, ncol=3)
    axes[1].set_xlim(steps[0] - .5 if len(steps) == 1 else steps[0],
                     steps[-1] + .5 if len(steps) == 1 else steps[-1])
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E8F0", linewidth=.8)
    fig.text(.085, .075,
             "Timing ratios are NOT GPU-Util or SM utilization. No hardware telemetry or paired sync control is supplied.",
             color="#475569", fontsize=10)
    lag_zero = sum(row["policy_lag"] == 0 for row in records)
    fig.text(.085, .042,
             f"Recorded interval: {steps[0]}-{steps[-1]}; no data were filled in. Lag=0 updates: {lag_zero}; lag=1 summary: {len(steady)}.",
             color="#64748B", fontsize=9)
    fig.savefig(output / "async_pipeline_timing.png", dpi=200, facecolor="white")
    fig.savefig(output / "async_pipeline_timing.pdf", facecolor="white")
    plt.close(fig)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Complete contiguous native training metrics JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", default="Async training run", help="Run description retained in summary.json")
    parser.add_argument("--title", default="Async training: pipeline timing")
    args = parser.parse_args()
    metadata = plot(read_records(args.source), args.output,
                    source=args.source, run=args.run, title=args.title)
    print(json.dumps({key: metadata[key] for key in
                      ("source_records", "available_steps", "all_available", "steady_policy_lag_one")}, indent=2))


if __name__ == "__main__":
    main()
