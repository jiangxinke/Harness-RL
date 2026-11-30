"""Periodically audit supervisor snapshots; this is not an agent wake-up service."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path


def audit(state, now, *, stale_seconds=1800):
    issues, jobs = [], {}
    if now - state.get("updated_at", 0) > stale_seconds:
        issues.append({"severity": "error", "reason": "supervisor_snapshot_stale"})
    for name, value in state.get("jobs", {}).items():
        status = value.get("status", {})
        phase = value.get("phase")
        item = {"phase": phase, "updates": status.get("completed_updates")}
        metrics = status.get("metrics", {})
        item["metrics"] = {}
        item["datasets"] = metrics.get("datasets", status.get("datasets", {}))
        for dataset, ds in item["datasets"].items():
            if ds.get("completion_rate", 1) < 0.9:
                issues.append({"job": name, "dataset": dataset, "severity": "warning", "reason": "low_completion_rate", "value": ds["completion_rate"]})
            if ds.get("active_question_group_rate", 1) == 0 and status.get("phase") != "rollout":
                issues.append({"job": name, "dataset": dataset, "severity": "warning", "reason": "no_dataset_reward_variance"})
        for key in ("reward_mean", "zero_reward_rate", "loss", "kl", "grad_norm", "adapter_delta_l2"):
            metric = metrics.get(key)
            if metric is None:
                continue
            if isinstance(metric, (int, float)) and not math.isfinite(metric):
                issues.append({"job": name, "severity": "error", "reason": "nonfinite_metric", "metric": key})
                metric = str(metric)
            item["metrics"][key] = metric
        if phase in {"failed", "needs_diagnosis"}:
            issues.append({"job": name, "severity": "error", "reason": phase})
        elif phase == "running":
            if value.get("alive") is False and value.get("checked_at", 0) >= value.get("launched", 0):
                issues.append({"job": name, "severity": "error", "reason": "process_not_alive"})
            if now - value.get("checked_at", 0) > stale_seconds:
                issues.append({"job": name, "severity": "error", "reason": "health_check_stale"})
            if status.get("updated_at") and now - status["updated_at"] > stale_seconds:
                issues.append({"job": name, "severity": "warning", "reason": "no_progress_for_30_minutes"})
            if metrics.get("zero_reward_rate") == 1:
                issues.append({"job": name, "severity": "warning", "reason": "all_zero_reward"})
        jobs[name] = item
    return {"checked_at": now, "jobs": jobs, "issues": issues,
            "all_jobs_complete": bool(jobs) and all(j["phase"] == "complete" for j in jobs.values())}


def attach_mixed_evaluation(result, name, summary):
    """Keep fixed-set quality and delivery failures in the periodic audit."""
    evaluation = {}
    for dataset in ("nba", "clause", "finre"):
        metrics = summary[dataset]
        evaluation[dataset] = {
            key: metrics[key]
            for key in (
                "questions", "scored", "empty_text", "prediction_status_counts",
                "accuracy", "rouge_l", "text_score_documents",
                "rouge_l_all_questions_zero_for_no_match", "levels",
            )
            if key in metrics
        }
        if metrics["empty_text"] or metrics["scored"] != metrics["questions"]:
            result["issues"].append({
                "job": name, "dataset": dataset, "severity": "error",
                "reason": "mixed_evaluation_has_failures",
            })
    result["jobs"][name]["evaluation"] = evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval-seconds", type=int, default=1800)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval_seconds < 1:
        parser.error("--interval-seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    while True:
        begun = time.monotonic()
        try:
            config = json.loads(args.config.read_text())
            state = json.loads(Path(config["state"]).read_text())
            result = audit(state, time.time())
            for job in config["jobs"]:
                if job.get("completion_file") == "EVALUATIONS_COMPLETE":
                    if result["jobs"].get(job["name"], {}).get("phase") == "complete":
                        root = Path(job.get("local_probe_output") or job["output"])
                        summary = json.loads((root / "summary.json").read_text())
                        attach_mixed_evaluation(result, job["name"], summary)
                    continue
                if job.get("completion_file") != "EVALUATION_COMPLETE":
                    continue
                if result["jobs"].get(job["name"], {}).get("phase") != "complete":
                    continue
                report = json.loads((Path(job["output"]) / "report.json").read_text())
                result["jobs"][job["name"]]["evaluation"] = {
                    "status": report.get("status"), "counts": report.get("status_counts"),
                    "expected_tasks": report.get("expected_tasks"),
                }
                if report.get("status") == "evaluation_failed":
                    result["issues"].append({"job": job["name"], "severity": "warning", "reason": "evaluation_has_failures"})
        except Exception as exc:  # noqa: BLE001 -- preserve persistent monitoring after a failed probe.
            result = {"checked_at": time.time(), "all_jobs_complete": False,
                      "issues": [{"severity": "error", "reason": "audit_failed", "kind": type(exc).__name__}]}
        line = json.dumps(result, ensure_ascii=False, allow_nan=False)
        with (args.output / "history.jsonl").open("a") as handle:
            handle.write(line + "\n")
        temporary = args.output / "latest.tmp"
        temporary.write_text(line + "\n")
        temporary.replace(args.output / "latest.json")
        print(line, flush=True)
        if args.once or result["all_jobs_complete"]:
            return
        time.sleep(max(0, args.interval_seconds - (time.monotonic() - begun)))


if __name__ == "__main__":
    main()
