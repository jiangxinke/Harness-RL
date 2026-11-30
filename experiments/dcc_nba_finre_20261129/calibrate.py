"""Compare native and shaped learning signals on identical training rollouts.

This does not update weights or evaluate held-out tasks. Native delivery and
all failures are preserved. Private trajectory output belongs outside Git.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "dcc_20261104"))
from mixing import CoverageSampler, dataset_metrics, rollout_quality_issues
from serving import load_endpoints, route_row
from train_lora import (
    collect_episode_jobs,
    init_worker,
    read_rows,
    validate_rollout_environment,
)


def signal(episodes, key):
    groups = {}
    for episode in episodes:
        value = (
            episode["reward"]
            if key == "shaped"
            else episode["samples"][-1]
            .get("metadata", {})
            .get("reward_components", {})
            .get("accuracy", 0)
        )
        groups.setdefault((episode["dataset"], episode["index"] // 8), []).append(value)
    return {
        name: {
            "groups": sum(dataset == name for dataset, _ in groups),
            "active_groups": sum(
                statistics.pstdev(values) > 1e-8
                for (dataset, _), values in groups.items()
                if dataset == name
            ),
            "mean": statistics.mean(
                value
                for (dataset, _), values in groups.items()
                if dataset == name
                for value in values
            ),
        }
        for name in sorted({dataset for dataset, _ in groups})
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--endpoints", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--local-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--batches", type=int, default=1)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["SP_TRAINING_LOCAL_ROOT"] = str(args.local_root)
    cfg = json.loads(args.config.read_text())
    validate_rollout_environment(cfg)
    rows = read_rows(cfg["data_path"])
    sampler = CoverageSampler(rows, cfg["seed"], protocol=cfg["question_sampling"])
    endpoints = load_endpoints(args.endpoints, "unused:1")
    all_episodes, issues = [], []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker,
        initargs=(str(args.config),),
    ) as pool:
        for batch in range(args.batches):
            selected = sampler.sample(batch)
            jobs = [
                (
                    route_row(
                        rows[selected[index // 8]],
                        endpoints[index % len(endpoints)]["server"],
                        args.local_root,
                    ),
                    index,
                    batch,
                    endpoints[index % len(endpoints)]["server"],
                    None,
                    cfg["hf_checkpoint"],
                )
                for index in range(64)
            ]
            episodes = [None] * 64

            def result(value, episodes=episodes, batch=batch):
                episodes[value["index"]] = value
                print(
                    json.dumps(
                        {
                            "batch": batch,
                            "collected": sum(e is not None for e in episodes),
                            "dataset": value["dataset"],
                            "reward": value["reward"],
                        }
                    ),
                    flush=True,
                )

            def error(job, exc, retry, batch=batch):
                with (args.output / "infrastructure.jsonl").open("a") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "batch": batch,
                                "index": job[1],
                                "retry": retry,
                                "error": str(exc)[:1000],
                            }
                        )
                        + "\n"
                    )

            collect_episode_jobs(pool, jobs, result, error)
            with (args.output / ("batch-" + str(batch) + ".jsonl")).open("x") as handle:
                for episode in episodes:
                    handle.write(json.dumps(episode, ensure_ascii=False) + "\n")
            issues.extend(
                rollout_quality_issues(episodes, cfg.get("rollout_quality_limits"))
            )
            all_episodes.extend(episodes)
    # Keep batch IDs distinct in the aggregate group diagnostic.
    for episode in all_episodes:
        episode["index"] += episode["step"] * 64
    advantage_diagnostics = []
    if cfg.get("advantage_protocol") == "classification-components-v1":
        from advantages import classification_advantages

        for offset in range(0, len(all_episodes), 64):
            values, audit = classification_advantages(
                all_episodes[offset : offset + 64]
            )
            advantage_diagnostics.append(audit)
            if not any(abs(value) > 1e-8 for value in values):
                issues.append("classification batch has no effective advantage")
    summary = {
        "native": signal(all_episodes, "native"),
        "shaped": signal(all_episodes, "shaped"),
        "datasets": dataset_metrics(all_episodes),
        "coverage": sampler.statistics(),
        "advantage_protocol": cfg.get("advantage_protocol", "scalar-zscore-v1"),
        "advantage_diagnostics": advantage_diagnostics,
        "issues": issues,
        "interpretation": "same-trajectory reward diagnostics; not evidence of trained-policy improvement",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if issues:
        raise RuntimeError("calibration quality gate: " + "; ".join(issues))
    (args.output / "CALIBRATION_COMPLETE").touch()


if __name__ == "__main__":
    main()
