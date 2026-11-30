"""Resume fixed CLAUSE validation, select safely, and run paired held-out tests.

All endpoints, paths and environment values come from a private runtime JSON.
Only checkpoint validation can select the policy. Failed candidates remain in
the report and cannot prevent independent candidates from being evaluated.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

try:
    from .selection import choose_checkpoint, load_run
except ImportError:
    from selection import choose_checkpoint, load_run


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def resolve_checkpoint(roots, step):
    """Use the first explicitly supplied, completely published checkpoint.

    Prefer local compute storage when supplied first. A shared-storage archive
    or a directory still being copied is not a published inference adapter.
    Do not guess paths belonging to a different experiment.
    """
    for root in roots:
        candidate = Path(root) / f"step{step:03d}"
        try:
            if not all((candidate / name).is_file() for name in (
                "adapter_model.safetensors", "adapter_config.json", "recovery.json"
            )):
                continue
            record = json.loads((candidate / "recovery.json").read_text())
            if record.get("step") != step:
                raise ValueError("checkpoint step differs from its publication record")
            return candidate
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"no published checkpoint for step {step}")


def render_command(template, output, adapter=None):
    if not isinstance(template, list) or not template or any(not isinstance(x, str) for x in template):
        raise ValueError("evaluation command must be a nonempty argument array")
    values = {"{output}": str(output), "{adapter}": str(adapter) if adapter else ""}
    if adapter is None and any("{adapter}" in item for item in template):
        raise ValueError("raw evaluation must not contain an adapter placeholder")
    result = []
    for item in template:
        for token, value in values.items():
            item = item.replace(token, value)
        result.append(item)
    if result.count("--output") != 1 or result[result.index("--output") + 1] != str(output):
        raise ValueError("command must bind its exact evaluation output")
    if adapter is not None and (result.count("--adapter") != 1
                               or result[result.index("--adapter") + 1] != str(adapter)):
        raise ValueError("trained evaluation must bind the selected adapter")
    return result


def execute(config, name, template, adapter=None):
    output = Path(config["evaluation_root"]) / name
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "EVALUATION_COMPLETE").is_file():
        command = render_command(template, output, adapter)
        stage_file = Path(config["review_root"]) / (name + "-stage.json")
        write_json(stage_file, {
            "command": command, "local_output": str(output),
            "persistent_output": str(Path(config["persistent_evaluation_root"]) / name),
            "local_is_authoritative": True,
            "snapshot_seconds": config.get("snapshot_seconds", 300),
            "final_files": ["report.json", "scores.jsonl", "inference/manifest.json", "inference/predictions.jsonl"],
        })
        with (Path(config["review_root"]) / (name + ".log")).open("ab", buffering=0) as log:
            subprocess.run([sys.executable, config["stage_script"], "--config", str(stage_file)],
                           cwd=config.get("cwd"), env={**os.environ, **config.get("environment", {})},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    manifest = json.loads((output / "inference/manifest.json").read_text())
    if manifest.get("central_adapter") != (str(adapter) if adapter is not None else None):
        raise ValueError("completed evaluation belongs to a different requested adapter; choose a fresh output")
    return output


def review_completed_arms(baseline_directory, specifications):
    """Select across a declared arm/step set without rerunning failed outputs.

    All candidates must finish before selection. A completed native failure is
    excluded independently; an unfinished candidate keeps the whole comparison
    pending. This also binds every saved run to its requested adapter.
    """
    if not specifications:
        raise ValueError("declare all arm/step candidates before selection")
    seen = set()
    for spec in specifications:
        key = (spec["arm"], spec["step"])
        if (not isinstance(key[0], str) or not key[0]
                or type(key[1]) is not int or key[1] <= 0 or key in seen):
            raise ValueError("arm/step candidates must be unique and positive")
        seen.add(key)
        if not (Path(spec["run_directory"]) / "EVALUATION_COMPLETE").is_file():
            raise ValueError("all declared arm/step evaluations must finish before selection")
    manifest, baseline = load_run(Path(baseline_directory))
    candidates, excluded = [], []
    for spec in specifications:
        try:
            candidate_manifest, measured = load_run(Path(spec["run_directory"]), manifest)
            if candidate_manifest.get("central_adapter") != str(spec["adapter"]):
                raise ValueError("completed arm belongs to a different requested adapter")
            candidates.append({**spec, "quality": measured})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            excluded.append({"arm": spec["arm"], "step": spec["step"], "reason": str(exc)})
    candidates.sort(key=lambda row: (row["step"], row["arm"]))
    selected = choose_checkpoint(baseline, candidates)
    return {"baseline": baseline, "candidates": candidates, "excluded": excluded,
            "selected": selected, "status": "selected" if selected else "no_checkpoint_passed"}


def run(config):
    review_root = Path(config["review_root"])
    review_root.mkdir(parents=True, exist_ok=True)
    manifest, baseline = load_run(Path(config["baseline"]))
    steps = config["steps"]
    if not steps or len(set(steps)) != len(steps) or any(type(step) is not int or step <= 0 for step in steps):
        raise ValueError("candidate steps must be unique positive integers")
    templates = config["validation_commands"]
    if not templates:
        raise ValueError("at least one validation command is required")

    def candidate(index, step):
        adapter = resolve_checkpoint(config["checkpoint_roots"], step)
        output = execute(config, f"step{step:03d}-validation", templates[index % len(templates)], adapter)
        _, quality = load_run(output, manifest)
        return {"step": step, "run_directory": str(output), "adapter": str(adapter), "quality": quality}

    candidates, excluded = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(templates), len(steps))) as pool:
        jobs = {pool.submit(candidate, index, step): step for index, step in enumerate(steps)}
        for future in concurrent.futures.as_completed(jobs):
            try:
                candidates.append(future.result())
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                excluded.append({"step": jobs[future], "reason": str(exc)})
            write_json(review_root / "progress.json", {
                "phase": "validation", "completed_candidates": sorted(row["step"] for row in candidates),
                "excluded": excluded,
            })
    selected = choose_checkpoint(baseline, candidates)
    report = {"baseline": baseline, "candidates": sorted(candidates, key=lambda x: x["step"]),
              "excluded": excluded, "selected": selected,
              "status": "selected" if selected else "no_checkpoint_passed"}
    write_json(review_root / "checkpoint-selection.json", report)
    if selected and config.get("test_commands"):
        commands = config["test_commands"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            raw = pool.submit(execute, config, "raw-test", commands["raw"])
            trained = pool.submit(execute, config, "selected-test", commands["trained"], selected["adapter"])
            raw_manifest, raw_quality = load_run(raw.result(), split="test")
            if ({row["task_id"] for row in manifest["task_inputs"]}
                    & {row["task_id"] for row in raw_manifest["task_inputs"]}):
                raise ValueError("test and checkpoint-validation identities overlap")
            _, trained_quality = load_run(trained.result(), raw_manifest, split="test")
        report["test"] = {"raw": raw_quality, "trained": trained_quality, "selected_step": selected["step"]}
        report["status"] = "paired_evaluation_complete"
    write_json(review_root / "report.json", report)
    (review_root / "CLAUSE_REVIEW_COMPLETE").write_text(report["status"] + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = run(json.loads(args.config.read_text()))
    print(json.dumps({"status": report["status"], "selected_step": (report["selected"] or {}).get("step")}))


if __name__ == "__main__":
    main()
