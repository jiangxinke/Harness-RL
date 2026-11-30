"""Freeze one shared policy on validation, then aggregate paired full tests.

No inference or scoring runs here. Native predictions/scores are read intact;
policy failures count as zero. Generated selections/reports belong outside Git.

Workflow: select --config CONFIG --output DIR; prepare-test --selection DIR
--arm raw|rl --output TEST_DIR (before inference); aggregate --selection DIR
--raw RAW_SUMMARY --rl RL_SUMMARY --output REPORT_JSON.

Selection CONFIG contains ``baselines`` (raw validation summary paths) and
``candidates`` (objects with step, summaries, training_source and optional trial;
legacy singular summary is accepted). All repeats of a checkpoint form one
candidate, ranked by repeat means. required_repeats={raw:3,candidate:3} can
enforce a predeclared repeat count before freezing.
A shared training_source can instead be set at the top level. Cross-revision
metadata-only changes require source_compatibility={repository,revisions,reason};
the native/model-input source Git objects are checked, not merely asserted.
Selection gain is the absolute accuracy difference versus mean raw repeats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

NAMES = ("nba", "finre")
COUNTS = {"validation": {"nba": 26, "finre": 53}, "test": {"nba": 43, "finre": 88}}
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
INFERENCE_SOURCES = (
    "StackPlanner2-DCCv2",
    "slime/slime_plugins/stackplanner/benchmark_training.py",
    "slime/slime_plugins/stackplanner/model_factory.py",
    "slime/slime_plugins/stackplanner/generate.py",
    "slime/slime_plugins/stackplanner/prompt_guidance.py",
    "experiments/dcc_20261104/serving.py",
)
PASSIVE = {"diagnose_delivery", "diagnose_http"}
DYNAMIC = {
    "task_inputs",
    "selected_count",
    "shard_index",
    "full_selection_count",
    "central_adapter",
    "central_adapter_sha256",
    "central_adapter_config_sha256",
    "harness_revision",
} | PASSIVE
REQUIRED_PROTOCOL = {
    "protocol",
    "delivery_contract",
    "mode",
    "context_tokens",
    "max_response_tokens",
    "frozen_model",
    "harness_revision",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "enable_thinking",
    "frozen_enable_thinking",
    "max_iterations",
    "subagent_max_turns",
    "subagent_timeout_seconds",
    "max_parallel_delegates",
    "native_app_config_sha256",
    "episode_timeout_seconds",
    "episode_deadline_policy",
    "infrastructure_retries",
    "recovery_limits",
    "prefetch_public_sources",
    "execution_guidance_sha256",
    "guidance_delivery",
}
INFRASTRUCTURE = {
    "infrastructure_error",
    "runtime_error",
    "input_error",
    "oom",
    "adapter_error",
    "adapter-error",
    "timeout-startup",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    # U+2028 can be part of a JSON string; do not use str.splitlines().
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encoded(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


def index_unique(values):
    result = {}
    for row in values:
        identity = row["task_id"]
        if identity in result:
            raise ValueError(f"duplicate task ID: {identity}")
        result[identity] = row
    return result


def adapter_files(path):
    return {name: sha256(Path(path) / name) for name in ADAPTER_FILES}


def _selection(recipe, name, phase, count):
    from dcc_harness.data import load_tasks

    entry = recipe["evaluation"][name][phase]
    spec = read(entry["selection"])
    if (
        entry["count"] != count
        or spec.get("training_use") is not False
        or spec.get("phase") != phase
        or spec.get("selection_mode") != "full-test"
    ):
        raise ValueError(
            "requires a frozen full selection for the requested phase/count"
        )
    if not spec.get("source_sha256") or sha256(spec["source"]) != spec["source_sha256"]:
        raise ValueError("selection source fingerprint is missing or changed")
    tasks = load_tasks(spec["source"])
    identities = {
        task.id: {
            "task_id": task.id,
            "benchmark": task.benchmark,
            "split": task.split,
            "input_sha256": task.input_sha256(),
        }
        for task in tasks
    }
    ids = spec["ids"]
    dataset = "rulearena_nba" if name == "nba" else "finauditing_finre"
    if (
        len(tasks) != count
        or len(identities) != count
        or len(ids) != count
        or len(set(ids)) != count
        or set(ids) != set(identities)
        or any(
            t.split != "test" or t.metadata.get("dcc", {}).get("dataset") != dataset
            for t in tasks
        )
    ):
        raise ValueError("selection does not cover the complete native task inventory")
    return identities, [t.to_dict() for t in tasks]


def _summarize(predictions, scores):
    failed_infra = Counter(
        p["status"] for p in predictions.values() if p["status"] in INFRASTRUCTURE
    )
    if failed_infra:
        raise ValueError(
            f"unresolved inference infrastructure errors: {dict(failed_infra)}"
        )
    values = {}
    for key, score in scores.items():
        status = score["status"]
        if status == "scored":
            accuracy = score.get("metrics", {}).get("accuracy")
            if accuracy not in (0, 1) or predictions[key]["status"] != "completed":
                raise ValueError(
                    "scored classifications require completed predictions and native 0/1 accuracy"
                )
            values[key] = int(accuracy)
        elif status == "inference_failed" and predictions[key]["status"] != "completed":
            values[key] = 0
        else:
            raise ValueError(
                "native scoring is missing, inconsistent, or has an evaluation error"
            )
    correct = sum(values.values())
    return {
        "questions": len(values),
        "correct": correct,
        "accuracy": correct / len(values),
        "scored": sum(s["status"] == "scored" for s in scores.values()),
        "prediction_status_counts": dict(
            Counter(p["status"] for p in predictions.values())
        ),
        "scoring_status_counts": dict(Counter(s["status"] for s in scores.values())),
        "empty_predictions": sum(
            not p.get("delivery", "").strip() for p in predictions.values()
        ),
    }, values


def load_evaluation(summary_path, phase, *, expected_counts=None):
    """Recompute a completed arm from native artifacts, rather than trusting its summary."""
    path = Path(summary_path).resolve()
    summary = read(path)
    provenance = summary["provenance"]
    if (
        not (path.parent / "EVALUATIONS_COMPLETE").is_file()
        or provenance.get("phase") != phase
    ):
        raise ValueError(f"requires a completed {phase} evaluation")
    recipe = read(provenance["recipe"])
    if set(recipe["evaluation"]) != set(NAMES) or set(provenance["shards"]) != set(
        NAMES
    ):
        raise ValueError("evaluation must cover exactly NBA and FinRE")
    expected_counts = expected_counts or COUNTS[phase]
    adapter = provenance.get("adapter")
    files = adapter_files(adapter) if adapter else None
    artifact_paths = {
        path,
        path.parent / "EVALUATIONS_COMPLETE",
        Path(provenance["recipe"]),
    }
    result = {
        "path": str(path),
        "phase": phase,
        "adapter": adapter,
        "adapter_files": files,
        "datasets": {},
        "protocols": {},
        "scorers": {},
        "identities": {},
        "tasks": {},
        "revisions": set(),
        "execution_versions": set(),
        "config_attestation": [],
        "inference_runs": [],
    }
    for name in NAMES:
        expected, public_tasks = _selection(recipe, name, phase, expected_counts[name])
        spec_path = Path(recipe["evaluation"][name][phase]["selection"])
        artifact_paths.update({spec_path, Path(read(spec_path)["source"])})
        result["identities"][name], result["tasks"][name] = expected, public_tasks
        predictions, scores, indexes = {}, {}, set()
        shards = [Path(p) for p in provenance["shards"][name]]
        result["inference_runs"].extend(str(p.resolve()) for p in shards)
        if len({p.resolve() for p in shards}) != len(shards):
            raise ValueError("duplicate shard paths")
        for shard in shards:
            if not (shard / "EVALUATION_COMPLETE").is_file():
                raise ValueError("cannot use an incomplete shard")
            manifest = read(shard / "inference/manifest.json")
            execution = read(shard / "protocol-provenance.json")
            if REQUIRED_PROTOCOL - manifest.keys():
                raise ValueError(
                    "inference manifest lacks required budget/sampling/source fields"
                )
            revision = manifest["harness_revision"]
            if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
                raise ValueError("inference requires a pinned source revision")
            result["revisions"].add(revision)
            result["execution_versions"].add(execution["version"])
            index = manifest["shard_index"]
            if (
                index in indexes
                or not isinstance(index, int)
                or not 0 <= index < len(shards)
                or manifest["shard_count"] != len(shards)
                or manifest["full_selection_count"] != len(expected)
                or execution["shard_index"] != index
                or execution["shard_count"] != len(shards)
                or execution["full_selection_count"] != len(expected)
                or execution["dataset"] != name
                or execution["root_revision"] != revision
                or execution["training_performed"] is not False
                or execution["arm"] != ("rl" if adapter else "raw")
                or execution.get("adapter_updates") != (adapter if adapter else 0)
            ):
                raise ValueError(
                    "shard provenance or coverage differs from the frozen evaluation"
                )
            indexes.add(index)
            if manifest.get("central_adapter") != adapter:
                raise ValueError("summary and shard adapter paths differ")
            if manifest.get("central_adapter_sha256") != (
                files["adapter_model.safetensors"] if files else None
            ):
                raise ValueError("adapter weights changed since inference")
            config_hash = manifest.get("central_adapter_config_sha256")
            if "central_adapter_config_sha256" in manifest and config_hash != (
                files["adapter_config.json"] if files else None
            ):
                raise ValueError("adapter configuration changed since inference")
            result["config_attestation"].append(
                "attested"
                if "central_adapter_config_sha256" in manifest
                else "historical_not_attested"
            )
            protocol = {k: v for k, v in manifest.items() if k not in DYNAMIC}
            if name in result["protocols"] and result["protocols"][name] != protocol:
                raise ValueError("native inference protocol differs across shards")
            result["protocols"][name] = protocol
            part = index_unique(manifest["task_inputs"])
            if (
                manifest["selected_count"] != len(part)
                or not part
                or any(expected.get(k) != v for k, v in part.items())
            ):
                raise ValueError(
                    "shard manifest public task identities differ from selection"
                )
            pred = index_unique(rows(shard / "inference/predictions.jsonl"))
            score = index_unique(rows(shard / "scores.jsonl"))
            if set(pred) != set(part) or set(score) != set(part):
                raise ValueError("shard has missing or foreign predictions/scores")
            for key, row in pred.items():
                if any(row.get(k) != v for k, v in part[key].items()):
                    raise ValueError(
                        "prediction public input SHA or task identity differs"
                    )
                if row.get("protocol") != manifest["protocol"]:
                    raise ValueError("prediction delivery protocol differs")
                if key in predictions:
                    raise ValueError("duplicate task across shards")
            for key, row in score.items():
                if any(
                    row.get(k) != part[key][k]
                    for k in ("task_id", "benchmark", "split")
                ):
                    raise ValueError("score task identity differs")
            predictions.update(pred)
            scores.update(score)
            report = read(shard / "report.json")
            scorer = report.get("evaluation_provenance")
            if not scorer:
                raise ValueError("native scorer provenance is missing")
            for failure in report.get("preflight_failures", []):
                key = failure.get("task_id")
                if (
                    failure.get("status") != "inference_failed"
                    or key not in pred
                    or score[key]["status"] != "inference_failed"
                    or failure.get("inference_status") != pred[key]["status"]
                ):
                    raise ValueError(
                        "native scorer preflight has an unresolved input/scoring failure"
                    )
            benchmarks = {item["benchmark"] for item in part.values()}
            dataset = "rulearena_nba" if name == "nba" else "finauditing_finre"
            if set(scorer) != benchmarks:
                raise ValueError("native scorer benchmark differs from task inventory")
            for value in scorer.values():
                evaluator = value.get("evaluators", {}).get(dataset, {})
                if (
                    not evaluator.get("version")
                    or not evaluator.get("source_sha256")
                    or not value.get("official_sources")
                    or not value.get("public_sha256")
                    or not value.get("gold_sha256")
                ):
                    raise ValueError(
                        "native scorer definition/label-binding attestation is incomplete"
                    )
            for value in score.values():
                if value["status"] == "scored":
                    metric = value.get("metrics", {})
                    evaluator = scorer[value["benchmark"]]["evaluators"][dataset]
                    if (
                        metric.get("dataset") != dataset
                        or metric.get("evaluation_version") != evaluator["version"]
                    ):
                        raise ValueError(
                            "score does not use the attested native evaluator"
                        )
            if name in result["scorers"] and result["scorers"][name] != scorer:
                raise ValueError("native scorer/label binding differs across shards")
            result["scorers"][name] = scorer
            artifact_paths.update(
                shard / filename
                for filename in (
                    "EVALUATION_COMPLETE",
                    "inference/manifest.json",
                    "inference/predictions.jsonl",
                    "scores.jsonl",
                    "report.json",
                    "protocol-provenance.json",
                )
            )
        if (
            indexes != set(range(len(shards)))
            or set(predictions) != set(expected)
            or set(scores) != set(expected)
        ):
            raise ValueError(
                "evaluation does not cover every selected task exactly once"
            )
        measured, values = _summarize(predictions, scores)
        for key, value in measured.items():
            old = summary[name].get(key)
            if key == "accuracy":
                if not isinstance(old, (int, float)) or not math.isclose(
                    old, value, abs_tol=1e-12
                ):
                    raise ValueError(
                        "summary accuracy differs from native full-denominator scores"
                    )
            elif old != value:
                raise ValueError(f"summary {key} differs from native artifacts")
        result["datasets"][name] = {**measured, "values": values}
    if len(result["revisions"]) != 1 or len(result["execution_versions"]) != 1:
        raise ValueError("evaluation mixes execution source revisions/versions")
    result["artifact_snapshot_sha256"] = hashlib.sha256(
        encoded(sorted((str(p.resolve()), sha256(p)) for p in artifact_paths))
    ).hexdigest()
    return result


def _source_compatibility(arms, attestation):
    revisions = sorted(set().union(*(a["revisions"] for a in arms)))
    if len(revisions) == 1:
        return {"revisions": revisions, "compatibility": "identical source revision"}
    if (
        not attestation
        or not attestation.get("reason")
        or not set(revisions) <= set(attestation.get("revisions", []))
    ):
        raise ValueError(
            "source revisions differ; explicit reviewed source compatibility is required"
        )
    signatures = {}
    for revision in revisions:
        signatures[revision] = {
            path: subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(attestation["repository"]),
                    "rev-parse",
                    revision + ":" + path,
                ],
                text=True,
            ).strip()
            for path in INFERENCE_SOURCES
        }
    if any(value != signatures[revisions[0]] for value in signatures.values()):
        raise ValueError(
            "reviewed revisions change native/model-input source; use a new paired baseline"
        )
    return {
        "revisions": revisions,
        "compatibility": "explicit metadata/host-only review",
        "reason": attestation["reason"],
        "verified_source_objects": signatures,
    }


def require_same_protocol(arms, *, compatibility=None, same_tasks=True):
    first = arms[0]
    for arm in arms[1:]:
        if (
            arm["protocols"] != first["protocols"]
            or arm["execution_versions"] != first["execution_versions"]
        ):
            raise ValueError("native inference budgets/sampling/guidance differ")
        if same_tasks and (
            arm["identities"] != first["identities"]
            or arm["scorers"] != first["scorers"]
        ):
            raise ValueError("public tasks or native scorer/label binding differ")
        if not same_tasks:
            for name in NAMES:
                definitions = lambda x, name=name: {
                    benchmark: {
                        key: value.get(key)
                        for key in ("evaluators", "official_sources", "models")
                    }
                    for benchmark, value in x["scorers"][name].items()
                }
                if definitions(arm) != definitions(first):
                    raise ValueError(
                        "native scoring definitions differ between validation and test"
                    )
    return _source_compatibility(arms, compatibility)


def _documents(task):
    for item in task.get("files", []):
        if item.get("name") == "dcc-context.json":
            return {doc["sha256"] for doc in json.loads(item["text"])["documents"]}
    raise ValueError("native training/validation task lacks its document context")


def training_separation(path, validation):
    held = [task for name in NAMES for task in validation["tasks"][name]]
    ids, groups = {t["id"] for t in held}, {t["group_id"] for t in held}
    documents = set().union(*(_documents(t) for t in held))
    counts = Counter()
    seen = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task = row["metadata"]["benchmark_task"]
            dataset = task.get("metadata", {}).get("dcc", {}).get("dataset")
            name = {"rulearena_nba": "nba", "finauditing_finre": "finre"}.get(dataset)
            if (
                name is None
                or task.get("split") != "train"
                or not task.get("group_id")
                or task["id"] in seen
                or task["id"] in ids
                or task["group_id"] in groups
                or _documents(task) & documents
            ):
                raise ValueError(
                    "training source is not two-task, unique and validation-disjoint"
                )
            seen.add(task["id"])
            counts[name] += 1
    if any(not counts[name] for name in NAMES):
        raise ValueError("training source must cover both datasets")
    return {
        "source": str(Path(path).resolve()),
        "sha256": sha256(path),
        "tasks": dict(counts),
        "task_group_document_overlap": 0,
    }


def _aggregate(arm):
    return {
        name: {k: v for k, v in arm["datasets"][name].items() if k != "values"}
        for name in NAMES
    }


def _load_repeats(
    paths, expected_counts, *, required=None, label="candidate", compatibility=None
):
    if not isinstance(paths, list) or not paths:
        raise ValueError(f"{label} repeats must be a nonempty summary list")
    if required is not None and len(paths) != required:
        raise ValueError(
            f"predeclared {label} repeat count is {required}, got {len(paths)}"
        )
    if len({Path(p).resolve() for p in paths}) != len(paths):
        raise ValueError("a repeated summary cannot count as another inference repeat")
    repeats = [
        load_evaluation(p, "validation", expected_counts=expected_counts) for p in paths
    ]
    seen = set()
    for arm in repeats:
        runs = set(arm["inference_runs"])
        if seen & runs:
            raise ValueError(
                "separate repeats must reference separate native inference runs"
            )
        seen.update(runs)
    require_same_protocol(repeats, compatibility=compatibility)
    return repeats


def _accuracy_range(repeats):
    return {
        name: {
            "mean": sum(a["datasets"][name]["correct"] for a in repeats)
            / (len(repeats) * repeats[0]["datasets"][name]["questions"]),
            "minimum": min(a["datasets"][name]["accuracy"] for a in repeats),
            "maximum": max(a["datasets"][name]["accuracy"] for a in repeats),
        }
        for name in NAMES
    }


def _mean_metrics(repeats):
    ranges = _accuracy_range(repeats)
    result = {}
    for name in NAMES:
        measured = [a["datasets"][name] for a in repeats]
        status = Counter()
        for item in measured:
            status.update(item["prediction_status_counts"])
        result[name] = {
            "questions": measured[0]["questions"],
            "repeats": len(repeats),
            "accuracy": ranges[name]["mean"],
            "correct_mean": statistics.mean(m["correct"] for m in measured),
            "scored_mean": statistics.mean(m["scored"] for m in measured),
            "empty_predictions_mean": statistics.mean(
                m["empty_predictions"] for m in measured
            ),
            "prediction_status_counts_total": dict(status),
        }
    return result


def _repeat_disagreement(repeats):
    return {
        name: sum(
            len({a["datasets"][name]["values"][key] for a in repeats}) > 1
            for key in repeats[0]["datasets"][name]["values"]
        )
        for name in NAMES
    }


def _repeat_record(arm):
    return {
        "summary": arm["path"],
        "summary_sha256": sha256(arm["path"]),
        "artifact_snapshot_sha256": arm["artifact_snapshot_sha256"],
        "metrics": _aggregate(arm),
        "adapter_config_attestation": sorted(set(arm["config_attestation"])),
    }


def _recheck_chosen_repeats(chosen, counts):
    # Legacy single-summary freezes remain readable. New freezes bind every
    # native repeat so neither a lucky run nor a changed non-primary run can win.
    records = chosen.get("validation_repeats") or [chosen]
    repeats = []
    for record in records:
        arm = load_evaluation(record["summary"], "validation", expected_counts=counts)
        if (
            sha256(arm["path"]) != record["summary_sha256"]
            or arm["artifact_snapshot_sha256"] != record["artifact_snapshot_sha256"]
            or arm["adapter_files"] != chosen["adapter_files"]
        ):
            raise ValueError(
                "chosen validation artifacts changed after selection was frozen"
            )
        repeats.append(arm)
    return repeats


def freeze_selection(config, output, *, expected_counts=None):
    """Select only on complete validation and atomically freeze adapter files."""
    required = config.get("required_repeats", {})
    if (
        not isinstance(required, dict)
        or set(required) - {"raw", "candidate"}
        or any(type(n) is not int or n < 1 for n in required.values())
    ):
        raise ValueError("required_repeats must specify positive raw/candidate counts")
    baselines = _load_repeats(
        config["baselines"],
        expected_counts,
        required=required.get("raw"),
        label="raw",
        compatibility=config.get("source_compatibility"),
    )
    if not baselines or any(a["adapter"] for a in baselines):
        raise ValueError("at least one raw validation baseline is required")
    reference = _accuracy_range(baselines)
    candidates, arms, policies = [], list(baselines), set()
    for item in config["candidates"]:
        paths = item.get("summaries") if "summaries" in item else [item["summary"]]
        if (
            "summary" in item
            and "summaries" in item
            and (
                not paths or Path(item["summary"]).resolve() != Path(paths[0]).resolve()
            )
        ):
            raise ValueError("singular summary must agree with the first listed repeat")
        repeats = _load_repeats(
            paths,
            expected_counts,
            required=required.get("candidate"),
            compatibility=config.get("source_compatibility"),
        )
        arm = repeats[0]
        if (
            not arm["adapter"]
            or type(item["step"]) is not int
            or item["step"] < 1
            or any(a["adapter_files"] != arm["adapter_files"] for a in repeats)
        ):
            raise ValueError(
                "candidate repeats need the same actual adapter weights/config and positive optimizer step"
            )
        policy = hashlib.sha256(encoded(arm["adapter_files"])).hexdigest()
        if policy in policies:
            raise ValueError(
                "the same policy appears as separate candidates; group its summaries as repeats"
            )
        policies.add(policy)
        for repeat in repeats:
            recovery = Path(repeat["adapter"]) / "recovery.json"
            if recovery.exists() and read(recovery)["step"] != item["step"]:
                raise ValueError("candidate step differs from checkpoint recovery")
        separation = training_separation(
            item.get("training_source") or config["training_source"], arm
        )
        ranges = _accuracy_range(repeats)
        gain = {name: ranges[name]["mean"] - reference[name]["mean"] for name in NAMES}
        key = (min(gain.values()), statistics.mean(gain.values()))
        records = [_repeat_record(a) for a in repeats]
        candidates.append(
            {
                "trial": item.get("trial"),
                "step": item["step"],
                "summary": arm["path"],
                "summary_sha256": sha256(arm["path"]),
                "adapter": arm["adapter"],
                "artifact_snapshot_sha256": arm["artifact_snapshot_sha256"],
                "adapter_files": arm["adapter_files"],
                "summaries": [a["path"] for a in repeats],
                "validation_repeats": records,
                "metrics": _mean_metrics(repeats),
                "accuracy_range": ranges,
                "repeat_task_correctness_disagreements": _repeat_disagreement(repeats),
                "gain_vs_raw_mean": gain,
                "gain_vs_strongest_raw": {
                    n: ranges[n]["mean"] - reference[n]["maximum"] for n in NAMES
                },
                "regressed_datasets": [n for n in NAMES if gain[n] < 0],
                "selection_key": list(key),
                "training_isolation": separation,
                "adapter_config_attestation": sorted(
                    {v for a in repeats for v in a["config_attestation"]}
                ),
            }
        )
        arms.extend(repeats)
    if not candidates:
        raise ValueError("at least one validation candidate is required")
    compatibility = require_same_protocol(
        arms, compatibility=config.get("source_compatibility")
    )
    chosen = max(
        candidates, key=lambda c: (*c["selection_key"], -c["step"], c["summary"])
    )
    _recheck_chosen_repeats(chosen, expected_counts or COUNTS["validation"])
    frozen = {
        "version": 2,
        "selection_phase": "validation",
        "basis": "maximum minimum candidate repeat-mean native accuracy gain versus mean raw repeats, then mean gain; earliest step breaks exact ties",
        "required_repeats": required,
        "validation_counts": dict(expected_counts or COUNTS["validation"]),
        "raw_repeats": [
            {
                **_repeat_record(b),
                "sha256": sha256(b["path"]),
            }
            for b in baselines
        ],
        "raw_accuracy_range": reference,
        "raw_task_correctness_disagreements": _repeat_disagreement(baselines),
        "chosen": chosen,
        "candidates": candidates,
        "protocols": arms[0]["protocols"],
        "scorers": arms[0]["scorers"],
        "execution_versions": sorted(arms[0]["execution_versions"]),
        "source_provenance": compatibility,
        "source_compatibility": config.get("source_compatibility"),
    }
    output = Path(output).resolve()
    existing = output / "checkpoint-selection.json"
    if existing.exists():
        previous = read(existing)
        if {k: v for k, v in previous.items() if k != "created_at"} != frozen:
            raise ValueError(
                "selection is already frozen; refuse to change it after test access"
            )
        verify_frozen(output)
        return previous
    if output.exists():
        raise FileExistsError(
            "selection output must be new or an identical completed freeze"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        adapter = staging / "selected-adapter"
        adapter.mkdir()
        for filename in ADAPTER_FILES:
            shutil.copyfile(Path(chosen["adapter"]) / filename, adapter / filename)
        if adapter_files(adapter) != chosen["adapter_files"]:
            raise ValueError("checkpoint changed during freeze")
        frozen["created_at"] = time.time()
        write_new(staging / "checkpoint-selection.json", frozen)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return frozen


def verify_frozen(directory):
    directory = Path(directory).resolve()
    frozen = read(directory / "checkpoint-selection.json")
    if (
        frozen.get("selection_phase") != "validation"
        or adapter_files(directory / "selected-adapter")
        != frozen["chosen"]["adapter_files"]
    ):
        raise ValueError("frozen selection or adapter files changed")
    return frozen


def prepare_test(selection, output, arm):
    """Bind an empty test run to the immutable selection before any inference."""
    selection, output = Path(selection).resolve(), Path(output).resolve()
    frozen = verify_frozen(selection)
    receipt = {
        "selection": str(selection),
        "selection_sha256": sha256(selection / "checkpoint-selection.json"),
        "adapter_files": frozen["chosen"]["adapter_files"],
        "arm": arm,
    }
    target = output / "selection-before-test.json"
    if target.exists():
        previous = read(target)
        if {k: v for k, v in previous.items() if k != "created_at"} != receipt:
            raise ValueError("test run is already bound to another selection or arm")
        return previous
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "cannot retrospectively freeze selection after test artifacts exist"
        )
    output.mkdir(parents=True, exist_ok=True)
    receipt["created_at"] = time.time()
    write_new(target, receipt)
    return receipt


def _mcnemar(wins, losses):
    discordant = wins + losses
    return min(
        1.0,
        2
        * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
        / 2**discordant,
    )


def aggregate_tests(selection, raw_path, rl_path, *, expected_counts=None):
    selection = Path(selection).resolve()
    frozen = verify_frozen(selection)
    arms = [
        load_evaluation(p, "test", expected_counts=expected_counts)
        for p in (raw_path, rl_path)
    ]
    raw, rl = arms
    if (
        raw["adapter"] is not None
        or rl["adapter_files"] != frozen["chosen"]["adapter_files"]
    ):
        raise ValueError("test arms must be raw and exactly the frozen shared adapter")
    for arm, name in zip(arms, ("raw", "rl"), strict=True):
        receipt_path = Path(arm["path"]).parent / "selection-before-test.json"
        receipt = read(receipt_path)
        if (
            receipt.get("arm") != name
            or receipt.get("selection") != str(selection)
            or receipt.get("selection_sha256")
            != sha256(selection / "checkpoint-selection.json")
            or receipt.get("adapter_files") != frozen["chosen"]["adapter_files"]
        ):
            raise ValueError(
                "test run was not bound to this frozen selection before inference"
            )
        for paths in read(arm["path"])["provenance"]["shards"].values():
            # Compare filesystem timestamps to one another: overlayfs can
            # quantize mtime below Python's wall-clock sub-millisecond value.
            if any(
                receipt_path.stat().st_mtime_ns
                > (Path(p) / "inference/manifest.json").stat().st_mtime_ns
                for p in paths
            ):
                raise ValueError(
                    "selection receipt was written after test inference began"
                )
    source = require_same_protocol(
        arms, compatibility=frozen.get("source_compatibility")
    )
    validations = _recheck_chosen_repeats(frozen["chosen"], frozen["validation_counts"])
    require_same_protocol(validations, compatibility=frozen.get("source_compatibility"))
    require_same_protocol(
        [*validations, *arms],
        compatibility=frozen.get("source_compatibility"),
        same_tasks=False,
    )
    result = {
        "selection_sha256": sha256(selection / "checkpoint-selection.json"),
        "chosen_step": frozen["chosen"]["step"],
        "chosen_trial": frozen["chosen"]["trial"],
        "selection_basis": "validation only; test results cannot change the frozen choice",
        "validation_repeat_counts": {
            "raw": len(frozen["raw_repeats"]),
            "chosen": len(validations),
        },
        "source_provenance": source,
        "datasets": {},
    }
    for name in NAMES:
        before, after = raw["datasets"][name], rl["datasets"][name]
        wins = sum(
            after["values"][key] > value for key, value in before["values"].items()
        )
        losses = sum(
            after["values"][key] < value for key, value in before["values"].items()
        )
        result["datasets"][name] = {
            "raw": {k: v for k, v in before.items() if k != "values"},
            "rl": {k: v for k, v in after.items() if k != "values"},
            "correct_delta": after["correct"] - before["correct"],
            "accuracy_delta": after["accuracy"] - before["accuracy"],
            "paired_wins": wins,
            "paired_losses": losses,
            "paired_ties": before["questions"] - wins - losses,
            "mcnemar_exact_two_sided": _mcnemar(wins, losses),
        }
    result["both_datasets_improved"] = all(
        result["datasets"][n]["correct_delta"] > 0 for n in NAMES
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("select")
    choose.add_argument("--config", required=True, type=Path)
    choose.add_argument("--output", required=True, type=Path)
    prepare = commands.add_parser("prepare-test")
    prepare.add_argument("--selection", required=True, type=Path)
    prepare.add_argument("--arm", required=True, choices=("raw", "rl"))
    prepare.add_argument("--output", required=True, type=Path)
    aggregate = commands.add_parser("aggregate")
    aggregate.add_argument("--selection", required=True, type=Path)
    aggregate.add_argument("--raw", required=True, type=Path)
    aggregate.add_argument("--rl", required=True, type=Path)
    aggregate.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "select":
        result = freeze_selection(read(args.config), args.output)
        print(
            json.dumps(
                {
                    "chosen": result["chosen"],
                    "frozen_adapter": str(args.output.resolve() / "selected-adapter"),
                }
            )
        )
    elif args.command == "prepare-test":
        print(json.dumps(prepare_test(args.selection, args.output, args.arm)))
    else:
        result = aggregate_tests(args.selection, args.raw, args.rl)
        write_new(args.output, result)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
