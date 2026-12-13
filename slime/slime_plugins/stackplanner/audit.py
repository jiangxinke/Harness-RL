"""Completion checks for a StackPlanner training run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


class AuditError(RuntimeError):
    """Raised when persisted metrics and checkpoints do not prove completion."""


def _load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AuditError(f"training metrics are unreadable: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditError(f"invalid metrics JSON on line {line_number}: {exc}") from exc
        if isinstance(record, dict):
            records.append(record)
    return records


_Counts = dict[tuple[int, int], int]


def _successful_steps(
    records: list[dict[str, Any]],
) -> tuple[set[tuple[int, int]], int, _Counts, _Counts]:
    steps: list[tuple[int, int]] = []
    sample_counts: _Counts = {}
    scheduler_samples: _Counts = {}
    rollout_sizes: dict[int, int] = {}
    legacy_seen = multi_step_seen = False
    identity_keys = ("train/rollout_id", "train/step_in_rollout", "train/steps_in_rollout")
    for record in records:
        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            continue
        # Older critic logs reused the actor update key. They cannot prove an
        # actor update, even when the critic optimizer succeeded at that step.
        if "train/critic-grad_norm" in metrics:
            continue
        if metrics.get("train/optimizer_update_successful") != 1:
            continue
        if any(key in metrics for key in identity_keys):
            values = [metrics.get(key) for key in identity_keys]
            if any(type(value) is not int for value in values):
                raise AuditError("successful update has an incomplete or invalid native step identity")
            rollout_id, step_id, num_steps = values
            if rollout_id < 0 or not 0 <= step_id < num_steps:
                raise AuditError("successful update has an invalid native step identity")
            if rollout_id in rollout_sizes and rollout_sizes[rollout_id] != num_steps:
                raise AuditError("successful updates have conflicting rollout step counts")
            rollout_sizes[rollout_id] = num_steps
            multi_step_seen |= num_steps > 1
            identity = (rollout_id, step_id)
        else:
            step = metrics.get("train/step")
            if not isinstance(step, int) or step < 0:
                continue
            # Preserve the legacy single-step interpretation. It cannot be
            # combined safely with a known multi-step rollout history.
            legacy_seen = True
            identity = (step, 0)
        if legacy_seen and multi_step_seen:
            raise AuditError("legacy and native multi-step update identities are ambiguous")
        steps.append(identity)
        count = metrics.get("train/global_batch_size")
        if count is not None:
            if type(count) is not int or count < 1:
                raise AuditError("successful update has an invalid global batch size")
            if identity in sample_counts and sample_counts[identity] != count:
                raise AuditError("successful update has conflicting global batch sizes")
            sample_counts[identity] = count
        total = metrics.get("train/scheduler_samples")
        if total is not None:
            if type(total) is not int or total < 1:
                raise AuditError("invalid scheduler sample count")
            if scheduler_samples.setdefault(identity, total) != total:
                raise AuditError("conflicting scheduler sample counts for one update")

    unique = set(steps)
    rollouts = {rollout for rollout, _ in unique}
    if rollouts and (
        max(rollouts) - min(rollouts) + 1 != len(rollouts)
        or sum(rollout_sizes.get(r, 1) for r in rollouts) != len(unique)
    ):
        raise AuditError("missing rollout or step before the latest successful update")
    return unique, len(steps) - len(unique), sample_counts, scheduler_samples


def audit_run(run_dir: str | Path, expected_updates: int | None = None) -> dict[str, Any]:
    """Verify optimizer-update metrics and the selected checkpoint format."""

    run_path = Path(run_dir).resolve()
    try:
        config = json.loads((run_path / "resolved_config.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AuditError(f"cannot read training configuration: {exc}") from exc
    if expected_updates is None:
        try:
            expected_updates = int(config["train_steps"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise AuditError(f"cannot determine expected optimizer updates: {exc}") from exc
    if expected_updates < 1:
        raise AuditError("expected optimizer updates must be positive")

    records = _load_records(run_path / "metrics/metrics.jsonl")
    successful_steps, duplicates, sample_counts, scheduler_samples = _successful_steps(records)
    if len(successful_steps) != expected_updates:
        raise AuditError(f"metrics do not prove exactly {expected_updates} successful optimizer updates; found {len(successful_steps)}")

    checkpoint_root = run_path / "checkpoints"
    source = checkpoint_root / "start/source.json"
    try:
        start = json.loads(source.read_text(encoding="utf-8")).get("start_rollout_id") if source.exists() else None
    except (OSError, ValueError, AttributeError) as exc:
        raise AuditError("invalid launch metadata") from exc
    if start is not None and (type(start) is not int or min(successful_steps)[0] != start):
        raise AuditError("first rollout differs from the recorded launch boundary")

    if config.get("checkpoint_save_mode", "full") == "weights_only":
        from slime.backends.megatron_utils.hf_checkpoint_saver import read_latest_hf_checkpoint

        try:
            latest = read_latest_hf_checkpoint(checkpoint_root)
        except Exception as exc:
            raise AuditError(f"HF checkpoint validation failed: {exc}") from exc
        if latest["iteration"] != max(rollout_id for rollout_id, _ in successful_steps):
            raise AuditError("HF checkpoint step does not match the latest successful optimizer update")
        return {
            "completion_verified": True,
            "successful_optimizer_updates": len(successful_steps),
            "deduplicated_metric_records": duplicates,
            "checkpoint": {"mode": "weights_only", "resumable": False, "iteration": latest["iteration"], "path": str(checkpoint_root / latest["directory"])},
        }
    tracker = checkpoint_root / "latest_checkpointed_iteration.txt"
    try:
        iteration = int(tracker.read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        raise AuditError(f"checkpoint tracker is unreadable: {exc}") from exc
    checkpoint_dir = checkpoint_root / f"iter_{iteration:07d}"
    if not checkpoint_dir.is_dir():
        raise AuditError(f"tracked checkpoint directory is missing: {checkpoint_dir}")
    common_path = checkpoint_dir / "common.pt"
    try:
        state = torch.load(common_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise AuditError(f"checkpoint state is unreadable: {exc}") from exc
    if not isinstance(state, dict):
        raise AuditError("checkpoint state must be a mapping")
    if state.get("iteration") != iteration:
        raise AuditError("checkpoint iteration does not match its tracker")
    if iteration != max(rollout_id for rollout_id, _ in successful_steps):
        raise AuditError("checkpoint iteration does not match the latest successful optimizer update")
    if not isinstance(state.get("optimizer"), dict):
        raise AuditError("checkpoint does not contain optimizer state")
    scheduler = state.get("opt_param_scheduler")
    # Native Megatron increments this scheduler by the global sample count.
    # An unknown legacy count contributes only its one-sample lower bound.
    required_samples = sum(sample_counts.values()) + len(successful_steps - sample_counts.keys())
    consumed = scheduler.get("num_steps") if isinstance(scheduler, dict) else None
    if type(consumed) not in (int, float) or not required_samples <= consumed < float("inf"):
        raise AuditError("checkpoint scheduler does not cover the expected updates")
    if len(sample_counts) == len(successful_steps):
        cursor = consumed - required_samples
        if start and not cursor:
            raise AuditError("resumed scheduler lost the earlier sample count")
        for step in sorted(successful_steps):
            cursor += sample_counts[step]
            if step in scheduler_samples and scheduler_samples[step] != cursor:
                raise AuditError("scheduler progression differs from the actor updates")

    return {
        "completion_verified": True,
        "successful_optimizer_updates": len(successful_steps),
        "deduplicated_metric_records": duplicates,
        "checkpoint": {
            "iteration": iteration,
            "path": str(checkpoint_dir),
        },
    }
