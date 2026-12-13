"""Strict append-only local metric records independent of W&B/TensorBoard."""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_METRICS_LOCK = threading.Lock()


def _json_value(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def append_local_metrics(metrics: dict[str, Any], step_key: str) -> None:
    """Append one metric group to ``SLIME_METRICS_JSONL`` when configured."""

    destination = os.environ.get("SLIME_METRICS_JSONL")
    if not destination:
        return
    record = {
        "recorded_at_unix": time.time(),
        "pid": os.getpid(),
        "step_key": step_key,
        "run_id": os.environ.get("SLIME_RUN_ID", ""),
        "metrics": {key: _json_value(value) for key, value in metrics.items()},
    }
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
    with _METRICS_LOCK, path.open("ab", buffering=0) as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(encoded)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def record_train_batch_materialized(
    batch: dict[str, Any],
    *,
    rollout_id: int,
    step_id: int,
    microbatch_ordinal: int,
    first_model_chunk: bool,
    schedule_plan: bool,
    parallel_state: Any,
    role: str = "actor",
) -> None:
    """Record one DP representative's batch, before its forward or plan call.

    Select TP0/CP0/PP0 and the caller's first model-chunk iterator. Counts
    describe real input sequences, excluding the dummy sequence in a DP slot.
    Mask element counts use tensor metadata; active mask values are not read.
    This event does not establish that the model call or optimizer completed.
    """
    if not os.environ.get("SLIME_METRICS_JSONL") or not first_model_chunk:
        return
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    cp_rank = parallel_state.get_context_parallel_rank()
    pp_rank = parallel_state.get_pipeline_model_parallel_rank()
    if tp_rank != 0 or cp_rank != 0 or pp_rank != 0:
        return
    padding = bool(batch.get("dp_padding", False))
    metrics = {
        "train_batch/rollout_id": rollout_id,
        "train_batch/step_in_rollout": step_id,
        "train_batch/microbatch_ordinal": microbatch_ordinal,
        "train_batch/dp_rank": parallel_state.get_data_parallel_rank(with_context_parallel=False),
        "train_batch/tp_rank": tp_rank,
        "train_batch/cp_rank": cp_rank,
        "train_batch/pp_rank": pp_rank,
        "train_batch/model_chunk": 0,
        "train_batch/role": role if role in {"actor", "critic"} else "other",
        "train_batch/event": "plan_batch_materialized" if schedule_plan else "batch_materialized",
        "train_batch/real_slots": int(not padding),
        "train_batch/padding_slots": int(padding),
        "train_batch/real_samples": 0 if padding else len(batch["total_lengths"]),
        "train_batch/real_tokens": 0 if padding else sum(batch["total_lengths"]),
        "train_batch/real_response_tokens": 0 if padding else sum(batch["response_lengths"]),
        "train_batch/real_loss_mask_numel": 0 if padding else sum(mask.numel() for mask in batch["loss_masks"]),
        "train_batch/active_mask_tokens_known": 0,
    }
    try:
        append_local_metrics(metrics, "train_batch/rollout_id")
    except OSError:
        logging.getLogger(__name__).warning("Could not append local training batch metrics")


@contextmanager
def measure_phase(name: str, index: int | None, *, step_key: str = "phase/rollout_id"):
    """Time a blocking operation immediately, even on the final rollout.

    Use a separate index so publishing, saving or draining cannot increment
    the training step. A failed operation must keep its original exception.
    """
    if not os.environ.get("SLIME_METRICS_JSONL"):
        yield
        return
    started = time.monotonic()
    failed = True
    try:
        yield
        failed = False
    finally:
        metrics = {step_key: index, f"perf/{name}_time": time.monotonic() - started}
        if failed:
            metrics[f"perf/{name}_failed"] = 1
        try:
            append_local_metrics(metrics, step_key)
        except OSError:
            logging.getLogger(__name__).warning("Could not append local phase timing for %s", name)
