from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from slime_plugins.stackplanner.audit import AuditError, audit_run


def _make_run(tmp_path: Path, updates: int = 3) -> Path:
    run = tmp_path / "run"
    (run / "metrics").mkdir(parents=True)
    (run / "resolved_config.yaml").write_text(
        json.dumps({"train_steps": updates}), encoding="utf-8"
    )
    records = [
        {
            "metrics": {
                "train/step": step,
                "train/optimizer_update_successful": 1,
            }
        }
        for step in range(updates)
    ]
    records.append(records[-1])
    (run / "metrics/metrics.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    checkpoint = run / "checkpoints"
    iteration = updates - 1
    state_dir = checkpoint / f"iter_{iteration:07d}"
    state_dir.mkdir(parents=True)
    (checkpoint / "latest_checkpointed_iteration.txt").write_text(
        str(iteration), encoding="utf-8"
    )
    torch.save(
        {
            "iteration": iteration,
            "optimizer": {"state": {}},
            "opt_param_scheduler": {"num_steps": updates},
        },
        state_dir / "common.pt",
    )
    return run


def test_audit_proves_deduplicated_updates_and_checkpoint(tmp_path: Path) -> None:
    report = audit_run(_make_run(tmp_path))

    assert report["completion_verified"] is True
    assert report["successful_optimizer_updates"] == 3
    assert report["deduplicated_metric_records"] == 1
    assert report["checkpoint"]["iteration"] == 2


def test_audit_rejects_missing_successful_update(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    lines = (run / "metrics/metrics.jsonl").read_text().splitlines()
    (run / "metrics/metrics.jsonl").write_text("\n".join(lines[:-2]) + "\n")

    with pytest.raises(AuditError, match="do not prove exactly"):
        audit_run(run)


def test_audit_rejects_checkpoint_that_lags_metrics(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    (run / "checkpoints/latest_checkpointed_iteration.txt").write_text("1")

    with pytest.raises(AuditError, match="tracked checkpoint directory is missing"):
        audit_run(run)


def test_audit_does_not_count_legacy_critic_success_as_actor_update(
    tmp_path: Path,
) -> None:
    run = _make_run(tmp_path)
    records = []
    for step in range(3):
        records.extend(
            [
                {
                    "metrics": {
                        "train/step": step,
                        "train/loss": 0.1,
                        "train/optimizer_update_successful": 0,
                    }
                },
                {
                    "metrics": {
                        "train/step": step,
                        "train/critic-loss": 0.2,
                        "train/critic-grad_norm": 1.0,
                        "train/optimizer_update_successful": 1,
                    }
                },
            ]
        )
    (run / "metrics/metrics.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    with pytest.raises(AuditError, match="found 0"):
        audit_run(run)


def test_legacy_critic_records_do_not_inflate_actor_duplicates(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    path = run / "metrics/metrics.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        for step in range(3):
            stream.write(
                json.dumps(
                    {
                        "metrics": {
                            "train/step": step,
                            "train/critic-grad_norm": 1.0,
                            "train/optimizer_update_successful": 1,
                        }
                    }
                )
                + "\n"
            )
    report = audit_run(run)
    assert report["successful_optimizer_updates"] == 3
    assert report["deduplicated_metric_records"] == 1


def test_scheduler_counts_global_samples_rather_than_optimizer_updates(
    tmp_path: Path,
) -> None:
    run = _make_run(tmp_path)
    path = run / "metrics/metrics.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        record["metrics"]["train/global_batch_size"] = 8
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(AuditError, match="scheduler"):
        audit_run(run)


def test_scheduler_sample_count_accepts_deduplication_and_resumed_history(
    tmp_path: Path,
) -> None:
    run = _make_run(tmp_path)
    path = run / "metrics/metrics.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        record["metrics"]["train/global_batch_size"] = 8
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    common = run / "checkpoints/iter_0000002/common.pt"
    state = torch.load(common, weights_only=False)
    state["opt_param_scheduler"]["num_steps"] = 40
    torch.save(state, common)
    assert audit_run(run)["successful_optimizer_updates"] == 3


def test_known_sample_counts_are_kept_when_legacy_steps_have_no_count(
    tmp_path: Path,
) -> None:
    run = _make_run(tmp_path)
    path = run / "metrics/metrics.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["metrics"]["train/global_batch_size"] = 8
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(AuditError, match="scheduler"):
        audit_run(run)


@pytest.mark.parametrize("count", [True, 0, -1, "8", 8.0])
def test_audit_rejects_invalid_native_global_batch_size(tmp_path: Path, count) -> None:
    run = _make_run(tmp_path)
    path = run / "metrics/metrics.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["metrics"]["train/global_batch_size"] = count
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(AuditError, match="invalid global batch size"):
        audit_run(run)
