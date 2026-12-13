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


def _weights_run(tmp_path, monkeypatch, *, iteration=2):
    from types import SimpleNamespace
    from slime.backends.megatron_utils import hf_checkpoint_saver as saver

    run = _make_run(tmp_path)
    (run / "resolved_config.yaml").write_text(json.dumps({"train_steps": 3, "checkpoint_save_mode": "weights_only"}))
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "config.json").write_text('{}')
    (origin / "tokenizer.json").write_text('{}')
    writer = saver._SafetensorShardWriter(origin, enabled=True)
    writer.write([("model.weight", torch.ones(2, 2))], shard_idx=0)
    writer.finalize()

    def export(args, path, model):
        saver._copy_hf_assets(args.hf_checkpoint, path)
        writer = saver._SafetensorShardWriter(path, enabled=True)
        writer.write([("model.weight", torch.ones(2, 2))], shard_idx=0)
        writer.finalize()

    monkeypatch.setattr(saver, "save_hf_model_to_path", export)
    saver.save_latest_hf_model(SimpleNamespace(save=str(run / "checkpoints"), hf_checkpoint=str(origin)), None, iteration=iteration)
    return run


def test_weights_audit_checks_hf_step_without_requiring_optimizer(tmp_path, monkeypatch):
    run = _weights_run(tmp_path, monkeypatch)
    # A corrupt legacy optimizer file must not be consulted in weights-only mode.
    (run / "checkpoints/iter_0000002/common.pt").write_bytes(b"not a checkpoint")
    result = audit_run(run)
    assert result["completion_verified"]
    assert result["checkpoint"]["mode"] == "weights_only"
    assert result["checkpoint"]["iteration"] == 2
    assert result["checkpoint"]["resumable"] is False


def test_weights_audit_rejects_truncated_shard_and_wrong_step(tmp_path, monkeypatch):
    run = _weights_run(tmp_path, monkeypatch)
    p = run / "metrics/metrics.jsonl"
    data = p.read_text().replace('"train/step": 2', '"train/step": 3')
    p.write_text(data)
    with pytest.raises(AuditError, match="latest successful"):
        audit_run(run)
    p.write_text(data.replace('"train/step": 3', '"train/step": 2'))
    shard = next((run / "checkpoints/hf_step_2").glob('*.safetensors'))
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(AuditError, match="HF checkpoint"):
        audit_run(run)
def test_audit_does_not_count_legacy_critic_success_as_actor_update(tmp_path: Path) -> None:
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


def test_weights_audit_uses_explicit_rollout_identity_for_uneven_updates(tmp_path, monkeypatch):
    run = _weights_run(tmp_path, monkeypatch, iteration=1)
    records = [
        {
            "metrics": {
                "train/step": rollout * steps + step,
                "train/rollout_id": rollout,
                "train/step_in_rollout": step,
                "train/steps_in_rollout": steps,
                "train/optimizer_update_successful": 1,
            }
        }
        for rollout, steps in enumerate([2, 1])
        for step in range(steps)
    ]
    (run / "metrics/metrics.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    result = audit_run(run)
    assert result["successful_optimizer_updates"] == 3
    assert result["deduplicated_metric_records"] == 0
    assert result["checkpoint"]["iteration"] == 1
    assert result["checkpoint"]["resumable"] is False
