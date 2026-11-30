"""Persistent completion must follow a closed, fully copied evaluation."""

import pytest
import tarfile

from stage_evaluation import ARCHIVE, MARKER, snapshot


def test_snapshot_does_not_publish_completion_or_open_temporary_files(tmp_path):
    local, persistent = tmp_path / "local", tmp_path / "persistent"
    local.mkdir()
    (local / "inference").mkdir()
    (local / "inference/predictions.jsonl").write_text('{"status":"unfinished"}\n')
    (local / "predictions.copying").write_text("unfinished write")
    (local / MARKER).write_text("complete only after final flush\n")
    snapshot(local, persistent)
    with tarfile.open(persistent / ARCHIVE) as handle:
        assert (
            handle.extractfile("./inference/predictions.jsonl").read()
            == b'{"status":"unfinished"}\n'
        )
        assert "./predictions.copying" not in handle.getnames()
        assert "./" + MARKER not in handle.getnames()
    assert not (persistent / "predictions.copying").exists()
    assert not (persistent / MARKER).exists()
    snapshot(local, persistent, complete=True)
    assert (persistent / "inference/predictions.jsonl").read_text() == (
        local / "inference/predictions.jsonl"
    ).read_text()
    assert (persistent / MARKER).read_text() == (local / MARKER).read_text()


def test_snapshot_rejects_recursive_directories(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        snapshot(tmp_path, tmp_path / "child")


def test_training_snapshot_persists_checkpoint_before_completion(tmp_path):
    local, persistent = tmp_path / "local", tmp_path / "persistent"
    checkpoint = local / "recovery/step048"
    checkpoint.mkdir(parents=True)
    (checkpoint / "optimizer.pt").write_bytes(b"optimizer state")
    (local / "metrics.jsonl").write_text('{"step":48}\n')
    (local / "TRAINING_COMPLETE").write_text("50\n")
    settings = {
        "marker": "TRAINING_COMPLETE",
        "archive_name": "training.tar",
        "final_files": ("metrics.jsonl",),
    }
    snapshot(local, persistent, **settings)
    assert not (persistent / "TRAINING_COMPLETE").exists()
    with tarfile.open(persistent / "training.tar") as handle:
        assert (
            handle.extractfile("./recovery/step048/optimizer.pt").read()
            == b"optimizer state"
        )
        assert "./TRAINING_COMPLETE" not in handle.getnames()
    snapshot(local, persistent, complete=True, **settings)
    assert (persistent / "metrics.jsonl").read_text() == '{"step":48}\n'
    assert (persistent / "TRAINING_COMPLETE").read_text() == "50\n"


def test_resume_preserves_optimizer_progress_and_ignores_partial_checkpoint(tmp_path):
    import json
    from stage_evaluation import resume_command

    for step in (48, 49):
        path = tmp_path / "recovery" / f"step{step:03d}"
        path.mkdir(parents=True)
        (path / "adapter_model.safetensors").write_bytes(b"weights")
        (path / "recovery.json").write_text(json.dumps({"step": step}))
        if step == 48:
            (path / "optimizer.pt").write_bytes(b"optimizer")
    assert resume_command(["train", "--resume", "old"], tmp_path) == [
        "train",
        "--resume",
        str(tmp_path / "recovery/step048"),
    ]
    (tmp_path / "recovery/step049/optimizer.pt").write_bytes(b"optimizer")
    assert resume_command(["train"], tmp_path)[-1].endswith("step049")


def test_owned_local_resume_starts_compute_before_shared_metadata(
    tmp_path, monkeypatch
):
    import json
    import sys
    from pathlib import Path
    from stage_evaluation import main

    local, persistent = tmp_path / "local", tmp_path / "persistent"
    local.mkdir()
    started = local / "STARTED"
    marker = persistent / MARKER
    original_exists = Path.exists

    def no_early_shared_probe(path):
        if path == marker and not original_exists(started):
            raise AssertionError("shared metadata probed before compute started")
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", no_early_shared_probe)
    code = (
        f"from pathlib import Path; Path({str(started)!r}).write_text('started'); "
        f"Path({str(local / MARKER)!r}).write_text('complete')"
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "command": [sys.executable, "-c", code],
                "local_output": str(local),
                "persistent_output": str(persistent),
                "local_is_authoritative": True,
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["stage", "--config", str(config)])
    main()
    assert started.exists() and marker.read_text() == "complete"
