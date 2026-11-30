import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from stage_training import persist


def test_incremental_persistence_skips_open_checkpoints_and_commits_marker_last(tmp_path):
    local, persistent = tmp_path / "local", tmp_path / "persistent"
    checkpoint = local / "recovery/step001"
    checkpoint.mkdir(parents=True)
    (checkpoint / "recovery.json").write_text(json.dumps({"step": 1}))
    (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
    writing = local / "recovery/step002.writing-test"
    writing.mkdir()
    (writing / "recovery.json").write_text("{}")
    (local / "metrics.jsonl").write_text("step 1\n")
    (local / "TRAINING_COMPLETE").write_text("100\n")
    state = {}
    persist(local, persistent, state)
    assert not (persistent / "TRAINING_COMPLETE").exists()
    assert (persistent / "recovery/step001/adapter_model.safetensors").read_bytes() == b"adapter"
    archive = next((persistent / "increments").glob("*.tar"))
    with tarfile.open(archive) as handle:
        names = handle.getnames()
        assert "TRAINING_COMPLETE" not in names
        assert not any("writing-test" in n for n in names)
    persist(local, persistent, state)
    assert len(list((persistent / "increments").glob("*.tar"))) == 1
    (local / "metrics.jsonl").write_text("step 1\nstep 2\n")
    persist(local, persistent, state, complete=True)
    assert len(list((persistent / "increments").glob("*.tar"))) == 2
    assert (persistent / "TRAINING_COMPLETE").read_text() == "100\n"


def test_private_run_environment_overrides_inherited_review_flag(tmp_path, monkeypatch):
    import stage_training

    local = tmp_path / "local"
    local.mkdir()
    (local / "TRAINING_COMPLETE").write_text("done\n")
    config = tmp_path / "stage.json"
    config.write_text(json.dumps({"command": ["trainer"], "local_output": str(local),
        "persistent_output": str(tmp_path / "persistent"), "state": str(tmp_path / "state.json"),
        "environment": {"SP_CLAUSE_SEMANTIC_REVIEW": "0"}}))
    monkeypatch.setenv("SP_CLAUSE_SEMANTIC_REVIEW", "1")
    captured = {}

    class Process:
        returncode = 0

        def poll(self):
            return self.returncode

    def launch(command, **kwargs):
        captured.update(kwargs)
        return Process()

    monkeypatch.setattr(stage_training.subprocess, "Popen", launch)
    monkeypatch.setattr(sys, "argv", ["stage_training", "--config", str(config)])
    stage_training.main()
    assert captured["env"]["SP_CLAUSE_SEMANTIC_REVIEW"] == "0"


def test_authoritative_local_run_starts_without_resolving_shared_storage(tmp_path, monkeypatch):
    import stage_training

    local = tmp_path / "local"
    local.mkdir()
    persistent = tmp_path / "slow-nas"
    config = tmp_path / "stage.json"
    config.write_text(json.dumps({"command": ["trainer"], "local_output": str(local),
        "persistent_output": str(persistent), "state": str(tmp_path / "state.json"),
        "local_is_authoritative": True}))
    resolve = Path.resolve

    def checked_resolve(path, *args, **kwargs):
        assert path != persistent, "NAS resolution must not block local startup"
        return resolve(path, *args, **kwargs)

    class Process:
        returncode = 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(Path, "resolve", checked_resolve)
    monkeypatch.setattr(stage_training.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(stage_training, "persist", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["stage_training", "--config", str(config)])
    stage_training.main()
