"""Ownership checks run against short-lived local test children only."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "supervision", Path(__file__).with_name("supervise.py")
)
supervision = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervision)


def test_queued_validation_does_not_require_shared_storage_probes():
    job = {"after_updates": {"training": 20}, "after": ["baseline"]}
    jobs = {"training": {"status": {"completed_updates": 19}}, "baseline": {"phase": "complete"}}
    assert not supervision.dependencies_ready(job, jobs)
    jobs["training"]["status"]["completed_updates"] = 20
    assert supervision.dependencies_ready(job, jobs)
    jobs["baseline"]["phase"] = "running"
    assert not supervision.dependencies_ready(job, jobs)


def test_restart_budget_resets_only_after_training_progress():
    previous = {"restarts": 3}
    supervision.record_training_progress(previous, {"completed_updates": 39})
    assert previous == {"restarts": 0, "total_restarts": 3, "restart_progress": 39}
    previous["restarts"] = 2
    for status in ({"completed_updates": 39}, {"completed_updates": 38}, {}):
        supervision.record_training_progress(previous, status)
        assert previous["restarts"] == 2
    supervision.record_training_progress(previous, {"completed_updates": 40})
    assert previous["restarts"] == 0
    assert previous["restart_progress"] == 40
    assert previous["total_restarts"] == 3


def test_stall_recovery_is_opt_in_and_does_not_interrupt_final_persistence():
    job = {"restart_after_stale_seconds": 2700, "target_updates": 100}
    report = {"alive": True, "status": {
        "phase": "backward", "completed_updates": 40, "updated_at": 1000,
    }}
    assert not supervision.training_progress_stalled(job, report, 3700)
    assert supervision.training_progress_stalled(job, report, 3701)
    assert not supervision.training_progress_stalled({}, report, 3701)
    report["status"]["completed_updates"] = 100
    assert not supervision.training_progress_stalled(job, report, 3701)
    report["status"].update(completed_updates=40, phase="needs_diagnosis")
    assert not supervision.training_progress_stalled(job, report, 3701)


def test_staged_probe_uses_local_progress_but_requires_durable_completion(tmp_path):
    local, persistent = tmp_path / "local", tmp_path / "persistent"
    local.mkdir()
    persistent.mkdir()
    (local / "status.json").write_text('{"phase":"running"}')
    (persistent / "status.json").write_text('{"phase":"stale"}')
    (local / "driver.log").write_text("local log persisted by staging\n")
    (persistent / "EVALUATION_COMPLETE").touch()
    job = {"python": sys.executable, "record": str(tmp_path / "owner.json"),
           "output": str(persistent), "local_probe_output": str(local),
           "live_log": str(local / "driver.log"), "log": str(persistent / "bootstrap.log"),
           "logs_in_staged_output": True, "completion_file": "EVALUATION_COMPLETE"}
    report = supervision.remote(job, "probe")
    assert report["status"]["phase"] == "running"
    assert not report["complete"]
    assert not (persistent / "bootstrap.log").exists()
    (local / "EVALUATION_COMPLETE").touch()
    assert supervision.remote(job, "probe")["complete"]
    (persistent / "EVALUATION_COMPLETE").unlink()
    assert not supervision.remote(job, "probe")["complete"]


def test_owned_job_can_be_probed_and_stopped(tmp_path):
    marker = "import time; time.sleep(60)"
    job = {
        "python": sys.executable,
        "command": [sys.executable, "-c", marker],
        "cwd": str(tmp_path),
        "record": str(tmp_path / "owner.json"),
        "log": str(tmp_path / "log.txt"),
        "live_log": str(tmp_path / "local" / "live.txt"),
        "output": str(tmp_path / "outputs"),
        "ownership_marker": marker,
    }
    record = supervision.remote(job, "launch")
    try:
        report = supervision.remote(job, "probe")
        assert report["alive"] and not report["complete"]
        assert report["record"]["pid"] == record["pid"]
        assert Path(job["log"]).read_bytes() == Path(job["live_log"]).read_bytes()
        assert supervision.remote(job, "stop")["stopped"]
        assert not supervision.remote(job, "probe")["alive"]
    finally:
        supervision.remote(job, "stop")


def test_stale_pid_record_cannot_signal_unrelated_process(tmp_path):
    marker = "import time; time.sleep(60)"
    process = subprocess.Popen([sys.executable, "-c", marker])
    job = {
        "python": sys.executable,
        "record": str(tmp_path / "owner.json"),
        "log": str(tmp_path / "log.txt"),
        "output": str(tmp_path / "outputs"),
        "ownership_marker": marker,
    }
    Path(job["record"]).write_text(json.dumps({"pid": process.pid, "created": 0}))
    try:
        assert not supervision.remote(job, "stop")["stopped"]
        assert process.poll() is None
    finally:
        process.terminate()
        process.wait(timeout=5)
