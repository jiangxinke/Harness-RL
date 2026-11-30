"""Persistently supervise owned training/evaluation jobs from private runtime JSON.

Commands, SSH hosts and absolute artifact paths are runtime inputs, never source
constants. This supervisor only signals descendants of a recorded owned process,
whose creation time and command are checked before every stop/restart.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path

REMOTE = r"""
import json, os, pathlib, psutil, shutil, signal, subprocess, sys, time
request=json.loads(sys.argv[1])
operation=request['operation']
job=request['job']
record_path=pathlib.Path(job['record'])
log_path=pathlib.Path(job.get('live_log',job['log']))
def persist_log():
    if job.get('logs_in_staged_output'):
        return
    destination=pathlib.Path(job['log'])
    if log_path!=destination and log_path.exists():
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_suffix(destination.suffix+f'.copying-{os.getpid()}')
        shutil.copyfile(log_path,temporary)
        temporary.replace(destination)
if operation=='launch':
    log_path.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,**job.get('environment',{}))
    with log_path.open('ab',buffering=0) as log:
        process=subprocess.Popen(job['command'],cwd=job['cwd'],env=env,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    owner=psutil.Process(process.pid)
    record={'pid':owner.pid,'created':owner.create_time(),'command':owner.cmdline()}
    record_path.parent.mkdir(parents=True,exist_ok=True)
    record_path.write_text(json.dumps(record))
    print(json.dumps(record))
else:
    record=json.loads(record_path.read_text()) if record_path.exists() else {}
    alive=False
    try:
        owner=psutil.Process(record['pid'])
        alive=abs(owner.create_time()-record['created'])<0.01 and owner.status()!=psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess,KeyError):pass
    if operation=='stop':
        if alive:
            # The root must still be the launched command, or its exec replacement.
            expected=job.get('ownership_marker')
            if not expected or expected not in ' '.join(owner.cmdline()):
                raise RuntimeError('owned command changed; refusing to signal')
            children=owner.children(recursive=True)
            for process in reversed(children):
                try:process.terminate()
                except psutil.NoSuchProcess:pass
            owner.terminate()
            _,remaining=psutil.wait_procs([owner,*children],timeout=15)
            for process in remaining:
                try:process.kill()
                except psutil.NoSuchProcess:pass
        persist_log()
        print(json.dumps({'stopped':alive}))
    else:
        result={'alive':alive,'record':record}
        persistent_root=pathlib.Path(job['output'])
        local_root=pathlib.Path(job['local_probe_output']) if job.get('local_probe_output') else None
        root=local_root if local_root is not None and local_root.exists() else persistent_root
        status=root/'status.json'
        result['status']=json.loads(status.read_text()) if status.exists() else {}
        progress=pathlib.Path(job['live_progress']) if job.get('live_progress') else None
        if progress and progress.exists():
            snapshot=json.loads(progress.read_text())
            if not status.exists() or progress.stat().st_mtime>status.stat().st_mtime:
                result['status'].update(snapshot)
            destination=root/'progress.json'
            temporary=destination.with_suffix(f'.copying-{os.getpid()}')
            temporary.write_text(json.dumps(snapshot))
            temporary.replace(destination)
        marker=job.get('completion_file','TRAINING_COMPLETE')
        result['complete']=(root/marker).exists() and (root==persistent_root or (persistent_root/marker).exists())
        log=log_path
        persist_log()
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-8192))
                result['tail']=stream.read().decode(errors='replace')
            result['log_mtime']=log.stat().st_mtime
        recovery=root/'recovery'
        paths=sorted(recovery.glob('step[0-9][0-9][0-9]')) if recovery.exists() else []
        result['recovery']=str(paths[-1]) if paths else None
        print(json.dumps(result))
"""


def remote(job, operation):
    request = json.dumps({"operation": operation, "job": job})
    command = [job["python"], "-c", REMOTE, request]
    if job.get("host"):
        command = [
            "ssh",
            "-n",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            job["host"],
            shlex.join(command),
        ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=55, check=True
    )
    return json.loads(result.stdout)


def save(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(path)


def record_training_progress(previous, status):
    """Bound consecutive failures at one checkpoint, rather than a whole run."""
    updates = status.get("completed_updates")
    if isinstance(updates, int) and updates > previous.get("restart_progress", 0):
        previous.setdefault("total_restarts", previous.get("restarts", 0))
        previous["restart_progress"] = updates
        previous["restarts"] = 0


def dependencies_ready(job, jobs):
    return all(jobs.get(key, {}).get("phase") == "complete" for key in job.get("after", [])) and all(
        (jobs.get(key, {}).get("status", {}).get("completed_updates") or 0) >= count
        for key, count in job.get("after_updates", {}).items()
    )


def training_progress_stalled(job, report, now):
    """Opt-in watchdog for a live trainer, excluding durable finalization."""
    threshold = job.get("restart_after_stale_seconds")
    status = report.get("status", {})
    updates = status.get("completed_updates")
    updated = status.get("updated_at")
    return bool(
        threshold and report.get("alive")
        and isinstance(updates, int) and isinstance(updated, (int, float))
        and status.get("phase") not in {"complete", "needs_diagnosis"}
        and (job.get("target_updates") is None or updates < job["target_updates"])
        and now - updated > threshold
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    state_path = Path(cfg["state"])
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    state.setdefault("jobs", {})
    while True:
        cfg = json.loads(args.config.read_text())
        all_complete = True
        for original in cfg["jobs"]:
            job = dict(original)
            name = job["name"]
            previous = state["jobs"].setdefault(name, {"restarts": 0})
            if previous.get("phase") == "complete":
                # Completion markers are immutable until explicitly reopened.
                # Avoid copying closed logs and probing finished remote jobs.
                continue
            if not dependencies_ready(job, state["jobs"]):
                all_complete = False
                previous["phase"] = "queued"
                continue
            try:
                report = remote(job, "probe")
                record_training_progress(previous, report["status"])
                previous.update(report)
                previous.pop("probe_error", None)
                previous["checked_at"] = time.time()
                if report["complete"]:
                    previous["phase"] = "complete"
                    continue
                all_complete = False
                if training_progress_stalled(job, report, time.time()):
                    remote(job, "stop")
                    previous["stalled_recoveries"] = previous.get("stalled_recoveries", 0) + 1
                    report["alive"] = False
                    previous["alive"] = False
                    print(json.dumps({
                        "event": "stalled_owned_training_stopped", "job": name,
                        "updates": report["status"]["completed_updates"],
                        "stale_seconds": time.time() - report["status"]["updated_at"],
                    }), flush=True)
                if report["alive"]:
                    previous["phase"] = "running"
                    continue
                status = report["status"]
                if status.get("phase") == "needs_diagnosis":
                    previous["phase"] = "needs_diagnosis"
                    continue
                if previous.get("launched") and previous["restarts"] >= cfg.get(
                    "max_restarts", 3
                ):
                    previous["phase"] = "failed"
                    continue
                if previous.get("launched"):
                    previous["total_restarts"] = previous.get("total_restarts", previous["restarts"]) + 1
                    previous["restarts"] += 1
                if report["recovery"] and job.get("resume", False):
                    job["command"] = [*job["command"], "--resume", report["recovery"]]
                launched = remote(job, "launch")
                previous.update(phase="running", alive=True, launched=time.time(), record=launched)
                print(
                    json.dumps(
                        {
                            "event": "launched",
                            "job": name,
                            "restarts": previous["restarts"],
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 -- preserve the other independent jobs.
                all_complete = False
                previous.update(probe_error=type(exc).__name__, checked_at=time.time())
                print(
                    json.dumps(
                        {
                            "event": "probe_error",
                            "job": name,
                            "error": type(exc).__name__,
                        }
                    ),
                    flush=True,
                )
        state["updated_at"] = time.time()
        save(state_path, state)
        summary = {
            name: {
                "phase": value.get("phase"),
                "updates": value.get("status", {}).get("completed_updates"),
                "reward": value.get("status", {}).get("metrics", {}).get("reward_mean"),
            }
            for name, value in state["jobs"].items()
        }
        print(json.dumps({"event": "health", "jobs": summary}), flush=True)
        if all_complete:
            print("ALL_JOBS_COMPLETE", flush=True)
            return
        time.sleep(cfg.get("poll_seconds", 120))


if __name__ == "__main__":
    main()
