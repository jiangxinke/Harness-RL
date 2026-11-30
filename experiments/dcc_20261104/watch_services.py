"""Read-only engine health checks and bounded restarts of recorded owned services."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shlex
import subprocess
import time
from pathlib import Path

import requests
if __package__:
    from .supervise import remote, save
else:
    from supervise import remote, save

GPU_GATE = r'''
import json, subprocess, sys, psutil
devices=set(json.loads(sys.argv[1]))
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
uuids={line.split(',')[1].strip() for line in gpus.splitlines() if line.split(',')[0].strip() in devices}
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
blocked=[]
for line in apps.splitlines():
    uuid,pid=[part.strip() for part in line.split(',')]
    if uuid not in uuids:continue
    try:command=psutil.Process(int(pid)).cmdline()
    except psutil.NoSuchProcess:continue
    if not any(Path.endswith('/filler_worker.py') for Path in command):blocked.append(int(pid))
print(json.dumps({'blocked_pids':blocked}))
'''


def check(service):
    session = requests.Session()
    session.trust_env = False
    try:
        # /health can pass while the scheduler or adapter management is stuck.
        # The generation probe also exercises the actual engine.
        health_path = service.get("health_path", "/health_generate")
        response = session.get(f"http://{service['server']}{health_path}", timeout=service.get("health_timeout", 20))
        return {"healthy": response.ok, "http_status": response.status_code}
    except requests.RequestException as exc:
        return {"healthy": False, "error": type(exc).__name__}
    finally:
        session.close()


def experiment_complete(cfg):
    local = cfg.get("completion_marker")
    persistent = cfg.get("persistent_completion_marker")
    return bool(local and Path(local).exists() and (not persistent or Path(persistent).exists()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    path = Path(cfg["state"])
    path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(path.read_text()) if path.exists() else {"services": {}}
    while True:
        with concurrent.futures.ThreadPoolExecutor(len(cfg["services"])) as pool:
            reports = list(pool.map(check, cfg["services"]))
        for service, report in zip(cfg["services"], reports, strict=True):
            info = state["services"].setdefault(service["server"], {"restarts": 0})
            info.update(report, checked_at=time.time())
            if report["healthy"]:
                continue
            try:
                probe = remote(service["job"], "probe")
                if probe["alive"]:
                    info["phase"] = "unhealthy_owned_process_alive"
                    continue
                if info["restarts"] >= cfg.get("max_restarts", 3):
                    info["phase"] = "needs_diagnosis"
                    continue
                job = service["job"]
                gate = [job["python"], "-c", GPU_GATE, json.dumps(service["devices"])]
                if job.get("host"):
                    gate = ["ssh", "-o", "BatchMode=yes", job["host"], shlex.join(gate)]
                available = json.loads(subprocess.check_output(gate, text=True, timeout=30))
                if available["blocked_pids"]:
                    info.update(phase="needs_diagnosis", **available)
                    continue
                remote(job, "launch")
                info.update(phase="restarting", restarts=info["restarts"] + 1)
                deadline = time.monotonic() + 240
                while time.monotonic() < deadline and not check(service)["healthy"]:
                    time.sleep(5)
                progress = Path(cfg["training_progress"])
                if progress.exists() and check(service)["healthy"]:
                    policy = json.loads(progress.read_text())
                    if policy.get("policy_name"):
                        session = requests.Session()
                        session.trust_env = False
                        response = session.post(f"http://{service['server']}/load_lora_adapter", json={
                            "lora_name": policy["policy_name"],
                            "lora_path": str(Path(policy["policy_root"]) / policy["policy_name"]),
                        }, timeout=180)
                        response.raise_for_status()
                        if response.json().get("success") is False:
                            raise RuntimeError("adapter reload rejected")
                        session.close()
            except Exception as exc:  # noqa: BLE001 -- preserve persistent monitoring after a failed probe.
                info.update(phase="needs_diagnosis", error=type(exc).__name__)
        state["updated_at"] = time.time()
        save(path, state)
        print(json.dumps(state), flush=True)
        if experiment_complete(cfg):
            if cfg.get("stop_owned_after_completion", False):
                for service in cfg["services"]:
                    try:
                        remote(service["job"], "stop")
                    except (OSError, subprocess.SubprocessError, ValueError) as exc:
                        print(json.dumps({"event": "owned_cleanup_failed", "server": service["server"], "error": type(exc).__name__}), flush=True)
            return
        time.sleep(cfg.get("poll_seconds", 120))


if __name__ == "__main__":
    main()
