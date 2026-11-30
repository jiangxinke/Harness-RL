"""Keep training I/O local and persist incremental archives outside the compute process."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from stage_evaluation import copy_closed, resume_command


def closed_files(local):
    for path in local.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(local)
        if any(".writing-" in part or ".publishing" in part or ".copying" in part for part in relative.parts):
            continue
        if relative.name == "TRAINING_COMPLETE":
            continue
        yield relative, path


def persist(local, persistent, state, *, complete=False):
    persistent.mkdir(parents=True, exist_ok=True)
    signatures = state.setdefault("signatures", {})
    changed = []
    for relative, path in closed_files(local):
        stat = path.stat()
        signature = [stat.st_size, stat.st_mtime_ns]
        if signatures.get(str(relative)) != signature:
            changed.append((relative, path, signature))
    if changed:
        number = state.get("sequence", 0) + 1
        archive = local.parent / f"training-increment-{number:06d}.tar"
        with tarfile.open(archive, "w") as handle:
            for relative, path, _ in changed:
                handle.add(path, arcname=str(relative), recursive=False)
        directory = persistent / "increments"
        directory.mkdir(exist_ok=True)
        copy_closed(archive, directory / archive.name)
        archive.unlink()
        for relative, _, signature in changed:
            signatures[str(relative)] = signature
        state["sequence"] = number
    # Materialize closed checkpoints once for ordinary external consumers.
    copied = state.setdefault("checkpoints", [])
    for checkpoint in sorted((local / "recovery").glob("step[0-9][0-9][0-9]")):
        if checkpoint.name in copied or not (checkpoint / "recovery.json").exists():
            continue
        destination = persistent / "recovery" / checkpoint.name
        if all((destination / name).is_file() for name in ("recovery.json", "optimizer.pt", "adapter_model.safetensors")):
            copied.append(checkpoint.name)
            continue
        temporary = destination.with_name(checkpoint.name + ".copying")
        if temporary.exists():
            shutil.rmtree(temporary)
        shutil.copytree(checkpoint, temporary)
        temporary.replace(destination)
        copied.append(checkpoint.name)
    for relative in ("metrics.jsonl", "status.json"):
        source = local / relative
        if source.exists():
            copy_closed(source, persistent / relative)
    if complete:
        source = local / "final-adapter"
        if source.exists():
            destination = persistent / "final-adapter"
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(source, destination)
        # This marker is written only after all preceding artifacts are durable.
        copy_closed(local / "TRAINING_COMPLETE", persistent / "TRAINING_COMPLETE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    local, persistent = Path(cfg["local_output"]), Path(cfg["persistent_output"])
    local = local.resolve()
    # A newly prepared local run can start without stat-ing every NAS ancestor.
    # The explicit assertion applies only while that local directory survives;
    # after local loss, use the normal shared-storage restore path.
    authoritative = cfg.get("local_is_authoritative", False) and local.exists()
    persistent = persistent.absolute() if authoritative else persistent.resolve()
    if local == persistent or local in persistent.parents or persistent in local.parents:
        raise ValueError("local and persistent training roots must be disjoint")
    state_path = Path(cfg["state"])
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if not local.exists():
        local.mkdir(parents=True)
        for archive in sorted((persistent / "increments").glob("training-increment-*.tar")):
            with tarfile.open(archive) as handle:
                handle.extractall(local, filter="data")
        state = {}
    command = resume_command(cfg["command"], local)
    process = subprocess.Popen(command, env={**os.environ, **cfg.get("environment", {})})
    interval = max(30, cfg.get("snapshot_seconds", 120))
    next_snapshot = time.monotonic() + interval
    while process.poll() is None:
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        if process.poll() is None and time.monotonic() >= next_snapshot:
            try:
                persist(local, persistent, state)
                state_path.write_text(json.dumps(state))
            except (OSError, tarfile.TarError) as exc:
                print(json.dumps({"event": "persistence_retry", "kind": type(exc).__name__}), flush=True)
            next_snapshot = time.monotonic() + interval
    persist(local, persistent, state, complete=process.returncode == 0)
    state_path.write_text(json.dumps(state))
    if process.returncode:
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
