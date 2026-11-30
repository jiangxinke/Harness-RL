"""Run owned jobs locally and persist snapshots without blocking compute workers."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

MARKER = "EVALUATION_COMPLETE"
ARCHIVE = "evaluation-snapshot.tar"


def copy_closed(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".copying")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def snapshot(
    local: Path,
    persistent: Path,
    *,
    complete: bool = False,
    marker: str = MARKER,
    archive_name: str = ARCHIVE,
    final_files: tuple[str, ...] = (
        "report.json",
        "inference/manifest.json",
        "inference/predictions.jsonl",
    ),
):
    if Path(marker).name != marker or Path(archive_name).name != archive_name:
        raise ValueError("completion marker and archive must be filenames")
    local, persistent = local.resolve(), persistent.resolve()
    if (
        local == persistent
        or local in persistent.parents
        or persistent in local.parents
    ):
        raise ValueError("local and persistent evaluation directories must be disjoint")
    persistent.mkdir(parents=True, exist_ok=True)

    def closed(info):
        name = Path(info.name).name
        return (
            None
            if name == marker or ".copying" in name or ".writing-" in name
            else info
        )

    # One sequential shared-storage object avoids a metadata operation per
    # episode/trace file. Inference and native scoring still use local files.
    with tempfile.TemporaryDirectory(
        prefix="evaluation-snapshot-", dir=local.parent
    ) as staging:
        archive = Path(staging) / archive_name
        with tarfile.open(archive, "w") as handle:
            handle.add(local, arcname=".", filter=closed)
        copy_closed(archive, persistent / archive_name)
    if complete:
        for relative in final_files:
            source = local / relative
            if source.exists():
                copy_closed(source, persistent / relative)
        copy_closed(local / marker, persistent / marker)


def resume_command(command, local):
    """Resume the highest complete local optimizer/RNG checkpoint after a restart."""
    checkpoints = []
    for path in (local / "recovery").glob("step[0-9][0-9][0-9]"):
        if all(
            (path / name).is_file()
            for name in ("adapter_model.safetensors", "optimizer.pt", "recovery.json")
        ):
            record = json.loads((path / "recovery.json").read_text())
            if record.get("step") != int(path.name[4:]):
                raise ValueError(
                    "local checkpoint step does not match recovery metadata"
                )
            checkpoints.append(path)
    result = list(command)
    if checkpoints:
        if "--resume" in result:
            index = result.index("--resume")
            del result[index : index + 2]
        result.extend(["--resume", str(max(checkpoints))])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    local, persistent = (
        Path(config[key]) for key in ("local_output", "persistent_output")
    )
    marker = config.get("completion_marker", MARKER)
    archive_name = config.get("archive_name", ARCHIVE)
    options = {"marker": marker, "archive_name": archive_name}
    if "final_files" in config:
        options["final_files"] = tuple(config["final_files"])
    local_authoritative = config.get("local_is_authoritative", False) and local.exists()
    if not local_authoritative and (persistent / marker).exists():
        return
    if not local.exists():
        local.mkdir(parents=True)
        if (persistent / archive_name).exists():
            with tarfile.open(persistent / archive_name) as handle:
                handle.extractall(local, filter="data")
        elif persistent.exists():
            subprocess.run(
                ["rsync", "-a", str(persistent) + "/", str(local) + "/"],
                check=True,
                timeout=55,
            )
    command = config["command"]
    if config.get("resume_local_recovery", False):
        command = resume_command(command, local)
    process = subprocess.Popen(command)
    interval = max(30, float(config.get("snapshot_seconds", 120)))
    next_snapshot = time.monotonic() + interval
    while process.poll() is None:
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        if process.poll() is None and time.monotonic() >= next_snapshot:
            try:
                snapshot(local, persistent, **options)
            except (OSError, tarfile.TarError) as exc:
                print(
                    json.dumps(
                        {"event": "snapshot_retry", "error_type": type(exc).__name__}
                    ),
                    flush=True,
                )
            next_snapshot = time.monotonic() + interval
    snapshot(local, persistent, complete=process.returncode == 0, **options)
    if process.returncode:
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
