"""Standard-library node probes. The caller supplies files, packages and runtime imports."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any


class PreflightError(RuntimeError):
    """Raised when a run would be unsafe or cannot start as configured."""


@dataclasses.dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_manifest(path: Path, *, code: bool = False) -> dict[str, Any]:
    if path.is_file():
        return {".": {"size": path.stat().st_size, "sha256": sha256(path)}}
    if not path.is_dir():
        raise PreflightError(f"not staged: {path}")
    manifest = {}
    for candidate in sorted(path.rglob("*.py" if code else "*")):
        if not candidate.is_file() or ".git" in candidate.parts or "__pycache__" in candidate.parts:
            continue
        record: dict[str, Any] = {"size": candidate.stat().st_size}
        if code or candidate.suffix in {".json", ".yaml", ".jinja", ".txt"} or candidate.name == ".metadata":
            record["sha256"] = sha256(candidate)
        manifest[str(candidate.relative_to(path))] = record
    if not manifest:
        raise PreflightError(f"empty staged directory: {path}")
    return manifest


def port_check(name: str, host: str, port: int) -> CheckResult:
    if not (0 <= port <= 65535):
        return CheckResult(name, False, f"invalid port: {port}")
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
    except OSError as exc:
        return CheckResult(name, False, f"{host}:{port} unavailable: {exc}")
    if port == 0:
        return CheckResult(name, True, f"{host}:ephemeral (allocated per rollout worker)")
    return CheckResult(name, True, f"{host}:{port} available")


def node_visibility(spec: dict[str, Any]) -> dict[str, Any]:
    errors = []
    if list(sys.version_info[:2]) != list(spec["python"]) or sys.executable != spec["executable"]:
        errors.append("Python version/executable differs from driver")
    for name, expected in spec["versions"].items():
        try:
            if importlib.metadata.version(name) != expected:
                errors.append(f"package version differs: {name}")
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"package missing: {name}")
    for path, expected in spec["paths"].items():
        try:
            if file_manifest(Path(path), code=expected["code"]) != expected["files"]:
                errors.append(f"staged contents differ: {path}")
        except (OSError, RuntimeError) as exc:
            errors.append(str(exc))
    interfaces = {name for _, name in socket.if_nameindex()}
    for variable in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"):
        value = os.environ.get(variable, "")
        if not value:
            continue
        selector = value.removeprefix("^")
        patterns = selector.removeprefix("=").split(",")
        matches = {name for name in interfaces if any(name == pattern if selector.startswith("=") or variable.startswith("GLOO")
                                                     else name.startswith(pattern) for pattern in patterns)}
        usable = interfaces - matches if value.startswith("^") else matches
        if spec.get("multiple_hosts"):
            usable.discard("lo")
        if not usable:
            errors.append(f"{variable} selects no usable network interfaces on this node")
    for module in spec.get("imports", ()):
        try:
            __import__(module)
        except Exception as exc:
            errors.append(f"import {module}: {type(exc).__name__}: {exc}")
    marker = Path(spec["output_marker"])
    try:
        if marker.read_text() != spec["output_token"]:
            errors.append(f"shared output marker differs: {marker}")
        if not os.access(marker.parent, os.W_OK | os.X_OK):
            errors.append(f"output directory is not writable: {marker.parent}")
    except OSError:
        errors.append(f"output is not shared with driver: {marker.parent}")
    if spec.get("adapter"):
        host, port = spec["adapter"]
        check = port_check("adapter", host, port or 0)
        if not check.ok:
            errors.append(check.detail)
    for endpoint in spec.get("endpoints", []):
        parsed = urllib.parse.urlparse(endpoint)
        try:
            with socket.create_connection((parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)), timeout=5):
                pass
        except OSError as exc:
            errors.append(f"endpoint is unreachable from rollout manager: {parsed.hostname}: {exc}")
    memory_mib = []
    if spec.get("required_gpus"):
        try:
            output = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True, timeout=10)
            memory_mib = [int(line.strip()) for line in output.splitlines() if line.strip()]
            if len(memory_mib) < spec["required_gpus"]:
                errors.append(f"fewer than the required GPUs on this node: visible={len(memory_mib)}, required={spec['required_gpus']}")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            errors.append(f"GPU inventory failed: {exc}")
    return {"errors": errors, "gpu_memory_mib": memory_mib}


def run_node_probe(command: list[str], *, expected_python: tuple[int, int], **kwargs: Any) -> str:
    if sys.executable != command[0] or tuple(sys.version_info[:2]) != tuple(expected_python):
        return json.dumps({"errors": [f"Ray worker Python differs from driver: {sys.executable}; stage/use the same environment when starting Ray"]})
    return subprocess.check_output(command, **kwargs)
