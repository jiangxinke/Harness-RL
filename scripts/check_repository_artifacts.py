"""Reject tracked experiment payloads; allow code and reviewed summaries."""

from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


def allowed_experiment_file(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = parts[-1]
    if len(parts) in (2, 3) and name.endswith(".md"):
        return True
    if len(parts) == 3 and name in {"results.json", "results.csv"}:
        return True
    # Experiment launchers and tests are source, not generated run payloads.
    if PurePosixPath(name).suffix in {".py", ".sh"}:
        return True
    if len(parts) != 3:
        return False
    # Only reviewed public prompts/recipes. Runtime JSON, traces, predictions,
    # logs and arbitrary text files remain excluded.
    return name in {
        "workflow.txt", "execution_guidance.txt", "overrides.txt",
        "literal_guidance.txt", "scope_guidance.txt", "semantic_review_guidance.txt",
        "plan.json", "clause_training_guidance.json",
        "stability.example.json",
    }


def main() -> int:
    root = Path(subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip())
    entries = subprocess.check_output(
        ["git", "ls-files", "--stage", "-z"], cwd=root
    ).split(b"\0")
    violations = []
    archive_or_weight = re.compile(
        r"(?:\.(?:safetensors|ckpt|pt|pth|tar|tar\.gz|tar\.zst|tgz)"
        r"|\.part[0-9]+)$", re.IGNORECASE
    )
    for entry in entries:
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        if metadata.startswith(b"160000 "):
            continue
        path = raw_path.decode("utf-8", errors="surrogateescape")
        parts = PurePosixPath(path).parts
        if parts[0] == "experiments":
            if not allowed_experiment_file(path):
                violations.append(f"experiment payload: {path}")
        if archive_or_weight.search(path):
            violations.append(f"archive or model state: {path}")
        if (root / path).stat().st_size > 50 * 1024 * 1024:
            violations.append(f"file exceeds 50 MiB: {path}")
    if violations:
        print("Keep generated artifacts outside Git:", file=sys.stderr)
        print("\n".join(violations), file=sys.stderr)
        return 1
    print("Repository artifact policy passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
