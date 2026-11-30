"""Refresh a clean source worktree while active training uses its pinned snapshot."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--completion-marker", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    while not args.completion_marker.exists():
        result = {"checked_at": time.time()}
        try:
            subprocess.run(["git", "fetch", "--quiet", "origin"], cwd=args.repo, check=True, timeout=55)
            dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=args.repo, text=True, timeout=15)
            if not dirty:
                subprocess.run(["git", "pull", "--ff-only"], cwd=args.repo, check=True, timeout=55)
            result["phase"] = "fetched_worktree_dirty" if dirty else "pulled"
            result["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            result.update(phase="refresh_error", error=type(exc).__name__)
        with args.output.open("a") as handle:
            handle.write(json.dumps(result) + "\n")
        # Poll the completion marker locally; never scan shared storage.
        for _ in range(30):
            if args.completion_marker.exists():
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
