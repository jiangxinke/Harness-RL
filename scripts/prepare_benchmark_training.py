"""Prepare host-only CLAUSE, FinAuditing, NBA or WideSearch training JSONL.

For WideSearch use --bundle with the dcc_prepare_web_curriculum.py output
directory, --tasks with its train.jsonl, and --held-out for validation and
official test manifests. Use benchmark_data:dcc_reward with reward_config.bundle
set to the same root on each worker. Only independent training sources qualify.
The proxy rewards item F1 and preserves literal text such as NULL. It does not measure citation quality
or provide an official WideSearch score.

Set PYTHONPATH to the selected DCCv2 root, its backend/packages/harness, and
this repository's slime directory. Output contains private gold: host use only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path, help="native private train manifest")
    parser.add_argument("--held-out", action="append", default=[], type=Path, help="native validation/test manifest; repeat to check both")
    parser.add_argument("--bundle", type=Path, help="exported FinAuditing/NBA train bundle (sibling test checked) or WideSearch curriculum root")
    parser.add_argument("--output", required=True, type=Path, help="new private JSONL file (must not exist; create its parent directory first)")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("training output already exists; choose a new file")

    from dcc_harness.data import load_tasks
    from slime_plugins.stackplanner.benchmark_data import prepare_training_rows

    rows = prepare_training_rows(load_tasks(args.tasks), held_out=[task for path in args.held_out for task in load_tasks(path)], bundle=args.bundle)
    source_hash = hashlib.sha256(args.tasks.read_bytes()).hexdigest()
    heldout_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.held_out]
    for row in rows:
        row["metadata"].update(source_sha256=source_hash, held_out_sha256=heldout_hashes)
    # Finish validation/serialization before reserving the new output. Never
    # overwrite an existing file or depend on source-machine document paths.
    body = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(body)
    print(json.dumps({"rows": len(rows), "source_sha256": source_hash, "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
