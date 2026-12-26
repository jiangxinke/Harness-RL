"""Format adapters only. No terminal scores, answers or task predicates."""

import gzip
import json
import random
from pathlib import Path

from slime_plugins.stackplanner.evidence_share import (
    dialogue_receipts,
    visible_receipts,
)

WORK = Path(__file__).resolve().parents[3]
DATA = WORK / "Result" / "progress_audit"
FORMAL = WORK / "Result/DCC-Formal-20261128/paired-current-team-state-20261130-020321"
WIDE = WORK / "WideSearch_Qwen2.5-7B_HarnessRL_20261215T163511Z"


def episodes(name):
    if name == "dcc":
        for path in sorted(FORMAL.glob("*/*.raw-episodes.json.gz")):
            with gzip.open(path) as stream:
                data = json.load(stream)
            for ep in data:
                if not ep["posterior_reference"]:
                    yield path, ep["id"], visible_receipts(ep["trace"])
    if name == "wide":
        root = WIDE
        for line in (root / "trajectory_index.jsonl").open():
            e = json.loads(line)
            path = root / e["path"] / "model-events.jsonl"
            with path.open() as stream:
                yield (
                    e["task_id"],
                    e["episode"],
                    visible_receipts(map(json.loads, stream)),
                )
    if name == "alf":
        import pyarrow.parquet as pq

        for row in pq.read_table(DATA / "alf.parquet").to_pylist():
            events = dialogue_receipts(row["conversations"])
            yield row["id"], row["id"], events


def windows(name, limit=16):
    """First three distinct consecutive observations in one scope, once per episode."""
    rows = []
    for task, ep, events in episodes(name):
        seen = {}
        for scope, act, text, step in events:
            history = seen.setdefault(scope, [])
            history.append((act, text))
            last = history[-3:]
            if len({x for _, x in last}) == len({a for a, _ in last}) == 3:
                rows.append(
                    dict(texts=[x for _, x in last], actions=[a for a, _ in last])
                )
                break
    random.Random(42).shuffle(rows)
    if len(rows) < limit:
        raise ValueError(f"Insufficient windows for {name}")
    return rows[:limit]
