"""Replay frozen DCC archives into one exact state graph per task."""
import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from dcc_graph_to_svg import render
from dcc_judge_replay import freeze
from slime_plugins.stackplanner.dcc_graph import build_graph
from slime_plugins.stackplanner.dcc_replay import replay_group


def build(job):
    path, output, task, digest = job
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {task}")
    episodes = json.loads(gzip.decompress(data))
    for episode in episodes:
        episode["context"] = freeze(episode["context"])
    lanes, checks = replay_group(episodes)
    graph = build_graph(lanes, checks, merge="exact", score=True)
    expected = sorted((ep["id"], ev["decision_id"]) for ep in episodes
                      for ev in ep["trace"] if ev["kind"] == "model_request")
    if expected != sorted((e["episode_id"], e["decision_id"]) for e in graph["edges"]):
        raise ValueError(f"Decision mismatch for {task}")
    graph["checks"] = [asdict(c) for c in checks]
    graph["archive_sha256"] = digest
    with gzip.open(output / f"{task}.json.gz", "wt", compresslevel=2) as stream:
        json.dump(graph, stream, ensure_ascii=False)
    (output / f"{task}.svg").write_text(render(graph, task))
    return dict(task=task, episodes=len(episodes),
                policies=",".join(sorted({ep["policy"] for ep in episodes})),
                **graph["statistics"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ledger = json.loads((args.frozen / "frozen-sha256.json").read_text())
    paths = sorted(args.frozen.glob("*/*.raw-episodes.json.gz"))
    tasks = [p.name.removesuffix(".raw-episodes.json.gz") for p in paths]
    if not tasks or sorted(tasks) != sorted(ledger):
        raise ValueError("Archive inventory mismatch")
    args.output.mkdir(parents=True)
    jobs = [(p, args.output, t, ledger[t]) for p, t in zip(paths, tasks)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(build, jobs))
    with (args.output / "statistics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
