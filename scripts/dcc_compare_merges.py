"""Replay paired DCC raw archives and compare four merge policies on identical observations."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

from dcc_judge_replay import freeze
from slime_plugins.stackplanner.dcc_graph import _canonical, build_graph
from slime_plugins.stackplanner.dcc_replay import replay_group
from slime_plugins.stackplanner.dcc_merge import DEFAULT_JUDGE_MODEL
from slime_plugins.stackplanner.dcc_semantic import local_model_id


def state_key(state):
    return _canonical(dict(phase=state["phase"], facts=sorted(state["facts"], key=_canonical),
                           verification=sorted(state["verification"], key=_canonical)))


def batch_reader(review, exact):
    ids = {state_key(state): int(i) for i, state in review["states"].items()}
    expected = {state_key(o["state"]) for o in exact["occurrences"] if not o["state"]["unknown"]}
    if set(ids) != expected or set(exact["questions"].values()) != {review["question"]}:
        raise ValueError("Review does not cover the complete replayed state inventory and question")
    positives = {frozenset(row["nodes"]): row["reason"] for row in review["equivalent"]}
    if any(len(pair) != 2 or not pair <= set(ids.values()) for pair in positives):
        raise ValueError("Unknown or repeated endpoint in reviewed pair")

    def lookup(question, left, right):
        if question != review["question"]:
            raise ValueError("Review question mismatch")
        pair = frozenset((ids[state_key(left)], ids[state_key(right)]))
        if pair in positives:
            return dict(verdict="equivalent", facts=[positives[pair]])
        return dict(verdict="different or conflicting", facts=[])
    return lookup


def edge_identity(edge):
    return (edge["episode_id"], edge["decision_id"], edge["source_occurrence"], edge["target_occurrence"])


def metrics(graph):
    states = {o["exact_node"]: o["state"] for o in graph["occurrences"]}
    phase = verification = claim = joined = 0
    for node in graph["nodes"]:
        for a, b in combinations(node["exact_nodes"], 2):
            left, right = states[a], states[b]
            joined += 1
            phase += left["phase"] != right["phase"]
            verification += _canonical(left["verification"]) != _canonical(right["verification"])
            claims = [{_canonical(f[1]): _canonical(f[2]) for f in s["facts"] if f[0] == "claim"}
                      for s in (left, right)]
            claim += any(claims[0][k] != claims[1][k] for k in claims[0].keys() & claims[1].keys())
    records = list(graph["comparisons"].values())
    if any("error" in r for r in records):
        raise RuntimeError(f"Comparison failed: {next(r['error'] for r in records if 'error' in r)}")
    return dict(**graph["statistics"], compared=len(records), accepted=sum(r["accepted"] for r in records),
                joined_pairs=joined, cross_phase_pairs=phase, different_verification_pairs=verification,
                conflicting_claim_pairs=claim, self_loops=sum(e["source"] == e["target"] for e in graph["edges"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--embedding-dir", type=Path)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--skip-judge", action="store_true", help="Compare exact, Jaccard and local semantic cosine only")
    backend.add_argument("--judge-review", type=Path)
    backend.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Run the online bidirectional judge for every eligible pair")
    args = parser.parse_args()
    if not args.skip_judge and not args.judge_review and args.judge_model.startswith("deepseek-") and not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("Set DEEPSEEK_API_KEY to use the DeepSeek judge")
    paths = sorted(args.archives.glob("*/*.raw-episodes.json.gz"))
    if not paths:
        parser.error("No raw episode archives found")
    ledger = args.archives / "frozen-sha256.json"
    inventory = json.loads(ledger.read_text()) if ledger.exists() else None
    if inventory is not None and set(inventory) != {p.name.removesuffix(".raw-episodes.json.gz") for p in paths}:
        raise ValueError("Frozen archive inventory differs")
    review = json.loads(args.judge_review.read_text()) if args.judge_review else None
    embedding = local_model_id(args.embedding_dir or args.archives / "model", summary=True)
    judge_method = "judge-batch" if review else "judge-direct"
    judge_model = review["model"] if review else args.judge_model
    methods = [("exact", .85, None), ("jaccard-score", .85, None), ("cosine", .92, embedding)]
    if not args.skip_judge:
        methods.append((judge_method, .85, judge_model))
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in paths:
        compressed = path.read_bytes()
        archive_sha256 = hashlib.sha256(compressed).hexdigest()
        episodes = json.loads(gzip.decompress(compressed))
        del compressed
        if inventory is not None and inventory.get(path.name.removesuffix(".raw-episodes.json.gz")) != archive_sha256:
            raise ValueError(f"Frozen archive checksum differs for {path}")
        for ep in episodes:
            ep["context"] = freeze(ep["context"])
        lanes, checks = replay_group(episodes)
        task = path.name.removesuffix(".raw-episodes.json.gz")
        group = path.parent.name
        raw_ids = sorted((ep["id"], ev["decision_id"]) for ep in episodes for ev in ep["trace"]
                         if ev["kind"] == "model_request")
        folder = args.output / group
        folder.mkdir(exist_ok=True)
        judge = None
        for method, threshold, model in methods:
            start = perf_counter()
            graph = build_graph(lanes, checks, merge=method, threshold=threshold, model=model,
                                judge_fn=judge, score=True)
            seconds = perf_counter() - start
            obs = [(o["rollout"], o["step"], o["exact_node"]) for o in graph["occurrences"]]
            edges = [edge_identity(e) for e in graph["edges"]]
            if method == "exact":
                assert sorted(e[:2] for e in edges) == raw_ids
                original_obs, original_edges = obs, edges
                if review:
                    judge = batch_reader(review["groups"][f"{group}/{task}"], graph)
            assert (obs, edges) == (original_obs, original_edges)
            stats = metrics(graph)
            rows.append(dict(group=group, task=task, method=method, episodes=len(episodes),
                             build_seconds=round(seconds, 3), **stats))
            graph["checks"] = [asdict(c) for c in checks]
            graph["archive_sha256"] = archive_sha256
            with gzip.open(folder / f"{task}.{method}.json.gz", "wt", compresslevel=1) as stream:
                json.dump(graph, stream, ensure_ascii=False)
        print(group, task, [r["nodes"] for r in rows[-len(methods):]], flush=True)
    with (args.output / "statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
