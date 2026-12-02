"""Build judged DCC graphs from the paired raw-episode archives."""
import argparse
import gzip
import json
import os
from dataclasses import asdict
from pathlib import Path

from slime_plugins.stackplanner.dcc_graph import _canonical, build_graph
from slime_plugins.stackplanner.dcc_replay import replay_group
from slime_plugins.stackplanner.dcc_merge import DEFAULT_JUDGE_MODEL


def freeze(value):
    return tuple(map(freeze, value)) if isinstance(value, list) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=["judge-direct", "judge"], default="judge-direct")
    parser.add_argument("--model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--verdicts", type=Path, help="Replay recorded question/A/B verdicts for this model")
    args = parser.parse_args()
    if not args.verdicts and args.model.startswith("deepseek-") and not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("Set DEEPSEEK_API_KEY to use the DeepSeek judge")
    judge = None
    if args.verdicts:
        ledger = json.loads(args.verdicts.read_text())
        if ledger["model"] != args.model:
            parser.error("Recorded verdicts belong to a different model")
        verdicts = {_canonical(row["input"]): row["result"] for row in ledger["decisions"]}

        def judge(question, left, right):
            return verdicts[_canonical(dict(question=question, A=left, B=right))]

    paths = sorted(args.archives.glob("*/*.raw-episodes.json.gz"))
    if not paths:
        parser.error("No raw episode archives found")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for path in paths:
        with gzip.open(path, "rt") as stream:
            episodes = json.load(stream)
        for ep in episodes:
            ep["context"] = freeze(ep["context"])
        lanes, checks = replay_group(episodes)
        graph = build_graph(lanes, checks, merge=args.method, model=args.model, judge_fn=judge, score=True)
        rows = list(graph["comparisons"].values())
        errors = [row for row in rows if "error" in row]
        if errors:
            raise RuntimeError(f"{path.name}: {len(errors)} failed comparisons, first: {errors[0]['error']}")
        graph["checks"] = [asdict(check) for check in checks]
        requests = [(ep["id"], ev["decision_id"]) for ep in episodes for ev in ep["trace"]
                    if ev["kind"] == "model_request"]
        edges = graph["edges"]
        assert sorted(requests) == sorted((e["episode_id"], e["decision_id"]) for e in edges)
        task = path.name.removesuffix(".raw-episodes.json.gz")
        folder = args.output / path.parent.name
        folder.mkdir(exist_ok=True)
        with gzip.open(folder / f"{task}.{args.method}.json.gz", "wt", compresslevel=1) as stream:
            json.dump(graph, stream, ensure_ascii=False)
        summary.append(dict(group=path.parent.name, task=task, episodes=len(episodes), edges=len(edges),
                            observations=len(graph["occurrences"]), exact=len(graph["exact_nodes"]),
                            nodes=len(graph["nodes"]), pairs=len(rows),
                            judged=sum("forward" in r for r in rows), accepted=sum(r["accepted"] for r in rows)))
        print(summary[-1], flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
