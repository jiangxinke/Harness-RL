"""Freeze four scored native training rounds into the per-task raw replay format."""

import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from dcc_harness.data import load_tasks
from slime_plugins.stackplanner.config import TrainingConfig
from slime_plugins.stackplanner.dcc_archive import _benchmark_run, _exported
from slime_plugins.stackplanner.dcc_episode import DCCEpisode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--round",
        dest="rounds",
        type=Path,
        nargs=4,
        required=True,
        help="Four round directories in rollout_index order",
    )
    parser.add_argument("--evaluation-name", default="evaluation-completed-subset")
    parser.add_argument(
        "--weak",
        action="append",
        type=Path,
        default=[],
        help="Directory of per-task <task-id>.raw-episodes.json.gz native weak exports",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = TrainingConfig(dcc_benchmark_bundle=str(args.bundle.resolve()))
    tasks = {t.id: t for t in load_tasks(args.bundle / "public/tasks.jsonl")}
    benchmark = next(iter(tasks.values())).benchmark
    dataset = {"dcc_files": "finauditing", "dcc_inline": "rulearena-nba"}[benchmark]
    split_dir = (
        Path(__file__).resolve().parents[1] / "StackPlanner2-DCCv2/configs/dcc/splits"
    )
    planned = json.loads((split_dir / f"{dataset}-80-20-v1.json").read_text())[
        "partitions"
    ]["train"]
    if tasks.keys() != set(planned) or any(t.split != "train" for t in tasks.values()):
        raise ValueError("Replay bundle differs from fixed training partition")

    # Keep only the current question's material bodies while streaming the four runs.
    class LazyExamples:
        def __contains__(self, key):
            return key in tasks

        def __getitem__(self, key):
            return [example(key)]

    @lru_cache(maxsize=1)
    def example(key):
        return DCCEpisode(
            config, SimpleNamespace(metadata={}, label=key), tasks[key].prompt, key
        )

    streams = []
    for i, root in enumerate(args.rounds):
        manifest = json.loads((root / "inference/manifest.json").read_text())
        if manifest.get("smoke_task_id") is not None:
            raise ValueError(f"Diagnostic run cannot fill a production round: {root}")
        if manifest["settings"]["rollout_index"] != i:
            raise ValueError(f"Wrong rollout index in {root}")
        streams.append(
            _benchmark_run(root, LazyExamples(), evaluation=root / args.evaluation_name)
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "archive"
        staging.mkdir()
        folder = staging / dataset
        folder.mkdir()
        inventory = {}
        for records in zip(*streams, strict=True):
            first = records[0]
            key = first["context"][1]
            if key in inventory or any(
                row["context"] != first["context"] or row["rollout_index"] != i
                for i, row in enumerate(records)
            ):
                raise ValueError("Round order or task identity differs across runs")
            batch = list(records)
            for directory in args.weak:
                path = directory / f"{key}.raw-episodes.json.gz"
                if not path.exists():
                    continue
                for weak in _exported(
                    path,
                    {first["context"]: example(key)},
                    reference_only=False,
                    require_context=True,
                ):
                    if (weak.get("split"), weak.get("input_sha256")) != (
                        first["split"],
                        first["input_sha256"],
                    ):
                        raise ValueError(
                            f"Weak split or public input differs for {key}"
                        )
                    if weak.get("posterior_reference"):
                        raise ValueError("Weak archive contains a reference")
                    batch.append(weak)
            if len({row["id"] for row in batch}) != len(batch):
                raise ValueError(f"Repeated episode identity for {key}")
            path = folder / f"{key}.raw-episodes.json.gz"
            with gzip.open(path, "xt", encoding="utf-8", compresslevel=1) as output:
                json.dump(batch, output, ensure_ascii=False, allow_nan=False)
            with path.open("rb") as stream:
                inventory[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        if set(inventory) != set(planned):
            raise ValueError("Incomplete frozen rounds")
        (staging / "frozen-sha256.json").write_text(
            json.dumps(inventory, indent=2) + "\n"
        )
        staging.rename(args.output)


if __name__ == "__main__":
    main()
