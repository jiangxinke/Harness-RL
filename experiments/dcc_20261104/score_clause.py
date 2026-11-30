"""Run unchanged official CLAUSE scoring in its separately pinned environment."""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--native-site-packages", type=Path)
    args = parser.parse_args()
    if args.native_site_packages:
        # Native harness dependencies are shared as a fallback. The isolated
        # environment stays first, preserving the official Transformers pin.
        sys.path.append(str(args.native_site_packages))
    import transformers
    from dcc_harness.data import Task
    from dcc_harness.evaluation.offline import evaluate_run

    if transformers.__version__ != "4.44.2":
        raise RuntimeError("official CLAUSE scoring requires Transformers 4.44.2")
    request = json.loads(args.request.read_text())
    tasks = [Task.from_dict(row) for row in request["tasks"]]
    if any(task.benchmark != "clause" for task in tasks):
        raise ValueError("CLAUSE scoring received a different benchmark")
    options = request["options"]
    if options["clause"].get("without_bert", False):
        raise ValueError("final evaluation requires all official metrics")
    output = Path(request["output"])
    report = evaluate_run(tasks, run_dir=Path(request["inference"]),
                          output_dir=output, options=options, allow_partial=True)
    (output / "isolated-report.json").write_text(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
