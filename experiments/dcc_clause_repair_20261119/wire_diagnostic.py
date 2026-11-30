"""One separately declared native episode with passive HTTP observations.

This is a failure diagnosis, not a scored benchmark run or a replacement for a
saved prediction. Use the same frozen public selection and configuration as the
run being investigated; all runtime output belongs in private experiment storage.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from experiments.dcc_clause_repair_20261119.http_audit import observe_http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execution-guidance", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--serving-node")
    args = parser.parse_args()
    # evaluate.py shares script-local training helpers with its normal CLI.
    sys.path.insert(0, str(Path(__file__).parents[1] / "dcc_20261104"))
    from experiments.dcc_20261104 import evaluate

    cfg = json.loads(args.config.read_text())
    if cfg["frozen_base_url"].rstrip("/") != f"http://{args.server}/v1":
        parser.error("Central and frozen specialists must use this diagnostic replica")
    tasks = evaluate.select_tasks(args.selection)
    task = next((task for task in tasks if task.id == args.task_id), None)
    if task is None or task.benchmark != "clause":
        parser.error("task must be a CLAUSE member of the existing held-out selection")
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    local = args.output / "compute"
    local.mkdir()
    os.environ["SP_TRAINING_LOCAL_ROOT"] = str(local)
    evaluate.init_worker(str(args.config))
    declaration = {
        "purpose": "separate failure diagnosis; no benchmark score or prediction replacement",
        "task_id": task.id,
        "configuration": cfg,
        "selection": str(args.selection),
        "adapter": str(args.adapter) if args.adapter else None,
        "workers": 1,
        "infrastructure_retries": 0,
        "passive_http_observation": True,
        "harness_revision": os.environ.get("SP_HARNESS_REVISION"),
        "native_flags": {key: value for key, value in os.environ.items() if key.startswith("SP_CLAUSE_")},
    }
    (args.output / "declaration.json").write_text(json.dumps(declaration, indent=2))
    adapter_name = None
    try:
        if args.adapter:
            staged = local / "adapter"
            shutil.copytree(args.adapter, staged)
            if args.serving_node:
                subprocess.run(["ssh", "-n", args.serving_node, "mkdir", "-p", str(staged.parent)], check=True)
                subprocess.run(["rsync", "-a", str(staged), f"{args.serving_node}:{staged.parent}/"], check=True)
            adapter_name = "diagnose-" + uuid4().hex
            evaluate.post_json(args.server, "load_lora_adapter", {"lora_name": adapter_name, "lora_path": str(staged)})
        public_task = task.to_dict()
        public_task["gold"] = None
        job = {
            "task": public_task, "server": args.server, "adapter": adapter_name,
            "output": str(args.output), "bundle": None, "diagnose_delivery": True,
            "syntax_grammar_backend": cfg.get("frozen_syntax_grammar_backend"),
            "execution_guidance": args.execution_guidance.read_text().strip(),
        }
        with observe_http(args.output / "wire") as state:
            result = evaluate.infer(job)
        (args.output / "observation.json").write_text(json.dumps(state, indent=2))
        (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False))
        (args.output / "DIAGNOSTIC_COMPLETE").write_text(result["status"] + "\n")
        print(json.dumps({"task_id": task.id, "status": result["status"], "observation": state}), flush=True)
    finally:
        if adapter_name:
            evaluate.post_json(args.server, "unload_lora_adapter", {"lora_name": adapter_name})


if __name__ == "__main__":
    main()
