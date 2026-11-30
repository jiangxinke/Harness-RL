"""Prepare immutable CLAUSE-only training and paired evaluation, without launching GPUs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REWARD = "experiments.dcc_clause_repair_20261119.rewards:clause_repair_reward"


def filter_rows(rows, held_out):
    from dcc_harness.data import Task

    ids = {task.id for task in held_out}
    groups = {task.group_id for task in held_out if task.group_id}
    documents = {task.files[0].text for task in held_out}
    result = []
    for row in rows:
        value = row.get("metadata", {}).get("benchmark_task", {})
        if value.get("benchmark") != "clause":
            continue
        if value.get("split") != "train":
            raise ValueError("CLAUSE training rows must come from the train split")
        task = Task.from_dict(value)
        if task.id in ids or task.group_id in groups or task.files[0].text in documents:
            continue
        if task.gold is None:
            raise ValueError("CLAUSE training requires private labels on the host")
        result.append(row)
    if len(result) < 8:
        raise ValueError("at least eight CLAUSE training tasks must remain after exclusion")
    if len({row["metadata"]["benchmark_task"]["id"] for row in result}) != len(result):
        raise ValueError("duplicate CLAUSE training task")
    return result


def load_selection(path):
    from dcc_harness.data import load_tasks

    spec = json.loads(path.read_text())
    ids = spec["ids"]
    if len(ids) != 21 or len(set(ids)) != 21 or spec.get("training_use") is not False:
        raise ValueError("reuse a fixed 21-question nontraining selection")
    by_id = {task.id: task for task in load_tasks(spec["source"])}
    tasks = [by_id[task_id] for task_id in ids]
    if any(task.benchmark != "clause" for task in tasks) or not spec.get("scoring_source"):
        raise ValueError("CLAUSE selection requires its native private scoring source")
    return spec, tasks


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--source-rows", type=Path, required=True)
    parser.add_argument("--validation-selection", type=Path, required=True)
    parser.add_argument("--test-selection", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-root", type=Path, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--evaluation-server", help="dedicated evaluation replica for both Central and frozen specialists")
    parser.add_argument("--evaluation-serving-node", help="adapter staging host for the dedicated evaluation replica")
    parser.add_argument("--endpoints", type=Path, help="optional private inference replica manifest (fleet-capable trainer)")
    parser.add_argument("--serving-node")
    parser.add_argument("--scoring-python", required=True)
    parser.add_argument("--evaluation-resource-root", type=Path,
                        help="complete pinned CLAUSE scoring resources, separate from lexical training resources")
    parser.add_argument("--run-id", default="clause-repair-v1")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--training-gpus", type=int, default=8)
    parser.add_argument("--max-response-tokens", type=int, default=16384,
                        help="same per-call output budget for training and paired evaluation")
    parser.add_argument("--frozen-use-eval-sampling", action="store_true",
                        help="use evaluation sampling for frozen specialists during training; actor still explores")
    parser.add_argument("--frozen-enable-thinking", action=argparse.BooleanOptionalAction, default=True,
                        help="thinking mode for frozen specialists in both training and evaluation")
    parser.add_argument("--frozen-repetition-penalty", type=float,
                        help="optional provider repetition control for frozen specialists only")
    parser.add_argument("--semantic-review", action="store_true",
                        help="opt in to the native one-pass reporter review in both arms")
    parser.add_argument("--syntax-grammar-backend", choices=("sglang",),
                        help="opt in to native final-turn grammar with an explicit provider capability in training and evaluation")
    parser.add_argument("--capped-repetition-feedback", action="store_true",
                        help="opt in to native capped-output repetition facts in both training and evaluation recovery")
    parser.add_argument("--source-ready-no-reread", action="store_true",
                        help="temporarily omit redundant source read tools only for authenticated complete current CLAUSE sources")
    parser.add_argument("--compact-reporter", action="store_true",
                        help="opt in to a task-specific CLAUSE reporter role, preserving native public schema and acceptance")
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0 or args.training_gpus < 1:
        parser.error("steps, learning rate and GPU count must be positive")
    if not 0 < args.max_response_tokens < 73728:
        parser.error("response token budget must be positive and smaller than the context")
    if args.evaluation_serving_node and not args.evaluation_server:
        parser.error("--evaluation-serving-node requires --evaluation-server")
    evaluation_server = args.evaluation_server or args.server
    evaluation_node = args.evaluation_serving_node if args.evaluation_server else args.serving_node
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError("choose a fresh preparation directory; existing experiments are immutable")
    config = json.loads(args.source_config.read_text())
    validation, val_tasks = load_selection(args.validation_selection)
    test, test_tasks = load_selection(args.test_selection)
    if {task.id for task in val_tasks} & {task.id for task in test_tasks}:
        raise ValueError("validation and test identities overlap")
    rows = filter_rows((json.loads(line) for line in args.source_rows.open() if line.strip()), val_tasks + test_tasks)
    root.mkdir(parents=True)
    rows_path, config_path = root / "clause-train.jsonl", root / "train.json"
    workflow = Path(__file__).with_name("workflow.txt").read_text().strip()
    local_output = root.parent / (args.run_id + "-compute")
    local_run = local_output / args.run_id
    if local_run.exists():
        raise FileExistsError("fresh preparation must not reuse an existing local training run")
    config.update(
        run_id=args.run_id, output_root=str(local_output),
        stackplanner_path=str(args.repo_root / "StackPlanner2-DCCv2"),
        slime_path=str(args.repo_root / "slime"), data_path=str(rows_path),
        mode="central-only", capability_decoupling=False, decoupling_scope="none",
        reward_function=REWARD, training_prompt_prefix=workflow,
        learning_rate=args.learning_rate, train_steps=args.steps,
        fully_async=True, colocate=False, offload=False,
        samples_per_prompt=8, rollout_batch_size=8, max_context_tokens=73728,
        max_response_tokens=args.max_response_tokens, max_iterations=64,
        report_recovery_max_attempts=12, delegate_recovery_max_attempts=12,
        capped_delegate_recovery_max_attempts=8, prefetch_public_sources=True,
        enable_thinking=True, frozen_enable_thinking=args.frozen_enable_thinking,
        frozen_use_eval_sampling=args.frozen_use_eval_sampling,
        frozen_repetition_penalty=args.frozen_repetition_penalty,
        frozen_syntax_grammar_backend=args.syntax_grammar_backend,
        actor_base_url="http://" + args.server + "/v1",
        frozen_base_url="http://" + args.server + "/v1", resume_from="",
    )
    # Do not inherit mixed dataset worker config pointers or any old resume state.
    with rows_path.open("w") as handle:
        for row in rows:
            row = {key: value for key, value in row.items() if not key.startswith("_training_")}
            row.update(_training_dataset="clause", _training_config=str(config_path))
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(config_path, config)
    evaluation_config = dict(config)
    # evaluate.py's --server routes Central only. Frozen specialists read their
    # configured URL, so bind both roles here instead of overriding one CLI flag.
    evaluation_config.update(
        actor_base_url="http://" + evaluation_server + "/v1",
        frozen_base_url="http://" + evaluation_server + "/v1",
    )
    if args.evaluation_resource_root:
        evaluation_config["reward_config"] = {
            **config.get("reward_config", {}),
            "resource_root": str(args.evaluation_resource_root.resolve()),
        }
    write_json(root / "eval.json", evaluation_config)
    write_json(root / "validation-selection.json", validation)
    write_json(root / "test-selection.json", test)
    (root / "workflow.txt").write_text(workflow + "\n")
    train = [sys.executable, "-m", "torch.distributed.run", "--standalone",
             f"--nproc_per_node={args.training_gpus}", str(args.repo_root / "experiments/dcc_20261104/train_lora.py"),
             "--config", str(config_path), "--server", args.server,
             "--fully-async", "--steps", str(args.steps), "--workers", "32",
             "--local-root", str(root.parent / (args.run_id + "-staged"))]
    if args.serving_node:
        train.extend(("--serving-node", args.serving_node))
    if args.endpoints:
        train.extend(("--endpoints", str(args.endpoints.resolve())))
    def evaluation(phase, destination):
        command = [sys.executable, str(args.repo_root / "experiments/dcc_20261104/evaluate.py"),
                   "--config", str(root / "eval.json"), "--selection", str(root / (phase + "-selection.json")),
                   "--server", evaluation_server, "--workers", "8", "--output", str(destination),
                   "--scoring-python", args.scoring_python, "--execution-guidance", str(root / "workflow.txt"),
                   "--local-root", str(root.parent / (args.run_id + "-evaluation-staged"))]
        if evaluation_node:
            command.extend(("--serving-node", evaluation_node))
        if args.syntax_grammar_backend:
            command.extend(("--syntax-grammar-backend", args.syntax_grammar_backend))
        return command
    review_environment = {"SP_CLAUSE_QUOTE_REVIEW": "1",
                          "SP_CLAUSE_SEMANTIC_REVIEW": "1" if args.semantic_review else "0",
                          "SP_CLAUSE_CAPPED_REPETITION_FEEDBACK": "1" if args.capped_repetition_feedback else "0",
                          "SP_CLAUSE_SOURCE_READY_NO_REREAD": "1" if args.source_ready_no_reread else "0",
                          "SP_CLAUSE_COMPACT_REPORTER": "1" if args.compact_reporter else "0"}
    if args.syntax_grammar_backend:
        review_environment["SP_CLAUSE_SYNTAX_GRAMMAR"] = "1"
    stage = {"command": train, "environment": review_environment,
             "local_output": str(local_output / args.run_id),
             "persistent_output": str(args.save_root / args.run_id),
             "state": str(root.parent / (args.run_id + "-persistence.json")), "snapshot_seconds": 120,
             "local_is_authoritative": True}
    local_run.mkdir(parents=True)
    write_json(root / "stage-training.json", stage)
    write_json(root / "commands.json", {
        "quote_review_environment": review_environment,
        "training_staged": [sys.executable, str(args.repo_root / "experiments/dcc_20261104/stage_training.py"),
                            "--config", str(root / "stage-training.json")],
        "raw_validation": evaluation("validation", args.save_root / "evaluation/raw-validation"),
        "raw_test": evaluation("test", args.save_root / "evaluation/raw-test"),
        "checkpoint_validation_template": evaluation("validation", args.save_root / "evaluation/STEP-validation")
                                          + ["--adapter", str(args.save_root / args.run_id / "recovery/stepSTEP")],
        "final_test_template": evaluation("test", args.save_root / "evaluation/selected-test")
                               + ["--adapter", "SELECTED_ADAPTER"],
    })
    write_json(root / "recipe.json", {
        "dataset": "clause", "training_tasks": len(rows), "training_steps": args.steps,
        "training_objective": "native alignment F1 times matched-group ROUGE-L; public quote rates are diagnostic only",
        "initialization": "fresh base model and fresh Central-only LoRA/optimizer; do not resume mixed RL",
        "learning_rate": args.learning_rate, "fully_async": True,
        "frozen_use_eval_sampling": args.frozen_use_eval_sampling,
        "frozen_enable_thinking": args.frozen_enable_thinking,
        "frozen_repetition_penalty": args.frozen_repetition_penalty,
        "evaluation_shares_training_endpoint": evaluation_server == args.server,
        "max_response_tokens": args.max_response_tokens,
        "review_environment": review_environment,
        "validation_ids": validation["ids"], "test_ids": test["ids"],
        "checkpoint_gates": ["complete native delivery/scoring", "no loss of matched-document coverage",
                             "no increase in empty prediction arrays",
                             "no loss of alignment F1", "no loss of all-question zero-for-no-match ROUGE-L",
                             "no loss of native matched-document ROUGE-L"],
        "checkpoint_updates": sorted({step for step in (5, 10, 20, 40, args.steps) if step <= args.steps}),
        "evaluation_note": "same workflow and sampling in raw and trained arms; frozen historical question lists; no new model results exist at preparation time",
    })
    print(json.dumps({"training_tasks": len(rows), "steps": args.steps, "output": str(root), "launched": False}))


if __name__ == "__main__":
    main()
