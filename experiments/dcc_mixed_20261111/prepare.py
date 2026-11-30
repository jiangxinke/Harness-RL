"""Build local-only resolved configs, mixed rows, and frozen evaluation manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rewards import CLAUSE_REWARDS, DEFAULT_CLAUSE_REWARD
from task_interfaces import ADAPTERS, exclude_evaluation_rows, fixed_selection


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    from dcc_harness.data import load_tasks

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--run-id", default="mixed-v1")
    parser.add_argument("--datasets", nargs="+", choices=[a.name for a in ADAPTERS],
                        default=[a.name for a in ADAPTERS])
    parser.add_argument(
        "--clause-reward", choices=sorted(CLAUSE_REWARDS),
        default=DEFAULT_CLAUSE_REWARD,
        help="Training-only objective; native offline scoring is unchanged",
    )
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    mixed_path = root / "mixed-train.jsonl"
    if mixed_path.exists():
        raise FileExistsError(
            "prepared experiment is immutable; choose a fresh output directory"
        )
    recipe = {
        "seed": args.seed,
        "steps": args.steps,
        "datasets": {},
        "evaluation": {},
        "selection_basis": "fixed before inference; no prediction/score filtering",
        "balanced_question_quotas": "balanced; extra slots rotate across datasets",
    }
    all_rows = []
    for adapter in ADAPTERS:
        if adapter.name not in args.datasets:
            continue
        cfg = json.loads(
            (args.source_root / (adapter.original_config + ".json")).read_text()
        )
        source = args.source_root / "data" / adapter.evaluation_source
        candidates = load_tasks(source)
        selected = fixed_selection(candidates, adapter, args.seed)
        if adapter.name == "clause":
            dev_source = args.source_root / "data/clause/public/validation.jsonl"
            dev_candidates = load_tasks(dev_source)
            dev_scoring = args.source_root / "data/clause/private/validation.jsonl"
        else:
            dev_source = source
            selected_ids = {t.id for t in selected}
            dev_candidates = [t for t in candidates if t.id not in selected_ids]
            dev_scoring = None
        dev = fixed_selection(dev_candidates, adapter, args.seed + 1)
        held_out = selected + dev
        rows = [
            json.loads(line)
            for line in (args.source_root / "data" / adapter.rows_file).open()
            if line.strip()
        ]
        rows = [row for row in rows if adapter.accepts(row)]
        original_count = len(rows)
        rows = exclude_evaluation_rows(rows, held_out)
        config_path = root / (adapter.name + "-train.json")
        for row in rows:
            row["_training_dataset"] = adapter.name
            row["_training_config"] = str(config_path)
        all_rows.extend(rows)
        cfg.update(
            run_id=args.run_id + "-" + adapter.name,
            output_root=str(args.save_root),
            stackplanner_path=str(args.repo_root / "StackPlanner2-DCCv2"),
            slime_path=str(args.repo_root / "slime"),
            data_path=str(mixed_path),
            hf_checkpoint=str(args.source_root / "models/Qwen3-30B-A3B"),
            tokenizer=str(args.source_root / "models/Qwen3-30B-A3B"),
            frozen_base_url="http://" + args.server + "/v1",
            actor_base_url="http://" + args.server + "/v1",
            learning_rate=3e-6,
            train_steps=args.steps,
            fully_async=True,
            colocate=False,
            offload=False,
            max_context_tokens=73728,
            max_response_tokens=8192,
            enable_thinking=True,
            frozen_enable_thinking=True,
            max_iterations=64,
            report_recovery_max_attempts=12,
            delegate_recovery_max_attempts=12,
            capped_delegate_recovery_max_attempts=8,
            prefetch_public_sources=True,
            episode_timeout_seconds=1800,
            subagent_timeout_seconds=900,
            samples_per_prompt=8,
            rollout_batch_size=8,
            eval_temperature=0.6,
            eval_top_p=0.95,
            eval_top_k=20,
            eval_min_p=0.0,
        )
        if adapter.name == "clause":
            cfg["reward_function"] = CLAUSE_REWARDS[args.clause_reward]
        if adapter.execution_guidance:
            cfg["training_prompt_prefix"] += " " + adapter.execution_guidance
        # All datasets share the exact same actor temperature used by the loss.
        cfg["temperature"] = 0.8
        write(config_path, cfg)
        eval_cfg = dict(cfg, max_response_tokens=16384)
        write(root / (adapter.name + "-eval.json"), eval_cfg)
        for phase, tasks, public_source, private_source in (
            (
                "test",
                selected,
                source,
                args.source_root / "data" / adapter.scoring_source
                if adapter.scoring_source
                else None,
            ),
            ("validation", dev, dev_source, dev_scoring),
        ):
            spec = {
                "selection_mode": "fixed-21",
                "training_use": False,
                "source": str(public_source),
                "seed": args.seed if phase == "test" else args.seed + 1,
                "ids": [t.id for t in tasks],
                "phase": phase,
            }
            if private_source:
                spec["scoring_source"] = str(private_source)
            write(root / (adapter.name + "-" + phase + "-selection.json"), spec)
        recipe["datasets"][adapter.name] = {
            "before_exclusion": original_count,
            "training_tasks": len(rows),
            "excluded_for_evaluation": original_count - len(rows),
            "metric": adapter.metric,
            "training_reward_function": cfg["reward_function"],
            "sp_rsi_target": adapter.target,
            "test_ids": [t.id for t in selected],
            "validation_ids": [t.id for t in dev],
        }
        recipe["evaluation"][adapter.name] = {
            "config": str(root / (adapter.name + "-eval.json")),
            "selection": str(root / (adapter.name + "-test-selection.json")),
            "validation_selection": str(
                root / (adapter.name + "-validation-selection.json")
            ),
            "bundle": str(args.source_root / "data" / adapter.bundle)
            if adapter.bundle
            else None,
            "metric": adapter.metric,
        }
    with mixed_path.open("w") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    cfg = json.loads((root / (next(iter(recipe["datasets"])) + "-train.json")).read_text())
    cfg["run_id"] = args.run_id
    write(root / "mixed-train.json", cfg)
    write(root / "recipe.json", recipe)
    print(
        json.dumps(
            {
                "rows": len(all_rows),
                "datasets": {
                    k: v["training_tasks"] for k, v in recipe["datasets"].items()
                },
                "output": str(root),
            }
        )
    )


if __name__ == "__main__":
    main()
