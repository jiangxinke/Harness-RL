"""Prepare two-task training and complete train-side validation/test manifests.

Inputs must be native exported split bundles, with FinRE optionally converted
to the native files transport. Generated rows/manifests contain private data
and belong outside Git. No validation or test labels affect task selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

COMMON_GUIDANCE = (
    "Complete this unattended audit using the supplied evidence and native tools. "
    "Delegate the original question, all evidence paths, and its exact answer format. "
    "Give the specialist read_file and grep, and bash when local calculation or XML extraction is needed. "
    "For Coder document analysis set coder_task_kind=data_processing and requires_implementation=false. "
    "Read the task rules, inspect the relevant original evidence, verify the delegated conclusion, "
    "and deliver the completed answer through the available native finalization mechanism. "
    "Keep working notes separate from the requested final answer. "
)
GUIDANCE = {
    "nba": COMMON_GUIDANCE
    + (
        "Check every operation for both teams. Compute salary, service years, contract limits, "
        "trade matching, exception eligibility, apron and hard-cap restrictions using the supplied CBA. "
        "Use local arithmetic for numeric thresholds. Do not infer a violation merely from being over the cap; "
        "check applicable exceptions. Finish with exactly one single-line conclusion: "
        "Answer: False. OR Answer: True. Illegal Operation: X. Problematic Team: Y. "
        "X and Y must each be the original single capital letter, with no Team/Operation prefix."
    ),
    "finre": COMMON_GUIDANCE
    + (
        "Preserve both original namespace-qualified concept identifiers. Search their roles and relationship "
        "in the supplied taxonomy and filing, tracing locators and arcs rather than relying on a keyword hit. "
        "For an axis/member pair check allowed dimensional membership (CombinationErr); "
        "for placement under an abstract category check category membership (Inappropriateness); "
        "for sibling versus parent/child hierarchy check redefinition (Reversal). "
        "Use these definitions to verify the evidence, not concept suffixes alone. "
        "A grep preview can truncate a long XML line; use read_file or local Python to inspect the actual links. "
        "Original XML can be a fragment; retain the supplied bytes and inspect it without inventing repairs. "
        "The final answer must be exactly one label: Reversal, Inappropriateness, or CombinationErr."
    ),
}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def training_unit_rows(rows, mode="inventory-v1"):
    """Select host-only training units after native split/bundle validation.

    Grouping uses native PublicTask content, including ordered filenames and
    complete file bytes. Gold only validates a group; it never chooses a key
    or representative. The returned manifest contains private provenance.
    """
    from dcc_harness.data import Task

    if mode not in {"inventory-v1", "unique-public-input-v1"}:
        raise ValueError("unsupported training unit")
    groups, source_ids = defaultdict(list), set()
    for row in rows:
        metadata = row["metadata"]
        task = Task.from_dict(metadata["benchmark_task"])
        if task.split != "train" or task.id in source_ids:
            raise ValueError("training units require unique native train IDs")
        source_ids.add(task.id)
        public_sha = task.input_sha256()
        if metadata.get("input_sha256") != public_sha:
            raise ValueError("training unit input_sha256 differs from native public input")
        source_sha = hashlib.sha256(json.dumps(
            task.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=False,
        ).encode()).hexdigest()
        if metadata.get("source_task_sha256") != source_sha:
            raise ValueError("training unit source_task_sha256 differs from native task")
        groups[public_sha].append((task, row, source_sha))

    selected, aliases, cross_group_count = [], [], 0
    for public_sha, members in sorted(groups.items()):
        # A conflicting label is invalid training data in either mode, even
        # though legacy inventory mode otherwise preserves every original row.
        labels = {json.dumps(json.loads(row["label"]), sort_keys=True,
                             ensure_ascii=False, allow_nan=False) for _, row, _ in members}
        if len(labels) != 1:
            raise ValueError("same native public input has conflicting training gold")
        native_groups = {task.group_id for task, _, _ in members}
        if len(native_groups) > 1:
            cross_group_count += 1
            if mode == "unique-public-input-v1":
                raise ValueError("same native public input crosses native groups")
        ordered = sorted(members, key=lambda member: member[0].id)
        representative = ordered[0][0].id
        retained = ordered[:1] if mode == "unique-public-input-v1" else ordered
        selected.extend(row for _, row, _ in retained)
        aliases.append({
            "input_sha256": public_sha,
            "representative_id": representative,
            "source_ids": [task.id for task, _, _ in ordered],
            "retained_ids": [task.id for task, _, _ in retained],
            "native_group_ids": sorted(native_groups, key=lambda value: (value is not None, value or "")),
            "source_task_sha256": {task.id: source_sha for task, _, source_sha in ordered},
        })
    if mode == "inventory-v1":
        selected = rows  # Preserve legacy row objects and order exactly.
    else:
        selected.sort(key=lambda row: row["metadata"]["benchmark_task"]["id"])
    manifest = {
        "schema": "private-training-units-v1",
        "training_unit": mode,
        "source_training_ids": sorted(source_ids),
        "training_ids_in_row_order": [row["metadata"]["benchmark_task"]["id"] for row in selected],
        "source_training_tasks": len(rows),
        "unique_public_inputs": len(groups),
        "training_tasks": len(selected),
        "cross_native_group_input_groups": cross_group_count,
        "groups": aliases,
        "meaning": "Native public-input equivalence classes are not statistically independent examples.",
    }
    return selected, manifest


def write_private(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    from dcc_harness.data import load_tasks, validate_disjoint
    from slime_plugins.stackplanner.benchmark_data import prepare_training_rows
    from slime_plugins.stackplanner.config import TrainingConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="base model and original nba.json/finauditing.json",
    )
    parser.add_argument(
        "--nba-splits",
        type=Path,
        required=True,
        help="train-side train/test split root",
    )
    parser.add_argument("--finre-splits", type=Path, required=True)
    parser.add_argument("--nba-test-bundle", type=Path, required=True)
    parser.add_argument("--finre-test-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-root", type=Path, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--run-id", default="nba-finre-shaped-v1")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--learning-rate", type=float, default=3e-6)
    parser.add_argument(
        "--training-unit", choices=("inventory-v1", "unique-public-input-v1"), default="inventory-v1",
        help="Explicit training-weight ablation; full validation/test selections remain unchanged",
    )
    parser.add_argument(
        "--reward",
        choices=("native", "strict", "shaped", "strict-consistent", "shaped-consistent"),
        default="shaped",
        help="The explicit -consistent modes use the v2 repeated-identical-answer guard; legacy modes retain v1",
    )
    args = parser.parse_args(argv)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(
            "prepared experiment is immutable; choose an empty output directory"
        )
    repo = Path(__file__).resolve().parents[2]
    mixed = root / "mixed-train.jsonl"
    all_rows, recipe = (
        [],
        {
            "datasets": {},
            "evaluation": {},
            "seed": args.seed,
            "steps": args.steps,
            "reward": args.reward,
            "training_unit": args.training_unit,
            "training_unit_interpretation": "Changing to unique public inputs changes training weights; it is an ablation, not evidence of improvement or statistical independence.",
            "validation_origin": "training region only; native group-disjoint split",
            "question_sampling": "coverage-stratified-v2",
            "within_dataset_strata": "Proportional spread by retained inventory counts; not class-balanced",
            "quotas": {"nba": 4, "finre": 4},
        },
    )
    for name, split_root, test_bundle, original in (
        ("nba", args.nba_splits, args.nba_test_bundle, "nba"),
        ("finre", args.finre_splits, args.finre_test_bundle, "finauditing"),
    ):
        dataset = "rulearena_nba" if name == "nba" else "finauditing_finre"

        def tasks(bundle, dataset=dataset):
            return [
                t
                for t in load_tasks(bundle / "public/tasks.jsonl")
                if t.metadata.get("dcc", {}).get("dataset") == dataset
            ]

        train_bundle, validation_bundle = split_root / "train", split_root / "test"
        train, validation, test = (
            tasks(train_bundle),
            tasks(validation_bundle),
            tasks(test_bundle),
        )
        if not train or not validation or not test:
            raise ValueError(
                "each dataset requires nonempty training, validation and test partitions"
            )
        validate_disjoint(train, validation, test)
        rows = prepare_training_rows(train, held_out=test, bundle=train_bundle)
        cfg_path = root / (name + "-train.json")
        for row in rows:
            gold = json.loads(row["label"])
            task = row["metadata"]["benchmark_task"]
            stratum = str(gold["answer"])
            if name == "nba":
                import re

                complexity = re.search(r"-comp(\d+)-", task["id"])
                if not complexity:
                    raise ValueError("NBA task lacks its recorded complexity")
                stratum = complexity.group(1) + ":" + stratum
            row.update(
                _training_dataset=name,
                _training_config=str(cfg_path),
                _training_stratum=stratum,
            )
        source_rows = rows
        rows, unit_manifest = training_unit_rows(source_rows, args.training_unit)
        if args.training_unit == "unique-public-input-v1" and len(rows) < 4:
            raise ValueError("unique training units must retain at least four questions per dataset")
        unit_path = root / (name + "-training-units-private.json")
        write_private(unit_path, unit_manifest)
        cfg = json.loads((args.source_root / (original + ".json")).read_text())
        cfg.update(
            run_id=args.run_id + "-" + name,
            output_root=str(args.save_root.resolve()),
            stackplanner_path=str(repo / "StackPlanner2-DCCv2"),
            slime_path=str(repo / "slime"),
            data_path=str(mixed),
            hf_checkpoint=str(args.source_root / "models/Qwen3-30B-A3B"),
            tokenizer=str(args.source_root / "models/Qwen3-30B-A3B"),
            actor_base_url="http://" + args.server + "/v1",
            frozen_base_url="http://" + args.server + "/v1",
            reward_function=(
                "slime_plugins.stackplanner.benchmark_data:dcc_reward"
                if args.reward == "native" else
                "slime_plugins.stackplanner.classification_rewards:classification_reward_v2"
                if args.reward.endswith("-consistent") else
                "slime_plugins.stackplanner.classification_rewards:classification_reward"
            ),
            reward_config={"bundle": str(train_bundle.resolve())},
            question_sampling="coverage-stratified-v2",
            advantage_protocol="classification-components-v1"
            if args.reward != "native"
            else "scalar-zscore-v1",
            learning_rate=args.learning_rate,
            train_steps=args.steps,
            fully_async=True,
            colocate=False,
            offload=False,
            max_context_tokens=73728,
            max_response_tokens=8192,
            enable_thinking=True,
            frozen_enable_thinking=True,
            frozen_use_eval_sampling=True,
            max_iterations=48,
            report_recovery_max_attempts=6,
            delegate_recovery_max_attempts=6,
            capped_delegate_recovery_max_attempts=4,
            max_parallel_delegates=2,
            subagent_max_turns=32,
            prefetch_public_sources=True,
            episode_timeout_seconds=1200,
            subagent_timeout_seconds=600,
            samples_per_prompt=8,
            rollout_batch_size=8,
            temperature=0.8,
            top_p=1.0,
            eval_temperature=0.0,
            eval_top_p=1.0,
            eval_top_k=None,
            eval_min_p=None,
            training_prompt_prefix=GUIDANCE[name],
            rollout_quality_limits={
                "minimum_completion_rate": 0.75,
                "maximum_empty_prediction_rate": 0.25,
            },
            seed=args.seed,
        )
        if args.reward in ("strict", "strict-consistent"):
            cfg["reward_config"]["shaping"] = {"partial_weight": 0.0}
        TrainingConfig.from_mapping(cfg)
        write(cfg_path, cfg)
        write(root / (name + "-eval.json"), cfg)
        guidance = root / (name + "-guidance.txt")
        guidance.write_text(GUIDANCE[name] + "\n")
        recipe["datasets"][name] = {
            "source_training_tasks": len(source_rows),
            "unique_public_inputs": unit_manifest["unique_public_inputs"],
            "training_tasks": len(rows),
            "private_training_unit_manifest": str(unit_path),
            "private_training_unit_manifest_sha256": hashlib.sha256(unit_path.read_bytes()).hexdigest(),
            "source_strata_counts": dict(sorted(Counter(row["_training_stratum"] for row in source_rows).items())),
            "training_strata_counts": dict(sorted(Counter(row["_training_stratum"] for row in rows).items())),
            "planned_question_exposures": args.steps * 4,
            "planned_training_unit_epochs": args.steps * 4 / len(rows),
            "validation_tasks": len(validation),
            "test_tasks": len(test),
            "benchmark": train[0].benchmark,
            "strata_host_only": True,
        }
        recipe["evaluation"][name] = {
            "config": str(root / (name + "-eval.json")),
            "guidance": str(guidance),
        }
        for phase, selected, bundle in (
            ("validation", validation, validation_bundle),
            ("test", test, test_bundle),
        ):
            # A FinRE-only public manifest lets full-test enforce all 53/88 IDs
            # even when the scoring bundle also contains FinMR/FinSM.
            source = root / (name + "-" + phase + "-public.jsonl")
            source.write_text(
                "".join(
                    json.dumps(t.to_dict(), ensure_ascii=False) + "\n" for t in selected
                )
            )
            selection = root / (name + "-" + phase + "-selection.json")
            write(
                selection,
                {
                    "selection_mode": "full-test",
                    "training_use": False,
                    "phase": phase,
                    "source": str(source),
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "ids": [t.id for t in selected],
                },
            )
            recipe["evaluation"][name][phase] = {
                "selection": str(selection),
                "bundle": str(bundle.resolve()),
                "count": len(selected),
            }
        all_rows.extend(rows)
    with mixed.open("x") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    cfg = json.loads((root / "nba-train.json").read_text())
    cfg["run_id"] = args.run_id
    write(root / "mixed-train.json", cfg)
    write(root / "recipe.json", recipe)
    print(
        json.dumps(
            {"rows": len(all_rows), "datasets": recipe["datasets"], "output": str(root)}
        )
    )


if __name__ == "__main__":
    main()
