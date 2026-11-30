"""Synthetic native-task checks; no benchmark validation/heldout data is read."""

import copy
import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest
from dcc_harness.data import InputFile, Task

SPEC = importlib.util.spec_from_file_location("nba_finre_prepare", Path(__file__).with_name("prepare.py"))
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def native_row(task, label=None):
    serialized = task.to_dict()
    return {
        "prompt": task.prompt,
        "label": json.dumps(task.gold if label is None else label),
        "metadata": {
            "benchmark_task": serialized,
            "input_sha256": task.input_sha256(),
            "source_task_sha256": hashlib.sha256(json.dumps(
                serialized, sort_keys=True, ensure_ascii=False, allow_nan=False,
            ).encode()).hexdigest(),
        },
    }


def task(identifier="task-a", **changes):
    values = {
        "id": identifier, "benchmark": "dcc_files", "split": "train",
        "prompt": "Check the supplied original relation.", "gold": {"answer": "Reversal"},
        "group_id": "same-native-group", "metadata": {"host_provenance": identifier},
        "files": (InputFile("dcc-context.json", "{\"mode\":\"files\"}"),
                  InputFile("original.xml", "<root>original\r\nbytes</root>")),
    }
    values.update(changes)
    return Task(**values)


def test_host_provenance_aliases_merge_without_gold_or_text_in_private_manifest():
    first = task("task-z", gold={"answer": "PRIVATE_GOLD"}, document="PRIVATE_DOCUMENT")
    second = replace(first, id="task-a", metadata={"host_provenance": "other-host"})
    rows = [native_row(first), native_row(second)]
    selected, manifest = prepare.training_unit_rows(rows, "unique-public-input-v1")
    assert selected == [rows[1]]
    assert manifest["source_training_ids"] == ["task-a", "task-z"]
    assert manifest["training_ids_in_row_order"] == ["task-a"]
    assert manifest["groups"][0]["input_sha256"] == first.input_sha256() == second.input_sha256()
    assert manifest["groups"][0]["source_ids"] == ["task-a", "task-z"]
    assert manifest["groups"][0]["representative_id"] == "task-a"
    serialized = json.dumps(manifest)
    assert "PRIVATE_GOLD" not in serialized and "PRIVATE_DOCUMENT" not in serialized
    assert "original\r\nbytes" not in serialized and "host_provenance" not in serialized
    assert all("source_ids" not in row["metadata"] for row in rows)


@pytest.mark.parametrize("change", [
    {"files": (InputFile("dcc-context.json", "{\"mode\":\"files\"}"), InputFile("original.xml", "<root>changed XML</root>"))},
    {"files": (InputFile("dcc-context.json", "{\"mode\":\"changed\"}"), InputFile("original.xml", "<root>original\r\nbytes</root>"))},
    {"files": (InputFile("dcc-context.json", "{\"mode\":\"files\"}"), InputFile("renamed.xml", "<root>original\r\nbytes</root>"))},
    {"files": tuple(reversed(task().files))},
    {"public_metadata": {"public_instruction": "different"}},
    {"document": "different inline evidence"},
    {"prompt": "Different task instruction."},
])
def test_complete_native_public_input_changes_are_not_merged(change):
    first, second = task("task-a"), task("task-b", **change)
    rows = [native_row(first), native_row(second)]
    selected, manifest = prepare.training_unit_rows(rows, "unique-public-input-v1")
    assert len(selected) == manifest["unique_public_inputs"] == 2
    assert first.input_sha256() != second.input_sha256()


@pytest.mark.parametrize("mode", ["inventory-v1", "unique-public-input-v1"])
def test_groups_are_independent_of_gold_and_conflicting_gold_fails(mode):
    rows = [native_row(task("task-a")), native_row(task("task-b"), {"answer": "CombinationErr"})]
    with pytest.raises(ValueError, match="conflicting training gold"):
        prepare.training_unit_rows(rows, mode)


def test_representative_and_unique_output_are_input_order_independent():
    a = task("task-a", gold={"answer": "Reversal", "aux": 1})
    z = task("task-z", gold={"aux": 1, "answer": "Reversal"})
    b = task("task-b", prompt="Other public input.")
    rows = [native_row(z), native_row(b), native_row(a)]
    selected, manifest = prepare.training_unit_rows(rows, "unique-public-input-v1")
    reversed_selected, reversed_manifest = prepare.training_unit_rows(list(reversed(rows)), "unique-public-input-v1")
    assert selected == reversed_selected == [rows[2], rows[1]]
    assert manifest == reversed_manifest


def test_legacy_inventory_keeps_every_row_and_original_order():
    rows = [native_row(task("task-z")), native_row(task("task-a"))]
    before = copy.deepcopy(rows)
    selected, manifest = prepare.training_unit_rows(rows)
    assert selected is rows and selected == before
    assert manifest["source_training_tasks"] == manifest["training_tasks"] == 2
    assert manifest["unique_public_inputs"] == 1
    assert manifest["training_ids_in_row_order"] == ["task-z", "task-a"]


def test_cross_group_aliases_are_explicit_and_saved_hashes_are_not_trusted():
    first, second = task("task-a"), task("task-b", group_id="other-native-group")
    rows = [native_row(first), native_row(second)]
    selected, manifest = prepare.training_unit_rows(rows)
    assert selected is rows and manifest["cross_native_group_input_groups"] == 1
    with pytest.raises(ValueError, match="crosses native groups"):
        prepare.training_unit_rows(rows, "unique-public-input-v1")
    forged = native_row(task("task-c", prompt="Different public input."))
    forged["metadata"]["input_sha256"] = first.input_sha256()
    with pytest.raises(ValueError, match="input_sha256"):
        prepare.training_unit_rows([forged])
    forged = native_row(first)
    forged["metadata"]["benchmark_task"]["metadata"]["host_provenance"] = "changed"
    with pytest.raises(ValueError, match="source_task_sha256"):
        prepare.training_unit_rows([forged])


@pytest.fixture
def synthetic_prepare(tmp_path, monkeypatch):
    from slime_plugins.stackplanner import benchmark_data, config

    source = tmp_path / "source"
    source.mkdir()
    for name in ("nba", "finauditing"):
        (source / (name + ".json")).write_text("{}")
    partitions, calls = {}, []
    for dataset in ("nba", "finre"):
        for phase in ("train", "validation", "test"):
            native = []
            for index in range(4):
                key = f"{dataset}-{phase}-{index}"
                gold = {"answer": bool(index % 2)} if dataset == "nba" else {"answer": ("Reversal", "Inappropriateness", "CombinationErr")[index % 3]}
                native.append(task(
                    f"{dataset}-{phase}-comp{index % 3}-task{index}",
                    benchmark="dcc_inline" if dataset == "nba" else "dcc_files",
                    split="train" if phase == "train" else "test",
                    prompt=key, document=key if dataset == "nba" else "", gold=gold,
                    group_id=key, metadata={"dcc": {"dataset": "rulearena_nba" if dataset == "nba" else "finauditing_finre"}},
                    files=(InputFile("dcc-context.json", key), InputFile("original.xml", key)),
                ))
            if phase == "train":
                native.append(replace(native[0], id=f"zz-{dataset}-comp0-alias"))
            bundle = tmp_path / dataset / ("train" if phase == "train" else "test" if phase == "validation" else "heldout")
            (bundle / "public").mkdir(parents=True)
            manifest = bundle / "public/tasks.jsonl"
            manifest.write_text("".join(json.dumps(item.to_dict()) + "\n" for item in native))
            partitions[(dataset, phase)] = (bundle, native)

    def native_preparation(tasks, held_out=(), *, bundle=None):
        calls.append({"source_ids": [item.id for item in tasks], "heldout_ids": [item.id for item in held_out]})
        return [native_row(item) for item in tasks]

    monkeypatch.setattr(benchmark_data, "prepare_training_rows", native_preparation)
    monkeypatch.setattr(config.TrainingConfig, "from_mapping", classmethod(lambda cls, value: None))

    def run(output, mode=None):
        argv = ["--source-root", str(source), "--nba-splits", str(tmp_path / "nba"),
                "--finre-splits", str(tmp_path / "finre"),
                "--nba-test-bundle", str(partitions[("nba", "test")][0]),
                "--finre-test-bundle", str(partitions[("finre", "test")][0]),
                "--output", str(output), "--save-root", str(tmp_path / "save"),
                "--server", "unused.invalid:1", "--run-id", "synthetic"]
        if mode is not None:
            argv += ["--training-unit", mode]
        prepare.main(argv)

    return run, partitions, calls


def test_prepare_modes_preserve_full_evaluation_and_private_alias_traceability(tmp_path, synthetic_prepare):
    run, partitions, calls = synthetic_prepare
    legacy, unique = tmp_path / "legacy", tmp_path / "unique"
    run(legacy)
    run(unique, "unique-public-input-v1")
    assert len(calls) == 4 and all(len(call["source_ids"]) == 5 for call in calls)

    def normalized(path, root):
        return path.read_text().replace(str(root), "PREPARED")

    for dataset in ("nba", "finre"):
        for suffix in ("-eval.json", "-guidance.txt", "-validation-public.jsonl",
                       "-validation-selection.json", "-test-public.jsonl", "-test-selection.json"):
            assert normalized(legacy / (dataset + suffix), legacy) == normalized(unique / (dataset + suffix), unique)
        for mode, directory, count in (("inventory-v1", legacy, 5), ("unique-public-input-v1", unique, 4)):
            recipe = json.loads((directory / "recipe.json").read_text())
            assert recipe["training_unit"] == mode and recipe["steps"] == 300
            data = recipe["datasets"][dataset]
            assert data["source_training_tasks"] == 5 and data["unique_public_inputs"] == 4
            assert data["training_tasks"] == count and data["planned_training_unit_epochs"] == 1200 / count
            private = directory / (dataset + "-training-units-private.json")
            assert private.stat().st_mode & 0o777 == 0o600
            assert data["private_training_unit_manifest_sha256"] == hashlib.sha256(private.read_bytes()).hexdigest()
            aliases = json.loads(private.read_text())
            assert set(aliases["source_training_ids"]) == {item.id for item in partitions[(dataset, "train")][1]}
            assert sum(len(group["source_ids"]) for group in aliases["groups"]) == 5
            cfg = json.loads((directory / (dataset + "-train.json")).read_text())
            assert cfg["samples_per_prompt"] == cfg["rollout_batch_size"] == 8
            assert cfg["question_sampling"] == "coverage-stratified-v2"
            assert cfg["advantage_protocol"] == "classification-components-v1"
            assert cfg["reward_function"].endswith(":classification_reward")
    legacy_rows = [json.loads(line) for line in (legacy / "mixed-train.jsonl").read_text().splitlines()]
    unique_rows = [json.loads(line) for line in (unique / "mixed-train.jsonl").read_text().splitlines()]
    assert len(legacy_rows) == 10 and len(unique_rows) == 8
    for dataset, offset in (("nba", 0), ("finre", 5)):
        assert [row["metadata"]["benchmark_task"]["id"] for row in legacy_rows[offset:offset + 5]] == [item.id for item in partitions[(dataset, "train")][1]]


def test_full_source_isolation_rejects_leak_in_alias_that_dedup_would_drop(tmp_path, synthetic_prepare):
    run, partitions, calls = synthetic_prepare
    bundle, training = partitions[("nba", "train")]
    leaky = replace(training[-1], group_id=partitions[("nba", "test")][1][0].group_id)
    (bundle / "public/tasks.jsonl").write_text("".join(json.dumps(item.to_dict()) + "\n" for item in [*training[:-1], leaky]))
    with pytest.raises(ValueError, match="base group leaks"):
        run(tmp_path / "rejected", "unique-public-input-v1")
    assert not calls, "native isolation must run before either row preparation or deduplication"
