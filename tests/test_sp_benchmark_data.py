"""Native CLAUSE data/reward contracts, with no model or network access."""

import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from dcc_harness.clause_metrics import protocol
from dcc_harness.data import InputFile, Task
from dcc_harness.datasets.clause import prompt_text
from slime_plugins.stackplanner.rewards import EpisodeOutcome


def api():
    return importlib.import_module("slime_plugins.stackplanner.benchmark_data")


@pytest.fixture(autouse=True)
def isolated_scorer_cache():
    api()._clause_training_context.cache_clear()
    yield
    api()._clause_training_context.cache_clear()


def task(**overrides):
    text = "Payment is due today.\r\nDelivery is due tomorrow."
    gold = [
        {
            "perturbation": [
                {
                    "changed_text": sentence,
                    "contradicted_text": None,
                    "contradiction_exists": "YES",
                    "explanation": "PRIVATE GOLD",
                }
                for sentence in ("Payment is due today.", "Delivery is due tomorrow.")
            ]
        }
    ]
    values = {
        "id": "PRIVATE-ID",
        "benchmark": "clause",
        "split": "train",
        "prompt": prompt_text("l1"),
        "files": (InputFile("document.txt", text),),
        "public_metadata": {"prompt_variant": "l1"},
        "group_id": "PRIVATE-GROUP",
        "gold": gold,
        "metadata": {
            "protocol": protocol()["protocol"],
            "source": "CUAD",
            "category": "ambiguity",
            "perturbations": 2,
            "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
        },
    }
    return Task(**(values | overrides))


def test_preparation_preserves_public_bytes_and_private_host_task():
    source = task()
    rows = api().prepare_training_rows([source])
    assert len(rows) == 1
    row = rows[0]
    assert row["label"] == json.dumps(source.gold, ensure_ascii=False, allow_nan=False)
    assert all(
        secret not in row["prompt"]
        for secret in ("PRIVATE GOLD", source.id, source.group_id)
    )
    assert "/mnt/user-data/uploads/document.txt" in row["prompt"]
    assert row["metadata"]["protocol"] == protocol()["protocol"]
    assert row["metadata"]["input_sha256"] == source.input_sha256()
    restored = api().task_from_sample(
        SimpleNamespace(metadata=json.loads(json.dumps(row["metadata"])))
    )
    assert restored == source
    assert (
        restored.files[0].text.encode()
        == b"Payment is due today.\r\nDelivery is due tomorrow."
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"split": "test"},
        {"split": "validation"},
        {"gold": None},
        {"group_id": None},
        {"prompt": "unpinned"},
        {"prompt": prompt_text("l2"), "public_metadata": {"prompt_variant": "l2"}},
        {"metadata": {"protocol": "wrong"}},
    ],
)
def test_invalid_training_records_are_rejected(changes):
    with pytest.raises(ValueError):
        api().prepare_training_rows([task(**changes)])


def test_duplicates_and_heldout_identity_group_or_document_are_rejected():
    with pytest.raises(ValueError):
        api().prepare_training_rows([task(), task()])
    for held in (
        task(split="test"),
        task(id="other", split="test"),
        task(id="other", group_id="other", split="test"),
    ):
        with pytest.raises(ValueError):
            api().prepare_training_rows([task()], held_out=[held])


def test_reconstruction_rejects_changed_document_and_prompt():
    for field in ("document", "prompt"):
        row = api().prepare_training_rows([task()])[0]
        row["metadata"]["benchmark_task"][field] = "tampered"
        with pytest.raises(ValueError):
            api().task_from_sample(SimpleNamespace(metadata=row["metadata"]))


def test_reconstruction_rejects_changed_private_gold():
    row = api().prepare_training_rows([task()])[0]
    row["metadata"]["benchmark_task"]["gold"][0]["perturbation"][0]["changed_text"] = (
        "OTHER GOLD"
    )
    with pytest.raises(ValueError, match="source_task_sha256"):
        api().task_from_sample(SimpleNamespace(metadata=row["metadata"]))


def test_contract_module_import_does_not_require_native_sp():
    code = """
import sys
class BlockNative:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'dcc_harness', 'deerflow'}:
            raise ImportError('native runtime intentionally unavailable')
sys.meta_path.insert(0, BlockNative())
from slime_plugins.stackplanner.benchmark_data import clause_reward, prepare_training_rows
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def lexical_resource(monkeypatch):
    # Pinned nltk/rouge-score resources are unavailable locally. Keep the native
    # plugin parsing, validation, alignment and score_task; replace TextMetrics only.
    import dcc_harness.clause_metrics as metrics

    class Calculator:
        def __init__(self, **kwargs):
            assert kwargs["without_bert"] is True
            self.provenance = {"bert": {"enabled": False}}
            self.truncated_groups = 0

        def sentence_tokenize(self, text):
            return [part.strip() + "." for part in text.split(".") if part.strip()]

        def score(self, gold, prediction):
            return {"rouge-l": 0.5}

    monkeypatch.setattr(metrics, "TextMetrics", Calculator)


@pytest.mark.parametrize(
    "texts, expected",
    [
        ([], 0),
        (["Unrelated sentence."], 0),
        (["Payment is due today."], 1 / 3),
        (["Payment is due today.", "Unrelated sentence."], 0.25),
        (["Payment is due today.", "Delivery is due tomorrow."], 0.5),
    ],
)
def test_custom_reward_uses_native_alignment_counts_times_group_rouge(
    lexical_resource, texts, expected
):
    answer = json.dumps([{"text": text, "explanation": ""} for text in texts])
    result = api().clause_reward(
        EpisodeOutcome("e", "", answer, verifier={"benchmark_task": task()}), {}
    )
    assert result.value == pytest.approx(expected)
    assert not result.infrastructure_failure


@pytest.mark.parametrize("absolute", [False, True])
def test_reward_resource_root_is_stable_when_worker_changes_directory(
    tmp_path, monkeypatch, lexical_resource, absolute
):
    import dcc_harness.clause_metrics as metrics
    from slime_plugins.stackplanner import config

    repository = tmp_path / "training"
    worker = tmp_path / "worker" / "slime"
    worker.mkdir(parents=True)
    monkeypatch.setattr(config, "_REPOSITORY_ROOT", repository)
    monkeypatch.chdir(worker)
    resource = (
        tmp_path / "absolute"
        if absolute
        else "StackPlanner2-DCCv2/.benchmark-data/clause/resources"
    )
    expected = (
        tmp_path / "absolute"
        if absolute
        else repository / "StackPlanner2-DCCv2/.benchmark-data/clause/resources"
    )
    original = metrics.TextMetrics

    def checked_calculator(**kwargs):
        assert kwargs["nltk_data"] == expected / "nltk_data"
        return original(**kwargs)

    monkeypatch.setattr(metrics, "TextMetrics", checked_calculator)
    result = api().clause_reward(
        EpisodeOutcome(
            "e",
            "",
            '[{"text":"Payment is due today.","explanation":""}]',
            verifier={"benchmark_task": task()},
        ),
        {"resource_root": str(resource)},
    )
    assert not result.infrastructure_failure, result.detail
    assert result.value == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "answer,status",
    [
        ("{}", "completed"),
        ("garbage", "completed"),
        ('[{"text":"Payment is due today."}]', "completed"),
        ("[]", "running"),
        ("[]", "failed"),
        ("", "completed"),
    ],
)
def test_bad_or_unfinished_policy_output_has_zero_reward(answer, status):
    result = api().clause_reward(
        EpisodeOutcome(
            "e", "", answer, status=status, verifier={"benchmark_task": task()}
        ),
        {},
    )
    assert result.value == 0 and not result.infrastructure_failure


def test_resource_failure_is_infrastructure_not_policy_failure(monkeypatch):
    import dcc_harness.clause_metrics as metrics

    def unavailable(**kwargs):
        raise FileNotFoundError("pinned metric resource absent")

    monkeypatch.setattr(metrics, "TextMetrics", unavailable)
    result = api().clause_reward(
        EpisodeOutcome(
            "e",
            "",
            '[{"text":"Payment is due today.","explanation":""}]',
            verifier={"benchmark_task": task()},
        ),
        {},
    )
    assert result.value == 0 and result.infrastructure_failure
    assert "pinned metric resource absent" in result.detail


def test_native_scoring_failure_is_infrastructure(lexical_resource, monkeypatch):
    import dcc_harness.clause_metrics as metrics

    def unavailable(*args):
        raise RuntimeError("metric calculation unavailable")

    monkeypatch.setattr(metrics.TextMetrics, "score", unavailable)
    result = api().clause_reward(
        EpisodeOutcome(
            "e",
            "",
            '[{"text":"Payment is due today.","explanation":""}]',
            verifier={"benchmark_task": task()},
        ),
        {},
    )
    assert result.value == 0 and result.infrastructure_failure
    assert "metric calculation unavailable" in result.detail


def test_cli_resolves_paths_records_hashes_and_refuses_existing_output(tmp_path):
    module = api()
    del module  # Feature must exist before exercising its command-line handoff.
    source = task().to_dict()
    document = tmp_path / "document.txt"
    document.write_bytes(source["files"][0]["text"].encode())
    source["files"] = [{"name": "document.txt", "path": "document.txt"}]
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps(source) + "\n", encoding="utf-8")
    output = tmp_path / "training.jsonl"
    script = (
        Path(__file__).resolve().parents[1] / "scripts/prepare_benchmark_training.py"
    )
    command = [
        sys.executable,
        str(script),
        "--tasks",
        str(manifest),
        "--output",
        str(output),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, env=os.environ.copy(), check=False
    )
    assert result.returncode == 0, result.stderr
    row = json.loads(output.read_text(encoding="utf-8"))
    assert (
        row["metadata"]["source_sha256"]
        == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    assert "path" not in row["metadata"]["benchmark_task"]["files"][0]
    original = output.read_bytes()
    assert subprocess.run(command, capture_output=True, check=False).returncode != 0
    assert output.read_bytes() == original


@pytest.fixture
def dcc_bundle(tmp_path, monkeypatch):
    """Real native bundles/split exporter; only the unavailable RAG service is fake."""
    from dcc_harness.data import load_tasks
    from dcc_harness.preprocessing.document_splits import (
        make_definition as document_split,
    )
    from dcc_harness.preprocessing.models import Asset, Sample
    from dcc_harness.preprocessing.pipeline import prepare, render
    from dcc_harness.preprocessing.ragflow import index_bundle
    from dcc_harness.preprocessing.splits import export_splits, make_definition

    native_tests = Path(__file__).resolve().parents[1] / "StackPlanner2-DCCv2/tests"
    monkeypatch.syspath_prepend(str(native_tests))
    from test_dcc_preprocessing import FakeRagflow

    def build(dataset):
        nba = dataset == "rulearena_nba"
        base = tmp_path / dataset
        base.mkdir()
        original = base / "original"
        gold = {
            "rulearena_nba": {
                "answer": True,
                "illegal_operation": "A",
                "problematic_team": "B",
                "relevant_rules": [],
            },
            "finauditing_finre": {"answer": "Reversal"},
            "finauditing_finsm": {"answer": "['A', 'B']"},
            "finauditing_finmr": {
                "answer": {"extracted_value": "1", "calculated_value": "1"}
            },
        }[dataset]
        samples = [
            Sample(
                f"PRIVATE-ID-{i}",
                dataset,
                "test",
                "Apply the rules and return the required answer.",
                (
                    Asset(
                        "evidence",
                        text=f"Team Situations:\nTeam {i}.\n\nPlayer Situations:\nPlayer {i}.\n\nOperations:\nOperation A.",
                    ),
                ),
                (Asset("rules", text="Public rules."),),
                gold=gold,
                metadata={"complexity": 0, "private": "PRIVATE-LABEL-METADATA"},
            )
            for i in range(10)
        ]
        cfg = {
            "document_mode": "inline" if nba else "ragflow",
            "ragflow": {
                "base_url": "https://rag.example",
                "poll_interval": 0,
                "parse_timeout": 3,
            },
        }
        prepare(cfg, original, samples=samples)
        if not nba:
            index_bundle(original, cfg["ragflow"], client=FakeRagflow())
        render(original, cfg)
        definition = (make_definition if nba else document_split)(original)
        split_root = base / "splits"
        export_splits(original, definition, split_root)
        bundle = split_root / "train"
        return (
            bundle,
            load_tasks(bundle / "public/tasks.jsonl"),
            load_tasks(split_root / "test/public/tasks.jsonl"),
        )

    return build


@pytest.mark.parametrize(
    "dataset",
    ["rulearena_nba", "finauditing_finre", "finauditing_finsm", "finauditing_finmr"],
)
def test_dcc_training_rows_bind_bundle_and_keep_private_labels_out_of_public_input(
    dcc_bundle, dataset
):
    bundle, tasks, held = dcc_bundle(dataset)
    row = api().prepare_training_rows(tasks, held_out=held, bundle=bundle)[0]
    assert (
        json.loads(row["label"])
        == json.loads((bundle / "private/gold.jsonl").read_text().splitlines()[0])[
            "gold"
        ]
    )
    assert row["prompt"] == tasks[0].prompt
    assert (
        "PRIVATE-ID" not in row["prompt"]
        and "PRIVATE-LABEL-METADATA" not in row["prompt"]
    )
    assert row["metadata"]["dcc_bundle"]["path"] == str(bundle.resolve())
    assert row["metadata"]["dataset_plugin"].startswith(
        "dcc_harness.preprocessing.native:"
    )
    restored = api().task_from_sample(SimpleNamespace(metadata=row["metadata"]))
    assert restored == tasks[0]


def test_dcc_warm_lookup_reuses_authenticated_split_until_inventory_changes(dcc_bundle, monkeypatch):
    from dcc_harness.preprocessing import releases

    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    original = releases.validate_ready_bundle
    checked = []

    def counted(path):
        checked.append(path)
        return original(path)

    monkeypatch.setattr(releases, "validate_ready_bundle", counted)
    rows = api().prepare_training_rows(tasks, bundle=bundle)
    for task, row in zip(tasks, rows, strict=True):
        assert api().task_from_sample(row) == task
    assert checked == [bundle, bundle.parent / "test"]

    # Both addition and replacement must invalidate the warm context.
    (bundle / "private" / "extra.txt").write_text("fixture")
    assert api().task_from_sample(rows[0]) == tasks[0]
    assert len(checked) == 4
    path = bundle.parent / "test/private/gold.jsonl"
    before = path.stat()
    modified = bytearray(path.read_bytes())
    modified[0] ^= 1
    path.write_bytes(modified)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError):
        api().task_from_sample(rows[0])


def test_dcc_training_rejects_heldout_relabelled_task_and_private_label_tampering(
    dcc_bundle,
):
    from dataclasses import replace

    bundle, tasks, held = dcc_bundle("rulearena_nba")
    with pytest.raises(ValueError):
        api().prepare_training_rows([replace(held[0], split="train")], bundle=bundle)
    row = api().prepare_training_rows(tasks, bundle=bundle)[0]
    row["metadata"]["dataset_plugin"] = "untrusted:factory"
    with pytest.raises(ValueError):
        api().task_from_sample(SimpleNamespace(metadata=row["metadata"]))
    row = api().prepare_training_rows(tasks, bundle=bundle)[0]
    labels = bundle / "private/gold.jsonl"
    contents = [
        json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines()
    ]
    contents[0]["gold"]["answer"] = False
    labels.write_text(
        "".join(json.dumps(value) + "\n" for value in contents), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        api().task_from_sample(SimpleNamespace(metadata=row["metadata"]))


def test_private_gold_edit_with_same_size_and_mtime_invalidates_context(dcc_bundle):
    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    row = api().prepare_training_rows(tasks, bundle=bundle)[0]
    path = bundle / "private/gold.jsonl"
    previous = path.stat()
    original = path.read_bytes()
    changed = original.replace(b'"answer": true', b'"answer": null', 1)
    assert changed != original and len(changed) == len(original)
    path.write_bytes(changed)
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    with pytest.raises(ValueError):
        api().task_from_sample(SimpleNamespace(metadata=row["metadata"]))


def native_trainer(monkeypatch):
    location = Path(__file__).resolve().parents[1] / "experiments/dcc_20261104"
    monkeypatch.syspath_prepend(str(location))
    return importlib.import_module("train_lora")


def native_data_config(tmp_path, bundle, rows):
    from slime_plugins.stackplanner.config import Experiment, TrainingConfig

    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return TrainingConfig(
        experiment=Experiment.BENCHMARK,
        run_id="data-preflight-test",
        custom_generate_function="slime_plugins.stackplanner.benchmark_training:generate",
        data_path=str(data),
        output_root=str(tmp_path / "output"),
        samples_per_prompt=8,
        rollout_batch_size=8,
        kl_coefficient=0.0,
        reward_config={"bundle": str(bundle)},
    ).as_dict()


def test_native_data_failure_is_detected_before_allocating_gpus(
    dcc_bundle, tmp_path, monkeypatch
):
    import torch

    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    rows = api().prepare_training_rows(tasks, bundle=bundle)
    cfg = native_data_config(tmp_path, bundle, rows)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    (bundle.parent / "split-definition.json").unlink()
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        lambda *_: pytest.fail("GPU touched before native data validation"),
    )
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(
        sys, "argv", ["train_lora.py", "--config", str(path), "--server", "unused:1"]
    )
    with pytest.raises(FileNotFoundError, match="split-definition"):
        native_trainer(monkeypatch).main()
    assert not Path(cfg["output_root"]).exists()


def test_native_data_only_checks_actual_bundles_without_cuda_or_output(
    dcc_bundle, tmp_path, monkeypatch, capsys
):
    import torch

    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    rows = api().prepare_training_rows(tasks, bundle=bundle)
    cfg = native_data_config(tmp_path, bundle, rows)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        lambda *_: pytest.fail("data-only check allocated CUDA"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_lora.py",
            "--config",
            str(path),
            "--server",
            "unused:1",
            "--validate-data-only",
        ],
    )
    native_trainer(monkeypatch).main()
    result = json.loads(capsys.readouterr().out)
    assert result["native_data"]["verified_rows"] == len(rows)
    assert result["native_data"]["datasets"] == {"rulearena_nba": len(rows)}
    assert not Path(cfg["output_root"]).exists()
    assert "PRIVATE-ID" not in json.dumps(result) and "PRIVATE-LABEL" not in json.dumps(
        result
    )


def test_native_preflight_authenticates_bundle_once_for_all_rows(
    dcc_bundle, tmp_path, monkeypatch
):
    from dcc_harness.preprocessing import releases

    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    rows = api().prepare_training_rows(tasks, bundle=bundle)
    cfg = native_data_config(tmp_path, bundle, rows)
    original, calls = releases.verified_samples, []

    def counted(path):
        calls.append(path)
        return original(path)

    api()._load_dcc_training_context.cache_clear()
    monkeypatch.setattr(releases, "verified_samples", counted)
    assert native_trainer(monkeypatch).validate_dcc_training_data(cfg) == {
        "verified_rows": len(rows),
        "datasets": {"rulearena_nba": len(rows)},
    }
    assert calls == [bundle, bundle.parent / "test"]


@pytest.mark.parametrize(
    "field",
    [
        "input_sha256",
        "source_task_sha256",
        "protocol",
        "reward_protocol",
        "dataset_plugin",
    ],
)
def test_batch_preflight_keeps_private_task_metadata_binding(
    dcc_bundle, tmp_path, monkeypatch, field
):
    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    rows = api().prepare_training_rows(tasks, bundle=bundle)
    rows[-1]["metadata"][field] = "detached"
    with pytest.raises(ValueError):
        native_trainer(monkeypatch).validate_dcc_training_data(
            native_data_config(tmp_path, bundle, rows)
        )


@pytest.mark.parametrize("field", ["prompt", "label", "label_type", "reward_bundle"])
def test_native_preflight_rejects_detached_public_prompt_label_or_reward_bundle(
    dcc_bundle, tmp_path, monkeypatch, field
):
    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    rows = api().prepare_training_rows(tasks, bundle=bundle)
    if field == "prompt":
        rows[0][field] += "unbound addition"
    elif field == "label":
        rows[0][field] = json.dumps({"answer": False})
    elif field == "label_type":
        value = json.loads(rows[0]["label"])
        value["answer"] = 1
        rows[0]["label"] = json.dumps(value)
    cfg = native_data_config(tmp_path, bundle, rows)
    if field == "reward_bundle":
        cfg["reward_config"]["bundle"] = str(bundle.parent / "test")
    with pytest.raises(ValueError, match="native training"):
        native_trainer(monkeypatch).validate_dcc_training_data(cfg)


@pytest.mark.parametrize(
    "dataset,answer,value",
    [
        (
            "rulearena_nba",
            "Answer: True. Illegal Operation: A. Problematic Team: B.",
            1,
        ),
        ("rulearena_nba", "Answer: False.", 0),
        ("finauditing_finre", "Reversal", 1),
        ("finauditing_finre", "not a valid class", 0),
        ("finauditing_finsm", '["A"]', 2 / 3),
        ("finauditing_finsm", "[]", 0),
    ],
)
def test_dcc_rewards_reuse_native_parsers_and_unrounded_scalar_metrics(
    dcc_bundle, dataset, answer, value
):
    bundle, tasks, _ = dcc_bundle(dataset)
    result = api().dcc_reward(
        EpisodeOutcome("e", "", answer, verifier={"benchmark_task": tasks[0]}),
        {"bundle": str(bundle)},
    )
    assert not result.infrastructure_failure, result.detail
    assert result.value == pytest.approx(value)
    assert "training" in result.detail


def test_dcc_reward_rejects_wrong_bundle_and_missing_judge(dcc_bundle):
    bundle, tasks, _ = dcc_bundle("finauditing_finmr")
    result = api().dcc_reward(
        EpisodeOutcome("e", "", "{}", verifier={"benchmark_task": tasks[0]}),
        {"bundle": str(bundle)},
    )
    assert result.infrastructure_failure
    other, _, _ = dcc_bundle("rulearena_nba")
    result = api().dcc_reward(
        EpisodeOutcome("e", "", "Answer: False", verifier={"benchmark_task": tasks[0]}),
        {"bundle": str(other)},
    )
    assert result.infrastructure_failure


@pytest.mark.parametrize(
    "dataset,answer",
    [
        ("rulearena_nba", "Answer: False"),
        ("finauditing_finre", "Reversal"),
    ],
)
def test_classification_rewards_supply_completion_gate_diagnostics(
    dcc_bundle, dataset, answer
):
    bundle, tasks, _ = dcc_bundle(dataset)
    result = api().dcc_reward(
        EpisodeOutcome("e", "", answer, verifier={"benchmark_task": tasks[0]}),
        {"bundle": str(bundle)},
    )
    assert not result.infrastructure_failure
    assert result.components["empty_prediction"] == 0
    assert result.components["policy_completed"] == 1


@pytest.mark.parametrize(
    "response,value,infra",
    [
        ("A", 1, False),
        ("S", 0, False),
        ("E", 0, False),
        ("C", 0, False),
        ("invalid judge output", 0, True),
    ],
)
def test_finmr_training_uses_official_judge_and_classifies_invalid_judge_as_infrastructure(
    dcc_bundle, monkeypatch, response, value, infra
):
    import types

    from dcc_harness.evaluation.dcc_official import finmr

    bundle, tasks, _ = dcc_bundle("finauditing_finmr")
    calls = []
    module = types.ModuleType("training_test_judge")

    def factory(config):
        def call(request):
            calls.append(request)
            return response

        return call

    module.factory = factory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    options = {
        "bundle": str(bundle),
        "datasets": {
            "finauditing_finmr": {
                "judge": {
                    "use": "training_test_judge:factory",
                    "model": "Qwen3-8B",
                    "api": "chat",
                }
            }
        },
    }
    answer = '{"extracted_value":"1","calculated_value":"1"}'
    result = api().dcc_reward(
        EpisodeOutcome("e", "", answer, verifier={"benchmark_task": tasks[0]}), options
    )
    assert result.infrastructure_failure is infra
    assert result.value == value
    assert calls[0]["payload"]["messages"][1]["content"] == finmr.get_prompt(
        {"extracted_value": "1", "calculated_value": "1"}, answer
    )


def test_dcc_plugin_selection_and_episode_environment_restore(dcc_bundle, monkeypatch):
    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    row = api().prepare_training_rows(tasks, bundle=bundle)[0]
    monkeypatch.setenv("DCC_BUNDLE", "original-bundle")
    plugin = api().training_plugin(tasks[0])
    assert plugin.name == "dcc_inline" and not plugin.tools
    with (
        pytest.raises(RuntimeError, match="cancelled"),
        api().training_bundle_scope(tasks[0], row["metadata"], {"bundle": str(bundle)}),
    ):
        assert os.environ["DCC_BUNDLE"] == str(bundle.resolve())
        raise RuntimeError("cancelled")
    assert os.environ["DCC_BUNDLE"] == "original-bundle"
    fin, fin_tasks, _ = dcc_bundle("finauditing_finre")
    plugin = api().training_plugin(fin_tasks[0])
    assert {tool.name for tool in plugin.tools} == {"ragflow_retrieve"}
    with (
        pytest.raises(ValueError),
        api().training_bundle_scope(tasks[0], row["metadata"], {"bundle": str(fin)}),
    ):
        pytest.fail("wrong reward bundle must be rejected before graph execution")


def test_dcc_preparation_cli_joins_labels_from_explicit_train_bundle(
    dcc_bundle, tmp_path
):
    bundle, _, _ = dcc_bundle("rulearena_nba")
    output = tmp_path / "nba_train.jsonl"
    script = (
        Path(__file__).resolve().parents[1] / "scripts/prepare_benchmark_training.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--tasks",
            str(bundle / "public/tasks.jsonl"),
            "--bundle",
            str(bundle),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert len(output.read_text(encoding="utf-8").splitlines()) == 8


def test_file_transport_uses_native_plugin_labels_and_unchanged_official_reward(
    dcc_bundle, tmp_path
):
    import shutil

    from dcc_harness.data import load_tasks
    from dcc_harness.preprocessing.file_search import export_file_bundle
    from slime_plugins.stackplanner.classification_rewards import classification_reward

    source, _, _ = dcc_bundle("finauditing_finre")
    root = tmp_path / "files"
    for split in ("train", "test"):
        export_file_bundle(
            source.parent / split, root / split, {"document_mode": "files"}
        )
    shutil.copyfile(
        source.parent / "split-definition.json", root / "split-definition.json"
    )
    tasks = load_tasks(root / "train/public/tasks.jsonl")
    row = api().prepare_training_rows(tasks, bundle=root / "train")[0]
    assert api().training_plugin(tasks[0]).name == "dcc_files"
    assert "PRIVATE-LABEL-METADATA" not in row["prompt"]
    outcome = EpisodeOutcome("e", "", "Reversal", verifier={"benchmark_task": tasks[0]})
    options = {"bundle": str(root / "train")}
    native = api().dcc_reward(outcome, options)
    shaped = classification_reward(outcome, options)
    assert not native.infrastructure_failure and not shaped.infrastructure_failure
    assert native.value == shaped.value == shaped.components["accuracy"] == 1
    assert api().task_from_sample(SimpleNamespace(metadata=row["metadata"])) == tasks[0]


def test_unchanged_bundle_is_not_fully_revalidated_for_each_rollout(
    dcc_bundle, monkeypatch
):
    from dcc_harness.preprocessing import releases

    bundle, tasks, _ = dcc_bundle("rulearena_nba")
    original = releases.validate_ready_bundle
    calls = []

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(releases, "validate_ready_bundle", counted)
    row = api().prepare_training_rows(tasks, bundle=bundle)[0]
    first = len(calls)
    assert first >= 2
    api().task_from_sample(SimpleNamespace(metadata=row["metadata"]))
    assert len(calls) == first


@pytest.mark.parametrize("finish", ["stop", "length", "content_filter"])
def test_qwen_training_judge_disables_thinking_without_changing_official_prompt(
    monkeypatch, finish
):
    import openai

    calls = []

    class Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="A"), finish_reason=finish
                    )
                ]
            )

    monkeypatch.setattr(openai, "OpenAI", Client)
    callback = api().make_qwen_judge(
        {
            "model": "Qwen3-8B",
            "base_url": "http://127.0.0.1:18003/v1",
            "api_key_env": None,
        }
    )
    request = {
        "api": "chat",
        "payload": {
            "model": "Qwen3-8B",
            "messages": [{"role": "user", "content": "PINNED OFFICIAL PROMPT"}],
            "max_tokens": 128,
        },
    }
    if finish == "stop":
        assert callback(request) == "A"
    else:
        with pytest.raises(RuntimeError):
            callback(request)
    assert calls[0]["messages"] == request["payload"]["messages"]
    assert calls[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
