"""Offline native WideSearch curriculum and reward contracts."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from dcc_harness.web_curriculum import PUBLIC_TABLES, REGISTRIES, public_table_tasks, registry_tasks
from slime_plugins.stackplanner.benchmark_data import (
    dcc_reward,
    prepare_training_rows,
    task_from_sample,
    training_bundle_scope,
)
from slime_plugins.stackplanner.rewards import EpisodeOutcome


@pytest.fixture
def task(tmp_path):
    source = next(item for item in REGISTRIES if item.key == "http_status")
    text = "Value,Description\n100,HiddenAlpha\n101,HiddenBeta\n"
    (tmp_path / "sources").mkdir()
    (tmp_path / "sources" / "http_status.csv").write_text(text, encoding="utf-8")
    return registry_tasks(source, text)[0]


def test_independent_curriculum_round_trip(task, tmp_path):
    source = next(item for item in PUBLIC_TABLES if item.key == "china-prefectures")
    text = json.dumps([{"name": name, "code": code, "provinceCode": "13"}
                       for name, code in [("HiddenOne", "1301"), ("HiddenTwo", "1302")]])
    (tmp_path / "sources" / "china-prefectures.json").write_text(text, encoding="utf-8")
    table = public_table_tasks(source, text)[0]
    test = replace(task, id="official", prompt="Held out", split="test", metadata={})
    rows = prepare_training_rows([task, table], held_out=[test], bundle=tmp_path)
    for expected, row in zip([task, table], json.loads(json.dumps(rows)), strict=True):
        assert expected.prompt in row["prompt"]
        assert all(value not in row["prompt"] for value in ("Hidden", expected.id, expected.metadata["teacher_query"]))
        assert json.loads(row["label"]) == expected.gold
        assert task_from_sample(SimpleNamespace(**row)) == expected
        with pytest.raises(ValueError), training_bundle_scope(expected, row["metadata"], {"bundle": tmp_path / "other"}):
            pass


def test_only_canonical_native_train_is_accepted(task, tmp_path):
    validation = next(item for item in REGISTRIES if item.key == "icmp_types")
    held = registry_tasks(validation, "Type,Name\n1,A\n2,B\n")[0]
    for invalid in (
        replace(task, split="test"),
        replace(task, metadata={"source": "official"}),
        replace(held, split="train"),
        replace(task, metadata={**task.metadata, "registry": "../untrusted"}),
        replace(task, prompt="changed"),
        replace(task, public_metadata={"answer_columns": ["other"]}),
        replace(task, gold=task.gold[:1]),
        replace(task, metadata={**task.metadata, "evaluation": {}}),
    ):
        with pytest.raises(ValueError):
            prepare_training_rows([invalid], bundle=tmp_path)
    with pytest.raises(ValueError):
        prepare_training_rows([task, task], bundle=tmp_path)
    for overlap in (task, replace(held, prompt=task.prompt), replace(task, id="other", prompt="other", split="validation")):
        with pytest.raises(ValueError):
            prepare_training_rows([task], held_out=[overlap], bundle=tmp_path)


def test_sample_identity_and_source_rechecked(task, tmp_path):
    row = prepare_training_rows([task], bundle=tmp_path)[0]
    with pytest.raises(ValueError):
        task_from_sample({**row, "label": "[]"})
    for field in ("protocol", "reward_protocol", "dataset_plugin", "source_task_sha256"):
        with pytest.raises(ValueError):
            task_from_sample({**row, "metadata": {**row["metadata"], field: "wrong"}})
    # Same tasks, different source bytes. This must invalidate the cached identity.
    with (tmp_path / "sources" / "http_status.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError):
        task_from_sample(row)


def test_proxy_reward_distinguishes_partial_answers_from_failures(task, tmp_path):
    def score(answer, *, status="completed", target=task):
        outcome = EpisodeOutcome("episode", "", answer, status=status, verifier={"benchmark_task": target.to_dict()})
        return dcc_reward(outcome, {"bundle": tmp_path})

    exact = score(json.dumps(task.gold))
    assert exact.value == exact.components["score"] == 1.0
    assert json.loads(exact.detail)["evaluation_protocol"] == "literal_text_proxy"
    partial = score(json.dumps([task.gold[0], {**task.gold[1], "name": "wrong"}]))
    assert partial.value == partial.components["f1_by_item"] == 0.75
    assert partial.components["f1_by_row"] == 0.5 and partial.components["score"] == 0.0
    for result in (score("no table"), score("[]"), score(json.dumps(task.gold), status="unfinished")):
        assert result.value == 0 and not result.infrastructure_failure
    assert score("[]", status="infrastructure_error").infrastructure_failure
    assert score("[]", target=replace(task, split="test")).infrastructure_failure


def test_registry_literals_do_not_become_missing_values(tmp_path):
    from dcc_harness.widesearch_metrics import evaluate_widesearch

    source = next(item for item in REGISTRIES if item.key == "http_status")
    text = "Value,Description\n100,NULL\n101,001\n"
    (tmp_path / "sources").mkdir()
    (tmp_path / "sources" / "http_status.csv").write_text(text, encoding="utf-8")
    task = registry_tasks(source, text)[0]
    for answer in (json.dumps(task.gold), "| number | name |\n|---|---|\n|100|NULL|\n|101|001|"):
        outcome = EpisodeOutcome("example", "", answer, status="completed", verifier={"benchmark_task": task})
        result = dcc_reward(outcome, {"bundle": tmp_path})
        assert result.value == 1.0
        reference = evaluate_widesearch(answer, task.gold, task.metadata["evaluation"])
        assert reference["evaluation_protocol"] == "strict_exact_proxy" and reference["f1_by_item"] < 1
    with pytest.raises(ValueError, match="proxy"):
        evaluate_widesearch([], [], {}, judge=lambda x: x, literal_cells=True)


@pytest.mark.parametrize("missing", ["dateparser", "pycountry", "pandas", None])
def test_widesearch_preflight_imports_only_for_selected_live_rows(tmp_path, monkeypatch, missing):
    from slime_plugins.stackplanner import cli

    path = tmp_path / "train.jsonl"
    rows = [{"prompt": "widesearch", "label": "", "metadata": {"dataset_plugin": plugin}}
            for plugin in ("dcc", "widesearch")]
    path.write_text("\n\n".join(map(json.dumps, rows)), encoding="utf-8")
    cfg = cli.TrainingConfig(experiment=cli.Experiment.BENCHMARK, data_path=str(path))
    checked = []

    def load(module):
        checked.append(module)
        if module == missing:
            raise ImportError("not installed")

    monkeypatch.setattr(cli.importlib, "import_module", load)
    assert cli._data_check(replace(cfg, data_limit=1)).ok
    assert cli._data_check(replace(cfg, train_only=True)).ok
    assert cli._data_check(replace(cfg, experiment=cli.Experiment.CENTRAL_BASELINE)).ok
    assert not checked
    result = cli._data_check(cfg)
    assert result.ok is (missing is None)
    if missing:
        assert "WideSearch" in result.name and missing in result.detail and "requirements.txt" in result.detail
    else:
        assert set(checked) == {"pandas", "dateparser", "pycountry"}
