"""Selection must protect denominators, both tasks, immutable weights and test isolation."""

import copy
import json
from pathlib import Path

import pytest
from dcc_harness.data import InputFile, Task

from experiments.dcc_nba_finre_20261129 import selection as api

COUNTS = {"nba": 4, "finre": 4}
REVISION = "a" * 40


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values),
        encoding="utf-8",
    )


def checkpoint(root, step=10, content="policy"):
    root.mkdir(parents=True)
    (root / "adapter_model.safetensors").write_bytes(content.encode())
    write(root / "adapter_config.json", {"r": 16, "lora_alpha": 32})
    write(root / "recovery.json", {"step": step})
    return root


def task(name, phase, index, *, public_index=None):
    public_index = index if public_index is None else public_index
    doc = f"{name}-{phase}-document-{public_index}"
    context = json.dumps({"documents": [{"sha256": doc}]})
    return Task(
        id=f"{name}-{phase}-{index}",
        benchmark="dcc_inline" if name == "nba" else "dcc_files",
        split="train" if phase == "train" else "test",
        prompt=f"Audit {name}/{phase}/{public_index}",
        group_id=f"{name}-{phase}-group-{index}",
        metadata={
            "dcc": {
                "dataset": "rulearena_nba" if name == "nba" else "finauditing_finre"
            }
        },
        files=(InputFile("dcc-context.json", context),),
    )


def training(path):
    write_rows(
        path,
        [
            {"metadata": {"benchmark_task": task(name, "train", 0).to_dict()}}
            for name in api.NAMES
        ],
    )
    return path


def protocol():
    return {
        "protocol": "sp-native-benchmarks-v3",
        "phase": "inference",
        "delivery_contract": "native-finish-or-text-v1",
        "mode": "central-only",
        "context_tokens": 73728,
        "max_response_tokens": 8192,
        "frozen_model": "Qwen3-30B-A3B",
        "harness_revision": REVISION,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": None,
        "min_p": None,
        "seed": 20261129,
        "enable_thinking": True,
        "frozen_enable_thinking": True,
        "max_iterations": 48,
        "subagent_max_turns": 32,
        "subagent_timeout_seconds": 600,
        "max_parallel_delegates": 2,
        "native_app_config_sha256": "b" * 64,
        "episode_timeout_seconds": 1200,
        "episode_deadline_policy": "keep-zero-without-resampling-v1",
        "infrastructure_retries": 2,
        "recovery_limits": {"report_recovery_max_attempts": 6},
        "prefetch_public_sources": True,
        "execution_guidance_sha256": "c" * 64,
        "guidance_delivery": "latest-user-inline-v1",
        "selection_mode": "full-test",
    }


def suite(
    root,
    *,
    phase="validation",
    correct=None,
    adapter=None,
    failures=None,
    duplicate_inputs=False,
    new_config_hash=False,
    settings=None,
    revision=REVISION,
):
    correct = correct or {name: [1, 0, 1, 0] for name in api.NAMES}
    failures = failures or {}
    recipe = {"evaluation": {}}
    summary = {
        "provenance": {
            "recipe": str(root / "recipe.json"),
            "phase": phase,
            "adapter": str(adapter) if adapter else None,
            "shards": {},
        }
    }
    for name in api.NAMES:
        tasks = [
            task(
                name,
                phase,
                index,
                public_index=0 if duplicate_inputs and index == 1 else None,
            )
            for index in range(4)
        ]
        source = root / (name + "-public.jsonl")
        write_rows(source, [t.to_dict() for t in tasks])
        select = root / (name + "-selection.json")
        write(
            select,
            {
                "training_use": False,
                "phase": phase,
                "selection_mode": "full-test",
                "source": str(source),
                "source_sha256": api.sha256(source),
                "ids": [t.id for t in tasks],
            },
        )
        recipe["evaluation"][name] = {phase: {"selection": str(select), "count": 4}}
        pred_all, score_all, parts = {}, {}, []
        for shard_index in range(2):
            shard = root / name / ("shard-" + str(shard_index))
            parts.append(str(shard))
            selected = tasks[shard_index::2]
            identities = [
                {
                    "task_id": t.id,
                    "benchmark": t.benchmark,
                    "split": t.split,
                    "input_sha256": t.input_sha256(),
                }
                for t in selected
            ]
            manifest = {
                **protocol(),
                **(settings or {}),
                "harness_revision": revision,
                "task_inputs": identities,
                "central_adapter": str(adapter) if adapter else None,
                "central_adapter_sha256": api.sha256(
                    adapter / "adapter_model.safetensors"
                )
                if adapter
                else None,
                "selected_count": len(selected),
                "full_selection_count": 4,
                "shard_count": 2,
                "shard_index": shard_index,
            }
            if new_config_hash:
                manifest["central_adapter_config_sha256"] = (
                    api.sha256(adapter / "adapter_config.json") if adapter else None
                )
            write(shard / "inference/manifest.json", manifest)
            write(
                shard / "protocol-provenance.json",
                {
                    "root_revision": revision,
                    "version": "nba-finre-full-v1",
                    "dataset": name,
                    "arm": "rl" if adapter else "raw",
                    "training_performed": False,
                    "adapter_updates": str(adapter) if adapter else 0,
                    "shard_count": 2,
                    "shard_index": shard_index,
                    "full_selection_count": 4,
                },
            )
            predictions, scores, preflight = [], [], []
            for identity in identities:
                index = int(identity["task_id"].rsplit("-", 1)[1])
                failed = index in failures.get(name, set())
                pred = {
                    **identity,
                    "protocol": manifest["protocol"],
                    "status": "recovery_exhausted" if failed else "completed",
                    "delivery": "" if failed else "label\u2028working text",
                }
                score = {k: identity[k] for k in ("task_id", "benchmark", "split")}
                score["status"] = "inference_failed" if failed else "scored"
                if failed:
                    preflight.append({**score, "inference_status": pred["status"]})
                else:
                    score["metrics"] = {
                        "accuracy": correct[name][index],
                        "dataset": "rulearena_nba"
                        if name == "nba"
                        else "finauditing_finre",
                        "evaluation_version": "native-" + name + "-v1",
                    }
                predictions.append(pred)
                scores.append(score)
                pred_all[pred["task_id"]], score_all[score["task_id"]] = pred, score
            write_rows(shard / "inference/predictions.jsonl", predictions)
            write_rows(shard / "scores.jsonl", scores)
            dataset = "rulearena_nba" if name == "nba" else "finauditing_finre"
            write(
                shard / "report.json",
                {
                    "status": "evaluation_failed" if preflight else "completed",
                    "preflight_failures": preflight,
                    "evaluation_provenance": {
                        selected[0].benchmark: {
                            "bundle": name + "-" + phase,
                            "public_sha256": name + phase + "public",
                            "gold_sha256": name + phase + "labels",
                            "evaluators": {
                                dataset: {
                                    "version": "native-" + name + "-v1",
                                    "source_sha256": "d" * 64,
                                }
                            },
                            "official_sources": {"pinned": "e" * 64},
                        }
                    },
                },
            )
            (shard / "EVALUATION_COMPLETE").touch()
        summary[name] = api._summarize(pred_all, score_all)[0]
        summary["provenance"]["shards"][name] = parts
    write(root / "recipe.json", recipe)
    write(root / "summary.json", summary)
    (root / "EVALUATIONS_COMPLETE").touch()
    return root / "summary.json"


@pytest.fixture
def experiment(tmp_path):
    train = training(tmp_path / "train.jsonl")
    baseline1 = suite(
        tmp_path / "raw1", correct={"nba": [1, 0, 0, 0], "finre": [1, 0, 0, 0]}
    )
    baseline2 = suite(
        tmp_path / "raw2", correct={"nba": [1, 0, 0, 0], "finre": [1, 1, 0, 0]}
    )
    adapter = checkpoint(tmp_path / "checkpoint", step=10)
    candidate = suite(
        tmp_path / "candidate",
        adapter=adapter,
        correct={"nba": [1, 1, 0, 0], "finre": [1, 1, 1, 0]},
        new_config_hash=True,
    )
    config = {
        "baselines": [str(baseline1), str(baseline2)],
        "training_source": str(train),
        "candidates": [{"step": 10, "summary": str(candidate), "trial": "any-run-id"}],
    }
    return config, adapter, candidate


def test_native_policy_failures_and_duplicate_input_hashes_keep_all_tasks(tmp_path):
    path = suite(tmp_path / "case", failures={"finre": {3}}, duplicate_inputs=True)
    loaded = api.load_evaluation(path, "validation", expected_counts=COUNTS)
    assert loaded["datasets"]["finre"]["accuracy"] == 0.5
    assert loaded["datasets"]["finre"]["scored"] == 3
    assert (
        loaded["datasets"]["finre"]["prediction_status_counts"]["recovery_exhausted"]
        == 1
    )
    assert len(loaded["identities"]["finre"]) == 4
    assert len({v["input_sha256"] for v in loaded["identities"]["finre"].values()}) == 3
    assert set(loaded["config_attestation"]) == {"historical_not_attested"}


def test_exact_counts_phase_and_native_score_failures_are_enforced(tmp_path):
    path = suite(tmp_path / "case")
    with pytest.raises(ValueError, match="phase/count"):
        api.load_evaluation(path, "validation")
    with pytest.raises(ValueError, match="completed test"):
        api.load_evaluation(path, "test", expected_counts=COUNTS)
    scores = path.parent / "nba/shard-0/scores.jsonl"
    changed = api.rows(scores)
    changed[0]["status"] = "evaluation_error"
    write_rows(scores, changed)
    with pytest.raises(ValueError, match="evaluation error"):
        api.load_evaluation(path, "validation", expected_counts=COUNTS)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "public_sha", "budget"])
def test_missing_duplicate_or_changed_native_artifacts_are_rejected(tmp_path, mutation):
    path = suite(tmp_path / "case")
    shard = path.parent / "nba/shard-0"
    if mutation == "budget":
        target = shard / "inference/manifest.json"
        value = api.read(target)
        value["max_response_tokens"] = 4096
        write(target, value)
    else:
        target = shard / "inference/predictions.jsonl"
        value = api.rows(target)
        if mutation == "missing":
            value.pop()
        elif mutation == "duplicate":
            value.append(value[0])
        else:
            value[0]["input_sha256"] = "bad"
        write_rows(target, value)
    with pytest.raises(ValueError):
        api.load_evaluation(path, "validation", expected_counts=COUNTS)


def test_selection_protects_weakest_task_and_shows_all_raw_repeats(
    tmp_path, experiment
):
    config, _, _ = experiment
    other = checkpoint(
        tmp_path / "regressed-adapter", step=20, content="different-policy"
    )
    regressed = suite(
        tmp_path / "regressed",
        adapter=other,
        correct={"nba": [0, 0, 0, 0], "finre": [1, 1, 1, 1]},
    )
    config["candidates"].append({"step": 20, "summary": str(regressed)})
    result = api.freeze_selection(config, tmp_path / "frozen", expected_counts=COUNTS)
    assert result["chosen"]["step"] == 10
    assert result["raw_accuracy_range"]["finre"] == {
        "mean": 0.375,
        "minimum": 0.25,
        "maximum": 0.5,
    }
    assert result["candidates"][1]["regressed_datasets"] == ["nba"]
    assert len(result["raw_repeats"]) == 2
    assert result["chosen"]["gain_vs_strongest_raw"]["finre"] == 0.25
    assert result["chosen"]["adapter_config_attestation"] == ["attested"]


@pytest.mark.parametrize("leak", ["task", "group", "document"])
def test_training_validation_separation_is_checked_from_native_public_evidence(
    tmp_path, experiment, leak
):
    config, _, path = experiment
    held = api.rows(path.parent / "nba-public.jsonl")[0]
    data = api.rows(config["training_source"])
    native = data[0]["metadata"]["benchmark_task"]
    if leak == "task":
        native["id"] = held["id"]
    elif leak == "group":
        native["group_id"] = held["group_id"]
    else:
        native["files"] = held["files"]
    write_rows(Path(config["training_source"]), data)
    with pytest.raises(ValueError, match="validation-disjoint"):
        api.freeze_selection(config, tmp_path / "frozen", expected_counts=COUNTS)


def test_selection_and_adapter_cannot_change_after_freezing(tmp_path, experiment):
    config, _, _ = experiment
    target = tmp_path / "frozen"
    original = api.freeze_selection(config, target, expected_counts=COUNTS)
    assert api.freeze_selection(config, target, expected_counts=COUNTS) == original
    changed = copy.deepcopy(config)
    changed["candidates"][0]["trial"] = "renamed-after-test"
    with pytest.raises(ValueError, match="already frozen"):
        api.freeze_selection(changed, target, expected_counts=COUNTS)
    (target / "selected-adapter/adapter_config.json").write_text('{"r": 32}')
    with pytest.raises(ValueError, match="changed"):
        api.verify_frozen(target)


def test_new_adapter_config_attestation_rejects_later_edits(tmp_path, experiment):
    _, adapter, candidate = experiment
    write(adapter / "adapter_config.json", {"r": 32})
    with pytest.raises(ValueError, match="configuration changed"):
        api.load_evaluation(candidate, "validation", expected_counts=COUNTS)


def frozen_tests(tmp_path, config, *, failures=None):
    target = tmp_path / "frozen"
    api.freeze_selection(config, target, expected_counts=COUNTS)
    raw_root, rl_root = tmp_path / "raw-test", tmp_path / "rl-test"
    api.prepare_test(target, raw_root, "raw")
    api.prepare_test(target, rl_root, "rl")
    raw = suite(
        raw_root, phase="test", correct={name: [1, 0, 0, 0] for name in api.NAMES}
    )
    rl = suite(
        rl_root,
        phase="test",
        adapter=target / "selected-adapter",
        correct={name: [1, 1, 0, 0] for name in api.NAMES},
        failures=failures,
        new_config_hash=True,
    )
    return target, raw, rl


def test_full_paired_test_keeps_failures_zero_and_reports_discordance(
    tmp_path, experiment
):
    config, _, _ = experiment
    target, raw, rl = frozen_tests(tmp_path, config, failures={"finre": {3}})
    result = api.aggregate_tests(target, raw, rl, expected_counts=COUNTS)
    assert result["both_datasets_improved"]
    fin = result["datasets"]["finre"]
    assert fin["raw"]["questions"] == fin["rl"]["questions"] == 4
    assert fin["rl"]["scored"] == 3
    assert (
        fin["correct_delta"],
        fin["paired_wins"],
        fin["paired_losses"],
        fin["paired_ties"],
    ) == (1, 1, 0, 3)
    assert api._mcnemar(8, 0) == pytest.approx(2 / 256)
    assert api._mcnemar(0, 0) == 1


def test_test_artifacts_require_a_prior_freeze_receipt(tmp_path, experiment):
    config, _, _ = experiment
    target = tmp_path / "frozen"
    api.freeze_selection(config, target, expected_counts=COUNTS)
    already_tested = suite(tmp_path / "test", phase="test")
    with pytest.raises(ValueError, match="retrospectively"):
        api.prepare_test(target, already_tested.parent, "raw")


def test_test_protocol_changes_and_changed_validation_evidence_are_rejected(
    tmp_path, experiment
):
    config, _, candidate = experiment
    target, raw, rl = frozen_tests(tmp_path, config)
    for name in api.NAMES:
        for shard in (rl.parent / name).glob("shard-*"):
            path = shard / "inference/manifest.json"
            changed = api.read(path)
            changed["max_response_tokens"] = 4096
            write(path, changed)
    with pytest.raises(ValueError, match="budgets/sampling"):
        api.aggregate_tests(target, raw, rl, expected_counts=COUNTS)
    # Undo the test budget change, then change which validation tasks succeeded
    # without changing its summary accuracy. The frozen native artifact hash catches it.
    for name in api.NAMES:
        for shard in (rl.parent / name).glob("shard-*"):
            path = shard / "inference/manifest.json"
            changed = api.read(path)
            changed["max_response_tokens"] = 8192
            write(path, changed)
    for shard in (candidate.parent / "nba").glob("shard-*"):
        path = shard / "scores.jsonl"
        changed = api.rows(path)
        for score in changed:
            score["metrics"]["accuracy"] = 1 - score["metrics"]["accuracy"]
        write_rows(path, changed)
    with pytest.raises(ValueError, match="validation artifacts changed"):
        api.aggregate_tests(target, raw, rl, expected_counts=COUNTS)


def test_changed_revisions_require_review_and_identical_inference_sources(
    tmp_path, monkeypatch
):
    first = api.load_evaluation(
        suite(tmp_path / "first"), "validation", expected_counts=COUNTS
    )
    second = api.load_evaluation(
        suite(tmp_path / "second", revision="f" * 40),
        "validation",
        expected_counts=COUNTS,
    )
    with pytest.raises(ValueError, match="source compatibility"):
        api.require_same_protocol([first, second])
    attestation = {
        "repository": str(tmp_path),
        "revisions": [REVISION, "f" * 40],
        "reason": "passive hash metadata only",
    }
    monkeypatch.setattr(
        api.subprocess, "check_output", lambda *a, **k: "same-git-object\n"
    )
    assert api.require_same_protocol([first, second], compatibility=attestation)[
        "compatibility"
    ].startswith("explicit")
    monkeypatch.setattr(
        api.subprocess, "check_output", lambda args, **k: args[-1][:40] + "\n"
    )
    with pytest.raises(ValueError, match="native/model-input source"):
        api.require_same_protocol([first, second], compatibility=attestation)


def repeated_experiment(tmp_path, experiment):
    config, stable, first = copy.deepcopy(experiment)
    raw3 = suite(tmp_path / "raw3", correct={name: [1, 0, 0, 0] for name in api.NAMES})
    config["baselines"].append(str(raw3))
    stable_repeats = [first] + [
        suite(
            tmp_path / ("stable-repeat-" + str(i)),
            adapter=stable,
            correct={"nba": [1, 1, 0, 0], "finre": [1, 1, 1, 0]},
            new_config_hash=True,
        )
        for i in range(2)
    ]
    spiky = checkpoint(tmp_path / "spiky-checkpoint", step=20, content="spiky-policy")
    spiky_repeats = [
        suite(
            tmp_path / ("spiky-repeat-" + str(i)),
            adapter=spiky,
            correct={name: values for name in api.NAMES},
            new_config_hash=True,
        )
        for i, values in enumerate(([1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0]))
    ]
    config["candidates"] = [
        {"trial": "stable", "step": 10, "summaries": [str(p) for p in stable_repeats]},
        {
            "trial": "single-lucky-repeat",
            "step": 20,
            "summaries": [str(p) for p in spiky_repeats],
        },
    ]
    config["required_repeats"] = {"raw": 3, "candidate": 3}
    return config, stable_repeats, spiky_repeats


def test_a_lucky_single_repeat_cannot_beat_a_better_checkpoint_repeat_mean(
    tmp_path, experiment
):
    config, stable, spiky = repeated_experiment(tmp_path, experiment)
    result = api.freeze_selection(config, tmp_path / "frozen", expected_counts=COUNTS)
    assert result["chosen"]["trial"] == "stable"
    assert result["chosen"]["metrics"]["nba"] == {
        "questions": 4,
        "repeats": 3,
        "accuracy": 0.5,
        "correct_mean": 2,
        "scored_mean": 4,
        "empty_predictions_mean": 0,
        "prediction_status_counts_total": {"completed": 12},
    }
    assert result["candidates"][1]["accuracy_range"]["nba"]["maximum"] == 1
    assert result["candidates"][1]["accuracy_range"]["nba"]["mean"] == pytest.approx(
        5 / 12
    )
    assert len(result["chosen"]["validation_repeats"]) == len(stable) == len(spiky) == 3
    assert result["raw_task_correctness_disagreements"]["finre"] == 1
    assert result["chosen"]["repeat_task_correctness_disagreements"] == {
        "nba": 0,
        "finre": 0,
    }


def test_repeat_counts_are_predeclared_and_cannot_be_filled_with_duplicate_runs(
    tmp_path, experiment
):
    config, _, _ = repeated_experiment(tmp_path, experiment)
    config["candidates"][0]["summaries"].pop()
    with pytest.raises(ValueError, match="predeclared candidate repeat count"):
        api.freeze_selection(config, tmp_path / "missing", expected_counts=COUNTS)
    config["candidates"][0]["summaries"].append(config["candidates"][0]["summaries"][0])
    with pytest.raises(ValueError, match="another inference repeat"):
        api.freeze_selection(config, tmp_path / "duplicate", expected_counts=COUNTS)
    config["baselines"].pop()
    with pytest.raises(ValueError, match="predeclared raw repeat count"):
        api.freeze_selection(config, tmp_path / "raw-missing", expected_counts=COUNTS)


def test_checkpoint_repeats_cannot_be_split_into_independent_candidates(
    tmp_path, experiment
):
    config, adapter, _ = experiment
    another = suite(
        tmp_path / "another-repeat",
        adapter=adapter,
        correct={name: [1, 1, 1, 1] for name in api.NAMES},
    )
    config["candidates"].append({"step": 10, "summary": str(another)})
    with pytest.raises(ValueError, match="group its summaries as repeats"):
        api.freeze_selection(config, tmp_path / "frozen", expected_counts=COUNTS)


@pytest.mark.parametrize("changed_file", ["weights", "config"])
def test_repeat_group_requires_identical_weights_and_adapter_config(
    tmp_path, experiment, changed_file
):
    config, _, first = experiment
    other_config = checkpoint(
        tmp_path / "other-config",
        step=10,
        content="changed-policy" if changed_file == "weights" else "policy",
    )
    if changed_file == "config":
        write(other_config / "adapter_config.json", {"r": 16, "lora_alpha": 64})
    another = suite(
        tmp_path / "different-config-repeat", adapter=other_config, new_config_hash=True
    )
    config["candidates"] = [{"step": 10, "summaries": [str(first), str(another)]}]
    with pytest.raises(ValueError, match="same actual adapter weights/config"):
        api.freeze_selection(config, tmp_path / "frozen", expected_counts=COUNTS)


def test_repeat_group_cannot_reuse_one_previous_native_shard(tmp_path, experiment):
    config, stable, _ = repeated_experiment(tmp_path, experiment)
    primary = api.read(stable[0])
    later = api.read(stable[1])
    later["provenance"]["shards"]["nba"][0] = primary["provenance"]["shards"]["nba"][0]
    write(stable[1], later)
    with pytest.raises(ValueError, match="separate native inference runs"):
        api.freeze_selection(config, tmp_path / "frozen", expected_counts=COUNTS)


def test_every_repeat_must_be_complete_and_use_the_same_protocol(tmp_path, experiment):
    config, stable, _ = repeated_experiment(tmp_path, experiment)
    (stable[2].parent / "EVALUATIONS_COMPLETE").unlink()
    with pytest.raises(ValueError, match="completed validation"):
        api.freeze_selection(config, tmp_path / "incomplete", expected_counts=COUNTS)
    (stable[2].parent / "EVALUATIONS_COMPLETE").touch()
    for name in api.NAMES:
        for shard in (stable[2].parent / name).glob("shard-*"):
            path = shard / "inference/manifest.json"
            manifest = api.read(path)
            manifest["episode_timeout_seconds"] = 600
            write(path, manifest)
    with pytest.raises(ValueError, match="budgets/sampling/guidance"):
        api.freeze_selection(
            config, tmp_path / "different-protocol", expected_counts=COUNTS
        )


def flip_validation_correctness_without_changing_summary(summary):
    for shard in (Path(summary).parent / "nba").glob("shard-*"):
        path = shard / "scores.jsonl"
        scores = api.rows(path)
        for score in scores:
            score["metrics"]["accuracy"] = 1 - score["metrics"]["accuracy"]
        write_rows(path, scores)


def test_freeze_rechecks_every_chosen_repeat_not_only_the_first(
    tmp_path, experiment, monkeypatch
):
    config, stable, _ = repeated_experiment(tmp_path, experiment)
    original = api.require_same_protocol

    def mutate_after_first_validation(*args, **kwargs):
        result = original(*args, **kwargs)
        flip_validation_correctness_without_changing_summary(stable[1])
        return result

    monkeypatch.setattr(api, "require_same_protocol", mutate_after_first_validation)
    target = tmp_path / "frozen"
    with pytest.raises(ValueError, match="validation artifacts changed"):
        api.freeze_selection(config, target, expected_counts=COUNTS)
    assert not target.exists()


def test_test_aggregation_rechecks_non_primary_chosen_validation_repeats(
    tmp_path, experiment
):
    config, stable, _ = repeated_experiment(tmp_path, experiment)
    target, raw, rl = frozen_tests(tmp_path, config)
    result = api.aggregate_tests(target, raw, rl, expected_counts=COUNTS)
    assert result["validation_repeat_counts"] == {"raw": 3, "chosen": 3}
    flip_validation_correctness_without_changing_summary(stable[2])
    with pytest.raises(ValueError, match="validation artifacts changed"):
        api.aggregate_tests(target, raw, rl, expected_counts=COUNTS)
