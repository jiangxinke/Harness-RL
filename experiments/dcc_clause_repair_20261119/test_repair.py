import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location("clause_repair_" + name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quote_diagnostics_do_not_treat_whitespace_or_two_source_spans_as_rewritten_outputs():
    module = load("rewards")
    findings = [{"text": "First.\nSecond."}, {"text": "First. Second."}, {"text": "Invented."}]
    before = json.dumps(findings)
    result = module.quotation_diagnostics("First.\nSecond.", findings)
    assert result["exact_contiguous_quote_rate"] == pytest.approx(1 / 3)
    assert result["whitespace_contiguous_quote_rate"] == pytest.approx(2 / 3)
    assert json.dumps(findings) == before


def test_corrected_reward_keeps_alignment_penalties_and_only_adds_observations(monkeypatch):
    from slime_plugins.stackplanner import benchmark_data
    from slime_plugins.stackplanner.rewards import RewardResult

    expected = RewardResult(.08, {"custom_f1": .1, "rouge_l": .8})
    monkeypatch.setattr(benchmark_data, "clause_reward", lambda outcome, config: expected)
    task = SimpleNamespace(files=[SimpleNamespace(text="One. Middle. Two.")])
    # Non-contiguous, real source sentences need not form a whole-source substring.
    outcome = SimpleNamespace(status="completed", final_answer='[{"text":"One. Two.","explanation":"Conflict."}]',
                              verifier={"benchmark_task": task})
    result = load("rewards").clause_repair_reward(outcome, {})
    assert result.value == expected.value
    assert result.components["exact_contiguous_quote_rate"] == 0
    assert result.components["custom_f1"] == .1


def test_conditional_rouge_cannot_select_a_checkpoint_that_loses_coverage():
    module = load("selection")
    base = {"matched_documents": 11, "alignment_f1_macro": .3,
            "rouge_l_all_questions_zero_for_no_match": .32}
    candidate = {"step": 100, "quality": {**base, "matched_documents": 8,
                 "matched_document_rouge_l": .81, "alignment_f1_times_rouge_l_macro": .4}}
    assert module.choose_checkpoint(base, [candidate]) is None
    better = {"step": 10, "quality": {**base, "matched_documents": 12,
              "matched_document_rouge_l": .65, "alignment_f1_times_rouge_l_macro": .3}}
    assert module.choose_checkpoint(base, [candidate, better]) is better


def test_tied_or_lower_training_objective_cannot_be_reported_as_an_improved_checkpoint():
    module = load("selection")
    baseline = {"matched_documents": 11, "alignment_f1_macro": .3,
                "rouge_l_all_questions_zero_for_no_match": .32,
                "matched_document_rouge_l": .65, "alignment_f1_times_rouge_l_macro": .2}
    tied = {"step": 5, "quality": dict(baseline)}
    lower = {"step": 10, "quality": {**baseline, "alignment_f1_times_rouge_l_macro": .19}}
    assert module.choose_checkpoint(baseline, [tied, lower]) is None
    improved = {"step": 20, "quality": {**baseline, "alignment_f1_times_rouge_l_macro": .21}}
    assert module.choose_checkpoint(baseline, [tied, lower, improved]) is improved


def test_quality_requires_complete_fixed_scores_and_counts_no_match_as_zero():
    module = load("selection")
    rows = [{"task_id": "a", "status": "scored", "metrics": {
        "n": 2, "m": 1, "FP": 0, "FN": 1, "text_scores": {"rouge-l": .8}}},
        {"task_id": "b", "status": "scored", "metrics": {
            "n": 2, "m": 4, "FP": 4, "FN": 2, "text_scores": None}}]
    result = module.quality(rows, expected=2)
    assert result["matched_documents"] == 1
    assert result["rouge_l_all_questions_zero_for_no_match"] == .4
    assert result["alignment_f1_times_rouge_l_macro"] == pytest.approx(.8 / 3)
    with pytest.raises(ValueError, match="exactly once"):
        module.quality([rows[0], rows[0]], expected=2)
    with pytest.raises(ValueError, match="completed"):
        module.quality([rows[0], {**rows[1], "status": "error"}], expected=2)


def test_aggregate_score_gain_cannot_hide_new_empty_arrays():
    module = load("selection")
    baseline = {"matched_documents": 11, "alignment_f1_macro": .3,
                "rouge_l_all_questions_zero_for_no_match": .32,
                "matched_document_rouge_l": .65, "alignment_f1_times_rouge_l_macro": .2,
                "empty_arrays": 0}
    improved = {"step": 5, "quality": {**baseline, "alignment_f1_times_rouge_l_macro": .25}}
    empty = {"step": 10, "quality": {**improved["quality"], "empty_arrays": 1,
                                     "alignment_f1_times_rouge_l_macro": .3}}
    assert module.choose_checkpoint(baseline, [empty]) is None
    assert module.choose_checkpoint(baseline, [empty, improved]) is improved


def test_training_excludes_evaluation_identity_family_and_identical_document():
    from dcc_harness.data import InputFile, Task

    def task(index, group=None, text=None):
        return Task(id=str(index), benchmark="clause", split="train", prompt="Audit.",
                    gold=[{}], files=(InputFile(name="document.txt", text=text or f"Contract {index}."),), group_id=group)

    held = task("held", group="family", text="Shared contract.")
    tasks = [held, task("other-family-id", group="family"), task("other-copy-id", text="Shared contract.")]
    tasks += [task(i) for i in range(8)]
    rows = [{"metadata": {"benchmark_task": item.to_dict()}} for item in tasks]
    kept = load("prepare").filter_rows(rows, [held])
    assert [row["metadata"]["benchmark_task"]["id"] for row in kept] == [str(i) for i in range(8)]


def test_malformed_delivery_stays_a_zero_reward_instead_of_crashing_diagnostics(monkeypatch):
    from slime_plugins.stackplanner import benchmark_data
    from slime_plugins.stackplanner.rewards import RewardResult

    zero = RewardResult(0.0, {}, detail="malformed policy delivery")
    monkeypatch.setattr(benchmark_data, "clause_reward", lambda outcome, config: zero)
    outcome = SimpleNamespace(status="completed", final_answer="[{", verifier={})
    assert load("rewards").clause_repair_reward(outcome, {}) is zero


@pytest.mark.parametrize("separate_resources", [False, True])
@pytest.mark.parametrize("frozen_use_eval_sampling", [False, True])
@pytest.mark.parametrize("evaluation_location", ["shared", "remote", "local"])
def test_fresh_preparation_rebinds_workers_and_keeps_train_eval_budgets_equal(
    tmp_path, monkeypatch, separate_resources, frozen_use_eval_sampling, evaluation_location
):
    import sys

    from dcc_harness.data import InputFile, Task

    module = load("prepare")
    separate_evaluation = evaluation_location != "shared"
    held = []
    selections = []
    for split in ("validation", "test"):
        tasks = [Task(id=f"{split}-{i}", benchmark="clause", split=split, prompt="Audit.",
                      gold=[{}], files=(InputFile(name="document.txt", text=f"{split} {i}."),))
                 for i in range(21)]
        held.extend(tasks)
        source = tmp_path / (split + ".jsonl")
        source.write_text("".join(json.dumps(task.to_dict()) + "\n" for task in tasks))
        selection = tmp_path / (split + ".json")
        selection.write_text(json.dumps({"source": str(source), "scoring_source": str(source),
                                         "ids": [task.id for task in tasks], "training_use": False}))
        selections.append(selection)
    training = [Task(id=f"train-{i}", benchmark="clause", split="train", prompt="Audit.",
                     gold=[{}], files=(InputFile(name="document.txt", text=f"Training {i}."),))
                for i in range(8)]
    source_rows = tmp_path / "mixed.jsonl"
    source_rows.write_text("".join(json.dumps({"metadata": {"benchmark_task": task.to_dict()},
                                               "_training_config": "/old/mixed.json",
                                               "_training_dataset": "mixed"}) + "\n" for task in training))
    source_config = tmp_path / "source.json"
    source_config.write_text(json.dumps({"resume_from": "/old/adapter", "mode": "all-roles",
                                         "reward_config": {"resource_root": "lexical-training-resources"},
                                         "max_response_tokens": 8192}))
    output = tmp_path / "prepared"
    monkeypatch.setattr(sys, "argv", ["prepare", "--source-config", str(source_config),
        "--source-rows", str(source_rows), "--validation-selection", str(selections[0]),
        "--test-selection", str(selections[1]), "--repo-root", str(tmp_path / "repo"),
        "--output", str(output), "--save-root", str(tmp_path / "saves"), "--server", "localhost:1234",
        "--scoring-python", sys.executable, "--semantic-review", "--serving-node", "train-node.invalid"])
    if separate_resources:
        sys.argv.extend(["--evaluation-resource-root", str(tmp_path / "full-evaluation-resources")])
        sys.argv.extend(["--syntax-grammar-backend", "sglang"])
    if frozen_use_eval_sampling:
        sys.argv.append("--frozen-use-eval-sampling")
        sys.argv.append("--capped-repetition-feedback")
        sys.argv.append("--source-ready-no-reread")
        sys.argv.append("--compact-reporter")
    if separate_evaluation:
        sys.argv.extend(["--evaluation-server", "evaluation.invalid:2345"])
        if evaluation_location == "remote":
            sys.argv.extend(["--evaluation-serving-node", "evaluation-node.invalid"])
    module.main()
    train = json.loads((output / "train.json").read_text())
    evaluation = json.loads((output / "eval.json").read_text())
    assert train["mode"] == "central-only" and train["resume_from"] == ""
    evaluation_server = "evaluation.invalid:2345" if separate_evaluation else "localhost:1234"
    assert train["actor_base_url"] == train["frozen_base_url"] == "http://localhost:1234/v1"
    assert evaluation["actor_base_url"] == evaluation["frozen_base_url"] == f"http://{evaluation_server}/v1"
    assert train["frozen_use_eval_sampling"] is frozen_use_eval_sampling
    assert train["frozen_syntax_grammar_backend"] == ("sglang" if separate_resources else None)
    assert evaluation["frozen_syntax_grammar_backend"] == train["frozen_syntax_grammar_backend"]
    assert evaluation["frozen_use_eval_sampling"] is frozen_use_eval_sampling
    assert json.loads((output / "recipe.json").read_text())["frozen_use_eval_sampling"] is frozen_use_eval_sampling
    assert train["max_response_tokens"] == evaluation["max_response_tokens"] == 16384
    assert train["max_context_tokens"] > 65536
    assert train["reward_config"]["resource_root"] == "lexical-training-resources"
    assert evaluation["reward_config"]["resource_root"] == (
        str(tmp_path / "full-evaluation-resources") if separate_resources else "lexical-training-resources")
    rows = [json.loads(line) for line in (output / "clause-train.jsonl").read_text().splitlines()]
    assert all(row["_training_config"] == str(output / "train.json")
               and row["_training_dataset"] == "clause" for row in rows)
    stage = json.loads((output / "stage-training.json").read_text())
    commands = json.loads((output / "commands.json").read_text())
    training_command = stage["command"]
    assert training_command[training_command.index("--server") + 1] == "localhost:1234"
    assert training_command[training_command.index("--serving-node") + 1] == "train-node.invalid"
    for name in ["raw_validation", "raw_test", "checkpoint_validation_template", "final_test_template"]:
        command = commands[name]
        if separate_resources:
            assert command[command.index("--syntax-grammar-backend") + 1] == "sglang"
        else:
            assert "--syntax-grammar-backend" not in command
        assert command[command.index("--server") + 1] == evaluation_server
        if evaluation_location == "local":
            assert "--serving-node" not in command
        else:
            assert command[command.index("--serving-node") + 1] == (
                "evaluation-node.invalid" if separate_evaluation else "train-node.invalid")
    recipe = json.loads((output / "recipe.json").read_text())
    assert recipe["evaluation_shares_training_endpoint"] is not separate_evaluation
    expected_environment = {"SP_CLAUSE_QUOTE_REVIEW": "1", "SP_CLAUSE_SEMANTIC_REVIEW": "1"}
    expected_environment["SP_CLAUSE_CAPPED_REPETITION_FEEDBACK"] = "1" if frozen_use_eval_sampling else "0"
    expected_environment["SP_CLAUSE_SOURCE_READY_NO_REREAD"] = "1" if frozen_use_eval_sampling else "0"
    expected_environment["SP_CLAUSE_COMPACT_REPORTER"] = "1" if frozen_use_eval_sampling else "0"
    if separate_resources:
        expected_environment["SP_CLAUSE_SYNTAX_GRAMMAR"] = "1"
    assert stage["environment"] == commands["quote_review_environment"] == expected_environment
    with pytest.raises(FileExistsError):
        module.main()
    sys.argv[sys.argv.index("--output") + 1] = str(tmp_path / "another-preparation")
    with pytest.raises(FileExistsError, match="existing local training run"):
        module.main()
