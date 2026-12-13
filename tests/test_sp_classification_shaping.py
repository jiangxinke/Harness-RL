"""Training-only shaping must not reward official-parser ambiguity or all-label spam."""

import pytest
from slime_plugins.stackplanner import classification_rewards as api
from slime_plugins.stackplanner.classification_rewards import classification_credit


def test_nba_dense_credit_requires_correct_decision_before_private_fields():
    gold = {
        "answer": True,
        "illegal_operation": "Operation A",
        "problematic_team": "Team B",
    }
    good = "Answer: True. Illegal Operation: Operation A. Problematic Team: Team B"
    partly = "Answer: True. Illegal Operation: Operation A. Problematic Team: Team C"
    wrong = "Answer: False. Illegal Operation: Operation A. Problematic Team: Team B"
    assert classification_credit("rulearena_nba", good, gold, 1)[0] == 1
    score, components = classification_credit("rulearena_nba", partly, gold, 0)
    assert 0 < score <= 0.3
    assert components["decision_correct"] == components["operation_correct"] == 1
    assert components["team_correct"] == 0
    assert classification_credit("rulearena_nba", wrong, gold, 0)[0] == 0


def test_nba_native_substring_success_cannot_reward_both_boolean_answers():
    gold = {"answer": False, "illegal_operation": "", "problematic_team": ""}
    score, components = classification_credit(
        "rulearena_nba", "Answer: True\nAnswer: False", gold, 1
    )
    assert score == 0
    assert components["answer_valid"] == 0


@pytest.mark.parametrize(
    "answer", ["Reversal", '"Reversal"', '{"label":"Reversal"}', '["Reversal"]']
)
def test_finre_unambiguous_correct_class_has_full_credit(answer):
    score, components = classification_credit(
        "finauditing_finre", answer, {"answer": "Reversal"}, 1
    )
    assert score == 1
    assert components["answer_valid"] == 1


@pytest.mark.parametrize(
    "answer",
    [
        "Reversal or Inappropriateness",
        '["Reversal", "CombinationErr"]',
        '{"label":"Reversal", "answer":"CombinationErr"}',
        '{"answer":"Reversal", "answer":"CombinationErr"}',
        "not Reversal",
    ],
)
def test_finre_ambiguous_official_substring_matches_receive_no_shaping_credit(answer):
    score, components = classification_credit(
        "finauditing_finre", answer, {"answer": "Reversal"}, 1
    )
    assert score == 0
    assert components["answer_valid"] == 0


def test_finre_partial_credit_is_bounded_and_only_for_the_correct_relation_family():
    good = {"answer": "Inappropriateness"}
    score, components = classification_credit("finauditing_finre", "Reversal", good, 0)
    assert 0 < score <= 0.1
    assert components["relation_family_correct"] == 1
    assert classification_credit("finauditing_finre", "CombinationErr", good, 0)[0] == 0
    assert (
        classification_credit(
            "finauditing_finre", "Reversal", {"answer": "CombinationErr"}, 0
        )[0]
        == 0
    )


def test_correctness_dominates_every_allowed_partial_score():
    gold = {"answer": True, "illegal_operation": "A", "problematic_team": "B"}
    correct, _ = classification_credit(
        "rulearena_nba",
        "Answer: True. Illegal Operation: A. Problematic Team: B",
        gold,
        1,
    )
    partial, _ = classification_credit(
        "rulearena_nba",
        "Answer: True. Illegal Operation: A. Problematic Team: C",
        gold,
        0,
    )
    assert correct - 0.02 > partial


def test_invalid_shaping_weight_and_other_benchmarks_are_rejected():
    with pytest.raises(ValueError):
        classification_credit(
            "finauditing_finre",
            "Reversal",
            {"answer": "Reversal"},
            1,
            partial_weight=float("nan"),
        )
    with pytest.raises(ValueError):
        classification_credit("clause", "[]", {}, 0)
    with pytest.raises(ValueError, match="finauditing_finre partial weight"):
        classification_credit("finauditing_finre", "Reversal", {"answer": "Reversal"}, 1, partial_weight=.2)


NBA_GOLD = {"answer": True, "illegal_operation": "A", "problematic_team": "B"}
NBA_ANSWER = "Answer: True. Illegal Operation: A. Problematic Team: B."


def credit_v2(text, gold=None, accuracy=1):
    return classification_credit(
        "rulearena_nba", text, NBA_GOLD if gold is None else gold, accuracy,
        guard_protocol="consistent-fields-v2",
    )


@pytest.mark.parametrize("text", [
    NBA_ANSWER + " " + NBA_ANSWER,
    NBA_ANSWER + "\nThe same finding is explained here.\n\n" + NBA_ANSWER,
    NBA_ANSWER + "\n\nA complete explanation remains a separate paragraph.\n\n" + NBA_ANSWER,
    "Answer: True.\nIllegal Operation: A.\nProblematic Team: B.\n" * 2,
    "Answer:\nTrue.\nIllegal Operation:\nA.\nProblematic Team:\nB.\n" * 2,
    NBA_ANSWER + "\nanswer: true\nillegal operation: a\nproblematic team: b",
    NBA_ANSWER + "\nIllegal Operation: A.\nProblematic Team: B.",
])
def test_v2_only_recovers_consistent_native_correct_complete_declarations(text):
    assert classification_credit("rulearena_nba", text, NBA_GOLD, 1)[0] == 0
    score, components = credit_v2(text)
    assert score == components["strict_success"] == components["answer_valid"] == 1
    assert components["decision_correct"] == components["operation_correct"] == components["team_correct"] == 1
    assert components["partial_credit"] == 0


@pytest.mark.parametrize("text", [
    NBA_ANSWER + " Answer: False.",
    NBA_ANSWER + " Answer: True. Illegal Operation: C. Problematic Team: B.",
    NBA_ANSWER + " Answer: True. Illegal Operation: A. Problematic Team: C.",
    NBA_ANSWER + " Illegal Operation: C.",
    NBA_ANSWER + " Problematic Team: C.",
    "Answer: True.\nAnswer: True.",
    "Answer: True. Illegal Operation: A.\nAnswer: True. Problematic Team: B.",
    NBA_ANSWER + "\nAnswer: True.",
    "Illegal Operation: A.\n" + NBA_ANSWER,
    NBA_ANSWER + "\n" + NBA_ANSWER + "\nAnswer: maybe.",
    NBA_ANSWER + "\nIllegal Operation:",
    NBA_ANSWER + "\nProblematic Team:",
    NBA_ANSWER + "\nProblematic Team: BC.",
    NBA_ANSWER + "\nIllegal Operation: A or C.",
    NBA_ANSWER + "\nProblematic Team: B/C.",
    NBA_ANSWER + "\nor C\n" + NBA_ANSWER,
    NBA_ANSWER + "\nand Team C\n" + NBA_ANSWER,
    NBA_ANSWER + "\nor Team: C\n" + NBA_ANSWER,
    NBA_ANSWER + "\n(or C)\n" + NBA_ANSWER,
    NBA_ANSWER + "\n(C)\n" + NBA_ANSWER,
    NBA_ANSWER + "\nC\n" + NBA_ANSWER,
    NBA_ANSWER + "\n- C\n" + NBA_ANSWER,
    NBA_ANSWER + "\n1. C\n" + NBA_ANSWER,
])
def test_v2_rejects_conflicting_incomplete_or_malformed_declarations(text):
    score, components = credit_v2(text)
    assert score == components["strict_success"] == 0


def test_v2_recovery_requires_native_correctness_and_full_gold_match():
    repeated = NBA_ANSWER + "\n" + NBA_ANSWER
    assert credit_v2(repeated, accuracy=0) == classification_credit("rulearena_nba", repeated, NBA_GOLD, 0)
    assert credit_v2(repeated, accuracy=0)[0] == 0
    assert credit_v2(repeated, gold={**NBA_GOLD, "illegal_operation": "C"})[0] == 0
    assert credit_v2(repeated, gold={**NBA_GOLD, "problematic_team": "C"})[0] == 0
    assert credit_v2(repeated, gold={"answer": False})[0] == 0


@pytest.mark.parametrize("text", [
    "Answer: False.\nAnswer: False.",
    "Answer: False. Illegal Operation: A. Problematic Team: B.\n" * 2,
    "Answer: False.\nIllegal Operation: A.\nAnswer: False.\nIllegal Operation: A.",
])
def test_v2_false_declarations_only_require_false_and_consistent_optional_fields(text):
    score, components = credit_v2(text, gold={"answer": False})
    assert score == components["strict_success"] == components["decision_correct"] == 1
    assert components["operation_correct"] == components["team_correct"] == 0


@pytest.mark.parametrize("text", [
    "Answer: False. Illegal Operation: A.\nAnswer: False. Illegal Operation: C.",
    "Answer: False. Problematic Team: B.\nAnswer: False. Problematic Team: C.",
    "Answer: False.\nAnswer: True.",
    "Answer: False.\nAnswer: False. Illegal Operation: A/C.",
    "Answer: False.\nAnswer: False. Problematic Team:",
])
def test_v2_false_optional_fields_cannot_contradict_or_contain_alternatives(text):
    assert credit_v2(text, gold={"answer": False})[0] == 0


@pytest.mark.parametrize("text,accuracy", [
    (NBA_ANSWER, 1),
    (NBA_ANSWER + "\nAn explanation follows the final field.", 1),
    ("Answer: True. Illegal Operation: A. Problematic Team: C.", 0),
    ("Answer: False.", 0),
])
def test_v2_never_changes_existing_single_answer_or_partial_results(text, accuracy):
    assert credit_v2(text, accuracy=accuracy) == classification_credit("rulearena_nba", text, NBA_GOLD, accuracy)


@pytest.mark.parametrize("text", ["Reversal", '{"label":"Inappropriateness"}', 'Reversal or CombinationErr', '[]'])
@pytest.mark.parametrize("accuracy", [0, 1])
def test_v2_does_not_change_any_finre_credit(text, accuracy):
    arguments = ("finauditing_finre", text, {"answer": "Reversal"}, accuracy)
    assert classification_credit(*arguments, guard_protocol="consistent-fields-v2") == classification_credit(*arguments)


def test_guard_protocol_is_explicit_and_versioned():
    for protocol in [None, "v2", "", [], True]:
        with pytest.raises(ValueError, match="guard protocol"):
            classification_credit("rulearena_nba", NBA_ANSWER, NBA_GOLD, 1, guard_protocol=protocol)


def test_versioned_wrappers_bind_their_guard_without_config_override(monkeypatch):
    from types import SimpleNamespace

    from dcc_harness.data import Task
    from slime_plugins.stackplanner import benchmark_data
    from slime_plugins.stackplanner.rewards import EpisodeOutcome, RewardResult

    native = RewardResult(1.0, {"accuracy": 1.0, "policy_completed": 1.0})
    monkeypatch.setattr(benchmark_data, "dcc_reward", lambda outcome, config: native)
    context = SimpleNamespace(resources={"dcc": {"labels": {"synthetic": {"gold": NBA_GOLD}}}})
    monkeypatch.setattr(benchmark_data, "_dcc_training_context", lambda *a, **kw: (context, None, None))
    task = Task(id="synthetic", benchmark="dcc_inline", split="train", prompt="Synthetic task",
                metadata={"dcc": {"dataset": "rulearena_nba"}})
    outcome = EpisodeOutcome("synthetic", "unused", NBA_ANSWER + "\n" + NBA_ANSWER,
                             verifier={"benchmark_task": task})
    old = api.classification_reward(outcome, {})
    new = api.classification_reward_v2(outcome, {})
    assert old.value == old.components["strict_success"] == 0
    assert new.value == new.components["strict_success"] == 1
    assert old.detail == "classification-shaping-v1; native accuracy retained; bounded train-only field/family credit"
    assert "consistent-fields-v2" in new.detail
    canonical = api.classification_reward_v3(outcome, {})
    assert canonical.value == 0
    assert "canonical-single-fields-v3" in canonical.detail
    single = EpisodeOutcome("synthetic", "unused", NBA_ANSWER, verifier={"benchmark_task": task})
    assert api.classification_reward_v3(single, {}).value == 1
    for entry in [api.classification_reward, api.classification_reward_v2, api.classification_reward_v3]:
        with pytest.raises(ValueError, match="unsupported classification shaping"):
            entry(outcome, {"shaping": {"guard_protocol": "consistent-fields-v2"}})
        assert entry(EpisodeOutcome("synthetic", "unused", "", status="unfinished"), {}) is native


def credit_v3(text, gold=None, accuracy=1):
    return classification_credit(
        "rulearena_nba", text, NBA_GOLD if gold is None else gold, accuracy,
        guard_protocol="canonical-single-fields-v3",
    )


@pytest.mark.parametrize("text,accuracy", [
    ("Answer: True. Illegal Operation: A. Problematic Team: B or C.", 1),
    ("Answer: True. Illegal Operation: A. Problematic Team: B/C.", 1),
    ("Answer: True. Illegal Operation: A. Problematic Team: B and C.", 1),
    ("Answer: True. Illegal Operation: A. Problematic Team: B, C.", 1),
    (NBA_ANSWER + "\nor C", 1),
    (NBA_ANSWER + "\nand Team C", 1),
    (NBA_ANSWER + "\n(C)", 1),
    (NBA_ANSWER + "\n(C).", 1),
    (NBA_ANSWER + "\nTeam C.", 1),
    (NBA_ANSWER + "\n(Team C).", 1),
    (NBA_ANSWER + "\nOperation C.", 1),
    (NBA_ANSWER + "\n- C", 1),
    ("Answer: True. Illegal Operation: A or C. Problematic Team: B.", 0),
    ("Answer: True. Illegal Operation: A/C. Problematic Team: B.", 0),
    ("Answer: True. Illegal Operation: A.", 0),
    (NBA_ANSWER + "\n" + NBA_ANSWER, 1),
    (NBA_ANSWER + "\nProblematic Team: B.", 1),
])
def test_v3_canonical_single_answer_rejects_alternatives_and_incomplete_fields(text, accuracy):
    score, components = credit_v3(text, accuracy=accuracy)
    assert score == components["strict_success"] == components["answer_valid"] == 0


@pytest.mark.parametrize("text", [
    "Answer: False or True.",
    "Answer: False/True.",
    "Answer: False.\nor True",
])
def test_v3_rejects_boolean_alternatives_even_when_the_official_false_substring_matches(text):
    assert credit_v3(text, gold={"answer": False})[0] == 0


@pytest.mark.parametrize("text", [
    NBA_ANSWER,
    NBA_ANSWER + "\nAn explanation follows the final field.",
    "Analysis precedes the conclusion.\n" + NBA_ANSWER,
])
def test_v3_preserves_native_correct_single_canonical_answers(text):
    score, components = credit_v3(text)
    assert score == components["strict_success"] == components["answer_valid"] == 1
    assert components["decision_correct"] == components["operation_correct"] == components["team_correct"] == 1


def test_v3_keeps_bounded_dense_credit_for_one_complete_wrong_selection():
    score, components = credit_v3(
        "Answer: True. Illegal Operation: A. Problematic Team: C.", accuracy=0,
    )
    assert score == pytest.approx(.2)
    assert components["decision_correct"] == components["operation_correct"] == 1
    assert components["team_correct"] == components["strict_success"] == 0
    assert components["answer_valid"] == 1
    assert credit_v3("Answer: False.", accuracy=0)[0] == 0


@pytest.mark.parametrize("text", ["Reversal", '{"label":"Inappropriateness"}', 'Reversal or CombinationErr', '[]'])
@pytest.mark.parametrize("accuracy", [0, 1])
def test_v3_keeps_finre_rewards_unchanged(text, accuracy):
    arguments = ("finauditing_finre", text, {"answer": "Reversal"}, accuracy)
    assert classification_credit(*arguments, guard_protocol="canonical-single-fields-v3") == classification_credit(*arguments)


@pytest.mark.parametrize("text,expected_native", [
    ("Answer: True. Illegal Operation: A. Problematic Team: B/C.", 1),
    ("Answer: True. Illegal Operation: A. Problematic Team: B or C.", 1),
    ("Answer: True. Illegal Operation: A/C. Problematic Team: B.", 0),
])
def test_v3_rejects_alternatives_using_the_actual_native_scorer(text, expected_native):
    from dcc_harness.evaluation.dcc.rulearena_nba import _score

    native = _score({}, {"gold": NBA_GOLD, "metadata": {"complexity": 0}}, text, {}, None)
    assert native["accuracy"] == expected_native
    # Preserve the recorded older objectives; switching requires a new recipe.
    for protocol in ["single-fields-v1", "consistent-fields-v2"]:
        assert classification_credit("rulearena_nba", text, NBA_GOLD,
                                     native["accuracy"], guard_protocol=protocol)[0] > 0
    assert credit_v3(text, accuracy=native["accuracy"])[0] == 0
