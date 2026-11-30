import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from finish_experiment import selection_key


def summary(nba, clause, finre, empty=0):
    return {"nba": {"accuracy": nba, "empty_text": empty},
            "clause": {"rouge_l": clause}, "finre": {"accuracy": finre}}


def test_one_large_gain_cannot_hide_another_dataset_regression():
    baseline = summary(.2, .6, .6)
    balanced = summary(.25, .65, .65)
    regressed = summary(.15, .9, .9)
    assert selection_key(balanced, baseline) > selection_key(regressed, baseline)


def test_incomplete_scoring_cannot_select_a_checkpoint():
    with pytest.raises(ValueError, match="complete"):
        selection_key(summary(.3, None, .8), summary(.2, .6, .6))


def test_empty_output_is_a_selection_penalty():
    baseline = summary(.2, .6, .6)
    assert selection_key(summary(.25, .65, .65), baseline) > selection_key(summary(.3, .7, .7, 1), baseline)


def test_conditional_rouge_gain_cannot_hide_clause_coverage_loss():
    baseline = summary(.2, .6, .6)
    baseline["clause"].update(questions=21, text_score_documents=10, rouge_l_all_questions_zero_for_no_match=.3)
    balanced = summary(.25, .65, .65)
    balanced["clause"].update(text_score_documents=11, rouge_l_all_questions_zero_for_no_match=.34)
    regressed = summary(.3, .9, .7)
    regressed["clause"].update(text_score_documents=3, rouge_l_all_questions_zero_for_no_match=.13)
    assert selection_key(balanced, baseline) > selection_key(regressed, baseline)
