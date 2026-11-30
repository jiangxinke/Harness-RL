"""Scalar adapters to existing native metrics; never change offline scoring."""

from dataclasses import replace

CLAUSE_REWARDS = {
    "alignment-f1-times-rouge-l": "slime_plugins.stackplanner.benchmark_data:clause_reward",
    "matched-rouge-l": "experiments.dcc_mixed_20261111.rewards:clause_rougel_reward",
}
DEFAULT_CLAUSE_REWARD = "alignment-f1-times-rouge-l"


def clause_rougel_reward(outcome, config):
    from slime_plugins.stackplanner.benchmark_data import clause_reward

    result = clause_reward(outcome, config)
    if result.infrastructure_failure:
        return result
    return replace(
        result,
        value=float(result.components.get("rouge_l", 0.0)),
        detail="CLAUSE native matched-group ROUGE-L; unmatched/unfinished predictions receive zero; coverage recorded separately",
    )
