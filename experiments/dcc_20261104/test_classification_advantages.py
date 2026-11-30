"""Keep small progress small after GRPO; strict correctness dominates it."""

import itertools
import json
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from advantages import classification_advantages
from train_lora import (
    group_advantages,
    validate_native_optimizer_config,
    validate_resume_protocol,
    validate_rollout_environment,
)


def batch(rewards, dataset="nba"):
    return [
        {
            "index": index,
            "dataset": dataset,
            "reward": reward,
            "samples": [
                {
                    "metadata": {
                        "reward_components": {
                            "accuracy": float(reward == 1),
                            "strict_success": float(reward == 1),
                            "partial_credit": reward if reward != 1 else 0,
                        }
                    }
                }
            ],
        }
        for index, reward in enumerate(rewards * 8)
    ]


def test_tiny_all_wrong_progress_is_not_rescaled_to_unit_variance():
    episodes = batch([0.1] * 7 + [0])
    old = group_advantages([episode["reward"] for episode in episodes])
    new, audit = classification_advantages(episodes)
    assert statistics.pstdev(old[:8]) > 0.99
    assert statistics.pstdev(new[:8]) == pytest.approx(0.1 * (7 / 64) ** 0.5)
    assert new[:7] == pytest.approx([0.0125] * 7)
    assert new[7] == pytest.approx(-0.0875)
    assert audit["nba"]["partial_only_active_groups"] == 8
    assert audit["nba"]["mean_abs_primary_advantage"] == 0


@pytest.mark.parametrize("dataset,cap", [("nba", 0.3), ("finre", 0.1)])
def test_every_extreme_partial_assignment_preserves_correct_and_wrong_signs(
    dataset, cap
):
    for correct in range(1, 8):
        for partial in itertools.product((0, cap), repeat=8 - correct):
            values, audit = classification_advantages(
                batch([1] * correct + list(partial), dataset)
            )
            assert min(values[:correct]) > 0
            assert max(values[correct:8]) < 0
            assert sum(values[:8]) == pytest.approx(0, abs=1e-12)
            assert audit[dataset]["incorrect_positive_with_correct_peer"] == 0


@pytest.mark.parametrize("reward", [0, 0.1, 1])
def test_constant_question_rewards_have_zero_advantage(reward):
    values, _ = classification_advantages(batch([reward] * 8))
    assert values == [0] * 64


def test_official_substring_match_does_not_override_strict_answer_guard():
    episodes = batch([0, 1] + [0] * 6)
    episodes[0]["samples"][0]["metadata"]["reward_components"]["accuracy"] = 1
    values, audit = classification_advantages(episodes)
    assert values[0] < 0 < values[1]
    assert audit["nba"]["strict_success_rate"] == 1 / 8


def test_policy_failures_are_zero_without_inventing_partial_components():
    episodes = batch([1] + [0] * 7)
    episodes[1]["samples"][0]["metadata"] = {"termination": "recovery_exhausted"}
    values, _ = classification_advantages(episodes)
    assert values[1] < 0


def test_incompatible_reward_or_question_group_is_rejected():
    episodes = batch([0.1] * 8)
    episodes[0]["reward"] = 0.2
    with pytest.raises(ValueError, match="decompose"):
        classification_advantages(episodes)
    episodes = batch([0.1] * 8)
    episodes[0]["index"] = 8
    with pytest.raises(ValueError, match="question group"):
        classification_advantages(episodes)


def test_resume_cannot_silently_change_advantage_estimator():
    validate_resume_protocol({}, {})
    config = {
        "question_sampling": "coverage-stratified-v2",
        "advantage_protocol": "classification-components-v1",
    }
    validate_resume_protocol(config, dict(config))
    with pytest.raises(ValueError, match="advantage_protocol"):
        validate_resume_protocol(
            config, {"question_sampling": "coverage-stratified-v2"}
        )


@pytest.mark.parametrize("advantage_protocol", ["scalar-zscore-v1", "classification-components-v1"])
def test_reward_guard_version_cannot_change_during_recovery(advantage_protocol):
    prefix = "slime_plugins.stackplanner.classification_rewards:"
    legacy = {"advantage_protocol": advantage_protocol, "reward_function": prefix + "classification_reward"}
    updated = {**legacy, "reward_function": prefix + "classification_reward_v2"}
    historical = {"advantage_protocol": advantage_protocol}
    validate_resume_protocol(legacy, historical)
    validate_resume_protocol(legacy, legacy)
    validate_resume_protocol(updated, updated)
    for wanted, saved in ((updated, historical), (updated, legacy), (legacy, updated)):
        with pytest.raises(ValueError, match="reward_function"):
            validate_resume_protocol(wanted, saved)


def test_native_optimizer_rejects_silently_ignored_reference_kl():
    validate_native_optimizer_config({"clip_epsilon": 0.1, "kl_coefficient": 0})
    with pytest.raises(ValueError, match="reference KL"):
        validate_native_optimizer_config({"kl_coefficient": 0.01})
    with pytest.raises(ValueError, match="clip_epsilon"):
        validate_native_optimizer_config({"clip_epsilon": float("nan")})


@pytest.mark.parametrize("entry", ["classification_reward", "classification_reward_v2"])
def test_excessive_partial_weight_fails_before_rollout_or_gpu_loading(tmp_path, entry):
    data = tmp_path / "rows.jsonl"
    data.write_text(
        json.dumps(
            {
                "metadata": {
                    "benchmark_task": {
                        "benchmark": "dcc_files",
                        "metadata": {"dcc": {"dataset": "finauditing_finre"}},
                    }
                }
            }
        )
        + "\n"
    )
    config = {
        "data_path": str(data),
        "advantage_protocol": "classification-components-v1",
        "reward_function": "slime_plugins.stackplanner.classification_rewards:" + entry,
        "reward_config": {"shaping": {"partial_weight": 0.2}},
    }
    with pytest.raises(ValueError, match="finauditing_finre partial weight"):
        validate_rollout_environment(config)
    config["reward_config"]["shaping"]["partial_weight"] = 0.1
    validate_rollout_environment(config)


def test_mixed_rows_cannot_silently_use_another_reward_guard(tmp_path):
    prefix = "slime_plugins.stackplanner.classification_rewards:"
    settings = tmp_path / "finre.json"
    settings.write_text(json.dumps({
        "reward_function": prefix + "classification_reward",
        "reward_config": {"shaping": {"partial_weight": .1}},
    }))
    data = tmp_path / "rows.jsonl"
    data.write_text(json.dumps({
        "_training_config": str(settings),
        "metadata": {"benchmark_task": {"benchmark": "dcc_files", "metadata": {
            "dcc": {"dataset": "finauditing_finre"},
        }}},
    }) + "\n")
    config = {"data_path": str(data), "advantage_protocol": "classification-components-v1",
              "reward_function": prefix + "classification_reward_v2"}
    with pytest.raises(ValueError, match="same bounded classification reward_function"):
        validate_rollout_environment(config)
    settings.write_text(json.dumps({"reward_function": config["reward_function"]}))
    validate_rollout_environment(config)
