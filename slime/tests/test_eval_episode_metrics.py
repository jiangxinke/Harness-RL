import ast
import asyncio
import copy
import json
import logging
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from slime.rollout.base_types import iter_samples
from slime.rollout.reward_normalization import excluded_from_actor_loss
from slime.rollout.sample_metrics import compute_actor_sample_metrics, compute_group_reward_metrics
from slime.utils.async_utils import gather_or_cancel
from slime.utils.eval_config import EvalDatasetConfig
from slime.utils import metric_utils
from slime.utils.types import Sample
from tqdm import tqdm


def load_rollout_metrics():
    """Execute the production metric bodies without importing GPU engines."""
    source = Path(__file__).resolve().parents[1] / "slime/ray/rollout.py"
    names = {
        "_log_eval_rollout_data", "compute_metrics_from_samples", "_compute_spec_metrics",
        "_compute_prefix_cache_metrics", "_compute_reward_cat_metrics", "_compute_top_p_kept_vocab_metrics",
    }
    nodes = [node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {
        **vars(metric_utils), "Any": Any, "Sample": Sample, "np": np, "torch": torch,
        "excluded_from_actor_loss": excluded_from_actor_loss,
        "compute_actor_sample_metrics": compute_actor_sample_metrics,
        "compute_group_reward_metrics": compute_group_reward_metrics,
        "logging_utils": SimpleNamespace(log=lambda *a, **k: None), "logger": logging.getLogger(__name__),
    }
    # Evaluation-only helpers are loaded from their real module when present.
    from slime.rollout import sample_metrics

    namespace.update(vars(sample_metrics))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return SimpleNamespace(**namespace)


rollout = load_rollout_metrics()


def arguments(*, repeats=1, passrate=False):
    return Namespace(
        custom_eval_rollout_log_function_path=None,
        n_samples_per_eval_prompt=9,
        n_samples_per_prompt=8,
        log_passrate=passrate,
        log_reward_category=None,
        reward_key="train",
        eval_reward_key="eval",
        advantage_estimator="grpo",
        wandb_always_use_train_step=False,
    )


def segment(episode, reward, *, group=None, masked=False, failed=False, truncated=False):
    return Sample(
        index=episode,
        group_index=group,
        rollout_id=episode,
        reward={"train": 0.125, "eval": reward},
        response_length=1,
        loss_mask=[0 if masked else 1],
        remove_sample=failed,
        metadata={"infrastructure_failure": {"kind": "fixture"}} if failed else {},
        status=Sample.Status.TRUNCATED if truncated else Sample.Status.COMPLETED,
    )


def log(monkeypatch, samples, rewards, *, repeats=1, passrate=False, truncated=None):
    emitted = []
    monkeypatch.setattr(rollout.logging_utils, "log", lambda *a, **k: emitted.append((a, k)))
    data = {"fixture": {"samples": samples, "rewards": rewards, "n_samples_per_eval_prompt": repeats}}
    if truncated is not None:
        data["fixture"]["truncated"] = truncated
    result = rollout._log_eval_rollout_data(0, arguments(repeats=repeats, passrate=passrate), data)
    return result, emitted


def test_segment_count_does_not_weight_eval_reward(monkeypatch):
    samples = [segment(0, 1)] * 3 + [segment(1, 0)]
    metrics, emitted = log(monkeypatch, samples, [1, 1, 1, 0])
    assert len(emitted) == 1
    assert metrics["eval/fixture"] == metrics["eval/fixture/reward/mean"] == 0.5
    assert metrics["eval/fixture/episode_reward/mean"] == 0.5
    assert metrics["eval/fixture/reward_groups/eligible_episodes"] == 2


def test_passrate_counts_repeats_once_after_unequal_fanout(monkeypatch):
    samples = [segment(0, 1, group=0)] * 3 + [
        segment(1, 0, group=0), segment(2, 0, group=1), segment(3, 0, group=1)
    ]
    metrics, _ = log(monkeypatch, samples, [1, 1, 1, 0, 0, 0], repeats=2, passrate=True)
    assert metrics["eval/fixture"] == 0.25
    assert metrics["eval/fixture-pass@1"] == 0.25
    assert metrics["eval/fixture-pass@2"] == 0.5
    assert metrics["eval/fixture/reward_groups/total"] == 2


def test_eval_zero_outcomes_remain_when_no_actor_tokens_are_eligible(monkeypatch):
    samples = [segment(0, 1)] * 3 + [segment(1, 0, masked=True), segment(2, 0, failed=True)]
    metrics, _ = log(monkeypatch, samples, [1, 1, 1, 0, 0])
    assert metrics["eval/fixture"] == pytest.approx(1 / 3)
    assert metrics["eval/fixture/episode_reward/mean"] == pytest.approx(1 / 3)
    assert metrics["eval/fixture/reward_groups/eligible_episodes"] == 3
    assert metrics["eval/fixture/infrastructure_failure_count"] == 1
    assert metrics["eval/fixture/role_tokens/unknown"] == 3


def test_disagreeing_segment_eval_rewards_reject_before_logging(monkeypatch):
    with pytest.raises(ValueError, match="inconsistent episode rewards"):
        log(monkeypatch, [segment(0, 1), segment(0, 0)], [1, 0])


def test_eval_rewards_already_per_episode_are_not_replaced_by_train_key(monkeypatch):
    metrics, _ = log(monkeypatch, [segment(0, 1)] * 3 + [segment(1, 0)], [1, 0])
    assert metrics["eval/fixture"] == metrics["eval/fixture/reward/mean"] == 0.5


def test_truncation_is_an_episode_outcome(monkeypatch):
    samples = [segment(0, 1, truncated=True)] * 3 + [segment(1, 0)]
    metrics, _ = log(monkeypatch, samples, [1, 1, 1, 0], truncated=[True, True, True, False])
    assert metrics["eval/fixture-truncated_ratio"] == metrics["eval/fixture/truncated_ratio"] == 0.5
    metrics, _ = log(monkeypatch, samples, [1, 1, 1, 0])
    assert metrics["eval/fixture/truncated_ratio"] == 0.5


def test_native_single_sample_rewards_and_dataset_repeats_stay_compatible(monkeypatch):
    samples = [Sample(reward={"train": 0}, response_length=1) for _ in range(4)]
    metrics, _ = log(monkeypatch, samples, [1, 1, 0, 1], repeats=2, passrate=True)
    assert metrics["eval/fixture"] == metrics["eval/fixture/reward/mean"] == 0.75
    assert metrics["eval/fixture-pass@2"] == 1
    assert metrics["eval/fixture/reward_groups/total"] == 2


def test_explicit_groups_keep_interleaved_episode_rewards_paired(monkeypatch):
    samples = [segment(0, 0, group=0), segment(0, 0, group=1),
               segment(1, 0, group=0), segment(1, 0, group=1)]
    # Identical local rollout IDs in different explicit prompt groups are distinct.
    metrics, _ = log(monkeypatch, samples, [1, 0, 1, 0], repeats=2, passrate=True)
    assert metrics["eval/fixture"] == 0.5
    assert metrics["eval/fixture-pass@2"] == 0.5


def test_per_episode_rewards_follow_first_appearance_before_prompt_regrouping(monkeypatch):
    samples = [segment(0, 0, group=0), segment(1, 0, group=1), segment(0, 0, group=0),
               segment(2, 0, group=0), segment(3, 0, group=1)]
    metrics, _ = log(monkeypatch, samples, [1, 0, 1, 0], repeats=2, passrate=True)
    assert metrics["eval/fixture"] == 0.5
    assert metrics["eval/fixture-pass@2"] == 0.5


def test_incomplete_explicit_groups_do_not_form_a_false_complete_passrate_group(monkeypatch):
    samples = [segment(0, 1, group=0), segment(1, 0, group=1)]
    with pytest.raises(ValueError, match="configured number of episodes per prompt"):
        log(monkeypatch, samples, [1, 0], repeats=2, passrate=True)


def test_reward_and_truncation_counts_must_align_with_segments_or_episodes(monkeypatch):
    samples = [segment(0, 1)] * 3 + [segment(1, 0)]
    with pytest.raises(ValueError, match="one selected reward"):
        log(monkeypatch, samples, [1, 0, 0])
    with pytest.raises(ValueError, match="one truncation flag"):
        log(monkeypatch, samples, [1, 0], truncated=[True])
    metrics, _ = log(monkeypatch, samples, [1, 0], truncated=[True, False])
    assert metrics["eval/fixture-truncated_ratio"] == metrics["eval/fixture/truncated_ratio"] == 0.5


def test_eval_does_not_mutate_masks_identity_or_selected_scores(monkeypatch):
    samples = [segment(0, 0, masked=True), segment(0, 0, failed=True), segment(1, 1)]
    rewards = [0, 0, 1]
    before = copy.deepcopy(samples)
    metrics, _ = log(monkeypatch, samples, rewards)
    assert metrics["eval/fixture"] == 0.5
    assert rewards == [0, 0, 1]
    assert samples == before


def test_no_samples_legacy_output_preserves_selected_rewards_and_passrate(monkeypatch):
    monkeypatch.setattr(rollout.logging_utils, "log", lambda *a, **k: None)
    data = {"fixture": {"rewards": [1, 1, 0, 1], "n_samples_per_eval_prompt": 2}}
    metrics = rollout._log_eval_rollout_data(0, arguments(passrate=True), data)
    assert metrics["eval/fixture"] == 0.75
    assert metrics["eval/fixture-pass@2"] == 1


def test_native_eval_worker_sets_prompt_identity_before_unequal_fanout(monkeypatch):
    """Use the real async worker body with a cached synthetic dataset/provider."""
    source = Path(__file__).resolve().parents[1] / "slime/rollout/sglang_rollout.py"
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.AsyncFunctionDef) and n.name == "eval_rollout_single_dataset")
    config = EvalDatasetConfig(name="fixture", path="fixture", n_samples_per_eval_prompt=2)
    args = Namespace(group_rm=False, multimodal_keys=None, apply_chat_template=False,
                     apply_chat_template_kwargs=None, hf_checkpoint="fixture", rollout_stop=None,
                     rollout_stop_token_ids=None, rollout_skip_special_tokens=True,
                     sglang_enable_deterministic_inference=True, rollout_seed=13,
                     eval_reward_key="eval", reward_key="train")
    dataset = SimpleNamespace(samples=[Sample(prompt="fixture", group_index=99) for _ in range(2)])
    seen = []

    async def generate(args, sample, sampling_params, evaluation):
        assert evaluation
        assert sample.group_index == sample.index // 2
        assert sampling_params["sampling_seed"] == 13 + sample.index % 2
        seen.append(sample.index)
        await asyncio.sleep(0)
        sample.rollout_id = sample.index
        sample.reward = {"train": 0.125, "eval": int(sample.index == 0)}
        sample.response_length = 1
        return [copy.deepcopy(sample) for _ in range(3 if sample.index == 0 else 1)]

    namespace = dict(Any=Any, Namespace=Namespace, EvalDatasetConfig=EvalDatasetConfig,
                     EVAL_PROMPT_DATASET={config.cache_key + ("fixture", False, None, None): dataset},
                     GenerateState=lambda args: SimpleNamespace(concurrency=2), generate_and_rm=generate,
                     gather_or_cancel=gather_or_cancel, iter_samples=iter_samples,
                     copy=copy, json=json, tqdm=tqdm, logger=logging.getLogger(__name__), Sample=Sample)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    data = asyncio.run(namespace["eval_rollout_single_dataset"](args, 7, config))
    monkeypatch.setattr(rollout.logging_utils, "log", lambda *a, **k: None)
    metrics = rollout._log_eval_rollout_data(7, arguments(passrate=True), data)
    assert sorted(seen) == list(range(4))
    assert [sample.index for sample in data["fixture"]["samples"]] == [0, 0, 0, 1, 2, 3]
    assert metrics["eval/fixture"] == 0.25
    assert metrics["eval/fixture-pass@2"] == 0.5
    assert all(sample.group_index == 99 for sample in dataset.samples)
